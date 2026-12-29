"""Select FLUX.2 blocks to skip without changing modules, weights or layer IDs.

The budget counts active backbone parameters, excluding LoRA A/B factors.
All weights remain loaded; an instance-local forward skips marked blocks before
checkpointing. DiffSynth source and the model class remain unchanged.
For training, attach after LoRA initialization and before optimizer creation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open

from diffsynth.core.gradient import gradient_checkpoint_forward
from diffsynth.models.flux2_dit import Flux2DiT


COLLECTIONS = ("transformer_blocks", "single_transformer_blocks")


@dataclass(frozen=True)
class LayerPruneReport:
    importance_path: str
    importance_sha256: str
    method: str | None
    target_params_b: float
    target_parameters: int
    original_parameters: int
    shared_parameters: int
    active_parameters: int
    kept_layers: tuple[str, ...]
    skipped_layers: tuple[str, ...]
    layer_parameters: dict[str, int]
    layer_scores: dict[str, float]
    original_lora_parameters: int = 0
    active_lora_parameters: int = 0
    mode: str = "skip"

    def stats(self):
        """JSON-serializable provenance; all layer names refer to the original model."""
        return asdict(self)


def read_layer_importance(path):
    """Read Amber/TinyFusion score files without loading the generator."""
    path = Path(path).expanduser().resolve()
    scores = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata_text = (handle.metadata() or {}).get("layer_importance")
        metadata = json.loads(metadata_text) if metadata_text else {}
        if not isinstance(metadata, dict):
            raise ValueError("layer_importance metadata must be an object")
        if metadata.get("format", "styletransfer.layer_importance.v1") != "styletransfer.layer_importance.v1":
            raise ValueError("Unsupported layer importance format")
        if metadata.get("score_direction", "higher_is_more_important") != "higher_is_more_important":
            raise ValueError("Expected higher-is-more-important scores")
        for name in handle.keys():
            parts = name.split(".")
            if (len(parts) != 2 or parts[0] not in COLLECTIONS or not parts[1].isdigit()
                    or str(int(parts[1])) != parts[1]):
                raise ValueError(f"Unexpected layer score key: {name}")
            value = handle.get_tensor(name)
            if not value.is_floating_point() or value.numel() != 1 or not torch.isfinite(value).all():
                raise ValueError(f"Expected one finite floating-point score for {name}")
            scores[name] = value.item()
    if not scores:
        raise ValueError("The importance file contains no layer scores")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return scores, metadata, digest


def _base_parameter_count(module):
    # PEFT wraps each Linear's weight in base_layer and adds A/B factors.
    # Use the same backbone budget and score metadata as fused inference.
    return sum(p.numel() for name, p in module.named_parameters()
               if not {"lora_A", "lora_B"}.intersection(name.split(".")))


def _inventory(dit):
    counts = {}
    for name in COLLECTIONS:
        blocks = getattr(dit, name, None)
        if not isinstance(blocks, torch.nn.ModuleList):
            raise ValueError(f"Expected FLUX.2 DiT ModuleList {name}")
        for i, block in enumerate(blocks):
            counts[f"{name}.{i}"] = _base_parameter_count(block)
    total = _base_parameter_count(dit)
    shared = total - sum(counts.values())
    if not counts or shared < 0:
        raise ValueError("Expected a nonempty DiT with independently owned block parameters")
    return counts, shared, total


def _check_metadata(metadata, counts, shared, total):
    if "layer_order" in metadata and metadata["layer_order"] != list(counts):
        raise ValueError("Score file layer order does not match the unpruned model")
    if "layers" in metadata:
        layers = metadata["layers"]
        if (not isinstance(layers, list) or len(layers) != len(counts)
                or any(not isinstance(row, dict) for row in layers)):
            raise ValueError("Invalid layer parameter metadata")
        recorded = {row.get("name"): row.get("parameters") for row in layers}
        if recorded != counts:
            raise ValueError("Score file block parameter counts do not match the model's base weights")
    for key, expected in (("shared_parameters", shared), ("total_dit_parameters", total)):
        if key in metadata and metadata[key] != expected:
            raise ValueError(f"Score file {key} does not match the model")


def _forward(self, hidden_states, encoder_hidden_states=None, timestep=None,
             img_ids=None, txt_ids=None, guidance=None, joint_attention_kwargs=None,
             kv_cache=None, use_gradient_checkpointing=False,
             use_gradient_checkpointing_offload=False):
    """Flux2DiT forward with static skips; bound only to the attached instance.

    Keep the native embeddings, modulations, block calls and KV key convention.
    Skip before checkpointing so bypassed blocks are never invoked, including
    during text/style prefill and backward recomputation.
    """
    if joint_attention_kwargs is not None:
        joint_attention_kwargs = joint_attention_kwargs.copy()
        joint_attention_kwargs.pop("scale", 1.0)  # Also unused by the native forward.
    num_txt_tokens = encoder_hidden_states.shape[1]
    timestep = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = self.time_guidance_embed(timestep, guidance)
    double_stream_mod_img = self.double_stream_modulation_img(temb)
    double_stream_mod_txt = self.double_stream_modulation_txt(temb)
    single_stream_mod = self.single_stream_modulation(temb)[0]
    hidden_states = self.x_embedder(hidden_states)
    encoder_hidden_states = self.context_embedder(encoder_hidden_states)
    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]
    image_rotary_emb = self.pos_embed(img_ids)
    text_rotary_emb = self.pos_embed(txt_ids)
    concat_rotary_emb = (
        torch.cat([text_rotary_emb[0], image_rotary_emb[0]], dim=0),
        torch.cat([text_rotary_emb[1], image_rotary_emb[1]], dim=0),
    )
    for block_id, block in enumerate(self.transformer_blocks):
        if block._layer_prune_skip:
            continue
        encoder_hidden_states, hidden_states = gradient_checkpoint_forward(
            block,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb_mod_params_img=double_stream_mod_img,
            temb_mod_params_txt=double_stream_mod_txt,
            image_rotary_emb=concat_rotary_emb,
            joint_attention_kwargs=joint_attention_kwargs,
            kv_cache=None if kv_cache is None else kv_cache.get(f"double_{block_id}"),
        )
    hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
    for block_id, block in enumerate(self.single_transformer_blocks):
        if block._layer_prune_skip:
            continue
        hidden_states = gradient_checkpoint_forward(
            block,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            hidden_states=hidden_states,
            encoder_hidden_states=None,
            temb_mod_params=single_stream_mod,
            image_rotary_emb=concat_rotary_emb,
            joint_attention_kwargs=joint_attention_kwargs,
            kv_cache=None if kv_cache is None else kv_cache.get(f"single_{block_id}"),
        )
    hidden_states = hidden_states[:, num_txt_tokens:]
    hidden_states = self.norm_out(hidden_states, temb)
    return self.proj_out(hidden_states)


def attach_layer_prune(model, importance_path=None, target_params_b=None):
    """Mark low-scored blocks for skipping and return a LayerPruneReport.

    Replace only this DiT instance's forward, never Flux2DiT.forward globally.
    Omitting BOTH optional arguments disables the patch. The active parameter
    budget (decimal billions) includes shared weights and excludes LoRA A/B.
    Ties follow original execution order. ModuleLists, weights, state_dict keys
    and KV keys retain their original indices. This does NOT reduce resident
    backbone weights. Existing text/style KV banks are invalidated.

    Attach after initializing LoRA and before creating an optimizer: skipped
    blocks are frozen so DDP/optimizer only track parameters used by forward.
    Reload the original model to compare a different static mask.
    """
    if importance_path is None and target_params_b is None:
        return None
    if importance_path is None or target_params_b is None:
        raise ValueError("Layer pruning requires both importance_path and target_params_b")
    if isinstance(target_params_b, bool) or not math.isfinite(target_params_b) or target_params_b <= 0:
        raise ValueError("target_params_b must be finite and positive")
    dit = model.dit if hasattr(model, "dit") else model
    if not isinstance(dit, Flux2DiT):
        raise ValueError("Expected a Flux2DiT module or a pipeline with .dit")
    if hasattr(dit, "layer_prune"):
        raise ValueError("Layer pruning is already attached; reload the original model to change the budget")
    if hasattr(dit, "token_prune") or hasattr(dit, "token_merge") or hasattr(dit, "structured_prune"):
        raise ValueError("Combining layer pruning with token pruning/merging or structured pruning is not supported")
    counts, shared, total = _inventory(dit)
    scores, metadata, digest = read_layer_importance(importance_path)
    if set(scores) != set(counts):
        missing, extra = sorted(set(counts) - set(scores)), sorted(set(scores) - set(counts))
        raise ValueError(f"Scores must cover every original layer exactly; missing={missing}, extra={extra}")
    _check_metadata(metadata, counts, shared, total)
    budget = int(Decimal(str(target_params_b)) * 1_000_000_000)
    if budget < shared:
        raise ValueError(f"Budget {budget:,} is below the unprunable shared parameters ({shared:,})")
    remaining, skipped = total, []
    for name in sorted(counts, key=lambda name: scores[name]):
        if remaining <= budget:
            break
        skipped.append(name)
        remaining -= counts[name]
    skipped_set = set(skipped)
    kept = tuple(name for name in counts if name not in skipped_set)
    original_lora = sum(p.numel() for p in dit.parameters()) - total
    skipped_lora = sum(sum(p.numel() for p in dit.get_submodule(name).parameters()) - counts[name]
                       for name in skipped)
    report = LayerPruneReport(
        importance_path=str(Path(importance_path).expanduser().resolve()), importance_sha256=digest,
        method=metadata.get("method"), target_params_b=float(target_params_b), target_parameters=budget,
        original_parameters=total, shared_parameters=shared, active_parameters=remaining,
        kept_layers=kept, skipped_layers=tuple(skipped),
        layer_parameters=counts, layer_scores=scores,
        original_lora_parameters=original_lora, active_lora_parameters=original_lora - skipped_lora)
    # Validation/selection is complete. No modules or parameters are replaced.
    controller = getattr(model, "style_kv_cache", None) or getattr(dit, "_style_kv_cache_controller", None)
    if controller is not None:
        controller.clear()
    for name in counts:
        block = dit.get_submodule(name)
        block._layer_prune_skip = name in skipped_set
        if block._layer_prune_skip:
            block.requires_grad_(False)
            for parameter in block.parameters():
                parameter.grad = None
    dit.forward = MethodType(_forward, dit)
    dit.layer_prune = report
    if model is not dit:
        model.layer_prune = report
    return report
