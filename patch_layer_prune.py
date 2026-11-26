"""Physically remove FLUX.2 blocks using an importance file and a DiT budget.

Load/fuse LoRA using the original layer indices BEFORE this patch. The patch
keeps ordinary ModuleLists in their original execution order, with compact new
indices. It holds no references to removed modules or their parameters.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open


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
    retained_parameters: int
    kept_layers: tuple[str, ...]
    removed_layers: tuple[str, ...]
    original_to_pruned: dict[str, str]
    layer_parameters: dict[str, int]
    layer_scores: dict[str, float]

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


def _inventory(dit):
    counts = {}
    for name in COLLECTIONS:
        blocks = getattr(dit, name, None)
        if not isinstance(blocks, torch.nn.ModuleList):
            raise ValueError(f"Expected FLUX.2 DiT ModuleList {name}")
        for i, block in enumerate(blocks):
            counts[f"{name}.{i}"] = sum(p.numel() for p in block.parameters())
    total = sum(p.numel() for p in dit.parameters())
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
            raise ValueError("Score file block parameter counts do not match the model; "
                             "fuse existing LoRA before pruning and add trainable adapters afterwards")
    for key, expected in (("shared_parameters", shared), ("total_dit_parameters", total)):
        if key in metadata and metadata[key] != expected:
            raise ValueError(f"Score file {key} does not match the model")


def attach_layer_prune(model, importance_path=None, target_params_b=None):
    """Prune a DiT (or pipe.dit) in place and return its LayerPruneReport.

    Omitting BOTH optional arguments disables the patch. Otherwise remove
    lowest-scored whole blocks until total retained parameters <= the budget
    (decimal billions), including shared non-block parameters. Ties follow
    original execution order. The relative order of retained blocks never
    changes. Existing text/style KV banks are cleared and reindexed, whether
    the KV patch was attached before or after layer pruning.

    Apply to an uncompiled model before creating an optimizer. A model cannot
    be pruned twice: reload the original to compare different budgets. The
    report contains names/counts only; removed weights are not kept for undo.
    """
    if importance_path is None and target_params_b is None:
        return None
    if importance_path is None or target_params_b is None:
        raise ValueError("Layer pruning requires both importance_path and target_params_b")
    if isinstance(target_params_b, bool) or not math.isfinite(target_params_b) or target_params_b <= 0:
        raise ValueError("target_params_b must be finite and positive")
    dit = model.dit if hasattr(model, "dit") else model
    if not isinstance(dit, torch.nn.Module):
        raise ValueError("Expected a DiT module or a pipeline with .dit")
    if hasattr(dit, "layer_prune"):
        raise ValueError("Layer pruning is already attached; reload the original model to change the budget")
    counts, shared, total = _inventory(dit)
    scores, metadata, digest = read_layer_importance(importance_path)
    if set(scores) != set(counts):
        missing, extra = sorted(set(counts) - set(scores)), sorted(set(scores) - set(counts))
        raise ValueError(f"Scores must cover every original layer exactly; missing={missing}, extra={extra}")
    _check_metadata(metadata, counts, shared, total)
    budget = int(Decimal(str(target_params_b)) * 1_000_000_000)
    if budget < shared:
        raise ValueError(f"Budget {budget:,} is below the unprunable shared parameters ({shared:,})")
    remaining, removed = total, []
    for name in sorted(counts, key=lambda name: scores[name]):
        if remaining <= budget:
            break
        removed.append(name)
        remaining -= counts[name]
    removed_set = set(removed)
    kept = tuple(name for name in counts if name not in removed_set)
    mapping = {}
    for collection in COLLECTIONS:
        names = [name for name in kept if name.startswith(collection + ".")]
        mapping.update({name: f"{collection}.{i}" for i, name in enumerate(names)})
    report = LayerPruneReport(
        importance_path=str(Path(importance_path).expanduser().resolve()), importance_sha256=digest,
        method=metadata.get("method"), target_params_b=float(target_params_b), target_parameters=budget,
        original_parameters=total, shared_parameters=shared, retained_parameters=remaining,
        kept_layers=kept, removed_layers=tuple(removed), original_to_pruned=mapping,
        layer_parameters=counts, layer_scores=scores)
    # All validation/selection happens above. Allocate both replacement lists
    # before mutation, retaining only kept modules, never a backup of originals.
    replacements = {
        collection: torch.nn.ModuleList([
            block for i, block in enumerate(getattr(dit, collection))
            if f"{collection}.{i}" not in removed_set
        ]) for collection in COLLECTIONS
    }
    controller = getattr(model, "style_kv_cache", None) or getattr(dit, "_style_kv_cache_controller", None)
    if controller is not None:
        controller.clear()
    for collection, blocks in replacements.items():
        # Preserve the container's training flag as well as its children's.
        blocks.training = getattr(dit, collection).training
        setattr(dit, collection, blocks)
    for kind, collection in zip(("double", "single"), COLLECTIONS):
        for index, block in enumerate(getattr(dit, collection)):
            if hasattr(block.attn, "_style_kv_key"):
                block.attn._style_kv_key = f"{kind}_{index}"
    dit.layer_prune = report
    if model is not dit:
        model.layer_prune = report
    # Patched attention methods hold self-references; collect the removed
    # modules' cycles and release unused CUDA allocator pages after pruning.
    gc.collect()
    if any(p.is_cuda for p in dit.parameters()):
        torch.cuda.empty_cache()
    return report
