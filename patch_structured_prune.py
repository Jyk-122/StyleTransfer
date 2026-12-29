"""Physically narrow Klein single blocks after LoRA loading, before the optimizer.

No per-forward masking. Both the fused path and token merging read the compact
widths from the attention instance. The residual stream keeps its original size.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from eval.common import sha256_file


FORMAT = "styletransfer.structured_prune.v1"


@dataclass(frozen=True)
class StructuredMask:
    path: Path
    sha256: str
    heads: torch.Tensor
    channels: torch.Tensor
    head_dim: int

    def config(self):
        return dict(mask_path=str(self.path), mask_sha256=self.sha256, scope="single",
                    head_dim=self.head_dim, original_heads=self.heads.shape[1],
                    original_channels=self.channels.shape[1],
                    kept_heads=self.heads.sum(1).tolist(), kept_channels=self.channels.sum(1).tolist())

    def indices(self, i):
        """Original coordinates in [Q,K,V,gate,up] and [attention,SwiGLU]."""
        attention = self.heads[i].repeat_interleave(self.head_dim)
        mlp = self.channels[i]
        rows = torch.cat((attention, attention, attention, mlp, mlp)).nonzero().flatten()
        cols = torch.cat((attention, mlp)).nonzero().flatten()
        return rows, cols


def read_structured_mask(path):
    """Validate the policy without loading a backbone. Scores are diagnostic only."""
    path = Path(path).expanduser().resolve()
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        if meta.get("format") != FORMAT or not {"head_mask", "channel_mask"}.issubset(handle.keys()):
            raise ValueError("Expected a single-block mask from prune.structured_prune")
        heads, channels = (handle.get_tensor(key) for key in ("head_mask", "channel_mask"))
        head_dim = int(meta.get("head_dim", 0))
    for name, mask in (("head", heads), ("channel", channels)):
        if (mask.dtype != torch.bool or mask.ndim != 2 or mask.numel() == 0
                or not mask.any(dim=1).all()):
            raise ValueError(f"Expected a bool {name}_mask [layers, width] keeping at least one per layer")
    if heads.shape[0] != channels.shape[0] or head_dim <= 0:
        raise ValueError("Invalid layer count or head dimension in structured mask")
    return StructuredMask(path, sha256_file(path), heads, channels, head_dim)


def _check_linear(module, shape):
    base = getattr(module, "base_layer", module)
    if (not isinstance(base, nn.Linear) or tuple(base.weight.shape) != shape
            or base.weight.is_meta or base.weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or getattr(base, "enable_fp8", False) or getattr(base, "disk_offload", False)
            or getattr(base, "lora_A_weights", ())):
        raise ValueError(f"Structured pruning needs a resident dense Linear of shape {shape} with no hot LoRA")
    if module is not base:
        if (not hasattr(module, "lora_A") or module.fan_in_fan_out or module.merged
                or getattr(module, "lora_variant", {}) or any(getattr(module, "use_dora", {}).values())
                or set(module.lora_A) != set(module.lora_B)):
            raise ValueError("Structured pruning supports standard, unmerged PEFT Linear LoRA only")
        for name, a in module.lora_A.items():
            b = module.lora_B[name]
            if (a.bias is not None or b.bias is not None or a.weight.shape[0] != b.weight.shape[1]
                    or (b.weight.shape[0], a.weight.shape[1]) != shape):
                raise ValueError("Expected compatible bias-free LoRA A/B factors")


def _slice_linear(linear, axis, indices):
    indices = indices.to(linear.weight.device)
    weight = linear.weight
    linear.weight = nn.Parameter(weight.index_select(axis, indices), requires_grad=weight.requires_grad)
    linear.out_features, linear.in_features = linear.weight.shape
    if axis == 0 and linear.bias is not None:
        bias = linear.bias
        linear.bias = nn.Parameter(bias.index_select(0, indices), requires_grad=bias.requires_grad)


class StructuredPrune:
    def __init__(self, mask):
        self.mask = mask
        self.lora_slices = {}

    def compact_projection(self, name, module, axis, indices):
        base = getattr(module, "base_layer", module)
        width = base.weight.shape[axis]
        if indices.numel() == width:
            return
        _slice_linear(base, axis, indices)
        if module is not base:
            # W + BA: selecting rows changes only B, selecting columns only A.
            module.out_features, module.in_features = base.weight.shape
            factor = "lora_B" if axis == 0 else "lora_A"
            for adapter, linear in getattr(module, factor).items():
                _slice_linear(linear, axis, indices)
                self.lora_slices[f"{name}.{factor}.{adapter}.weight"] = (axis, width, indices)

    def export_lora(self, state):
        """Restore the original LoRA coordinate system only at checkpoint export.

        This lets the standard full-model training and inference loaders consume
        either an initial or a recovered adapter before attaching the same mask.
        """
        for key, value in state.items():
            spec = self.lora_slices.get(key.removeprefix("pipe.dit."))
            if spec is None:
                continue
            axis, width, indices = spec
            shape = list(value.shape)
            shape[axis] = width
            state[key] = value.new_zeros(shape).index_copy_(axis, indices.to(value.device), value)
        return state

    def stats(self):
        return dict(**self.mask.config(), original_parameters=self.original_parameters,
                    active_parameters=self.active_parameters,
                    removed_parameters=self.original_parameters - self.active_parameters,
                    lora_checkpoint_layout="original_indices_zero_padded")

    def describe(self):
        return (f"Structured pruning of {len(self.mask.heads)} single blocks: "
                f"{self.active_parameters:,} / {self.original_parameters:,} DiT base parameters retained.")


def _base_count(dit):
    return sum(p.numel() for name, p in dit.named_parameters()
               if ".lora_A." not in name and ".lora_B." not in name)


@torch.no_grad()
def attach_structured_prune(model, mask=None):
    """Use after style KV and original-index LoRA, before token merging and DDP."""
    if mask is None:
        return None
    if not isinstance(mask, StructuredMask):
        mask = read_structured_mask(mask)
    dit = getattr(model, "dit", model)
    cache = getattr(dit, "_style_kv_cache_controller", None)
    if cache is None:
        raise ValueError("Attach text_style_kvcache before structured pruning")
    if any(hasattr(dit, name) for name in ("structured_prune", "layer_prune", "token_prune")):
        raise ValueError("Use structured pruning once, separately from layer/token pruning")
    blocks = dit.single_transformer_blocks
    if len(blocks) != len(mask.heads):
        raise ValueError("Mask must cover every single block in original layer order")
    # Validate ALL layers before changing even the first projection.
    for i, block in enumerate(blocks):
        attn = block.attn
        if ((attn.heads, attn.head_dim, attn.mlp_hidden_dim) !=
                (mask.heads.shape[1], mask.head_dim, mask.channels.shape[1])
                or attn.inner_dim != attn.heads * attn.head_dim or attn.mlp_mult_factor != 2):
            raise ValueError(f"Mask dimensions do not match single_{i}")
        _check_linear(attn.to_qkv_mlp_proj, (3 * attn.inner_dim + 2 * attn.mlp_hidden_dim, attn.query_dim))
        _check_linear(attn.to_out, (attn.out_dim, attn.inner_dim + attn.mlp_hidden_dim))
    cache.clear()
    controller = StructuredPrune(mask)
    controller.original_parameters = _base_count(dit)
    for i, block in enumerate(blocks):
        attn = block.attn
        rows, cols = mask.indices(i)
        prefix = f"single_transformer_blocks.{i}.attn."
        controller.compact_projection(prefix + "to_qkv_mlp_proj", attn.to_qkv_mlp_proj, 0, rows)
        controller.compact_projection(prefix + "to_out", attn.to_out, 1, cols)
        attn.heads = int(mask.heads[i].sum())
        attn.inner_dim = attn.heads * attn.head_dim
        attn.mlp_hidden_dim = int(mask.channels[i].sum())
        attn.mlp_ratio = attn.mlp_hidden_dim / attn.query_dim
    controller.active_parameters = _base_count(dit)
    dit.structured_prune = controller
    if model is not dit:
        model.structured_prune = controller
    return controller
