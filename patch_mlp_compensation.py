"""Frozen per-block MLP corrections for ToMeSD. Keep --plan-only torch-free."""
from __future__ import annotations

import json
import math
from pathlib import Path

from eval.common import sha256_file


FORMAT = "klein_mlp_compensation_v1"
METHODS = ("fixed", "channel", "lowrank")


def _check_merge_mode(merging):
    if merging and merging.get("mlp_schedule") is not None:
        raise ValueError("--mlp-compensation requires a uniform MLP ratio, without --token-merge-mlp-schedule")
    if (not merging or merging.get("mlp_diagnostic") is not None or merging["algorithm"] != "tomesd"
            or merging.get("mlp_destination") != "cycle"
            or (merging["ratio_mlp"], merging["ratio_attn"]) != (0.5, 0.5)):
        raise ValueError("--mlp-compensation requires tomesd + cycle with both ratios 0.5, "
                         "without --token-merge-mlp-diagnostic")


def compensation_spec(merging, method, path=None, coefficient=None, rank=None):
    """Validate the run and checkpoint header before loading the base model."""
    if method is None and path is None and rank is None and coefficient is None:
        return None
    if method not in METHODS:
        raise ValueError("Set --mlp-compensation to fixed, channel or lowrank")
    _check_merge_mode(merging)
    if rank is not None and (method != "lowrank" or rank < 1):
        raise ValueError("--mlp-compensation-rank must be positive and requires lowrank")
    if coefficient is not None:
        if method != "fixed" or path is not None or not math.isfinite(coefficient):
            raise ValueError("Use a finite --mlp-compensation-coefficient only with fixed and no checkpoint")
        return {"method": method, "coefficient": coefficient}
    if path is None:
        raise ValueError("Provide --mlp-compensation-path or a manual fixed coefficient")

    from safetensors import safe_open
    path = Path(path).expanduser().resolve()
    with safe_open(str(path), framework="numpy") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != FORMAT:
            raise ValueError("Expected a checkpoint from train_mlp_compensation.py")
        info = json.loads(metadata["config"])
    spec = dict(method=method, path=str(path), sha256=sha256_file(path), width=info["width"],
                layers=info["layers"], training=info["training"])
    if method == "fixed":
        spec["coefficient"] = float(info["coefficient"])
        if not math.isfinite(spec["coefficient"]):
            raise ValueError("Non-finite fixed coefficient in checkpoint")
    if method == "lowrank":
        spec["rank"] = info["max_rank"] if rank is None else rank
        if not 1 <= spec["rank"] <= info["max_rank"] <= info["width"]:
            raise ValueError(f"Requested rank must be in [1, {info['max_rank']}]")
    return spec


class MLPCompensation:
    """One map per layer, shared by the two independent role plans and all steps."""
    def __init__(self, spec, weights, layers, width, device, dtype):
        self.spec = spec
        self.weights = {}
        if spec["method"] == "fixed":
            return

        def weight(key, shape):
            value = weights.get(key)
            if value is None or value.ndim != len(shape) or not value.is_floating_point():
                raise ValueError(f"Missing or invalid compensation tensor {key}")
            if any(n != expected for n, expected in zip(value.shape, shape) if expected is not None):
                raise ValueError(f"Wrong shape for {key}: {tuple(value.shape)}")
            return value

        for layer in layers:
            if spec["method"] == "channel":
                tensors = (weight(f"{layer}.channel", (width,)),)
            else:
                r = spec["rank"]
                down = weight(f"{layer}.down", (None, width))
                up = weight(f"{layer}.up", (width, down.shape[0]))
                if not 1 <= r <= down.shape[0]:
                    raise ValueError(f"Insufficient rank in {layer}")
                tensors = (down[:r], up[:, :r])
            self.weights[layer] = tuple(v.contiguous().to(device=device, dtype=dtype) for v in tensors)
        import torch
        if not torch.stack([v.isfinite().all() for pair in self.weights.values() for v in pair]).all():
            raise ValueError("Non-finite MLP compensation weights")

    def predict(self, layer, x, plan, merged, *, update=None):
        """Score the correction alone, or add it directly to a full-length B update."""
        import torch

        if self.spec["method"] == "lowrank":
            down, up = self.weights[layer]
            # A(x - U(M(x))) = Ax - U(M(Ax)). Only center rank-wide features.
            z = torch.nn.functional.linear(x, down)
            delta = z - plan.unmerge(plan.merge(z))
            if update is None:
                return torch.nn.functional.linear(delta, up)
            return torch.addmm(update.flatten(0, 1), delta.flatten(0, 1), up.T).view_as(update)
        delta = x - plan.unmerge(merged)
        scale = self.spec["coefficient"] if self.spec["method"] == "fixed" else self.weights[layer][0]
        if update is None:
            return delta * scale
        if self.spec["method"] == "fixed":
            return torch.add(update, delta, alpha=scale)
        return torch.addcmul(update, delta, scale)


def attach_mlp_compensation(pipe, spec):
    """Attach after attach_token_merge, without changing weights or condition KV."""
    controller = pipe.dit.token_merge
    _check_merge_mode(controller.options)
    if controller.mlp_compensation is not None:
        raise ValueError("An MLP compensation is already attached")
    width = pipe.dit.inner_dim
    layers = controller.selected_layers
    if "path" in spec and (spec["width"] != width or not set(layers).issubset(spec["layers"])):
        raise ValueError("MLP compensation checkpoint does not cover this DiT width and selected layers")
    weights = {}
    if spec["method"] != "fixed":
        from safetensors.torch import load_file
        weights = load_file(spec["path"], device="cpu")
    controller.mlp_compensation = MLPCompensation(spec, weights, layers, width, pipe.device, pipe.torch_dtype)
    return controller.mlp_compensation
