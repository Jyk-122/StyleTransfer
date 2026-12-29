"""Calibrate single-block head/SwiGLU masks. Use 'remask --help' to reuse scores."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from safetensors import safe_open

from patch_structured_prune import FORMAT, read_structured_mask
from patch_token_merge import attach_token_merge
from prune import runtime
from token_merge_options import add_token_merge_arguments, inference_merge_kwargs, validate_token_merge_options


def parser(*, remask=False):
    if remask:
        p = argparse.ArgumentParser(description="Change both removal budgets using saved importance scores.")
        p.add_argument("--from-scores", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--overwrite", action="store_true")
    else:
        p = runtime.common_parser(__doc__)
        p.set_defaults(timestep_weight_power=0.0)
        add_token_merge_arguments(p, inference=True)
    p.add_argument("--head-prune-ratio", type=float, default=0.0,
                   help="Fraction of whole attention heads to remove per single block, in [0, 1).")
    p.add_argument("--mlp-prune-ratio", "--channel-prune-ratio", type=float, default=0.0,
                   help="Fraction of paired SwiGLU channels to remove per single block, in [0, 1).")
    return p


def _check_ratio(ratio):
    if not math.isfinite(ratio) or not 0 <= ratio < 1:
        raise ValueError("Head and MLP removal ratios must be finite and in [0, 1)")


def keep_mask(scores, ratio):
    """Round to nearest, breaking half ties up. Keep at least one unit per layer."""
    _check_ratio(ratio)
    if (scores.ndim != 2 or not scores.numel() or not scores.is_floating_point()
            or not scores.isfinite().all() or (scores < 0).any()):
        raise ValueError("Expected a nonempty matrix of finite nonnegative importance scores")
    width = scores.shape[1]
    remove = min(width - 1, math.floor(width * ratio + 0.5))
    order = scores.argsort(dim=1, descending=True, stable=True)
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, order[:, :width - remove], True)


class ProjectionEnergy:
    """Accumulate the squared change in the fused output if one unit vanished.

    For a head with features X and output columns W, ||X W^T||_F^2 equals
    <X^T X, W^T W>. This includes within-head correlations without constructing
    a separate residual-width output for every head. A channel is the 1D case.
    """
    def __init__(self, attn):
        self.heads, self.width = attn.heads, attn.inner_dim
        w = attn.to_out.weight.detach()
        wh = w[:, :self.width].T.reshape(self.heads, attn.head_dim, -1).float()
        self.head_gram = wh @ wh.transpose(1, 2)
        self.column_energy = torch.linalg.vector_norm(w[:, self.width:], dim=0, dtype=torch.float32).square()
        self.head_total = self.column_energy.new_zeros(self.heads)
        self.channel_total = torch.zeros_like(self.column_energy)
        self.head_step = torch.zeros_like(self.head_total)
        self.channel_step = torch.zeros_like(self.channel_total)
        self.head_tokens = self.channel_tokens = 0

    def attention(self, x):
        x = x.reshape(-1, self.heads, self.width // self.heads).transpose(0, 1).float()
        gram = x.transpose(1, 2) @ x
        self.head_step.add_((gram * self.head_gram).sum((1, 2)))
        self.head_tokens += x.shape[1]

    def mlp(self, module, args, output):
        x = output.flatten(0, 1)
        self.channel_step.add_(torch.linalg.vector_norm(x, dim=0, dtype=torch.float32).square())
        self.channel_tokens += x.shape[0]

    def observe(self, attn, stack):
        # Both execution paths use the same post-SwiGLU activation. Merging
        # can split to_out into two functional linears with different lengths.
        def fused(module, args):
            self.attention(args[0][..., :self.width])

        stack.callback(attn.to_out.register_forward_pre_hook(fused).remove)
        stack.callback(attn.mlp_act_fn.register_forward_hook(self.mlp).remove)
        if hasattr(attn, "_token_merge_attention_output"):
            original = attn._token_merge_attention_output

            def split(x):
                self.attention(x)
                return original(x)

            stack.callback(setattr, attn, "_token_merge_attention_output", original)
            attn._token_merge_attention_output = split

    def finish_step(self, weight):
        if not self.head_tokens or not self.channel_tokens:
            raise RuntimeError("Missing attention or MLP observations in a single block")
        self.head_total.add_(self.head_step, alpha=weight / self.head_tokens)
        self.channel_total.add_(self.channel_step, alpha=weight / self.channel_tokens)
        self.head_step.zero_()
        self.channel_step.zero_()
        self.head_tokens = self.channel_tokens = 0

    def scores(self):
        return self.head_total.clamp_min(0).sqrt(), (self.channel_total * self.column_energy).sqrt()


@torch.no_grad()
def score_units(pipe, args, cases, progress=print):
    """Give each case equal weight. Observe prefill and dynamic calls once per step."""
    if not cases or pipe.style_kv_cache.mode != "cached" or not pipe.dit.single_transformer_blocks:
        raise ValueError("Expected a cached, unpruned teacher with single blocks and calibration cases")
    with ExitStack() as stack:
        stack.callback(pipe.style_kv_cache.clear)
        meters = []
        for block in pipe.dit.single_transformer_blocks:
            meter = ProjectionEnergy(block.attn)
            meter.observe(block.attn, stack)
            meters.append(meter)

        def finish_step(step):
            for meter in meters:
                meter.finish_step(weights[step] / len(cases))

        for i, case in enumerate(cases):
            # Repeated styles/seeds must not silently drop their prefill statistics.
            pipe.style_kv_cache.clear()
            inputs = runtime.prepare_inputs(pipe, args, case)
            weights = runtime.timestep_weights(args, pipe.scheduler.timesteps).tolist()
            runtime.teacher_trajectory(pipe, inputs, on_step_end=finish_step)
            progress(f"[Structured pruning {i + 1}/{len(cases)}] {case['id']} seed={case['seed']}", flush=True)
        heads, channels = zip(*(meter.scores() for meter in meters))
        return torch.stack(heads).cpu(), torch.stack(channels).cpu(), weights


def _remask_inputs(args):
    source = read_structured_mask(args.from_scores)
    args.output = args.output.expanduser().resolve()
    if args.output == source.path or args.output.suffix != ".safetensors":
        raise ValueError("Use a different .safetensors output for the new mask")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(args.output)
    with safe_open(str(source.path), framework="pt", device="cpu") as handle:
        if not {"head_score", "channel_score"}.issubset(handle.keys()):
            raise ValueError("This mask does not include importance scores")
        heads, channels = handle.get_tensor("head_score"), handle.get_tensor("channel_score")
        if heads.shape != source.heads.shape or channels.shape != source.channels.shape:
            raise ValueError("Score and mask dimensions disagree")
        return heads, channels, source.head_dim, handle.metadata()["calibration"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    remask = bool(argv and argv[0] == "remask")
    args = parser(remask=remask).parse_args(argv[1:] if remask else argv)
    _check_ratio(args.head_prune_ratio)
    _check_ratio(args.mlp_prune_ratio)
    if remask:
        heads, channels, head_dim, calibration = _remask_inputs(args)
    else:
        options = inference_merge_kwargs(args)
        validate_token_merge_options(**options)
        torch.manual_seed(args.seed)
        pipe, _, cases, hashes = runtime.load_runtime(args)
        merge = attach_token_merge(pipe, **options)
        heads, channels, weights = score_units(pipe, args, cases)
        head_dim = pipe.dit.single_transformer_blocks[0].attn.head_dim
        info = runtime.calibration_metadata(args, cases, hashes)
        info.update(method="rms_projected_contribution", timestep_weights=weights,
                    timesteps=pipe.scheduler.timesteps.tolist(), phases=["cache_build", "cached_compute"],
                    token_merge=merge.config() if merge is not None else None)
        calibration = json.dumps(info, ensure_ascii=False, allow_nan=False)
    hm, cm = keep_mask(heads, args.head_prune_ratio), keep_mask(channels, args.mlp_prune_ratio)
    runtime.atomic_safetensors(args.output, dict(head_mask=hm, channel_mask=cm, head_score=heads,
                                               channel_score=channels),
                               dict(format=FORMAT, head_dim=str(head_dim), calibration=calibration,
                                    head_prune_ratio=str(args.head_prune_ratio),
                                    mlp_prune_ratio=str(args.mlp_prune_ratio)))
    print(f"Saved {len(hm)} single-block masks, keeping {int(hm[0].sum())}/{hm.shape[1]} heads and "
          f"{int(cm[0].sum())}/{cm.shape[1]} MLP channels per block: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
