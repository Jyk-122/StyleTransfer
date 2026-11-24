"""Amber-inspired one-block ablation on LoRA + text/style KV teacher trajectories."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from prune import runtime
from prune.gates import LayerGates


def parser():
    return runtime.common_parser(__doc__)


@torch.no_grad()
def score_layers(pipe, args, cases, layers, progress=print):
    gates = LayerGates(pipe.dit, layers)
    gates.logits.requires_grad_(False)
    sums = torch.zeros(len(layers), args.steps, dtype=torch.float64)
    squares = torch.zeros(len(layers), dtype=torch.float64)
    weights = None
    try:
        for case_id, case in enumerate(cases):
            gates.ablate = None
            pipe.style_kv_cache.clear()
            inputs = runtime.prepare_inputs(pipe, args, case)
            trajectory = runtime.teacher_trajectory(pipe, inputs)
            weights = runtime.timestep_weights(args, pipe.scheduler.timesteps)
            for index, row in enumerate(layers):
                gates.ablate = index
                # A removed block changes downstream text/style states as well.
                # Reusing the teacher's KV here would score a different model.
                pipe.style_kv_cache.clear()
                errors = []
                for latent, timestep, teacher in trajectory:
                    actual = pipe.model_fn(dit=pipe.dit, **{**inputs, "latents": latent}, timestep=timestep)
                    error = (actual.float() - teacher.float()).square().mean().item()
                    errors.append(error)
                errors = torch.tensor(errors, dtype=torch.float64)
                if not torch.isfinite(errors).all():
                    raise FloatingPointError(f"Nonfinite error at {case['id']} / {row['name']}")
                sums[index] += errors
                score = (errors * weights).sum()
                squares[index] += score.square()
                progress(f"[Amber {case_id + 1}/{len(cases)}] {row['name']}: {score.item():.8g}", flush=True)
        per_step = sums / len(cases)
        scores = (per_step * weights).sum(dim=1)
        variance = ((squares - len(cases) * scores.square()) / (len(cases) - 1)).clamp_min(0) if len(cases) > 1 else torch.zeros_like(scores)
        details = dict(num_cases=len(cases), timestep_weights=weights.tolist(),
                       timesteps=pipe.scheduler.timesteps.tolist(),
                       per_step_mse=per_step.tolist(), score_std=variance.sqrt().tolist(),
                       metric="weighted_mean_velocity_mse_on_teacher_states",
                       candidate_cache="rebuilt_after_each_ablation", complete=True)
        return scores, details
    finally:
        gates.remove()
        pipe.style_kv_cache.clear()


def main(argv=None):
    args = parser().parse_args(argv)
    torch.manual_seed(args.seed)
    pipe, _, cases, hashes = runtime.load_runtime(args)
    layers, shared, total = runtime.layer_spec(pipe.dit)
    metadata = runtime.run_metadata(args, cases, hashes, layers, shared, total, "amber_ablation")
    scores, details = score_layers(pipe, args, cases, layers)
    runtime.save_scores(args.output, layers, scores, {**metadata, **details})
    runtime.print_ranking(layers, scores)
    print(f"Saved {len(layers)} layer scores: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
