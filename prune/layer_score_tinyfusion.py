"""TinyFusion-inspired independent layer-gate search with initialized LoRA recovery.

This is the requested per-layer ranking variant, not a reproduction of the
paper's grouped N:M mask distribution. It uses Binary Concrete + STE gates,
velocity distillation on real teacher trajectories and a parameter budget.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from prune import runtime
from prune.gates import LayerGates, TrainableLoRA, student_mode


def parser():
    p = runtime.common_parser(__doc__)
    p.add_argument("--train-steps", type=int, default=1000, help="Optimizer updates; all sampling steps per update")
    p.add_argument("--gate-lr", type=float, default=0.02)
    p.add_argument("--lora-lr", type=float, default=1e-5)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--target-param-ratio", type=float, default=None,
                        help="Retained total DiT parameter ratio, including unprunable parameters; default 0.5")
    budget.add_argument("--target-params-b", type=float, help="Absolute retained DiT budget, in decimal billions")
    p.add_argument("--budget-weight", type=float, default=10.0)
    p.add_argument("--budget-warmup", type=int, default=200, help="Updates to anneal to the requested budget")
    p.add_argument("--initial-keep-probability", type=float, default=0.95)
    p.add_argument("--temperature-start", type=float, default=1.0)
    p.add_argument("--temperature-end", type=float, default=0.5)
    p.add_argument("--soft-gates", action="store_true", help="Use soft gates instead of hard forward / STE backward")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--gradient-checkpointing-offload", action="store_true")
    p.add_argument("--save-every", type=int, default=100, help="Save interim scores; 0 = only final")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-lora", type=Path, help="Optional search-stage LoRA; inference requires the recorded alpha")
    return p


def validate_search_args(args):
    positive = (args.gate_lr, args.lora_lr, args.budget_weight, args.temperature_start,
                args.temperature_end, args.max_grad_norm)
    if (args.train_steps < 1 or args.budget_warmup < 0 or args.save_every < 0 or args.log_every < 1
            or any(not math.isfinite(x) or x <= 0 for x in positive)
            or not 0 < args.initial_keep_probability < 1):
        raise ValueError("Invalid optimizer/search settings")
    if args.target_param_ratio is not None and not 0 < args.target_param_ratio < 1:
        raise ValueError("--target-param-ratio must lie between 0 and 1")
    if args.target_params_b is not None and (not math.isfinite(args.target_params_b) or args.target_params_b <= 0):
        raise ValueError("--target-params-b must be finite and positive")
    if args.no_gradient_checkpointing and args.gradient_checkpointing_offload:
        raise ValueError("Checkpoint offloading requires gradient checkpointing")
    if args.save_lora is not None:
        args.save_lora = args.save_lora.expanduser().resolve()
        inputs = [args.output, args.lora_path, args.metadata_path, args.prompt_embedding_path]
        if args.save_lora.suffix != ".safetensors" or args.save_lora in [p.expanduser().resolve() for p in inputs if p]:
            raise ValueError("--save-lora must be a separate .safetensors output, not an input or score file")
        if args.save_lora.exists() and not args.overwrite:
            raise FileExistsError(f"{args.save_lora} exists; use --overwrite or another path")


def train_scores(pipe, args, state, cases, layers, shared, total, on_save=None):
    target = (args.target_params_b * 1e9 / total if args.target_params_b is not None
              else args.target_param_ratio if args.target_param_ratio is not None else 0.5)
    if not shared / total < target < 1:
        raise ValueError(f"Target must exceed the unprunable fraction {shared / total:.4f} and be below 1")
    gates = LayerGates(pipe.dit, layers, args.initial_keep_probability)
    lora = TrainableLoRA(pipe.dit, state, args.alpha)
    layer_parameters = torch.tensor([row["parameters"] for row in layers], device=gates.logits.device, dtype=torch.float32)
    parameters = [gates.logits, *lora.parameters()]
    optimizer = torch.optim.AdamW([dict(params=[gates.logits], lr=args.gate_lr),
                                   dict(params=lora.parameters(), lr=args.lora_lr)], weight_decay=0)
    initial_ratio = gates.expected_ratio(layer_parameters, shared, total).detach().item()
    rng, order = random.Random(args.selection_seed), list(range(len(cases)))
    history = []
    try:
        for update in range(args.train_steps):
            if update % len(order) == 0:
                rng.shuffle(order)
            case = cases[order[update % len(order)]]
            # Always run the unchanged teacher in cached mode. Its fused weights
            # are shared with the student but are frozen throughout the search.
            inputs = runtime.prepare_inputs(pipe, args, case)
            trajectory = runtime.teacher_trajectory(pipe, inputs)
            weights = runtime.timestep_weights(args, pipe.scheduler.timesteps)
            fraction = update / max(1, args.train_steps - 1)
            temperature = args.temperature_start * (args.temperature_end / args.temperature_start) ** fraction
            gates.sample(temperature, hard=not args.soft_gates)
            warmup = min(args.budget_warmup, args.train_steps)
            budget_fraction = min(1.0, (update + 1) / warmup) if warmup else 1.0
            budget_target = initial_ratio + (target - initial_ratio) * budget_fraction
            optimizer.zero_grad(set_to_none=True)
            kd_value = 0.0
            with student_mode(pipe, gates, lora):
                # One static sampled mask and one set of weights across the whole
                # trajectory. Backward per step bounds activation memory.
                for step, (latent, timestep, teacher) in enumerate(trajectory):
                    if weights[step] == 0:
                        continue
                    prediction = pipe.model_fn(
                        dit=pipe.dit, **{**inputs, "latents": latent}, timestep=timestep,
                        use_gradient_checkpointing=not args.no_gradient_checkpointing,
                        use_gradient_checkpointing_offload=args.gradient_checkpointing_offload)
                    # Normalize to make the budget coefficient less scale-dependent.
                    loss = ((prediction.float() - teacher.float()).square().mean()
                            / teacher.float().square().mean().clamp_min(1e-6)) * float(weights[step])
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite distillation loss at update {update + 1}")
                    loss.backward()
                    kd_value += loss.detach().item()
                expected_ratio = gates.expected_ratio(layer_parameters, shared, total)
                penalty = args.budget_weight * (expected_ratio - budget_target).square()
                penalty.backward()
                torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
            row = dict(update=update + 1, case_id=case["id"], seed=case["seed"],
                       distillation_loss=kd_value, budget_loss=penalty.detach().item(),
                       expected_param_ratio=gates.expected_ratio(layer_parameters, shared, total).detach().item(),
                       budget_target=budget_target, temperature=temperature)
            if update == 0 or (update + 1) % args.log_every == 0 or update + 1 == args.train_steps:
                history.append(row)
                print(f"[TinyFusion {update + 1}/{args.train_steps}] KD={kd_value:.6g} "
                      f"expected_params={row['expected_param_ratio'] * total / 1e9:.4f} B "
                      f"target={budget_target * total / 1e9:.4f} B", flush=True)
            if on_save is not None and (update + 1 == args.train_steps or (args.save_every and (update + 1) % args.save_every == 0)):
                details = dict(complete=update + 1 == args.train_steps, completed_updates=update + 1,
                               metric="learned_keep_probability", search_variant="independent_binary_concrete_lora_kd",
                               student_mode="isolated", target_param_ratio=target,
                               expected_param_ratio=row["expected_param_ratio"],
                               gate_logits=gates.logits.detach().cpu().tolist(), history=history,
                               timestep_weights=weights.tolist(), timesteps=pipe.scheduler.timesteps.tolist())
                on_save(gates.probabilities().detach().cpu(), details)
        return gates.probabilities().detach().cpu(), lora.state_dict(), history
    finally:
        lora.remove()
        gates.remove()
        pipe.style_kv_cache.clear()


def main(argv=None):
    args = parser().parse_args(argv)
    validate_search_args(args)
    torch.manual_seed(args.seed)
    pipe, state, cases, hashes = runtime.load_runtime(args)
    layers, shared, total = runtime.layer_spec(pipe.dit)
    metadata = runtime.run_metadata(args, cases, hashes, layers, shared, total, "tinyfusion_inspired")

    def save(scores, details):
        runtime.save_scores(args.output, layers, scores, {**metadata, **details})

    scores, trained_lora, history = train_scores(pipe, args, state, cases, layers, shared, total, save)
    if args.save_lora is not None:
        runtime.atomic_safetensors(args.save_lora, trained_lora, {
            "search_lora": json.dumps(dict(stage="gate_search_not_final_pruning_recovery", alpha=args.alpha,
                                           source=str(args.lora_path), importance=str(args.output)))})
    runtime.print_ranking(layers, scores)
    print(f"Saved {len(layers)} layer scores: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
