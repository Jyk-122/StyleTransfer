"""Shared calibration inputs, teacher trajectories and pruning provenance."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random

import torch
from safetensors.torch import load_file, save_file

from eval.common import (local_model_identity, metadata_cases, read_image,
                         runtime_versions, sha256_file)
from eval.generate import make_pipeline
from fixed_prompt import DEFAULT_PROMPT, load_prompt_cache, make_cached_pipeline
from image_sizes import (add_reference_size_arguments, prepare_reference_images,
                         reference_size_settings, validate_height_width)
from patch_style_kv_cache import attach_style_kv_cache


def common_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--lora-path", type=Path, required=True, help="Existing style-transfer LoRA")
    p.add_argument("--alpha", type=float, default=0.5, help="Inference LoRA loading strength")
    p.add_argument("--metadata-path", type=Path, required=True,
                   help="JSON/JSONL with edit_image=[content, style]; target image is not needed")
    p.add_argument("--dataset-base-path", type=Path)
    p.add_argument("--prompt", default=None, help="Override metadata prompts")
    p.add_argument("--prompt-embedding-path", type=Path)
    p.add_argument("--output", type=Path, required=True, help="Output importance .safetensors")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=64, help="Fixed random calibration subset; 0 = all")
    p.add_argument("--selection-seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", help="Evaluate/train each pair with these seeds")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--device", default="cuda")
    # FP16 needs loss scaling during LoRA search; deliberately support BF16/FP32 only.
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--timestep-weight-power", type=float, default=1.0,
                   help="Weight by (t/1000)**power, normalized over steps; 0 = uniform")
    p.add_argument("--step-weights", type=float, nargs="+",
                   help="Explicit nonnegative weights in sampling order; overrides the power")
    add_reference_size_arguments(p)
    return p


def validate_args(args):
    validate_height_width(args.height, args.width, "output")
    reference_size_settings(args)
    if (args.limit < 0 or args.steps < 1 or not math.isfinite(args.alpha) or args.alpha <= 0
            or not math.isfinite(args.timestep_weight_power) or args.timestep_weight_power < 0):
        raise ValueError("Require limit >= 0, steps >= 1, alpha > 0 and finite nonnegative weighting power")
    if args.step_weights is not None:
        if (len(args.step_weights) != args.steps
                or any(not math.isfinite(w) or w < 0 for w in args.step_weights)
                or sum(args.step_weights) <= 0):
            raise ValueError("--step-weights needs one finite nonnegative weight per step, with positive sum")
    for field in ("model_path", "lora_path", "metadata_path", "dataset_base_path",
                  "prompt_embedding_path", "output"):
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.expanduser().resolve())
    if not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)
    for path in (args.lora_path, args.metadata_path, args.prompt_embedding_path):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    if args.output.suffix != ".safetensors":
        raise ValueError("--output must end in .safetensors")
    protected = {args.lora_path, args.prompt_embedding_path, args.metadata_path}
    if args.output in protected:
        raise ValueError("The importance output must not overwrite an input")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; choose another output or use --overwrite")


def calibration_cases(args, cache=None):
    cases = metadata_cases(args.metadata_path, args.dataset_base_path)
    if args.limit and args.limit < len(cases):
        indices = sorted(random.Random(args.selection_seed).sample(range(len(cases)), args.limit))
        cases = [cases[i] for i in indices]
    for case in cases:
        case["prompt"] = (args.prompt if args.prompt is not None else
                          case["prompt"] or (cache["prompt"] if cache else DEFAULT_PROMPT))
        if not case["prompt"].strip():
            raise ValueError("Prompt must not be empty")
        if cache is not None and case["prompt"] != cache["prompt"]:
            raise ValueError(f"{case['id']}: prompt does not match --prompt-embedding-path")
    hashes = {}
    for case in cases:
        for role in ("content", "style"):
            path = case[role]
            if path not in hashes:
                read_image(path)  # Fail before allocating the model for corrupt/missing references.
                hashes[path] = sha256_file(path)
    seeds = args.seeds if args.seeds is not None else [args.seed]
    return [{**case, "seed": seed} for case in cases for seed in seeds], hashes


def canonical_lora(pipe, path):
    """Use DiffSynth's scaling/conversion, but reject unmatched tensors instead of silently skipping."""
    raw = load_file(str(path), device="cpu")
    clean = {}
    for name, tensor in raw.items():
        for prefix in ("base_model.model.", "pipe.dit.", "dit."):
            if name.startswith(prefix):
                name = name[len(prefix):]
        if not any(part in name for part in (".lora_A.", ".lora_B.", ".lora_up.", ".lora_down.")) and not name.endswith(".alpha"):
            raise ValueError(f"Unsupported non-LoRA tensor: {name}")
        if name in clean:
            raise ValueError(f"Duplicate LoRA key after prefix removal: {name}")
        clean[name] = tensor
    state = pipe.lora_loader(device="cpu", torch_dtype=torch.float32).convert_state_dict(clean)
    if not state:
        raise ValueError("No LoRA pairs found in checkpoint")
    # Conversion must account for every A/B tensor, including orphan factors.
    factors = [name for name in clean if not name.endswith(".alpha")]
    if len(state) != len(factors):
        raise ValueError("Incomplete or duplicate LoRA factors in checkpoint")
    for name in sorted(state):
        if not name.endswith(".lora_A.weight"):
            continue
        target = name.removesuffix(".lora_A.weight")
        try:
            module = pipe.dit.get_submodule(target)
        except AttributeError as exc:
            raise ValueError(f"LoRA target not present in DiT: {target}") from exc
        a, b = state[name], state[target + ".lora_B.weight"]
        if (not isinstance(module, torch.nn.Linear) or a.ndim != 2 or b.ndim != 2
                or a.shape[0] < 1 or a.shape[0] != b.shape[1]
                or (b.shape[0], a.shape[1]) != tuple(module.weight.shape)):
            raise ValueError(f"Unsupported LoRA shape/target: {target}")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"Nonfinite LoRA factors: {target}")
    return state


def load_runtime(args):
    validate_args(args)
    cache = load_prompt_cache(args.prompt_embedding_path, args.dtype) if args.prompt_embedding_path else None
    cases, hashes = calibration_cases(args, cache)
    # Load the raw backbone first, then fuse exactly one copy of the current LoRA.
    loader_args = argparse.Namespace(**vars(args))
    loader_args.lora_path = None
    pipe = make_cached_pipeline(loader_args, cache) if cache else make_pipeline(loader_args)
    state = canonical_lora(pipe, args.lora_path)
    pipe.load_lora(pipe.dit, state_dict=state, alpha=args.alpha)
    pipe.eval().requires_grad_(False)
    attach_style_kv_cache(pipe, "cached")
    return pipe, state, cases, hashes


def layer_spec(dit):
    layers = []
    for collection in ("transformer_blocks", "single_transformer_blocks"):
        for index, block in enumerate(getattr(dit, collection)):
            layers.append({"name": f"{collection}.{index}",
                           "parameters": sum(p.numel() for p in block.parameters())})
    total = sum(p.numel() for p in dit.parameters())
    return layers, total - sum(row["parameters"] for row in layers), total


@torch.no_grad()
def prepare_inputs(pipe, args, case):
    """Use the same pipeline units and resize rules as infer.py, without VAE decoding."""
    sizes = reference_size_settings(args)
    references = prepare_reference_images([read_image(case[r]) for r in ("content", "style")], sizes)
    pipe.scheduler.set_timesteps(args.steps, denoising_strength=1.0,
                                 dynamic_shift_len=args.height // 16 * (args.width // 16))
    shared = dict(cfg_scale=1.0, embedded_guidance=4.0, input_image=None, denoising_strength=1.0,
                  edit_image=references, edit_image_auto_resize=sizes is None,
                  height=args.height, width=args.width, seed=case["seed"], rand_device="cpu",
                  initial_noise=None, num_inference_steps=args.steps, positive_only_lora=None,
                  negative_only_lora=None, inpaint_mask=None, inpaint_blur_size=None, inpaint_blur_sigma=None)
    positive = dict(prompt=case["prompt"], kv_cache=None, extra_text_embedding=None)
    negative = dict(negative_prompt="", kv_cache=None, extra_text_embedding=None)
    for unit in pipe.units:
        shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
    pipe.load_models_to_device(pipe.in_iteration_models)
    # PIL objects/unused inputs should not be retained by training/checkpoint closures.
    keys = ("latents", "embedded_guidance", "image_ids", "edit_latents", "edit_image_ids",
            "style_tokens", "condition_cache_key", "prompt_embeds", "text_ids")
    merged = {**shared, **positive}
    if "token_merge_state" in merged:
        keys += ("token_merge_state",)
    return {key: merged[key] for key in keys}


@torch.no_grad()
def teacher_trajectory(pipe, inputs, *, on_step_end=None):
    """All states follow the unchanged, LoRA-adapted, cached teacher's own rollout."""
    latent = inputs["latents"]
    trajectory = []
    for step, timestep in enumerate(pipe.scheduler.timesteps):
        t = timestep.reshape(1).to(device=pipe.device, dtype=pipe.torch_dtype)
        prediction = pipe.model_fn(dit=pipe.dit, **{**inputs, "latents": latent}, timestep=t)
        if on_step_end is not None:
            on_step_end(step)
        trajectory.append((latent.detach(), t, prediction.detach()))
        latent = pipe.step(pipe.scheduler, latents=latent, progress_id=step, noise_pred=prediction)
    return trajectory


def timestep_weights(args, timesteps):
    values = (torch.tensor(args.step_weights, dtype=torch.float64) if args.step_weights is not None
              else (timesteps.detach().cpu().double() / 1000).pow(args.timestep_weight_power))
    if not torch.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("Invalid timestep weights")
    return values / values.sum()


def calibration_metadata(args, cases, hashes):
    return dict(attention="text_style_kvcache", teacher_mode="cached", cfg=1,
                arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                lora_sha256=sha256_file(args.lora_path),
                metadata_sha256=sha256_file(args.metadata_path),
                prompt_embedding_sha256=sha256_file(args.prompt_embedding_path) if args.prompt_embedding_path else None,
                model_identity=local_model_identity(args.model_path), runtime=runtime_versions(),
                cases=[{k: row[k] for k in ("id", "content", "style", "prompt", "seed")} for row in cases],
                reference_sha256=hashes)


def run_metadata(args, cases, hashes, layers, shared_parameters, total_parameters, method):
    return dict(format="styletransfer.layer_importance.v1", method=method,
                score_direction="higher_is_more_important", prune_order="ascending",
                layer_order=[row["name"] for row in layers], layers=layers,
                shared_parameters=shared_parameters, total_dit_parameters=total_parameters,
                **calibration_metadata(args, cases, hashes))


def save_scores(path, layers, scores, metadata):
    values = scores.detach().float().cpu().reshape(-1)
    if values.numel() != len(layers) or not torch.isfinite(values).all():
        raise ValueError("Expected one finite importance score per layer")
    tensors = {row["name"]: value.clone() for row, value in zip(layers, values)}
    atomic_safetensors(path, tensors, {"layer_importance": json.dumps(metadata, ensure_ascii=False, allow_nan=False)})


def atomic_safetensors(path, tensors, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        save_file(tensors, str(temporary), metadata=metadata)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def print_ranking(layers, scores):
    print("Prune order (least important first):", flush=True)
    for index in torch.argsort(scores, stable=True).tolist():
        print(f"  {layers[index]['name']:32s} {float(scores[index]):.8g}  "
              f"{layers[index]['parameters'] / 1e6:.2f} M parameters", flush=True)
