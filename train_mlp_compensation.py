"""Fit and validate frozen MLP corrections on D trajectories, without updating the DiT or LoRA."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import torch
from safetensors.torch import save_file

from eval.common import load_manifest, metadata_cases, read_image, sha256_file, write_json
from eval.generate import make_pipeline
from image_sizes import add_reference_size_arguments, prepare_reference_images, reference_size_settings, validate_height_width
from infer import PROMPT
from patch_mlp_compensation import FORMAT, MLPCompensation
from patch_style_kv_cache import attach_style_kv_cache
from patch_token_merge import attach_token_merge


def fit_layer(gram, cross, rank, ridge):
    """Reduced-rank ridge regression for row vectors, X @ down.T @ up.T ~ Y."""
    # G + lambda I = LL^T. The optimum is L^-T times the best rank-r
    # approximation of L^-1 X^T Y, not a truncation of the unwhitened weights.
    scale = (gram.diagonal().mean() * ridge).clamp_min(1e-12)
    regularized = gram.clone()
    regularized.diagonal().add_(scale)
    lower = torch.linalg.cholesky(regularized)
    white = torch.linalg.solve_triangular(lower, cross, upper=False)
    _, vectors = torch.linalg.eigh(white.T @ white)
    up = vectors[:, -rank:].flip(1)
    down = torch.linalg.solve_triangular(lower.T, white @ up, upper=True).T
    channel = torch.where(gram.diagonal() > 0, cross.diagonal() / gram.diagonal(), 0.0)
    return channel, down, up


def scores(target_sse, errors, elements):
    """Compare to the zero correction, weighted by target energy across all tokens."""
    result = {}
    for name, sse in errors.items():
        fraction = max(sse, 0.0) / target_sse if target_sse else None
        result[name] = dict(mse=max(sse, 0.0) / elements,
                            gain=1 - fraction if fraction is not None else None,
                            relative_l2=math.sqrt(fraction) if fraction is not None else None)
    return dict(elements=elements, target_sse=target_sse, methods=result)


class Calibration:
    """Stream two C x C statistics per layer. No token features survive the callback."""
    def __init__(self):
        self.stats = {}
        self.elements = 0

    def __call__(self, layer, role, x, plan, target):
        x = x.float()
        delta = (x - plan.unmerge(plan.merge(x))).flatten(0, 1)
        y = target.flatten(0, 1)
        self.elements += y.numel()
        width = delta.shape[-1]
        if layer not in self.stats:
            self.stats[layer] = (x.new_zeros(width, width), x.new_zeros(width, width), x.new_zeros(()))
        gram, cross, energy = self.stats[layer]
        gram.addmm_(delta.T, delta)
        cross.addmm_(delta.T, y)
        energy.add_(y.square().sum())

    def fit(self, layers, ranks, ridge, coefficient=None):
        if not self.stats or set(layers) != self.stats.keys():
            raise ValueError("Missing D observations. Check the selected layers and reference sizes.")
        # Share a single coefficient over all layers, roles and steps.
        if coefficient is None:
            dot = sum(cross.trace() for _, cross, _ in self.stats.values())
            norm = sum(gram.trace() for gram, _, _ in self.stats.values())
            coefficient = float(dot / norm.clamp_min(1e-20))

        weights, totals = {}, {}
        for layer in layers:
            g, h, yy = self.stats.pop(layer)
            # Keep only one block in double precision during the solve.
            device = g.device if g.device.type == "cuda" else torch.device("cpu")
            g, h, yy = (v.to(device, torch.float64) for v in (g, h, yy))
            channel, down, up = fit_layer(g, h, max(ranks), ridge)
            for key, v in (("channel", channel), ("down", down), ("up", up)):
                weights[f"{layer}.{key}"] = v.float().cpu().contiguous()

            # Training SSE from sufficient statistics. up has orthonormal columns,
            # so each rank prefix contributes a sum of independent improvements.
            improvement = (2 * (down @ h * up.T).sum(1) - (down @ g * down).sum(1)).cumsum(0)
            errors = dict(zero=yy, fixed=yy - 2 * coefficient * h.trace() + coefficient**2 * g.trace(),
                          channel=yy - (2 * channel * h.diagonal() - channel.square() * g.diagonal()).sum())
            errors.update({f"lowrank_{r}": yy - improvement[r - 1] for r in ranks})
            for name, error in errors.items():
                totals[name] = totals.get(name, 0.0) + error.item()
            print(f"Fitted {layer}", flush=True)
        if not math.isfinite(coefficient) or any(not t.isfinite().all() for t in weights.values()):
            raise ValueError("Non-finite compensation weights. Check the input features and ridge.")
        return weights, coefficient, scores(totals["zero"], totals, self.elements)


class Validation:
    """Evaluate all predictions on the same held-out D inputs without changing the rollout."""
    def __init__(self, weights, coefficient, layers, width, ranks, device, dtype):
        specs = {"fixed": dict(method="fixed", coefficient=coefficient), "channel": dict(method="channel")}
        specs.update({f"lowrank_{r}": dict(method="lowrank", rank=r) for r in ranks})
        self.candidates = {key: MLPCompensation(spec, weights, layers, width, device, dtype)
                           for key, spec in specs.items()}
        self.stats = {}

    def __call__(self, layer, role, x, plan, target):
        merged = plan.merge(x)
        errors = [target.square().sum()]
        for model in self.candidates.values():
            prediction = model.predict(layer, x, plan, merged)
            errors.append((prediction.float() - target).square().sum())
        key = (layer, role)
        sse, count = self.stats.get(key, (0, 0))
        self.stats[key] = (sse + torch.stack(errors), count + target.numel())

    def report(self):
        if not self.stats:
            raise ValueError("Validation collected no MLP updates")
        names = ["zero", *self.candidates]
        stats = {key: (v.cpu().double(), n) for key, (v, n) in self.stats.items()}

        def aggregate(items):
            values, counts = zip(*items)
            totals = torch.stack(values).sum(0).tolist()
            return scores(totals[0], dict(zip(names, totals)), sum(counts))

        return dict(overall=aggregate(stats.values()),
                    roles={r: aggregate(v for (_, role), v in stats.items() if role == r)
                           for r in ("content", "output")},
                    layers={l: {r: aggregate([stats[l, r]]) for r in ("content", "output")}
                            for l in sorted({key[0] for key in stats})})


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--lora-path", type=Path)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--prompt-embedding-path", type=Path)
    p.add_argument("--prompt", help="Use one fixed prompt for all pairs, as in infer.py.")
    p.add_argument("--metadata-path", "--dataset_metadata_path", type=Path, required=True)
    p.add_argument("--dataset-base-path", "--dataset_base_path", type=Path)
    p.add_argument("--train-count", type=int, default=64)
    validation = p.add_mutually_exclusive_group()
    validation.add_argument("--validation-manifest", type=Path, help="Use every pair in an infer.py manifest.")
    validation.add_argument("--validation-count", type=int, default=16, help="Hold out this many metadata rows.")
    p.add_argument("--selection-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=768)
    add_reference_size_arguments(p)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--cfg", type=float, choices=(1.0,), default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument("--style-kv-mode", choices=("cached", "isolated"), default="cached")
    p.add_argument("--token-merge-layers", default="all")
    p.add_argument("--token-merge-seed", type=int, default=0)
    p.add_argument("--fixed-coefficient", type=float, help="Override the fitted global scalar.")
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--ridge", type=float, default=1e-3, help="Positive low-rank ridge relative to mean Gram diagonal.")
    return p


def split_pairs(args):
    rows = metadata_cases(args.metadata_path, args.dataset_base_path)
    random.Random(args.selection_seed).shuffle(rows)
    if args.validation_manifest:
        valid = load_manifest(args.validation_manifest)
    else:
        valid, rows = rows[:args.validation_count], rows[args.validation_count:]
    hashes = {}

    def pair(row, seed):
        result = {"id": row["id"], "seed": seed}
        for role in ("content", "style"):
            path = row[role]
            if path not in hashes:
                hashes[path] = sha256_file(path)
            result[role] = path
            result[role + "_sha256"] = hashes[path]
        return result

    valid = [pair(row, args.seed) for row in valid]
    held_out = {row[role + "_sha256"] for row in valid for role in ("content", "style")}
    train = []
    for row in rows:
        sample = pair(row, args.seed + len(train))
        if {sample["content_sha256"], sample["style_sha256"]}.isdisjoint(held_out):
            train.append(sample)
            if len(train) == args.train_count:
                break
    if len(train) < args.train_count:
        raise ValueError(f"Only {len(train)} eligible training pairs after holding out validation references. "
                         "Reduce --train-count or use a separate --validation-manifest.")
    return train, valid


@torch.no_grad()
def collect(pipe, observer, pairs, args, sizes, phase):
    controller = pipe.dit.token_merge
    controller.mlp_observer = observer
    try:
        for idx, row in enumerate(pairs, 1):
            refs = [read_image(row[role]) for role in ("content", "style")]
            pipe(prompt=args.prompt, edit_image=prepare_reference_images(refs, sizes),
                 edit_image_auto_resize=sizes is None, seed=row["seed"], height=args.height, width=args.width,
                 num_inference_steps=args.steps, cfg_scale=args.cfg, progress_bar_cmd=lambda steps: steps)
            print(f"{phase} {idx}/{len(pairs)} {row['id']}", flush=True)
    finally:
        controller.mlp_observer = None


def main(argv=None):
    args = parser().parse_args(argv)
    ranks = sorted(set(args.ranks))
    if min(args.train_count, args.validation_count, args.steps, *ranks) < 1:
        raise ValueError("Counts, steps and ranks must be positive")
    if not math.isfinite(args.alpha) or not math.isfinite(args.ridge) or args.ridge <= 0:
        raise ValueError("Require finite alpha and positive finite ridge")
    if args.fixed_coefficient is not None and not math.isfinite(args.fixed_coefficient):
        raise ValueError("Require a finite fixed coefficient")
    validate_height_width(args.height, args.width, "output")
    sizes = reference_size_settings(args)
    output = args.output_dir.expanduser().resolve()
    checkpoint = output / "compensation.safetensors"
    if checkpoint.exists():
        raise ValueError(f"{checkpoint} already exists. Use a new --output-dir.")
    train, valid = split_pairs(args)
    args.model_path = args.model_path.expanduser().resolve()
    if args.lora_path:
        args.lora_path = args.lora_path.expanduser().resolve()
    if args.prompt_embedding_path:
        from fixed_prompt import load_prompt_cache, make_cached_pipeline
        cache = load_prompt_cache(args.prompt_embedding_path.expanduser(), dtype=args.dtype)
        if args.prompt is not None and args.prompt != cache["prompt"]:
            raise ValueError("Prompt differs from the fixed prompt cache")
        args.prompt = cache["prompt"]
        pipe = make_cached_pipeline(args, cache)
    else:
        args.prompt = args.prompt or PROMPT
        pipe = make_pipeline(args)
    pipe.eval().requires_grad_(False)
    attach_style_kv_cache(pipe, args.style_kv_mode)
    ctrl = attach_token_merge(pipe, "tomesd", 0.5, 0.5, args.token_merge_layers,
                              mlp_destination="cycle", seed=args.token_merge_seed, mlp_diagnostic="D")
    width, layers = pipe.dit.inner_dim, ctrl.selected_layers
    if max(ranks) > width:
        raise ValueError(f"Rank exceeds MLP width {width}")
    training = dict(model_path=str(args.model_path), lora_sha256=sha256_file(args.lora_path) if args.lora_path else None,
                    alpha=args.alpha if args.lora_path else 0.0, steps=args.steps, cfg=args.cfg,
                    height=args.height, width=args.width, reference_sizes=sizes, dtype=args.dtype,
                    token_merge_seed=args.token_merge_seed, style_kv_mode=args.style_kv_mode)
    write_json(output / "pairs.json", {"train": train, "validation": valid})
    print(ctrl.describe(), flush=True)
    fit = Calibration()
    collect(pipe, fit, train, args, sizes, "Calibration")
    weights, coefficient, train_scores = fit.fit(layers, ranks, args.ridge, args.fixed_coefficient)
    config = dict(width=width, layers=layers, max_rank=max(ranks), coefficient=coefficient, training=training)
    val = Validation(weights, coefficient, layers, width, ranks, pipe.device, pipe.torch_dtype)
    collect(pipe, val, valid, args, sizes, "Validation")
    report = val.report()
    write_json(output / "fit_report.json", dict(config=config, token_merge=ctrl.config(), prompt=args.prompt,
               train_count=len(train), validation_count=len(valid), selection_seed=args.selection_seed,
               ranks=ranks, ridge=args.ridge, fixed_source="fit" if args.fixed_coefficient is None else "manual",
               train=train_scores, validation=report))
    temporary = checkpoint.with_suffix(".tmp")
    save_file(weights, str(temporary), metadata={"format": FORMAT, "config": json.dumps(config, allow_nan=False)})
    temporary.replace(checkpoint)
    print(f"Saved {checkpoint} (fixed coefficient {coefficient:.7g})")
    print("Method             train gain    validation gain    content gain    output gain")
    for name in train_scores["methods"]:
        columns = (train_scores, report["overall"], report["roles"]["content"], report["roles"]["output"])
        gains = [col["methods"][name]["gain"] for col in columns]
        print(f"{name:16s}" + "".join(f"{x:16.2%}" if x is not None else f"{'n/a':>16s}" for x in gains))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
