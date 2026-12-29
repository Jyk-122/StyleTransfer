"""Generate a content/style grid, lossless predictions, previews and an eval manifest.

python infer.py --content-count 10 --style-count 10 --output-dir /data/results/step2000_a05
python -m eval.run --manifest /data/results/step2000_a05/manifest.jsonl --output-dir /data/results/step2000_a05/scores
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
import sys
import time

from eval.common import fingerprint, local_model_identity, read_image, runtime_versions, sha256_file, write_json, write_jsonl
from eval.generate import make_pipeline
from image_sizes import add_reference_size_arguments, prepare_reference_images, reference_size_settings
from patch_mlp_compensation import METHODS as COMPENSATIONS, attach_mlp_compensation, compensation_spec
from token_merge_options import (DATME_ALGORITHMS, MLP_DIAGNOSTICS, add_token_merge_arguments,
                                 inference_merge_kwargs as _token_merge_kwargs,
                                 resolve_token_merge_layers, validate_schedule_lengths, validate_token_merge_options)

PROMPT = ("Transfer the visual style of image 2 to image 1 while preserving the content, "
          "structure, objects and layout of image 1.")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, default=Path("/data3/jiangyikun/AIGC/models/FLUX.2-klein-4B"))
    p.add_argument("--lora-path", type=Path,
                   default=Path("./models/style_transfer/FLUX.2-klein-4B_lora_StyleExpert-40k/step-2000.safetensors"))
    p.add_argument("--no-lora", action="store_true")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--references-dir", type=Path, default=Path("/data3/jiangyikun/AIGC/StyleExpert/assets/examples"))
    p.add_argument("--content-pattern", default="content_{index:02d}.png")
    p.add_argument("--style-pattern", default="style_{index:02d}.png")
    p.add_argument("--content-count", type=int, default=4)
    p.add_argument("--style-count", type=int, default=4)
    p.add_argument("--output-dir", type=Path,
                   default=Path("/data3/jiangyikun/AIGC/StyleTransfer/datasets/outputs/lora_styleexpert_2000"))
    p.add_argument("--prompt", default=None, help="Defaults to the style-transfer instruction or the cached prompt")
    p.add_argument("--prompt-embedding-path", type=Path, help="Fixed prompt cache; skip text encoder/tokenizer (CFG 1)")
    p.add_argument("--warmup-runs", type=int, default=0, help="Warmup calls excluded from timing; use 1+ for comparisons")
    p.add_argument("--profile-components", action="store_true",
                   help="Time VAE, DiT phases and attention/MLP/fused projections, decode and total; estimate style VAE cache savings")
    p.add_argument("--style-kv-mode", choices=("off", "isolated", "cached"), default=None,
                   help="Joint text/style attention (CFG 1); default: cached with pruning/merging, off otherwise")
    p.add_argument("--kv-mode", "--kv_mode", choices=("off", "on"), default="off",
                   help="Reuse fixed-timestep text/style KV and cache content from step 0 (CFG 1)")
    p.add_argument("--layer-prune-scores", type=Path,
                   help="Skip low-scored blocks using Amber/TinyFusion importance .safetensors; preserve layer IDs")
    p.add_argument("--target-params-b", type=float,
                   help="Active DiT base parameters in billions; all weights stay loaded. Requires --layer-prune-scores")
    p.add_argument("--structured-prune-mask", "--structured_prune_mask", type=Path,
                   help="Single-block head/channel mask from prune.structured_prune. Supports token merging.")
    p.add_argument("--token-prune", action="store_true",
                   help="Gather tokens using learned deterministic routers from the SAME --lora-path checkpoint")
    add_token_merge_arguments(p, inference=True)
    p.add_argument("--token-merge-mlp-diagnostic", type=str.upper, choices=MLP_DIAGNOSTICS,
                   help="Inference only, requires tomesd + cycle with both ratios 0.5. "
                        "A: full MLP, B: normal merging, C: average full outputs by group, "
                        "D: restore exact within-group differences (runs both MLPs).")
    p.add_argument("--mlp-compensation", choices=COMPENSATIONS,
                   help="Correct output/content MLP updates in ToMeSD + cycle 50/50 without a dense teacher.")
    p.add_argument("--mlp-compensation-path", type=Path, help="Checkpoint from train_mlp_compensation.py.")
    p.add_argument("--mlp-compensation-coefficient", type=float, help="Manual fixed scalar, without a checkpoint.")
    p.add_argument("--mlp-compensation-rank", type=int, help="Lowrank prefix, defaults to the fitted maximum.")
    p.add_argument("--visualize-datme", action="store_true",
                   help="Export content/output MLP maps and an overview for datme or datme_coverage with MLP ratio > 0.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=768)
    add_reference_size_arguments(p)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument("--plan-only", action="store_true", help="Check references and write the manifest without loading FLUX")
    return p


def _style_kv_mode(args, merging):
    accelerated = args.layer_prune_scores or args.token_prune or args.structured_prune_mask or merging
    return args.style_kv_mode or ("cached" if accelerated else "off")


def build_cases(args):
    reference_sizes = reference_size_settings(args)
    merging = validate_token_merge_options(**_token_merge_kwargs(args))
    correction = compensation_spec(merging, args.mlp_compensation, args.mlp_compensation_path,
                                   args.mlp_compensation_coefficient, args.mlp_compensation_rank)
    if correction is not None:
        merging["mlp_compensation"] = correction
    style_kv_mode = _style_kv_mode(args, merging)
    settings = {key: getattr(args, key) for key in ("alpha", "seed", "steps", "cfg", "height", "width", "dtype", "device")}
    settings.update(model_path=str(args.model_path), lora_path=str(args.lora_path) if args.lora_path else None,
                    alpha=args.alpha if args.lora_path else 0.0, output_format="raw_png",
                    profile_components=args.profile_components,
                    kv_mode=args.kv_mode, style_kv_mode=style_kv_mode,
                    kv_scope="text_style_content" if args.kv_mode == "on" else None,
                    style_kv_scope="text_style" if style_kv_mode != "off" else None,
                    token_prune=args.token_prune,
                    token_merge=merging,
                    layer_prune={"importance_path": str(args.layer_prune_scores),
                                 "importance_sha256": sha256_file(args.layer_prune_scores),
                                 "target_params_b": args.target_params_b} if args.layer_prune_scores else None,
                    edit_image_auto_resize=reference_sizes is None, reference_sizes=reference_sizes,
                    embedded_guidance=4.0, rand_device="cpu")
    if args.structured_prune_mask:
        settings["structured_prune"] = dict(mask_path=str(args.structured_prune_mask),
                                            mask_sha256=sha256_file(args.structured_prune_mask))
    if args.visualize_datme:
        settings["visualize_datme"] = True
    cases = []
    for i in range(args.content_count):
        for j in range(args.style_count):
            cases.append({
                "id": f"out_{i}_{j}", "content_id": f"content_{i:02d}", "style_id": f"style_{j:02d}",
                "content": str((args.references_dir / args.content_pattern.format(index=i)).resolve()),
                "style": str((args.references_dir / args.style_pattern.format(index=j)).resolve()),
                "output": f"out_{i}_{j}.png", "preview": f"out_{i}_{j}_triplet.jpg",
                "prompt": args.prompt if args.prompt is not None else PROMPT, "seed": args.seed, "generation": settings,
            })
    return cases


def save_outputs(output_dir, row, content, style, result, size):
    from PIL import Image, ImageDraw, ImageOps

    # Save the actual prediction first. The resized collage is only for visual inspection.
    prediction_path = output_dir / row["output"]
    temporary = prediction_path.with_suffix(".tmp.png")
    result.save(temporary)
    temporary.replace(prediction_path)

    gap, title_h = 10, 40
    canvas = Image.new("RGB", (size[0] * 3 + gap * 2, size[1] + title_h), "white")
    draw = ImageDraw.Draw(canvas)
    for column, (title, image) in enumerate(zip(("Content", "Style", "Result"), (content, style, result))):
        x = column * (size[0] + gap)
        preview = ImageOps.pad(image, size, method=Image.Resampling.LANCZOS, color="white")
        canvas.paste(preview, (x, title_h))
        draw.text((x + 12, 10), title, fill="black")
    canvas.save(output_dir / row["preview"], quality=95)


def main(argv=None):
    args = parser().parse_args(argv)
    merging = validate_token_merge_options(**_token_merge_kwargs(args))
    if args.token_merge_mlp_schedule is not None or args.token_merge_attn_schedule is not None:
        # Check local model metadata even in --plan-only. The patch also checks the loaded DiT.
        config_path = args.model_path.expanduser() / "transformer" / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if "num_layers" in config and "num_single_layers" in config:
                selected = resolve_token_merge_layers(args.token_merge_layers, config["num_layers"],
                                                      config["num_single_layers"])
                validate_schedule_lengths(args.token_merge_mlp_schedule, args.token_merge_attn_schedule, len(selected))
    if args.visualize_datme and (args.token_merge_algorithm not in DATME_ALGORITHMS or not args.token_merge_ratio_mlp):
        raise ValueError("--visualize-datme requires datme or datme_coverage and --token-merge-ratio-mlp > 0")
    if (args.layer_prune_scores is None) != (args.target_params_b is None):
        raise ValueError("Use --layer-prune-scores and --target-params-b together")
    if args.kv_mode == "on" and (args.style_kv_mode not in (None, "off") or args.layer_prune_scores
                                 or args.token_prune or args.structured_prune_mask or merging is not None):
        raise ValueError("Run --kv-mode on separately from --style-kv-mode, pruning and token merging")
    args.style_kv_mode = _style_kv_mode(args, merging)
    structured_mask = None
    if args.structured_prune_mask is not None:
        if args.style_kv_mode == "off" or args.token_prune or args.layer_prune_scores:
            raise ValueError("Structured pruning requires text_style_kvcache without layer or token pruning")
        from patch_structured_prune import attach_structured_prune, read_structured_mask
        structured_mask = read_structured_mask(args.structured_prune_mask)
        args.structured_prune_mask = structured_mask.path
    if merging is not None:
        if args.style_kv_mode == "off" or args.token_prune or args.layer_prune_scores is not None:
            raise ValueError("Token merging requires text_style_kvcache; run it separately from token/layer pruning")
    if args.token_prune:
        if args.layer_prune_scores is not None or args.no_lora or args.style_kv_mode == "off":
            raise ValueError("Token pruning requires the LoRA+router checkpoint and text_style_kvcache; "
                             "do not combine --no-lora, --style-kv-mode off or layer pruning")
        from patch_token_prune import attach_token_prune, read_token_prune_state
        read_token_prune_state(args.lora_path.expanduser())
    if args.layer_prune_scores is not None:
        from patch_layer_prune import read_layer_importance, attach_layer_prune
        if not math.isfinite(args.target_params_b) or args.target_params_b <= 0:
            raise ValueError("--target-params-b must be finite and positive")
        if args.style_kv_mode == "off":
            raise ValueError("Layer pruning requires text_style_kvcache: use --style-kv-mode cached or isolated")
        args.layer_prune_scores = args.layer_prune_scores.expanduser().resolve()
        read_layer_importance(args.layer_prune_scores)  # Validate the score artifact before loading models.
    reference_sizes = reference_size_settings(args)
    cache = None
    if args.prompt_embedding_path is not None:
        from fixed_prompt import load_prompt_cache, make_cached_pipeline
        args.prompt_embedding_path = args.prompt_embedding_path.expanduser().resolve()
        cache = load_prompt_cache(args.prompt_embedding_path, dtype=args.dtype)
        if args.cfg != 1 or args.prompt not in (None, cache["prompt"]):
            raise ValueError("Cache mode requires CFG 1 and a prompt matching the cache")
    if args.prompt is None:
        args.prompt = cache["prompt"] if cache is not None else PROMPT
    if (args.style_kv_mode != "off" or args.kv_mode == "on") and args.cfg != 1:
        raise ValueError("KV modes require CFG 1")
    if (args.content_count < 1 or args.style_count < 1 or args.steps < 1
            or args.warmup_runs < 0
            or not math.isfinite(args.alpha) or not math.isfinite(args.cfg) or not args.prompt.strip()
            or min(args.height, args.width) < 16 or args.height % 16 or args.width % 16):
        raise ValueError("Invalid counts/parameters; height and width must be positive multiples of 16")
    args.model_path = args.model_path.expanduser().resolve()
    args.lora_path = None if args.no_lora else args.lora_path.expanduser().resolve()
    args.references_dir = args.references_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    cases = build_cases(args)
    cases[0]["generation"].update(
        conditioning_mode="cached" if cache is not None else "text", warmup_runs=args.warmup_runs,
        prompt_embedding_sha256=sha256_file(args.prompt_embedding_path) if cache is not None else None)
    # Check every reference before loading the generator; wrong naming/counts fail early.
    references = {row[role] for row in cases for role in ("content", "style")}
    images = {path: read_image(path) for path in sorted(references)}
    hashes = {path: sha256_file(path) for path in images}
    root = Path(__file__).resolve().parent
    specification = {"cases": cases, "reference_sha256": hashes,
                     "lora_sha256": sha256_file(args.lora_path) if args.lora_path else None,
                     "model_identity": local_model_identity(args.model_path), "runtime": runtime_versions(),
                     "implementation": {name: sha256_file(root / name) for name in (
                         "infer.py", "eval/generate.py", "eval/common.py", "diffsynth/pipelines/flux2_image.py", "diffsynth/models/flux2_dit.py", "fixed_prompt.py", "image_sizes.py", "inference_profile.py", "patch_style_kv_cache.py", "patch_layer_prune.py", "patch_token_prune.py", "patch_token_merge.py", "token_merge_options.py")}}
    if args.kv_mode == "on":
        specification["implementation"]["patch_kvcache.py"] = sha256_file(root / "patch_kvcache.py")
    if structured_mask is not None:
        specification["implementation"]["patch_structured_prune.py"] = sha256_file(root / "patch_structured_prune.py")
    if args.visualize_datme:
        specification["implementation"]["datme_visualization.py"] = sha256_file(root / "datme_visualization.py")
    if args.mlp_compensation:
        specification["implementation"]["patch_mlp_compensation.py"] = sha256_file(root / "patch_mlp_compensation.py")
        correction = cases[0]["generation"]["token_merge"]["mlp_compensation"]
        trained = correction.get("training", {})
        current = dict(lora_sha256=specification["lora_sha256"], alpha=cases[0]["generation"]["alpha"],
                       steps=args.steps, token_merge_seed=args.token_merge_seed)
        changed = [key for key, value in current.items() if key in trained and trained[key] != value]
        if changed:
            print(f"Warning: MLP compensation was fitted with different {', '.join(changed)}.", file=sys.stderr)
    identity = fingerprint(specification)
    config_path = args.output_dir / "infer_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8"))["identity"] != identity:
            raise ValueError("Inputs/checkpoint/alpha/settings changed. Use a new --output-dir for this run.")
    elif any((args.output_dir / row["output"]).exists() for row in cases):
        raise ValueError("Existing raw predictions have no infer_config.json; choose a new --output-dir")
    write_json(config_path, {"identity": identity, **specification})
    # Keep expected pairs even if generation fails later, so evaluation reports full coverage.
    write_jsonl(args.output_dir / "manifest.jsonl", cases)
    print(f"Evaluation manifest: {args.output_dir / 'manifest.jsonl'} ({len(cases)} pairs)")
    if args.plan_only:
        return 0
    if args.visualize_datme:
        from datme_visualization import diagnostics_complete, save_datme_visualization
        diagnostic_root = args.output_dir / "datme"
        print(f"DaTMe diagnostics will be saved under {diagnostic_root}/<pair>/overview.png")
    state_path = args.output_dir / "infer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    pending = [row for row in cases if not (
        state.get(row["id"], {}).get("status") == "ok"
        and (args.output_dir / row["output"]).exists()
        and (args.output_dir / row["preview"]).exists()
        and (not args.visualize_datme or diagnostics_complete(diagnostic_root / row["id"]))
        and state[row["id"]].get("sha256") == sha256_file(args.output_dir / row["output"]))]
    if not pending:
        print("All predictions and previews already exist; prediction hashes verified.")
        return 0
    if args.style_kv_mode == "cached" or args.kv_mode == "on":
        # Keep one (prompt, style) pair's banks resident; reuse across contents.
        pending.sort(key=lambda row: row["style"])
    import torch
    load_start = time.perf_counter()
    pipe = make_cached_pipeline(args, cache) if cache is not None else make_pipeline(args)
    prune_report = None
    if args.layer_prune_scores is not None:
        # make_pipeline/make_cached_pipeline already fused the original-index LoRA.
        prune_report = attach_layer_prune(pipe, args.layer_prune_scores, args.target_params_b)
        write_json(args.output_dir / "layer_prune.json", prune_report.stats())
        print(f"Layer skipping: {prune_report.active_parameters / 1e9:.4f} B active / "
              f"{prune_report.original_parameters / 1e9:.4f} B loaded "
              f"(budget {args.target_params_b:g} B); active {len(prune_report.kept_layers)} / "
              f"{len(prune_report.layer_scores)} layers.", flush=True)
    kv_controller = None
    kv_field = "kv_cache" if args.kv_mode == "on" else "style_kv_cache"
    if args.kv_mode == "on":
        from patch_kvcache import attach_kvcache
        kv_controller = attach_kvcache(pipe)
    elif args.style_kv_mode != "off":
        from patch_style_kv_cache import attach_style_kv_cache
        kv_controller = attach_style_kv_cache(pipe, args.style_kv_mode)
    structured = None
    if structured_mask is not None:
        structured = attach_structured_prune(pipe, structured_mask)
        write_json(args.output_dir / "structured_prune.json", structured.stats())
        print(structured.describe(), flush=True)
    token_controller = None
    if args.token_prune:
        token_controller = attach_token_prune(pipe, checkpoint=args.lora_path, trainable=False)
        print("Token pruning: learned argmax routers; text/style selection is cached with K/V.", flush=True)
    merge_controller = None
    if merging is not None:
        from patch_token_merge import attach_token_merge
        merge_controller = attach_token_merge(pipe, **_token_merge_kwargs(args))
        if args.mlp_compensation:
            attach_mlp_compensation(pipe, correction)
        write_json(args.output_dir / "token_merge.json", merge_controller.config())
        print(merge_controller.describe(), flush=True)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)
    load_seconds = time.perf_counter() - load_start

    def generate(content, style):
        return pipe(prompt=args.prompt,
                    edit_image=prepare_reference_images([content, style], reference_sizes),
                    edit_image_auto_resize=reference_sizes is None, seed=args.seed,
                    num_inference_steps=args.steps, cfg_scale=args.cfg, height=args.height, width=args.width)

    for _ in range(args.warmup_runs):
        row = pending[0]
        generate(images[row["content"]], images[row["style"]])
    times = []
    component_samples = []
    kv_samples = []
    if args.profile_components:
        from inference_profile import profile_inference, summarize_profiles, print_profile_summary
    for index, row in enumerate(pending):
        try:
            content, style = images[row["content"]], images[row["style"]]
            components = None
            if args.visualize_datme:
                # Capture only real samples, with fresh state even on a text/style KV hit.
                merge_controller.datme_capture = {"content": {}, "output": {}}
            kv_before = kv_controller.stats() if kv_controller is not None else None
            if args.profile_components:
                result, components = profile_inference(pipe, lambda: generate(content, style), args.device)
                elapsed = components["seconds"]["total"]
            else:
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize(args.device)
                start = time.perf_counter()
                result = generate(content, style)
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize(args.device)
                elapsed = time.perf_counter() - start
            save_outputs(args.output_dir, row, content, style, result, (args.width, args.height))
            if args.visualize_datme:
                save_datme_visualization(diagnostic_root / row["id"], merge_controller.datme_capture,
                                         content, result, steps=args.steps, algorithm=args.token_merge_algorithm,
                                         ratio_mlp=args.token_merge_ratio_mlp, ratio_attn=args.token_merge_ratio_attn)
            times.append(elapsed)
            state[row["id"]] = {"status": "ok", "pipeline_seconds": elapsed,
                                "sha256": sha256_file(args.output_dir / row["output"])}
            if components is not None:
                state[row["id"]]["components"] = components
                component_samples.append({"id": row["id"], **components})
            if kv_controller is not None:
                kv_stats = kv_controller.stats()
                for key in ("hits", "misses", "content_builds", "content_hits"):
                    if key in kv_stats:
                        kv_stats[key] -= kv_before[key]
                state[row["id"]][kv_field] = kv_stats
                kv_samples.append({"id": row["id"], "pipeline_seconds": elapsed, **kv_stats})
            if token_controller is not None:
                state[row["id"]]["token_prune"] = token_controller.stats()
            if merge_controller is not None:
                state[row["id"]]["token_merge"] = merge_controller.stats()
            if args.visualize_datme:
                state[row["id"]]["datme_overview"] = f'datme/{row["id"]}/overview.png'
        except Exception as exc:
            state[row["id"]] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            print(f"{row['id']}: {exc}", file=sys.stderr)
        finally:
            if args.visualize_datme:
                merge_controller.datme_capture = None
        write_json(state_path, state)
        print(f"{index + 1}/{len(pending)} {row['id']}: {state[row['id']]['status']}", flush=True)
    if times:
        print(f"Mean pipeline time over {len(times)} new successful pairs: {sum(times) / len(times):.3f}s")
    component_report = summarize_profiles(component_samples) if args.profile_components else None
    if component_report is not None:
        print_profile_summary(component_report)
    warm_kv_times = [sample["pipeline_seconds"] for sample in kv_samples
                     if sample["misses"] == 0 and sample["hits"] == args.steps]
    cold_kv_pairs = sum(sample["misses"] > 0 for sample in kv_samples)
    if args.style_kv_mode == "cached" or args.kv_mode == "on":
        print(f"Text+style KV cache: {cold_kv_pairs} cold pairs, {len(warm_kv_times)} warm-cache pairs.")
        if warm_kv_times:
            print(f"Mean warm-cache pipeline time: {statistics.mean(warm_kv_times):.3f}s (excludes text/style KV construction).")
    write_json(args.output_dir / "timing.json", {
        "scope": "This invocation; pipeline time excludes loading, warmup, image I/O and saving",
        "conditioning_mode": "cached" if cache is not None else "text",
        "pipeline_load_seconds": load_seconds, "warmup_runs": args.warmup_runs,
        "successful_pairs": len(times), "pipeline_seconds": times,
        "mean_pipeline_seconds": statistics.mean(times) if times else None,
        "median_pipeline_seconds": statistics.median(times) if times else None,
        "component_profile": component_report,
        "layer_prune": prune_report.stats() if prune_report is not None else None,
        "structured_prune": structured.stats() if structured is not None else None,
        "token_merge": {"config": merge_controller.config() if merge_controller is not None else None,
                        "samples": [{"id": row["id"], **state[row["id"]]["token_merge"]}
                                    for row in pending if "token_merge" in state.get(row["id"], {})]},
        "token_prune": {"enabled": args.token_prune,
                        "samples": [{"id": row["id"], **state[row["id"]]["token_prune"]}
                                    for row in pending if "token_prune" in state.get(row["id"], {})]},
        kv_field: {"mode": "on" if args.kv_mode == "on" else args.style_kv_mode,
                   "scope": "text_style_content" if args.kv_mode == "on" else "text_style",
                   "samples": kv_samples, "cold_pairs": cold_kv_pairs, "warm_pairs": len(warm_kv_times),
                   "mean_warm_pipeline_seconds": statistics.mean(warm_kv_times) if warm_kv_times else None},
    })
    return int(any(state.get(row["id"], {}).get("status") != "ok" for row in cases))


if __name__ == "__main__":
    sys.exit(main())
