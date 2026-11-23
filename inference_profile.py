"""Opt-in wall-clock component timing for one content/style inference call.

Only this pipeline instance is wrapped, and methods are restored even on failure.
No latents are cached and no model outputs or inputs are changed.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from functools import wraps
import statistics
import time

import torch


COMPONENTS = ("content_vae", "style_vae", "dit", "decode")
DIT_PHASES = ("cache_build", "cached_compute", "regular")


def _synchronize(device):
    device = torch.device(device)
    if device.type == "cpu":
        return
    if device.type == "mps":
        torch.mps.synchronize()
    else:
        backend = getattr(torch, device.type, None)
        if backend is None or not hasattr(backend, "synchronize"):
            raise ValueError(f"Component timing cannot synchronize device {device}")
        backend.synchronize(device)


@contextmanager
def _wrap_method(obj, name, invoke):
    original = getattr(obj, name)
    had_instance_attribute = name in vars(obj)

    @wraps(original)
    def wrapped(*args, **kwargs):
        return invoke(original, *args, **kwargs)

    setattr(obj, name, wrapped)
    try:
        yield
    finally:
        if had_instance_attribute:
            setattr(obj, name, original)
        else:
            delattr(obj, name)


def profile_inference(pipe, generate, device):
    """Time the unchanged call; encode order must be [content, style], without input_image."""
    durations = {name: [] for name in COMPONENTS}
    dit_durations = {name: [] for name in DIT_PHASES}
    vae_inputs, style_latent = {}, {}

    def timed(name, method, *args, **kwargs):
        _synchronize(device)
        start = time.perf_counter()
        result = method(*args, **kwargs)
        _synchronize(device)
        durations[name].append(time.perf_counter() - start)
        return result

    def dit_forward(method, *args, **kwargs):
        joint_kwargs = kwargs.get("joint_attention_kwargs") or {}
        # The capture dictionary is empty at the start of prefill: check for
        # None, not truthiness. Both fresh and reused banks use cached_compute.
        if joint_kwargs.get("style_kv_capture") is not None:
            phase = "cache_build"
        elif kwargs.get("kv_cache") is not None:
            phase = "cached_compute"
        else:
            phase = "regular"
        result = timed("dit", method, *args, **kwargs)
        # Reuse the same measurement; do not add nested device synchronizations.
        dit_durations[phase].append(durations["dit"][-1])
        return result

    def encode(method, image, *args, **kwargs):
        index = len(durations["content_vae"]) + len(durations["style_vae"])
        if index >= 2:
            raise ValueError("Component timing expects exactly two VAE encodes: content, then style")
        role = ("content", "style")[index]
        result = timed(role + "_vae", method, image, *args, **kwargs)
        vae_inputs[role] = {"shape": list(image.shape), "dtype": str(image.dtype)}
        if role == "style":
            style_latent.update(shape=list(result.shape), dtype=str(result.dtype),
                                bytes=result.numel() * result.element_size())
        return result

    with ExitStack() as stack:
        stack.enter_context(_wrap_method(pipe.vae, "encode", encode))
        stack.enter_context(_wrap_method(pipe.vae, "decode", lambda method, *a, **kw: timed("decode", method, *a, **kw)))
        stack.enter_context(_wrap_method(pipe.dit, "forward", dit_forward))
        _synchronize(device)
        start = time.perf_counter()
        result = generate()
        _synchronize(device)
        total = time.perf_counter() - start

    counts = {name: len(values) for name, values in durations.items()}
    if counts["content_vae"] != 1 or counts["style_vae"] != 1 or counts["decode"] != 1 or counts["dit"] < 1:
        raise ValueError(f"Unexpected pipeline calls for component timing: {counts}")
    seconds = {name: sum(values) for name, values in durations.items()}
    seconds["other"] = max(0.0, total - sum(seconds.values()))
    seconds["total"] = total
    return result, {"seconds": seconds, "calls": counts, "dit_forward_seconds": durations["dit"],
                    "dit_breakdown": {"seconds": {name: sum(values) for name, values in dit_durations.items()},
                                      "calls": {name: len(values) for name, values in dit_durations.items()},
                                      "forward_seconds": dit_durations},
                    "vae_inputs": vae_inputs, "style_latent": style_latent}


def summarize_profiles(samples):
    report = {
        "method": "Wall-clock seconds with device synchronization at each component boundary; "
                  "includes profiling overhead. Warmup and failed/skipped pairs are excluded.",
        "scope": "Total covers one pipeline call, excluding model loading, reference file I/O and output saving. "
                 "VAE times cover encode/decode only. DiT is the sum of all forward calls. "
                 "DiT breakdown partitions that time without double counting: cache_build is text/style prefill "
                 "including KV extraction; cached_compute is the dynamic forward reading a new or reused bank; "
                 "regular covers forwards without KV extraction or injection (off/isolated). "
                 "Other includes preprocessing, text conditioning, scheduler work and transfers outside these calls.",
        "sample_count": len(samples), "samples": samples,
        "mean_seconds": None, "percent_of_total": None, "style_vae_cache_estimate": None,
        "dit_breakdown": None,
    }
    if not samples:
        return report
    means = {name: statistics.mean(sample["seconds"][name] for sample in samples)
             for name in (*COMPONENTS, "other", "total")}
    total, saved = means["total"], means["style_vae"]
    hit_total = total - saved
    phase_means, phase_calls, phase_images, phase_present_means = {}, {}, {}, {}
    for phase in DIT_PHASES:
        values = [sample["dit_breakdown"]["seconds"][phase] for sample in samples]
        calls = [sample["dit_breakdown"]["calls"][phase] for sample in samples]
        present = [value for value, count in zip(values, calls) if count > 0]
        phase_means[phase] = statistics.mean(values)
        phase_calls[phase] = sum(calls)
        phase_images[phase] = len(present)
        phase_present_means[phase] = statistics.mean(present) if present else None
    report.update(
        mean_seconds=means,
        percent_of_total={name: 100 * means[name] / total if total > 0 else None for name in (*COMPONENTS, "other")},
        dit_breakdown={
            "scope": "mean_seconds averages over all generated images, including zero for absent phases. "
                     "mean_seconds_when_present averages each phase's per-image sum only over images with calls. "
                     "percent_of_dit uses total DiT time as its denominator; total_calls excludes warmup.",
            "mean_seconds": phase_means, "total_calls": phase_calls,
            "sample_count_with_calls": phase_images, "mean_seconds_when_present": phase_present_means,
            "percent_of_dit": {name: 100 * value / means["dit"] if means["dit"] > 0 else None
                               for name, value in phase_means.items()},
        },
        style_vae_cache_estimate={
            "scope": "Ideal steady-state cache hit: subtract only style VAE encode time. "
                     "Assumes zero cache read/transfer cost; excludes first-use cache construction. "
                     "The DiT path is unchanged by this VAE-only estimate. No style VAE cache was used in this run.",
            "saved_seconds": saved, "estimated_total_seconds": hit_total,
            "saved_percent": 100 * saved / total if total > 0 else None,
            "estimated_speedup": total / hit_total if hit_total > 0 else None,
        },
    )
    return report


def print_profile_summary(report):
    if not report["sample_count"]:
        return
    means = report["mean_seconds"]
    breakdown = report["dit_breakdown"]
    show_breakdown = any(breakdown["total_calls"][name] for name in ("cache_build", "cached_compute"))
    print("Component timing (mean per generated image; synchronized wall time):")
    for name in (*COMPONENTS, "other"):
        print(f"  {name:12s} {means[name]:9.4f} s  {report['percent_of_total'][name]:6.2f}%")
        if name == "dit" and show_breakdown:
            for phase in DIT_PHASES:
                calls = breakdown["total_calls"][phase]
                if calls or phase != "regular":
                    fraction = breakdown["percent_of_dit"][phase]
                    fraction_text = f"{fraction:.2f}% of DiT" if fraction is not None else "DiT share n/a"
                    print(f"    {phase:14s} {breakdown['mean_seconds'][phase]:9.4f} s  "
                          f"{fraction_text} ({calls} calls total)")
    print(f"  {'total':12s} {means['total']:9.4f} s")
    build_images = breakdown["sample_count_with_calls"]["cache_build"]
    if build_images:
        print(f"Images with KV construction: {build_images}; mean "
              f"{breakdown['mean_seconds_when_present']['cache_build']:.4f} s per image with construction "
              "(sum of that image's timestep prefills).")
    estimate = report["style_vae_cache_estimate"]
    print(f"Ideal style VAE cache hit: {estimate['estimated_total_seconds']:.4f} s, "
          f"saving {estimate['saved_seconds']:.4f} s ({estimate['saved_percent']:.2f}%). "
          "Estimate only; no style VAE cache was used.")
