"""Opt-in wall-clock component timing for one content/style inference call.

Only this pipeline instance is wrapped, and methods are restored even on failure.
No latents are cached and no model outputs or inputs are changed.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from functools import partial, wraps
import statistics
import time

import torch


COMPONENTS = ("content_vae", "style_vae", "dit", "decode")
DIT_PHASES = ("cache_build", "cached_compute", "regular")
DIT_COMPUTE_PARTS = ("attention_core_and_layout", "attention_projections", "mlp_unfused",
                     "fused_input_projection", "fused_output_projection", "other")
DIT_BRANCHES = ("attention", "mlp", "other")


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


class _DiTComputeTimer:
    """Scoped instance instrumentation; keep the original fused GEMMs/backends.

    CUDA events are resolved only after the existing pipeline synchronization.
    In particular, do not synchronize between hundreds of nested module calls.
    The intervals include stream idle/launch gaps, not just CUDA kernel time.
    """

    def __init__(self, dit, device):
        self.dit, self.device = dit, torch.device(device)
        self.phase = None
        self.records = []
        self.enabled = False
        self.inside_single_mlp = False

    def attach(self, stack):
        doubles = list(getattr(self.dit, "transformer_blocks", ()))
        singles = list(getattr(self.dit, "single_transformer_blocks", ()))
        self.enabled = bool(doubles or singles)

        def wrap(module, category, attention_fraction=0.0):
            stack.enter_context(_wrap_method(module, "forward",
                                            partial(self.measure, category, attention_fraction)))

        merge = getattr(self.dit, "token_merge", None)
        if getattr(merge, "uses_datme", False):
            # Spatial matching is prepared outside the individual FFN timers.
            stack.enter_context(_wrap_method(merge, "prepare_datme", partial(self.measure, "mlp", 0.0)))
        elif getattr(merge, "per_layer", False):
            stack.enter_context(_wrap_method(merge, "prepare_tomesd", partial(self.measure, "mlp", 0.0)))
        if getattr(merge, "attn_destination", None) == "cycle":
            stack.enter_context(_wrap_method(merge, "prepare_style_tomesd", partial(self.measure, "attention", 0.0)))
        for block in doubles:
            attn = block.attn
            wrap(attn, "attention")
            for name in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"):
                wrap(getattr(attn, name), "attention_projections")
            wrap(attn.to_out[0], "attention_projections")
            wrap(block.ff, "mlp")
            wrap(block.ff_context, "mlp")
        for block in singles:
            attn = block.attn
            wrap(attn, "attention")
            # A single GEMM cannot be timed independently as attention and MLP.
            # Keep it as a measured shared category. Only the separate estimate
            # allocates its time in proportion to each branch's matrix FLOPs.
            qkv_width = 3 * attn.inner_dim
            mlp_width = attn.mlp_hidden_dim * attn.mlp_mult_factor
            wrap(attn.to_qkv_mlp_proj, "fused_input_projection", qkv_width / (qkv_width + mlp_width))
            wrap(attn.to_out, "fused_output_projection", attn.inner_dim / (attn.inner_dim + attn.mlp_hidden_dim))
            wrap(attn.mlp_act_fn, "mlp_activation")
            if hasattr(attn, "_token_merge_qkv"):
                # These slices use the existing Parameter objects directly;
                # timing only Linear.forward would miss both projections.
                for name, category in (("_token_merge_qkv", "attention_projections"),
                                       ("_token_merge_attention_output", "attention_projections"),
                                       ("_token_merge_plan", "single_mlp"),
                                       ("_token_merge_mlp", "single_mlp")):
                    stack.enter_context(_wrap_method(attn, name, partial(self.measure, category, 0.0)))

    def measure(self, category, attention_fraction, method, *args, **kwargs):
        if category == "mlp_activation" and self.inside_single_mlp:
            return method(*args, **kwargs)
        if category == "single_mlp":
            self.inside_single_mlp = True
            try:
                return self._measure(category, attention_fraction, method, *args, **kwargs)
            finally:
                self.inside_single_mlp = False
        return self._measure(category, attention_fraction, method, *args, **kwargs)

    def _measure(self, category, attention_fraction, method, *args, **kwargs):
        if not self.enabled or self.phase is None:
            return method(*args, **kwargs)
        if self.device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(self.device)
            start.record(stream)
            try:
                return method(*args, **kwargs)
            finally:
                end.record(stream)
                self.records.append((self.phase, category, attention_fraction, start, end))
        else:
            # CPU is synchronous. MPS/other backends need explicit synchronization
            # and incur more instrumentation overhead than the CUDA event path.
            _synchronize(self.device)
            start = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                _synchronize(self.device)
                self.records.append((self.phase, category, attention_fraction, start, time.perf_counter()))

    def result(self):
        if not self.enabled:
            return None
        records = [(phase, category, fraction,
                    start.elapsed_time(end) / 1000 if self.device.type == "cuda" else end - start)
                   for phase, category, fraction, start, end in self.records]

        def partition(values):
            sums = {name: 0.0 for name in ("total", "attention", "attention_projections", "mlp", "mlp_activation", "single_mlp",
                                           "fused_input_projection", "fused_output_projection")}
            fused_attention = 0.0
            for _, category, fraction, elapsed in values:
                sums[category] += elapsed
                fused_attention += fraction * elapsed
            fused = sums["fused_input_projection"] + sums["fused_output_projection"]
            seconds = {
                "attention_core_and_layout": max(0.0, sums["attention"] - sums["attention_projections"]
                                                  - fused - sums["mlp_activation"] - sums["single_mlp"]),
                "attention_projections": sums["attention_projections"],
                "mlp_unfused": sums["mlp"] + sums["mlp_activation"] + sums["single_mlp"],
                "fused_input_projection": sums["fused_input_projection"],
                "fused_output_projection": sums["fused_output_projection"],
            }
            seconds["other"] = max(0.0, sums["total"] - sum(seconds.values()))
            seconds["total"] = sums["total"]
            estimated = {
                "attention": seconds["attention_core_and_layout"] + seconds["attention_projections"] + fused_attention,
                "mlp": seconds["mlp_unfused"] + fused - fused_attention,
                "other": seconds["other"], "total": seconds["total"],
            }
            return {"seconds": seconds, "estimated_seconds": estimated}

        method = ("cuda_events" if self.device.type == "cuda" else
                  "cpu_wall_clock" if self.device.type == "cpu" else "synchronized_wall_clock")
        return {"method": method, **partition(records),
                "by_phase": {phase: partition([row for row in records if row[0] == phase]) for phase in DIT_PHASES}}


def profile_inference(pipe, generate, device):
    """Time the unchanged call; encode order must be [content, style], without input_image."""
    durations = {name: [] for name in COMPONENTS}
    dit_durations = {name: [] for name in DIT_PHASES}
    vae_inputs, style_latent = {}, {}
    compute_timer = _DiTComputeTimer(pipe.dit, device)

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
        compute_timer.phase = phase
        try:
            result = timed("dit", partial(compute_timer.measure, "total", 0.0, method), *args, **kwargs)
        finally:
            compute_timer.phase = None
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
        compute_timer.attach(stack)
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
                    "dit_compute": compute_timer.result(),
                    "vae_inputs": vae_inputs, "style_latent": style_latent}


def _summarize_dit_compute(samples):
    values = [sample["dit_compute"] for sample in samples if sample.get("dit_compute") is not None]
    if not values:
        return None

    def summarize(buckets):
        means = {name: statistics.mean(bucket["seconds"][name] for bucket in buckets)
                 for name in (*DIT_COMPUTE_PARTS, "total")}
        estimates = {name: statistics.mean(bucket["estimated_seconds"][name] for bucket in buckets)
                     for name in (*DIT_BRANCHES, "total")}
        total = means["total"]
        return {"mean_seconds": means, "estimated_mean_seconds": estimates,
                "percent_of_dit": {name: 100 * means[name] / total if total > 0 else None for name in DIT_COMPUTE_PARTS},
                "estimated_percent_of_dit": {name: 100 * estimates[name] / total if total > 0 else None
                                             for name in DIT_BRANCHES}}

    return {
        "methods": sorted({value["method"] for value in values}), "sample_count": len(values),
        "scope": "Scoped module intervals; instrumentation preserves the selected model/patch math and attention backend. "
                 "CUDA uses current-stream events without per-module synchronization; includes launch/idle gaps "
                 "and instrumentation overhead, not a sum of kernel times. CPU uses wall time; other backends "
                 "synchronize each interval. This clock differs from the outer component wall clock. "
                 "attention_core_and_layout is attention-module time excluding measured projections and MLP: "
                 "includes QK normalization, RoPE, KV concatenation/extraction, casts and layout operations. "
                 "It is not pure QK/softmax/AV kernel time. mlp_unfused includes double-stream FFNs and "
                 "single-stream activation, or the full split MLP when token merging is enabled (including "
                 "matching/merge/unmerge). Split QKV/output slices count as attention_projections; "
                 "unmodified fused single-stream input/output projections are separate. "
                 "Other covers the remaining DiT time, including embeddings, modulation, residuals and routers. "
                 "Phase means include zeros for absent phases; percentages use that phase's DiT interval sum.",
        "estimate_method": "Branch estimates allocate each fused GEMM's measured time by its attention/MLP "
                           "matrix FLOP ratio: input attention = 3*d/(3*d+mlp_hidden_dim*mlp_mult_factor); "
                           "output attention = d/(d+mlp_hidden_dim). These are attribution estimates, not separately "
                           "measured latencies or speedup predictions. In Klein 4B the attention fractions are 1/3 and 1/4.",
        **summarize(values),
        "by_phase": {phase: summarize([value["by_phase"][phase] for value in values]) for phase in DIT_PHASES},
    }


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
        "dit_compute": _summarize_dit_compute(samples),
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
    compute = report.get("dit_compute")
    if compute is not None:
        print(f"DiT compute timing ({', '.join(compute['methods'])}; mean per image, includes profiling overhead):")
        buckets = [("all forwards", compute)]
        if show_breakdown:
            buckets += [(phase, compute["by_phase"][phase]) for phase in DIT_PHASES
                        if breakdown["total_calls"][phase]]
        for label, bucket in buckets:
            print(f"  {label}: {bucket['mean_seconds']['total']:.4f} s; shares of this DiT scope")
            for name in DIT_COMPUTE_PARTS:
                fraction = bucket["percent_of_dit"][name]
                share = f"{fraction:6.2f}%" if fraction is not None else "n/a"
                print(f"    {name:28s} {bucket['mean_seconds'][name]:9.4f} s  {share}")
            shares = bucket["estimated_percent_of_dit"]
            if shares["attention"] is not None:
                print(f"    Estimated branch shares: attention {shares['attention']:.2f}%, "
                      f"MLP {shares['mlp']:.2f}%, other {shares['other']:.2f}%")
        print("  attention_core_and_layout includes RoPE/QK norm/KV handling and attention-only merging, not just attention kernels.\n"
              "  Estimated branch shares allocate fused projections by matrix FLOPs; not measured branch latencies.")
    estimate = report["style_vae_cache_estimate"]
    print(f"Ideal style VAE cache hit: {estimate['estimated_total_seconds']:.4f} s, "
          f"saving {estimate['saved_seconds']:.4f} s ({estimate['saved_percent']:.2f}%). "
          "Estimate only; no style VAE cache was used.")
