"""Lightweight CLI validation, also usable by infer.py --plan-only without torch."""
from __future__ import annotations

import math
import re


DATME_ALGORITHMS = ("datme", "datme_coverage")
TOKEN_MERGE_ALGORITHMS = ("tomesd", "toma", "tomesd_mlerp", *DATME_ALGORITHMS)
MLP_DESTINATIONS = ("fixed", "cycle", "random")
ATTN_DESTINATIONS = ("fixed", "cycle")
MLP_DIAGNOSTICS = ("A", "B", "C", "D")
MLP_UNMERGE_MODES = ("broadcast", "local_linear")


def add_token_merge_arguments(parser, *, inference=False):
    parser.add_argument("--token-merge-algorithm", choices=TOKEN_MERGE_ALGORITHMS, default="tomesd",
                        help="MLP algorithm (default: tomesd). Both DaTMe variants use global content-guided "
                             "ranking and spatial nearest neighbors. "
                             "datme_coverage prioritizes one destination per eligible 2x2 cell. "
                             "With tomesd or either DaTMe variant, attention uses ToMeSD. "
                             "toma and tomesd_mlerp support MLP only.")
    mlp = parser.add_mutually_exclusive_group()
    mlp.add_argument("--token-merge-ratio-mlp", type=float, default=0.0,
                     help="Fraction of output/content tokens REMOVED before MLP; 0 disables MLP merging.")
    mlp.add_argument("--token-merge-mlp-schedule", type=float, nargs="+", metavar="RATIO",
                     help="One MLP removal fraction per block in execution order (all double, then all single). "
                          "Klein 4B takes 25 values in [0, 0.75]. Requires tomesd, cycle, all layers and "
                          "--token-merge-ratio-attn 0.5. A zero keeps that block's full MLP.")
    if inference:
        parser.add_argument("--token-merge-mlp-unmerge", choices=MLP_UNMERGE_MODES, default="broadcast",
                            help="MLP output recovery. local_linear uses two representatives in the same "
                                 "4x4 tile and requires --token-merge-mlp-schedule. Default: broadcast.")
        parser.add_argument("--token-merge-attn-destination", choices=ATTN_DESTINATIONS, default="fixed",
                            help="Style attention anchors only. cycle rotates candidates in each 2x2 cell "
                                 "per block and timestep. Requires --token-merge-ratio-attn 0.5.")
        parser.add_argument("--token-merge-attn-schedule", type=float, nargs="+", metavar="RATIO",
                            help="Override only style attention removal per selected block (double then single, "
                                 "each in [0, 0.75]). Text keeps fixed anchors and --token-merge-ratio-attn 0.5.")
        parser.add_argument("--token-merge-attn-seed", type=int, default=0,
                            help="Seed for cycling style attention anchors, independent of MLP and image noise.")
    parser.add_argument("--token-merge-mlp-destination", choices=MLP_DESTINATIONS, default="fixed",
                        help="MLP destinations for ToMeSD and DaTMe. fixed preserves previous experiments, "
                             "cycle rotates shuffled candidates, random samples independently per block. "
                             "Both dynamic modes refresh at each timestep. Attention is unchanged.")
    parser.add_argument("--token-merge-seed", type=int, default=0,
                        help="Seed for MLP destination selection, independent of the image noise seed.")
    parser.add_argument("--token-merge-ratio-attn", type=float, default=0.0,
                        help="Fraction of text/style tokens REMOVED separately before Q/K/V projection; "
                             "0 disables attention merging. Output/content attention tokens stay full length.")
    parser.add_argument("--token-merge-layers", default="all",
                        help="all (default), double, single, or comma-separated zero-based IDs/ranges, "
                             "e.g. double_0-4,single_5-19")
    return parser


def inference_merge_kwargs(args):
    """Shared by inference and calibration on the cached teacher trajectory."""
    return dict(algorithm=args.token_merge_algorithm, ratio_mlp=args.token_merge_ratio_mlp,
                ratio_attn=args.token_merge_ratio_attn, layers=args.token_merge_layers,
                mlp_destination=args.token_merge_mlp_destination, seed=args.token_merge_seed,
                mlp_diagnostic=getattr(args, "token_merge_mlp_diagnostic", None),
                mlp_schedule=args.token_merge_mlp_schedule, mlp_unmerge=args.token_merge_mlp_unmerge,
                attn_destination=args.token_merge_attn_destination,
                attn_schedule=args.token_merge_attn_schedule, attn_seed=args.token_merge_attn_seed)


def _layer_terms(layers):
    if not isinstance(layers, str) or not layers.strip():
        raise ValueError("--token-merge-layers must be all, double, single, or layer IDs/ranges")
    terms = [term.strip() for term in layers.split(",")]
    for term in terms:
        if term in ("all", "double", "single"):
            continue
        match = re.fullmatch(r"(double|single)_(\d+)(?:-(\d+))?", term)
        if match is None or (match[3] is not None and int(match[3]) < int(match[2])):
            raise ValueError(f"Invalid token merging layer selector: {term!r}")
    if "all" in terms and len(terms) != 1:
        raise ValueError("Use all alone in --token-merge-layers")
    return terms


def _validate_schedule(branch, ratios):
    flag = f"--token-merge-{branch}-schedule"
    if not isinstance(ratios, (list, tuple)) or not ratios:
        raise ValueError(f"{flag} requires one ratio per block")
    for index, ratio in enumerate(ratios):
        if (not isinstance(ratio, (int, float)) or isinstance(ratio, bool)
                or not math.isfinite(ratio) or not 0 <= ratio <= 0.75):
            raise ValueError(f"{flag} block {index} requires a finite ratio in [0, 0.75]")


def validate_schedule_lengths(mlp_schedule, attn_schedule, layer_count):
    for branch, ratios in (("mlp", mlp_schedule), ("attn", attn_schedule)):
        if ratios is not None and len(ratios) != layer_count:
            raise ValueError(f"--token-merge-{branch}-schedule requires {layer_count} values "
                             f"(double then single), got {len(ratios)}")


def validate_token_merge_options(algorithm="tomesd", ratio_mlp=0.0, ratio_attn=0.0, layers="all",
                                 mlp_destination="fixed", seed=0, *, mlp_diagnostic=None, mlp_schedule=None,
                                 mlp_unmerge="broadcast", attn_destination="fixed", attn_schedule=None, attn_seed=0):
    terms = _layer_terms(layers)
    algorithm = algorithm or "tomesd"
    if algorithm not in TOKEN_MERGE_ALGORITHMS:
        raise ValueError(f"Token merging algorithm must be one of {', '.join(TOKEN_MERGE_ALGORITHMS)}")
    if mlp_destination not in MLP_DESTINATIONS:
        raise ValueError(f"--token-merge-mlp-destination must be one of {', '.join(MLP_DESTINATIONS)}")
    if type(seed) is not int:
        raise ValueError("--token-merge-seed must be an integer")
    if attn_destination not in ATTN_DESTINATIONS:
        raise ValueError(f"--token-merge-attn-destination must be one of {', '.join(ATTN_DESTINATIONS)}")
    if type(attn_seed) is not int:
        raise ValueError("--token-merge-attn-seed must be an integer")
    for branch, ratio in (("mlp", ratio_mlp), ("attn", ratio_attn)):
        if (not isinstance(ratio, (int, float)) or isinstance(ratio, bool)
                or not math.isfinite(ratio) or not 0 <= ratio < 1):
            raise ValueError(f"--token-merge-ratio-{branch} must be finite and in [0, 1); it is the removed fraction")
        if (branch == "attn" or algorithm in ("tomesd", "tomesd_mlerp")) and ratio > 0.75:
            raise ValueError("Local ToMeSD keeps one anchor per 2x2 cell; its maximum ratio is 0.75")
    if ratio_attn and algorithm not in ("tomesd", *DATME_ALGORITHMS):
        raise ValueError("ToMeSD attention merging requires --token-merge-algorithm tomesd, datme or datme_coverage")
    style_override = attn_destination != "fixed" or attn_schedule is not None
    if style_override and ratio_attn != 0.5:
        raise ValueError("Style attention cycle and --token-merge-attn-schedule require "
                         "--token-merge-ratio-attn 0.5 for fixed text merging")
    if attn_schedule is not None:
        _validate_schedule("attn", attn_schedule)
    if mlp_schedule is not None:
        if (algorithm, mlp_destination, ratio_attn, terms) != ("tomesd", "cycle", 0.5, ["all"]):
            raise ValueError("--token-merge-mlp-schedule requires --token-merge-algorithm tomesd "
                             "--token-merge-mlp-destination cycle --token-merge-ratio-attn 0.5 "
                             "--token-merge-layers all")
        if ratio_mlp or mlp_diagnostic is not None:
            raise ValueError("Use --token-merge-mlp-schedule without a uniform MLP ratio or A/B/C/D diagnostic")
        _validate_schedule("mlp", mlp_schedule)
        if attn_schedule is not None and len(attn_schedule) != len(mlp_schedule):
            raise ValueError("--token-merge-attn-schedule and --token-merge-mlp-schedule must have equal lengths")
        # Keep the scalar as the requested mean for summaries. Routing uses the full schedule.
        ratio_mlp = math.fsum(mlp_schedule) / len(mlp_schedule)
    if mlp_unmerge not in MLP_UNMERGE_MODES:
        raise ValueError(f"--token-merge-mlp-unmerge must be one of {', '.join(MLP_UNMERGE_MODES)}")
    if mlp_unmerge == "local_linear" and (mlp_schedule is None or not ratio_mlp):
        raise ValueError("--token-merge-mlp-unmerge local_linear requires --token-merge-mlp-schedule "
                         "with at least one nonzero ratio")
    if mlp_diagnostic is not None:
        if mlp_diagnostic not in MLP_DIAGNOSTICS:
            raise ValueError("--token-merge-mlp-diagnostic must be A, B, C or D")
        if (algorithm, mlp_destination, ratio_mlp, ratio_attn) != ("tomesd", "cycle", 0.5, 0.5):
            raise ValueError("--token-merge-mlp-diagnostic requires --token-merge-algorithm tomesd "
                             "--token-merge-mlp-destination cycle --token-merge-ratio-mlp 0.5 "
                             "--token-merge-ratio-attn 0.5")
    if not ratio_mlp and not ratio_attn:
        return None
    config = {"algorithm": algorithm, "ratio_mlp": float(ratio_mlp), "ratio_attn": float(ratio_attn),
              "layers": ",".join(terms), "scope": "attn_mlp" if ratio_attn and ratio_mlp else "attn" if ratio_attn else "mlp",
              "mlp_roles": ["output", "content"], "attn_roles": ["text", "style"], "window_size": 4}
    if mlp_diagnostic is not None:
        config["mlp_diagnostic"] = mlp_diagnostic
    if mlp_schedule is not None:
        config["mlp_schedule"] = list(map(float, mlp_schedule))
        config["mlp_unmerge"] = mlp_unmerge
    if style_override:
        config.update(attn_destination=attn_destination, attn_schedule_role="style",
                      attn_text_destination="fixed", ratio_attn_text=float(ratio_attn))
        if attn_destination == "cycle":
            config["attn_seed"] = attn_seed
        if attn_schedule is not None:
            config["attn_schedule"] = list(map(float, attn_schedule))
    if (ratio_mlp or mlp_schedule is not None) and mlp_destination != "fixed":
        if algorithm == "toma":
            raise ValueError("ToMA selects its own representatives and requires --token-merge-mlp-destination fixed")
        config.update(mlp_destination=mlp_destination, destination_seed=seed)
    if algorithm in DATME_ALGORITHMS and ratio_mlp:
        config.update(window_size=None, attn_window_size=4 if ratio_attn else None,
                      datme_ranking="global_per_role", datme_matching="global_spatial_nearest",
                      datme_output_source="resized_content_importance")
        if algorithm == "datme_coverage":
            config["datme_destination_cell_size"] = 2
    return config


def resolve_token_merge_layers(layers, double_count, single_count):
    available = [f"{kind}_{i}" for kind, count in (("double", double_count), ("single", single_count))
                 for i in range(count)]
    selected = set()
    for term in _layer_terms(layers):
        if term == "all":
            selected.update(available)
        elif term in ("double", "single"):
            selected.update(name for name in available if name.startswith(term + "_"))
        else:
            kind, indices = term.split("_", 1)
            bounds = [int(value) for value in indices.split("-")]
            count = double_count if kind == "double" else single_count
            if bounds[-1] >= count:
                raise ValueError(f"Token merging selector {term!r} exceeds this model's {count} {kind} layers")
            selected.update(f"{kind}_{i}" for i in range(bounds[0], bounds[-1] + 1))
    unknown = selected.difference(available)
    if unknown:
        raise ValueError(f"Token merging layers do not exist in this model: {sorted(unknown)}")
    if not selected:
        raise ValueError("Token merging selected no layers")
    return [name for name in available if name in selected]
