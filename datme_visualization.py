"""Render one inference pair's actual DaTMe assignments after pipeline timing."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from eval.common import write_json
from image_sizes import prepare_reference_image


ROLES = ("content", "output")
MAPS = ("importance", "roles", "group_size", "distance")
ROLE_COLORS = {"Source": "#E87945", "Destination": "#325AB0", "Protected": "#128475"}
IMPORTANCE = ("#2D2058", "#2B5588", "#158C8A", "#74C76B", "#FFE75B")
GROUP_SIZE = ("#EEF1F5", "#FFE2A5", "#FFAD53", "#F25B39", "#BD284A", "#601537")
DISTANCE = ("#EEF1F5", "#A6D8EA", "#539CCC", "#505DB1", "#74368D", "#31194F")
CELL, GAP, MARGIN = 384, 22, 36


def diagnostics_complete(directory):
    names = [f"{role}_{name}.png" for role in ROLES for name in MAPS]
    return all((directory / name).is_file() for name in [*names, "overview.png", "stats.json"])


def diagnostic_maps(capture):
    """Convert role-local compact IDs back to the original 2-D grid, without rematching."""
    if not capture:
        raise ValueError("Missing DaTMe MLP assignment for this image")
    score = capture["importance"][0, 0].detach().cpu().numpy()
    h, w = score.shape
    group, src, dst = (capture[key][0].detach().cpu().numpy() for key in ("group", "sources", "destinations"))
    roles = np.full(h * w, 2, dtype=np.uint8)
    roles[src], roles[dst] = 0, 1
    # Destination compact IDs precede protected singletons. Include the receiving
    # token itself when counting group size, and paint every member of the group.
    mass = np.bincount(group)
    sizes = mass[group]
    nearest = dst[group[src]]
    distance = np.zeros(h * w, dtype=np.float32)
    distance[src] = np.hypot(src // w - nearest // w, src % w - nearest % w)
    # Count actual coverage for both variants, including partial edge cells.
    cell = (np.arange(h)[:, None] // 2) * ((w + 1) // 2) + np.arange(w)[None, :] // 2
    cell = cell.ravel()
    maps = {"importance": score, "roles": roles.reshape(h, w),
            "group_size": sizes.reshape(h, w), "distance": distance.reshape(h, w)}
    stats = {
        "height": h, "width": w, "tokens": h * w, "kept": len(mass),
        "sources": len(src), "destinations": len(dst), "protected": h * w - len(src) - len(dst),
        "active_destinations": int((mass[:len(dst)] > 1).sum()),
        "eligible_cells_2x2": int(np.unique(cell[roles != 2]).size),
        "covered_cells_2x2": int(np.unique(cell[dst]).size),
        "max_group_size": int(sizes.max()), "fraction_tokens_in_groups_ge_8": float((sizes >= 8).mean()),
        "source_distance_p95": float(np.percentile(distance[src], 95)) if len(src) else 0.0,
        "source_distance_max": float(distance.max()),
    }
    return maps, stats


def _assignment_changes(snapshots, role):
    """Compare the actual sets of group members, independent of compact IDs and representative choice."""
    groups = np.concatenate([s[role]["group"].detach().cpu().numpy() for s in snapshots])
    destinations = np.concatenate([s[role]["destinations"].detach().cpu().numpy() for s in snapshots])
    changes, replacements = [], []
    for i in range(1, len(groups)):
        prev, curr = groups[i-1], groups[i]
        # A token's membership is unchanged iff the old and new groups are
        # both the size of their intersection. No dense N x N matrix needed.
        pairs = prev * len(curr) + curr
        _, inverse, count = np.unique(pairs, return_inverse=True, return_counts=True)
        intersection = count[inverse]
        changed = (np.bincount(prev)[prev] != intersection) | (np.bincount(curr)[curr] != intersection)
        changes.append(changed.mean())
        if destinations.shape[1]:
            replacements.append((~np.isin(destinations[i], destinations[i-1])).mean())
    return {
        "assignments": len(groups),
        "mean_destination_replaced": float(np.mean(replacements)) if replacements else None,
        "mean_group_membership_changed": float(np.mean(changes)) if changes else None,
    }


def _ramp(values, palette):
    colors = np.asarray([ImageColor.getrgb(color) for color in palette])
    stops = np.linspace(0, 1, len(colors))
    rgb = np.stack([np.interp(values, stops, channel) for channel in colors.T], axis=-1)
    return Image.fromarray(np.rint(rgb).astype(np.uint8))


def _colorize(maps, lo, hi):
    score = maps["importance"]
    normalized = (score - lo) / (hi - lo) if hi > lo else np.zeros_like(score)
    role_colors = np.asarray([ImageColor.getrgb(c) for c in ROLE_COLORS.values()], dtype=np.uint8)
    return {
        "importance": _ramp(normalized, IMPORTANCE),
        "roles": Image.fromarray(role_colors[maps["roles"]]),
        "group_size": _ramp(np.log2(maps["group_size"]) / 5, GROUP_SIZE),
        "distance": _ramp(np.log2(1 + maps["distance"]) / np.log2(17), DISTANCE),
    }


def _font(size, bold=False):
    names = ("DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold else ("DejaVuSans.ttf", "Arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _overview(directory, images, maps, stats, lo, hi, steps, ratio_mlp, ratio_attn, algorithm, selection):
    """Two aligned rows with the same scales, even when their token grids differ."""
    width = MARGIN * 2 + 5 * CELL + 4 * GAP
    columns = [MARGIN + i * (CELL + GAP) for i in range(5)]
    heights = [max(1, min(512, round(CELL * stats[r]["height"] / stats[r]["width"]))) for r in ROLES]
    top, caption = 184, 68
    canvas = Image.new("RGB", (width, top + sum(heights) + 2 * caption), "#F7F9FC")
    draw = ImageDraw.Draw(canvas)
    ink, muted = "#142741", "#425977"
    title, heading, small, tick = _font(29, True), _font(20, True), _font(16), _font(14)
    draw.rectangle((0, 0, width, 74), fill=ink)
    variant = "DaTMe 2x2 coverage" if algorithm == "datme_coverage" else "DaTMe"
    if selection:
        variant += f'   /   {selection["policy"]}   /   step 1, {selection["overview_layer"]}'
    draw.text((MARGIN, 18), f"{variant}   /   {directory.name}", fill="white", font=title)
    label = f"MLP {ratio_mlp:.1%}     /     Attention {ratio_attn:.1%}     /     {steps} steps"
    draw.text((width - MARGIN, 36), label, fill="#D4E3FA", font=heading, anchor="rm")
    for x, name in zip(columns, ("Image", "Spatial importance", "Token role", "Group size", "Match distance")):
        draw.text((x, 91), name, font=heading, fill=ink)
    draw.text((columns[0], 128), "Model input and generated result", font=small, fill=muted)
    for i, (name, color) in enumerate(ROLE_COLORS.items()):
        x = columns[2] + (0, 108, 255)[i]
        draw.rectangle((x, 131, x + 15, 146), fill=color)
        draw.text((x + 22, 128), name, font=small, fill=ink)

    def legend(x, palette, labels):
        strip = _ramp(np.linspace(0, 1, CELL)[None, :], palette)
        canvas.paste(strip.resize((CELL, 12)), (x, 128))
        for position, label in labels:
            anchor = "lt" if position == 0 else "rt" if position == 1 else "mt"
            draw.text((x + round(position * CELL), 147), label, fill=muted, font=tick, anchor=anchor)

    legend(columns[1], IMPORTANCE, [(0, f"{lo:.3g}"), (1, f"{hi:.3g}")])
    legend(columns[3], GROUP_SIZE, [(i / 5, s) for i, s in enumerate(("1", "2", "4", "8", "16", "32+"))])
    legend(columns[4], DISTANCE, [(np.log2(1 + n) / np.log2(17), str(n) if n < 16 else "16+")
                                  for n in (0, 1, 2, 4, 8, 16)])
    for role, height in zip(ROLES, heights):
        s = stats[role]
        w = min(CELL, max(1, round(height * s["width"] / s["height"])))
        for col, image in enumerate([images[role], *[maps[role][key] for key in MAPS]]):
            method = Image.Resampling.LANCZOS if col == 0 else Image.Resampling.NEAREST
            canvas.paste(image.resize((w, height), method), (columns[col] + (CELL - w) // 2, top))
        captions = (
            f'{role.title()}    /    {s["width"]} x {s["height"]} grid',
            f'{s["tokens"]:,} tokens    /    {s["kept"]:,} kept',
            f'Dst used {s["active_destinations"]}/{s["destinations"]}    /    '
            f'2x2 covered {s["covered_cells_2x2"]}/{s["eligible_cells_2x2"]}',
            f'Max {s["max_group_size"]}    /    {s["fraction_tokens_in_groups_ge_8"]:.1%} of tokens in groups >= 8',
            f'Sources    /    P95 {s["source_distance_p95"]:.2f}    /    Max {s["source_distance_max"]:.2f} tokens',
        )
        for i, text in enumerate(captions):
            draw.text((columns[i], top + height + 10), text, font=heading if i == 0 else small, fill=ink)
        top += height + caption
    canvas.save(directory / "overview.png")


def save_datme_visualization(directory, capture, content, result, *, steps, ratio_mlp, ratio_attn, algorithm="datme"):
    directory.mkdir(parents=True, exist_ok=True)
    maps, stats = {}, {}
    for role in ROLES:
        maps[role], stats[role] = diagnostic_maps(capture[role])
    lo = min(float(m["importance"].min()) for m in maps.values())
    hi = max(float(m["importance"].max()) for m in maps.values())
    colored = {role: _colorize(maps[role], lo, hi) for role in ROLES}
    for role in ROLES:
        for name, image in colored[role].items():
            # One packed Klein token covers 16 x 16 input/output pixels.
            image.resize((image.width * 16, image.height * 16), Image.Resampling.NEAREST).save(
                directory / f"{role}_{name}.png")
    # Reproduce the model's center crop, including its automatic size mode.
    spec = {"width": stats["content"]["width"] * 16, "height": stats["content"]["height"] * 16}
    images = {"content": prepare_reference_image(content, spec), "output": result}
    report = {"algorithm": algorithm, "importance_range": [lo, hi], **stats}
    if "snapshots" in capture:
        report["selection"] = {
            "policy": capture["policy"], "overview_step": 1, "overview_layer": capture["layers"][0],
            "layers": capture["layers"],
            **{role: _assignment_changes(capture["snapshots"], role) for role in ROLES},
        }
    _overview(directory, images, colored, stats, lo, hi, steps, ratio_mlp, ratio_attn, algorithm, report.get("selection"))
    write_json(directory / "stats.json", report)
