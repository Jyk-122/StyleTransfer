"""Instance-local attention/MLP token merging for text_style_kvcache Klein.

Local ToMeSD: one anchor per 2x2 cell, cosine matching restricted
to a 4x4 tile, then a per-role global removal budget. ToMeSD+MLERP uses the same
routing with maximum-norm aggregation. Local ToMA: greedy facility location
inside 4x4 tiles and matrix merge/unmerge (assignment scale 1000).
Spatial-only DaTMe: globally rank content and output separately using content
saliency. Optionally spread destinations across 2x2 cells. ToMeSD and DaTMe
can reselect MLP destinations per block and timestep.
Attention merging uses ToMeSD and each representative's original RoPE position.
Attention merges text/style separately; output/content attention stays full length.
Inference can rotate style anchors and override the style budget per layer;
text keeps its own one-dimensional fixed anchors and uniform budget.
Optional MLP merging still targets output/content. A fitted correction can be
attached separately without changing the DiT parameters.
Scheduled ToMeSD inference can recover MLP updates by local two-representative interpolation.
Inference diagnostics A-D separate group-mean bias from lost within-group updates.
References and deliberate adaptations are documented in README_PATCHES.md.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import gcd
from types import MethodType

import torch
import torch.nn.functional as F

from diffsynth.core.attention import attention_forward
from diffsynth.models.flux2_dit import apply_rotary_emb
from patch_style_kv_cache import _attention as isolated_attention
from token_merge_options import (DATME_ALGORITHMS, resolve_token_merge_layers,
                                 validate_schedule_lengths, validate_token_merge_options)


MLERP_EPS = 1e-6
LOCAL_LINEAR_EPS = 1e-6
DATME_SCALE = 4
DATME_DISTANCE_CHUNK_PAIRS = 1 << 20


@dataclass(frozen=True)
class ImageGrid:
    role: str
    start: int
    height: int
    width: int

    @property
    def count(self):
        return self.height * self.width


@dataclass(frozen=True)
class MergeLayout:
    text_tokens: int
    grids: tuple
    # Per-forward snapshot for checkpoint replay (double-stream, single-stream).
    mlp_plans: tuple = ()
    # ToMeSD source/destination candidates indexed by role, then by tile shape.
    mlp_tiles: tuple = ()
    # Only the style grid, present on condition prefill or isolated forwards.
    style_tiles: tuple = ()


def _read_layout(img_ids, text_tokens):
    # Read once per DiT forward, never once per layer. This immutable layout is
    # passed through checkpoint kwargs, so another forward cannot overwrite it.
    ids = img_ids[0] if img_ids.ndim == 3 else img_ids
    rows = ids.detach().cpu().tolist()
    grids, start = [], 0
    roles = {0: "output", 10: "content", 20: "style"}
    while start < len(rows):
        role_id = rows[start][0]
        end = start + 1
        while end < len(rows) and rows[end][0] == role_id:
            end += 1
        if role_id not in roles or len(rows[start]) != 4:
            raise ValueError("Token merging expects Klein [output=0, content=10, style=20] image IDs")
        height, width = int(rows[end - 1][1]) + 1, int(rows[end - 1][2]) + 1
        if height < 1 or width < 1 or height * width != end - start:
            raise ValueError("Token merging requires a complete rectangular grid for each image role")
        if any(row != [role_id, i // width, i % width, 0] for i, row in enumerate(rows[start:end])):
            raise ValueError("Token merging requires original row-major image IDs, with no prior token pruning")
        grids.append(ImageGrid(roles[role_id], start, height, width))
        start = end
    order = [g.role for g in grids]
    if order not in (["output", "content", "style"], ["output", "content"], ["style"]):
        raise ValueError(f"Unsupported token merging image layout: {order}")
    return MergeLayout(text_tokens, tuple(grids))


class IdentityPlan:
    def __init__(self, count):
        self.input_count = self.output_count = count

    def merge(self, x):
        return x

    def unmerge(self, x):
        return x

    def representative_indices(self, device):
        return torch.arange(self.input_count, device=device)


class HardPlan:
    def __init__(self, group, output_count, *, mlerp=False, representatives=None, mass=None):
        self.group = group  # [batch, original N] -> short-sequence index
        self.representatives = representatives  # original destination/unmerged-source positions
        self.mlerp = mlerp
        self.input_count, self.output_count = group.shape[1], output_count
        self.mass = mass if mass is not None else self.group_mass(group, output_count)

    @staticmethod
    def group_mass(group, output_count):
        mass = torch.zeros(group.shape[0], output_count, device=group.device, dtype=torch.float32)
        return mass.scatter_add_(1, group, torch.ones_like(group, dtype=torch.float32))

    def merge(self, x):
        # Accumulate small groups in fp32, then restore the model dtype.
        values = x.float()
        out = torch.zeros(x.shape[0], self.output_count, x.shape[-1], device=x.device, dtype=torch.float32)
        out.scatter_add_(1, self.group[..., None].expand_as(x), values)
        mean = out / self.mass[..., None]
        if self.mlerp:
            # ToFu MLERP: direction of the mean, magnitude of the largest member
            # (including the destination). Norms remain differentiable here;
            # only the discrete route in tomesd_plan is built under no_grad.
            norms = torch.linalg.vector_norm(values, dim=-1)
            max_norm = torch.zeros_like(self.mass)
            max_norm.scatter_reduce_(1, self.group, norms, reduce="amax", include_self=False)
            mean_norm = torch.linalg.vector_norm(mean, dim=-1)
            scale = max_norm / mean_norm.clamp_min(MLERP_EPS)
            # A cancelled/near-zero mean has no reliable direction. Keep the
            # mean in that case, also preserving zero and tiny singleton tokens.
            scale = torch.where(mean_norm > MLERP_EPS, scale, torch.ones_like(scale))
            mean = mean * scale[..., None]
        return mean.to(x.dtype)

    def unmerge(self, x):
        return x.gather(1, self.group[..., None].expand(-1, -1, x.shape[-1]))

    def representative_indices(self, device):
        if self.representatives is None or self.representatives.shape[0] != 1:
            raise ValueError("Attention merging needs original representative positions and batch size 1")
        return self.representatives[0].to(device)


def _local_linear_weights(tokens, groups):
    """Return secondary compact indices and signed weights for independent tiles.

    tokens: [batch, tiles, positions, channels], groups: [batch, tiles, positions].
    Group centroids are indexed by each member's position, so repeated columns
    denote the same candidate. All pairwise work stays within at most 16 positions.
    """
    # Center each tile to avoid subtracting large, nearly equal dot products.
    # A single Gram matrix avoids materializing [positions, candidates, channels].
    x = tokens.float()
    x = x - x.mean(dim=-2, keepdim=True)
    gram = x @ x.transpose(-2, -1)
    same = groups.unsqueeze(-1) == groups.unsqueeze(-2)
    avg = same.float()
    avg = avg / avg.sum(dim=-1, keepdim=True)
    cross = gram @ avg.transpose(-2, -1)  # <x_i, mu_B>
    centers = avg @ cross                 # <mu_A, mu_B>
    norm = centers.diagonal(dim1=-2, dim2=-1)
    scale = norm.unsqueeze(-1) + norm.unsqueeze(-2)
    distance2 = scale - 2 * centers
    invalid = same | (distance2 <= LOCAL_LINEAR_EPS * scale.clamp_min(1.0))
    inverse = distance2.masked_fill(invalid, torch.inf).reciprocal()

    # p[i,B] = <x_i - mu_A, mu_B - mu_A>. Maximize the mean squared length
    # explained by this direction over ALL members of A, using one B per group.
    p = cross - centers
    p = p - p.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
    scores = (avg @ p.square()) * inverse
    best = scores.argmax(dim=-1, keepdim=True)
    alpha = p.gather(-1, best) * inverse.gather(-1, best)
    # Remove rounding drift and limit extrapolation to one representative gap.
    # A shared scale preserves the zero sum. Singletons and degenerate groups get zero.
    alpha = alpha - avg @ alpha
    peak = torch.where(same, alpha.abs().transpose(-2, -1), 0.).amax(dim=-1, keepdim=True)
    alpha = alpha / peak.clamp_min(1.0)
    return groups.gather(-1, best.squeeze(-1)), alpha.squeeze(-1)


class LocalLinearPlan(HardPlan):
    """Keep the original ToMeSD means. Only interpolate when restoring the MLP result."""

    def __init__(self, x, tiles, group, output_count, representatives):
        super().__init__(group, output_count, representatives=representatives)
        self.secondary = torch.empty_like(group)
        self.alpha = torch.empty_like(group, dtype=torch.float32)
        with torch.autocast(device_type=x.device.type, enabled=False):
            for src, dst in tiles:
                ids = torch.cat((src, dst), dim=-1)
                secondary, alpha = _local_linear_weights(x[:, ids], group[:, ids])
                self.secondary[:, ids] = secondary
                self.alpha[:, ids] = alpha

    def unmerge(self, x):
        primary = super().unmerge(x)
        other = x.gather(1, self.secondary[..., None].expand(-1, -1, x.shape[-1]))
        return torch.lerp(primary, other, self.alpha.to(x.dtype).unsqueeze(-1))


class MatrixPlan:
    def __init__(self, count, parts, restore_order):
        self.input_count = count
        # (tile indices [tiles,q], mean matrix [B,tiles,k,q], assignment [B,tiles,q,k])
        self.parts = parts
        self.restore_order = restore_order
        self.output_count = sum(indices.numel() if mean is None else indices.shape[0] * mean.shape[-2]
                                for indices, mean, _ in parts)

    def merge(self, x):
        outputs = []
        for indices, mean, _ in self.parts:
            tiles = x[:, indices]  # [B, tiles, q, D]
            values = tiles if mean is None else mean.to(x.dtype) @ tiles
            outputs.append(values.flatten(1, 2))
        return torch.cat(outputs, dim=1)

    def unmerge(self, x):
        outputs = []
        offset = 0
        for indices, mean, assignment in self.parts:
            kept = indices.shape[1] if mean is None else mean.shape[-2]
            length = indices.shape[0] * kept
            values = x[:, offset:offset + length].unflatten(1, (indices.shape[0], kept))
            if assignment is not None:
                values = assignment.to(x.dtype) @ values
            outputs.append(values.flatten(1, 2))
            offset += length
        return torch.cat(outputs, dim=1).index_select(1, self.restore_order)


class PackedPlan:
    def __init__(self, parts):
        self.parts = parts  # contiguous segments, each (original length, role plan)
        self.input_count = sum(count for count, _ in parts)
        self.output_count = sum(plan.output_count for _, plan in parts)

    def merge(self, x):
        return torch.cat([plan.merge(segment) for segment, (_, plan) in zip(
            x.split([count for count, _ in self.parts], dim=1), self.parts)], dim=1)

    def unmerge(self, x):
        return torch.cat([plan.unmerge(segment) for segment, (_, plan) in zip(
            x.split([plan.output_count for _, plan in self.parts], dim=1), self.parts)], dim=1)

    def representative_indices(self, device):
        indices, offset = [], 0
        for count, plan in self.parts:
            indices.append(plan.representative_indices(device) + offset)
            offset += count
        return torch.cat(indices)


def merged_rotary_emb(rope, plan, text_prefix=0):
    """Gather ORIGINAL positions, never renumber short tokens or average cos/sin.

    Attention plans include text and images, preserving each role's positions.
    text_prefix optionally retains an unmerged prefix outside the supplied plan.
    Native Klein RoPE is shared across the batch; joint KV pipelines use B=1.
    """
    if rope is None or plan.input_count == plan.output_count:
        return rope
    if any(t.ndim != 2 or t.shape[0] != text_prefix + plan.input_count for t in rope):
        raise ValueError("Attention merging RoPE does not match the original token layout")
    indices = plan.representative_indices(rope[0].device) + text_prefix
    if text_prefix:
        indices = torch.cat([torch.arange(text_prefix, device=indices.device), indices])
    return tuple(t.index_select(0, indices.to(t.device)) for t in rope)


@dataclass(frozen=True)
class MatrixGeometry:
    groups: tuple
    restore_order: torch.Tensor


def _tile_geometry(height, width, ratio, device):
    tiles = []
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            h, w = min(4, height - y), min(4, width - x)
            indices = [(y + dy) * width + x + dx for dy in range(h) for dx in range(w)]
            tiles.append((h, w, indices))
    grouped = {}
    for h, w, indices in tiles:
        grouped.setdefault((h, w), []).append(indices)
    hard_groups, hard_capacity = [], 0
    for (h, w), indices in grouped.items():
        dst = [i for i in range(h * w) if (i // w) % 2 == 0 and (i % w) % 2 == 0]
        src = [i for i in range(h * w) if i not in dst]
        index = torch.tensor(indices, device=device, dtype=torch.long)
        hard_groups.append((index[:, src], index[:, dst]))
        hard_capacity += len(indices) * len(src)
    # Exact per-role budget when capacity permits; at least one token per tile.
    target = min(int(ratio * height * width), height * width - len(tiles))
    removed = [min(int(ratio * len(indices)), len(indices) - 1) for _, _, indices in tiles]
    remaining = target - sum(removed)
    while remaining:
        for i, (_, _, indices) in enumerate(tiles):
            if remaining and removed[i] < len(indices) - 1:
                # Spread rounding remainder instead of nearly eliminating the
                # first tiles when r*q is fractional (e.g. r=.3, q=16).
                removed[i] += 1
                remaining -= 1
    matrix_groups = {}
    for (_, _, indices), reduction in zip(tiles, removed):
        matrix_groups.setdefault((len(indices), len(indices) - reduction), []).append(indices)
    # Build the inverse tile permutation once from CPU geometry. ToMA then
    # restores with one fixed gather instead of sorting or repeatedly copying
    # the entire N*D tensor for each edge-tile group.
    order = [i for indices in matrix_groups.values() for tile in indices for i in tile]
    inverse = [0] * (height * width)
    for position, index in enumerate(order):
        inverse[index] = position
    matrices = tuple((torch.tensor(indices, device=device, dtype=torch.long), kept)
                     for (_, kept), indices in matrix_groups.items())
    return hard_groups, hard_capacity, MatrixGeometry(matrices, torch.tensor(inverse, device=device))


def _text_geometry(count, device):
    """One-dimensional ToMeSD adaptation: windows of 16, one anchor every 4.

    Text is never reshaped into an image or matched to style tokens. Geometry
    is independent of features, ratio, RNG and the current diffusion timestep.
    """
    windows = {}
    for start in range(0, count, 16):
        end = min(start + 16, count)
        windows.setdefault(end - start, []).append(list(range(start, end)))
    groups, capacity = [], 0
    for size, indices in windows.items():
        index = torch.tensor(indices, device=device, dtype=torch.long)
        dst = list(range(0, size, 4))
        src = [i for i in range(size) if i % 4]
        groups.append((index[:, src], index[:, dst]))
        capacity += len(indices) * len(src)
    return groups, capacity


def _cell_destinations(eligible, layers, policy, generator):
    """One eligible pixel per nonempty 2x2 cell, [layers, batch, height * width]."""
    batch, h, w = eligible.shape
    mask = F.pad(eligible, (0, w % 2, 0, h % 2))
    rows, cols = mask.shape[1] // 2, mask.shape[2] // 2
    mask = mask.reshape(batch, rows, 2, cols, 2).transpose(2, 3).reshape(batch, rows * cols, 4)
    draws = torch.rand((layers, *mask.shape), device=mask.device, generator=generator)
    draws.masked_fill_(~mask, 2.)
    if policy == "cycle":
        # Each cell has k valid choices (1..4). Draw a new permutation every
        # k selected blocks. Padding and protected positions always sort last.
        k = mask.sum(-1).clamp_min_(1)
        layer = torch.arange(layers, device=mask.device)[:, None, None]
        rounds = draws.argsort(-1).gather(0, (layer // k).unsqueeze(-1).expand_as(draws))
        choice = rounds.gather(-1, (layer % k).unsqueeze(-1))
    else:
        choice = draws.argmin(-1, keepdim=True)
    winners = torch.zeros_like(draws, dtype=torch.bool).scatter_(-1, choice, True) & mask
    winners = winners.reshape(layers, batch, rows, cols, 2, 2).transpose(3, 4)
    return winners.reshape(layers, batch, rows * 2, cols * 2)[:, :, :h, :w].flatten(2)


def _layer_tiles(groups, destinations):
    """Partition each original 4x4 tile for every layer without changing its capacity."""
    result = []
    for src, dst in groups:
        ids = torch.cat((src, dst), dim=1)
        order = destinations[:, ids].long().argsort(dim=-1, stable=True)
        tiles = ids.expand_as(order).gather(-1, order)
        result.append(tiles.split((src.shape[1], dst.shape[1]), dim=-1))
    return tuple(result)


@torch.no_grad()
def datme_importance(latents, grid):
    """Spatial high-pass magnitude on the packed VAE grid, [B, 1, H, W]."""
    h, w = grid.height, grid.width
    x = latents.float().transpose(1, 2).unflatten(2, (h, w))
    coarse = F.interpolate(x, size=(max(1, h // DATME_SCALE), max(1, w // DATME_SCALE)), mode="area")
    residual = x - F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)
    return torch.linalg.vector_norm(residual, dim=1, keepdim=True)


def _partition_datme(order, priority, n_dst):
    """Keep the original global rank order within each role, including nearest-neighbor ties."""
    count = priority.shape[1]
    selected = priority.topk(n_dst, dim=1, sorted=False).indices
    is_dst = torch.zeros_like(priority).scatter_(1, selected, 1)
    partition = is_dst.argsort(dim=1, stable=True)
    return torch.cat((order[:, :count].gather(1, partition), order[:, count:]), dim=1)


def _datme_coverage_order(order, height, width, removed, n_dst, cell_size):
    """Prioritize one destination per nonempty cell, keeping the protected suffix intact."""
    count = removed + n_dst
    candidates = order[:, :count]  # ascending global importance, excluding protected tokens
    rank = torch.arange(count, device=order.device).expand_as(candidates)
    rows = (height + cell_size - 1) // cell_size
    cols = (width + cell_size - 1) // cell_size
    cells = (candidates // (width * cell_size)) * cols + (candidates % width) // cell_size

    # One highest-ranked eligible token per cell. Integer ranks are unique
    # even on flat maps. Fully protected cells consume no destination slots.
    best = order.new_full((order.shape[0], rows * cols), -1)
    best.scatter_reduce_(1, cells, rank, reduce="amax")
    winner = best.gather(1, cells) == rank
    # Winners first, then global rank. This also covers as many distinct
    # cells as possible if n_dst is insufficient, without changing the budget.
    return _partition_datme(order, rank + winner * count, n_dst)


def _datme_layer_order(order, height, width, removed, n_dst, cell_size, layers, policy, generator):
    """Reselect from the unprotected prefix. Keep global protection and exact per-role budgets."""
    batch, count = order.shape
    eligible = removed + n_dst
    if policy == "cycle":
        # Advance by a full destination budget in a shuffled list. Reshuffle
        # when the starting offset repeats, even for ratios such as 50%.
        period = eligible // gcd(eligible, n_dst)
        draws = torch.rand(((layers + period - 1) // period, batch, eligible),
                           generator=generator, device=order.device)
        layer = torch.arange(layers, device=order.device)
        priority = (draws.argsort(-1)[layer // period] + layer[:, None, None] * n_dst) % eligible
    else:
        priority = torch.rand((layers, batch, eligible), generator=generator, device=order.device).argsort(-1)
    if cell_size is not None:
        # Cell winners take precedence. Global priority breaks budget ties
        # and fills slots left over by completely protected cells.
        ids = order[:, :eligible]
        mask = torch.zeros_like(order, dtype=torch.bool).scatter_(1, ids, True)
        winners = _cell_destinations(mask.reshape(batch, height, width), layers, policy, generator)
        priority += winners.gather(2, ids.expand(layers, -1, -1)) * eligible
    expanded = order.expand(layers, -1, -1).reshape(layers * batch, count)
    return _partition_datme(expanded, priority.flatten(0, 1), n_dst)


def _datme_nearest_grid(order, h, w, removed, n_dst):
    """Exact spatial nearest neighbor in two 1-D passes for large batches of layer plans.

    Minimize (dx² + dy²) * n_dst + destination_rank. The low-order rank
    preserves argmin tie order. The first pass minimizes over x in each
    row, then the second minimizes those costs over y.
    """
    def costs(n):
        coord = torch.arange(n, device=order.device, dtype=torch.int32)
        return (coord[:, None] - coord[None, :]).square() * n_dst

    dx, dy = costs(w), costs(h)
    rank = torch.arange(n_dst, device=order.device, dtype=torch.int32)
    chunk = DATME_DISTANCE_CHUNK_PAIRS // (h * w * max(h, w))
    results = []
    for ids in order.split(chunk):
        grid = ids.new_full(ids.shape, (h*h + w*w) * n_dst, dtype=torch.int32)
        grid.scatter_(1, ids[:, removed:removed + n_dst], rank.expand(len(ids), -1))
        row = (grid.view(-1, h, 1, w) + dx).amin(-1)
        nearest = (row[:, None] + dy[:, :, None]).amin(2)
        results.append(nearest.flatten(1).gather(1, ids[:, :removed]) % n_dst)
    return torch.cat(results)


def _datme_nearest_pairs(candidates, width, removed, n_dst):
    """Bound temporary memory while comparing each source to all destinations."""
    y = (candidates // width).float()
    x = (candidates % width).float()
    dst_y, dst_x = y[:, None, removed:], x[:, None, removed:]
    chunk = max(1, DATME_DISTANCE_CHUNK_PAIRS // (candidates.shape[0] * n_dst))
    nearest = torch.empty_like(candidates[:, :removed])
    for start in range(0, removed, chunk):
        end = min(start + chunk, removed)
        dy = y[:, start:end, None] - dst_y
        dx = x[:, start:end, None] - dst_x
        nearest[:, start:end] = dy.square_().addcmul_(dx, dx).argmin(dim=-1)
    return nearest


@torch.no_grad()
def datme_groups(importance, ratio, *, destination_cell_size=None, capture=None,
                 policy="fixed", layers=1, generator=None):
    """Return [layers * batch, tokens] global assignments for one role's grid."""
    batch, _, height, width = importance.shape
    count = height * width
    removed = int(ratio * count)
    kept = count - removed
    retained_ids = torch.arange(kept, device=importance.device).expand(layers * batch, -1)
    if not removed:
        if capture is not None:
            capture.update(importance=importance, group=retained_ids,
                           sources=retained_ids[:, :0], destinations=retained_ids[:, :0])
        return retained_ids, kept

    # Ascending score: sources, destinations, then floor(kept/2) singletons.
    # Equal scores follow row-major order. Protected tokens cannot receive sources.
    order = importance.flatten(1).argsort(dim=1, stable=True)
    n_dst = kept - kept // 2
    if policy != "fixed":
        order = _datme_layer_order(order, height, width, removed, n_dst, destination_cell_size,
                                   layers, policy, generator)
    elif destination_cell_size is not None:
        order = _datme_coverage_order(order, height, width, removed, n_dst, destination_cell_size)
    # Use the grid method only when it reduces work, fits the scratch budget,
    # and even the sentinel plus both squared distances fits in int32.
    compact = torch.empty_like(order)
    if (layers > 1 and count * (height + width) < removed * n_dst
            and count * max(height, width) <= DATME_DISTANCE_CHUNK_PAIRS
            and 2 * (height**2 + width**2) * n_dst < 2**31):
        compact[:, :removed] = _datme_nearest_grid(order, height, width, removed, n_dst)
    else:
        compact[:, :removed] = _datme_nearest_pairs(order[:, :removed + n_dst], width, removed, n_dst)
    compact[:, removed:] = retained_ids
    group = torch.empty_like(order).scatter_(1, order, compact)
    if capture is not None:
        # Keep the exact role-local assignments, including the chosen ties.
        # Device transfer and rendering happen after the timed pipeline call.
        capture.update(importance=importance, group=group, sources=order[:, :removed],
                       destinations=order[:, removed:removed + n_dst])
    return group, kept


@torch.no_grad()
def tomesd_plan(x, groups, remove_count, *, mlerp=False, local_linear=False):
    scores, sources, destinations = [], [], []
    metric = F.normalize(x.float(), dim=-1)
    for src, dst in groups:
        if src.shape[1] == 0:
            continue
        similarities = metric[:, src] @ metric[:, dst].transpose(-1, -2)
        best, target = similarities.max(dim=-1)
        scores.append(best.flatten(1))
        sources.append(src.flatten())
        destinations.append(dst[None].expand(x.shape[0], -1, -1).gather(2, target).flatten(1))
    source = torch.cat(sources)
    destination = torch.cat(destinations, dim=1)
    selected = torch.cat(scores, dim=1).topk(remove_count, dim=1, sorted=False).indices
    src = source[selected]
    dst = destination.gather(1, selected)
    n, batch = x.shape[1], x.shape[0]
    positions = torch.arange(n, device=x.device).expand(batch, -1)
    dropped = torch.zeros(batch, n, device=x.device, dtype=torch.long).scatter(1, src, 1)
    # Fixed-size argsort avoids CUDA nonzero/boolean-index shape synchronization.
    kept = (positions + dropped * n).argsort(dim=1)[:, :n - remove_count]
    group = torch.zeros_like(positions).scatter(1, kept, positions[:, :n - remove_count])
    group.scatter_(1, src, group.gather(1, dst))
    if local_linear:
        return LocalLinearPlan(x, groups, group, n - remove_count, kept)
    return HardPlan(group, n - remove_count, mlerp=mlerp, representatives=kept)


@torch.no_grad()
def toma_plan(x, groups):
    parts = []
    for indices, kept in groups.groups:
        if kept == indices.shape[1]:
            parts.append((indices, None, None))
            continue
        metric = F.normalize(x[:, indices].float(), dim=-1)
        similarity = metric @ metric.transpose(-1, -2)
        first = similarity.sum(dim=-1).argmax(dim=-1)
        chosen = torch.zeros_like(similarity[..., 0], dtype=torch.bool)
        chosen.scatter_(-1, first[..., None], True)
        covered = similarity.gather(-2, first[..., None, None].expand(*first.shape, 1, indices.shape[1])).squeeze(-2)
        representatives = [first]
        for _ in range(1, kept):
            gain = (similarity - covered.unsqueeze(-2)).clamp_min(0).sum(dim=-1)
            index = gain.masked_fill(chosen, -torch.inf).argmax(dim=-1)
            chosen.scatter_(-1, index[..., None], True)  # prevent duplicate representatives on ties
            representatives.append(index)
            row = similarity.gather(-2, index[..., None, None].expand(*index.shape, 1, indices.shape[1])).squeeze(-2)
            covered = torch.maximum(covered, row)
        representatives = torch.stack(representatives, dim=-1)
        # P sums to one over representatives for EACH original token.
        logits = similarity.gather(-1, representatives.unsqueeze(-2).expand(
            *similarity.shape[:-1], kept))
        assignment = (logits * 1000.0).softmax(dim=-1)
        mass = assignment.sum(dim=-2).clamp_min(1e-12)
        mean = assignment.transpose(-1, -2) / mass.unsqueeze(-1)
        parts.append((indices, mean, assignment))
    return MatrixPlan(x.shape[1], parts, groups.restore_order)


def _validate_linear(module):
    from diffsynth.core.vram.layers import AutoWrappedLinear
    base = getattr(module, "base_layer", module)
    if type(base) not in (torch.nn.Linear, AutoWrappedLinear):
        raise ValueError(f"MLP merging needs dense Linear or standard PEFT LoRA, got {type(base).__name__}")
    if getattr(base, "enable_fp8", False) or base.weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("MLP merging does not support quantized/FP8 fused linear weights")
    if module is not base:
        if not hasattr(module, "lora_A") or getattr(module, "fan_in_fan_out", False):
            raise ValueError("MLP merging supports standard PEFT Linear LoRA only")
        if getattr(module, "lora_variant", {}) or any(getattr(module, "use_dora", {}).values()):
            raise ValueError("MLP merging does not support DoRA or other nonlinear LoRA variants")


def sliced_linear(module, x, rows=slice(None), columns=slice(None), include_bias=True):
    """Evaluate only a fused linear slice, retaining original base/LoRA Parameters.

    Output-column splitting puts ALL affine biases on the attention contribution
    exactly once. No BA matrix is materialized and no checkpoint keys change.
    """
    base = getattr(module, "base_layer", module)
    if module is not base and module.disable_adapters and module.merged:
        module.unmerge()
    if hasattr(base, "computation"):
        if base.state == 1 and (base.vram_limit is None or base.check_free_vram()):
            base.preparing()
        weight, bias = base.computation()
    else:
        weight, bias = base.weight, base.bias
    bias = bias[rows] if include_bias and bias is not None else None
    result = F.linear(x, weight[rows, columns], bias)
    result_dtype = result.dtype
    for a, b in zip(getattr(base, "lora_A_weights", ()), getattr(base, "lora_B_weights", ())):
        result = result + F.linear(F.linear(x, a[:, columns].to(x)), b[rows].to(x))
    if module is not base and not module.disable_adapters and not module.merged:
        for name in module.active_adapters:
            if name not in module.lora_A:
                continue
            a, b = module.lora_A[name], module.lora_B[name]
            value = module._cast_input_dtype(x, a.weight.dtype)
            value = module.lora_dropout[name](value)
            value = F.linear(value, a.weight[:, columns], a.bias if include_bias else None)
            value = F.linear(value, b.weight[rows], b.bias[rows] if include_bias and b.bias is not None else None)
            result = result + value * module.scaling[name]
    return result.to(result_dtype)


class TokenMerge:
    def __init__(self, config, selected_layers):
        self.options, self.selected_layers = config, selected_layers
        self.mlp_schedule = config.get("mlp_schedule")
        self.mlp_unmerge = config.get("mlp_unmerge", "broadcast")
        self.attn_destination = config.get("attn_destination", "fixed")
        self.attn_schedule = config.get("attn_schedule")
        validate_schedule_lengths(self.mlp_schedule, self.attn_schedule, len(selected_layers))
        self.geometry = {}
        self.text_geometry = {}
        self.last_counts = {}
        self.last_attn_counts = {}
        self.cached_condition_counts = {}
        self.uses_datme = config["algorithm"] in DATME_ALGORITHMS and config["ratio_mlp"] > 0
        self.destination = config.get("mlp_destination", "fixed")
        self.mlp_diagnostic = config.get("mlp_diagnostic")
        self.mlp_observer = None  # Optional read-only fitting callback on the D trajectory.
        self.mlp_compensation = None
        self.per_layer = self.destination != "fixed" and self.mlp_diagnostic != "A" and config["ratio_mlp"] > 0
        self.layer_index = {name: i for i, name in enumerate(selected_layers)}
        self.mlp_algorithm = "datme_spatial" if config["algorithm"] == "datme" else config["algorithm"]
        self.mlp_errors = {}
        self.last_datme = {}
        self.datme_capture = None

    def config(self):
        config = {**self.options, "selected_layers": self.selected_layers,
                  "tomesd_anchor": "top_left_per_2x2", "toma_assignment_scale": 1000.0,
                  "pattern_reuse": self.uses_datme and not self.per_layer, "trainable_parameters": 0,
                  "attention": "text_style_merged" if self.options["ratio_attn"] else "full",
                  "attention_rope": "representative_original_position" if self.options["ratio_attn"] else "full",
                  "text_window_size": 16, "text_anchor_stride": 4,
                  "single_stream_shared_plan": False,
                  "attention_proportional_weights": False,
                  "condition_kv": "merged" if self.options["ratio_attn"] else "full", "version": 3}
        if self.options["algorithm"] == "tomesd_mlerp":
            config.update(aggregation="mlerp_max_norm", mlerp_epsilon=MLERP_EPS, mlerp_near_zero="mean")
        if self.options["algorithm"] in DATME_ALGORITHMS:
            config.update(mlp_algorithm=self.mlp_algorithm if self.uses_datme else None,
                          attn_algorithm="tomesd" if self.options["ratio_attn"] else None)
        if self.uses_datme:
            config.update(version=4, aggregation="mean", datme_scale=DATME_SCALE,
                          datme_protected="floor(kept_per_role / 2)",
                          datme_content="once_per_image", datme_output="once_per_image")
        if self.per_layer:
            config.update(version=5, mlp_destination_refresh="per_selected_layer_and_timestep",
                          attn_anchor="top_left_per_2x2" if self.options["ratio_attn"] else None)
            if self.uses_datme:
                config.update(datme_importance="once_per_image", datme_content="per_layer_and_timestep",
                              datme_output="per_layer_and_timestep")
            else:
                config["tomesd_anchor"] = f"{self.destination}_per_2x2"
        if self.mlp_diagnostic:
            config.update(version=6, aggregation="mean", mlp_grouping=self.mlp_diagnostic != "A")
        if self.mlp_compensation is not None:
            config.update(version=7, mlp_compensation=self.mlp_compensation.spec)
        if self.mlp_schedule is not None:
            config.update(version=8, ratio_mlp_by_layer=dict(zip(self.selected_layers, self.mlp_schedule)))
        if self.mlp_unmerge == "local_linear":
            config.update(version=9, local_linear=dict(selection="max_projected_energy",
                                                      distance_epsilon=LOCAL_LINEAR_EPS, group_max_abs_alpha=1.0))
        if "attn_destination" in self.options:
            ratios = self.attn_schedule or [self.options["ratio_attn"]] * len(self.selected_layers)
            config.update(version=10, ratio_attn_by_layer=dict(zip(self.selected_layers, ratios)),
                          attn_anchor="cycle_per_2x2" if self.attn_destination == "cycle" else "top_left_per_2x2")
        return config

    def stats(self):
        return {**self.config(), "last_forward_mlp_tokens": dict(self.last_counts),
                "last_forward_attn_tokens": dict(self.last_attn_counts),
                **({"mlp_error": self._mlp_error_stats()} if self.mlp_diagnostic == "D" else {}),
                **({"datme": dict(self.last_datme)} if self.uses_datme else {}),
                "cached_condition_attn_tokens": dict(self.cached_condition_counts)}

    def _mlp_error_stats(self):
        # Synchronize once per role after generation, never inside a DiT block.
        result = {}
        for role, samples in self.mlp_errors.items():
            within, bias, reference = torch.stack(samples).cpu().double().sum(0).tolist()
            total = within + bias
            result[role] = dict(layer_steps=len(samples), within_group_sse=within, mean_bias_sse=bias,
                                full_output_sse=reference, within_group_fraction=within / total if total else None,
                                relative_l2=(total / reference) ** 0.5 if reference else None)
        return result

    def describe(self):
        branches = []
        if self.mlp_diagnostic:
            mode = {"A": "full MLP, grouping bypassed", "B": "merged MLP", "C": "group means of full MLP outputs",
                    "D": "merged MLP plus within-group differences from full MLP"}[self.mlp_diagnostic]
            branches.append(f'MLP diagnostic {self.mlp_diagnostic}: {mode} '
                            f'(ToMeSD 50% groups, cycle, seed {self.options["destination_seed"]})')
        elif self.mlp_schedule is not None:
            branches.append(f'tomesd output/content MLP schedule (mean {self.options["ratio_mlp"]:.2%}, '
                            f'cycle, seed {self.options["destination_seed"]}, unmerge {self.mlp_unmerge}): '
                            + ", ".join(f"{r:.2%}" for r in self.mlp_schedule))
        elif self.options["ratio_mlp"]:
            branches.append(f'{self.mlp_algorithm} targets {self.options["ratio_mlp"]:.2%} removal for output/content MLP')
            if self.per_layer:
                branches[-1] += f' ({self.destination} destinations per layer and timestep, seed {self.options["destination_seed"]})'
        if "attn_destination" in self.options:
            policy = self.attn_destination
            if policy == "cycle":
                policy += f' seed {self.options["attn_seed"]}'
            ratios = (", ".join(f"{r:.2%}" for r in self.attn_schedule) if self.attn_schedule is not None
                      else f'{self.options["ratio_attn"]:.2%}')
            branches.append(f'tomesd text attention (fixed) {self.options["ratio_attn"]:.2%}, '
                            f'style attention ({policy}) {ratios}')
        elif self.options["ratio_attn"]:
            branches.append(f'tomesd targets {self.options["ratio_attn"]:.2%} removal for text/style attention')
        if self.mlp_compensation is not None:
            branches.append(f'{self.mlp_compensation.spec["method"]} MLP compensation on both output and content')
        return f'Token merging in {len(self.selected_layers)} layers. ' + " and ".join(branches) + "."

    @staticmethod
    def _counts(count, processed):
        return {"original": count, "processed": processed,
                "removed_ratio": 1 - processed / count if count else 0.0}

    def _geometry(self, grid, ratio, device):
        # Only ToMA changes the tile matrices with the ratio. All ToMeSD budgets
        # can reuse the same source/destination geometry and per-tile capacity.
        if self.options["algorithm"] != "toma":
            ratio = 0.0
        key = (grid.height, grid.width, ratio, str(device))
        if key not in self.geometry:
            self.geometry[key] = _tile_geometry(grid.height, grid.width, ratio, device)
        return self.geometry[key]

    def destination_generator(self, device, timestep, *, style=False):
        # Key by model time, not call count: SFT, cold/warm inference and
        # checkpoint replay must agree. This generator never touches noise RNG.
        time_key = round(float(timestep) * 1_000_000)
        base = self.options["attn_seed" if style else "destination_seed"]
        seed = (base * 1_000_003 + time_key) % (1 << 63)
        if style:
            # Separate streams even when style/content shapes and user seeds coincide.
            seed ^= 0x5354594C  # "STYL"
        return torch.Generator(device=device).manual_seed(seed)

    def _tomesd_tiles(self, grid, device, policy, generator):
        # ToMeSD candidate geometry is independent of each layer's top-k budget.
        groups, _, _ = self._geometry(grid, 0.0, device)
        eligible = torch.ones((1, grid.height, grid.width), device=device, dtype=torch.bool)
        dst = _cell_destinations(eligible, len(self.selected_layers), policy, generator)
        return _layer_tiles(groups, dst[:, 0])

    @torch.no_grad()
    def prepare_tomesd(self, layout, device, generator):
        """Prepare only the geometry. Cosine matching still sees each MLP's current features."""
        tiles = tuple(self._tomesd_tiles(grid, device, self.destination, generator) for grid in layout.grids[:2])
        return replace(layout, mlp_tiles=tiles)

    @torch.no_grad()
    def prepare_style_tomesd(self, layout, device, timestep):
        """Build all style candidates once for this timestep, independent of the dynamic image grids."""
        generator = self.destination_generator(device, timestep, style=True)
        tiles = self._tomesd_tiles(layout.grids[-1], device, self.attn_destination, generator)
        return replace(layout, style_tiles=tiles)

    @torch.no_grad()
    def prepare_datme(self, layout, latents, state, generator=None):
        """Compute saliency once per image. Batch all selected layers' routes at each new timestep."""
        output, content = layout.grids[:2]
        ratio = self.options["ratio_mlp"]
        report = state.setdefault("report", {"content_builds": 0, "output_builds": 0, "reused_forwards": 0})
        if "importance" not in state:
            clean = latents[:, content.start:content.start + content.count]
            importance = datme_importance(clean, content)
            output_scores = F.interpolate(importance, size=(output.height, output.width),
                                          mode="bilinear", align_corners=False)
            state["importance"] = (importance, output_scores)
        importance, output_scores = state["importance"]
        capture = self.datme_capture
        if self.per_layer and capture is not None:
            snapshot = {"content": {}, "output": {}}
            if "snapshots" not in capture:
                capture.update(snapshot, snapshots=[], layers=self.selected_layers, policy=self.destination)
            capture["snapshots"].append(snapshot)
            capture = snapshot
        layers = len(self.selected_layers) if self.per_layer else 1
        selection = dict(destination_cell_size=self.options.get("datme_destination_cell_size"),
                         policy=self.destination, layers=layers, generator=generator)
        content_idx, n_content = datme_groups(importance, ratio, **selection,
                                              capture=capture["content"] if capture else None)
        out_idx, n_out = datme_groups(output_scores, ratio, **selection,
                                     capture=capture["output"] if capture else None)
        report["content_builds"] += layers
        report["output_builds"] += layers
        report["last_output_source"] = "content"

        # Disjoint role ranges allow one scatter/gather per MLP. Compute group
        # sizes in one batch, then give each block immutable views of its own rows.
        groups = torch.cat((out_idx, content_idx + n_out), dim=1)
        mass = HardPlan.group_mass(groups, n_out + n_content)
        plans = tuple(self._datme_plans(layout, g, m, n_content, n_out)
                      for g, m in zip(groups.chunk(layers), mass.chunk(layers)))
        return MergeLayout(layout.text_tokens, layout.grids, plans if self.per_layer else plans[0])

    def _datme_plans(self, layout, group, mass, n_content, n_out):
        output, content, *style = layout.grids
        dynamic = HardPlan(group, n_out + n_content, mass=mass)
        counts = {"output": self._counts(output.count, n_out),
                  "content": self._counts(content.count, n_content)}
        parts = [(dynamic.input_count, dynamic)]
        if style:
            n_style = style[0].count
            parts.append((n_style, IdentityPlan(n_style)))
            counts["style"] = self._counts(n_style, n_style)
        image = PackedPlan(parts) if style else dynamic
        image.role_counts = counts
        joint = image
        if layout.text_tokens:
            nt = layout.text_tokens
            joint = PackedPlan([(nt, IdentityPlan(nt)), *parts])
            joint.role_counts = {"text": self._counts(nt, nt), **counts}
        return image, joint

    def text_plan(self, x):
        count = x.shape[1]
        remove = int(self.options["ratio_attn"] * count)
        if not remove:
            return IdentityPlan(count)
        key = (count, str(x.device))
        if key not in self.text_geometry:
            self.text_geometry[key] = _text_geometry(count, x.device)
        groups, capacity = self.text_geometry[key]
        remove = min(remove, capacity)
        return tomesd_plan(x, groups, remove) if remove else IdentityPlan(count)

    def plan(self, x, layout, layer, with_text, branch="mlp"):
        ratio = self.options[f"ratio_{branch}"]
        if branch == "mlp" and self.mlp_schedule is not None:
            # Keep zero-ratio blocks in the cycle and token counts. They take
            # the identity path below, including the original fused single block.
            ratio = self.mlp_schedule[self.layer_index[layer]]
        elif not ratio:
            return IdentityPlan(x.shape[1])
        if branch == "mlp" and layout.mlp_plans:
            plans = layout.mlp_plans[self.layer_index[layer]] if self.per_layer else layout.mlp_plans
            plan = plans[int(with_text)]
            if plan.input_count != x.shape[1]:
                raise ValueError("DaTMe layout does not match the MLP input")
            self.last_counts[layer] = plan.role_counts
            return plan
        # A must also use the original fused single-stream projection on cache hits,
        # exactly as in attention-only inference. An identity MLP plan selects it.
        full_reference = branch == "mlp" and self.mlp_diagnostic == "A"
        parts, counts = [], {}
        offset = layout.text_tokens if with_text else 0
        if offset:
            text_plan = self.text_plan(x[:, :offset]) if branch == "attn" else IdentityPlan(offset)
            parts.append((offset, text_plan))
            counts["text"] = self._counts(offset, text_plan.output_count)
        for i, grid in enumerate(layout.grids):
            segment = x[:, offset + grid.start:offset + grid.start + grid.count]
            merge_role = grid.role == "style" if branch == "attn" else grid.role in ("output", "content")
            if branch == "attn" and merge_role and self.attn_schedule is not None:
                # Only style uses this budget. Text still uses the uniform ratio, even at a zero style ratio.
                ratio = self.attn_schedule[self.layer_index[layer]]
            if full_reference or not merge_role or int(ratio * grid.count) == 0:
                plan = IdentityPlan(grid.count)
            else:
                hard_groups, capacity, matrix_groups = self._geometry(grid, ratio, x.device)
                if branch == "attn":
                    tiles = layout.style_tiles
                    if self.attn_destination == "cycle" and not tiles:
                        raise ValueError("Missing style attention candidates for this timestep")
                else:
                    tiles = layout.mlp_tiles[i] if layout.mlp_tiles else ()
                if tiles:
                    index = self.layer_index[layer]
                    hard_groups = [(src[index], dst[index]) for src, dst in tiles]
                remove = min(int(ratio * grid.count), capacity)
                if branch == "attn" or self.options["algorithm"] in ("tomesd", "tomesd_mlerp"):
                    plan = (tomesd_plan(segment, hard_groups, remove,
                                        mlerp=self.options["algorithm"] == "tomesd_mlerp",
                                        local_linear=branch == "mlp" and self.mlp_unmerge == "local_linear")
                            if remove else IdentityPlan(grid.count))
                elif self.options["algorithm"] == "toma":
                    plan = toma_plan(segment, matrix_groups)
                else:
                    raise ValueError("Spatial DaTMe requires a plan from the input latents")
            parts.append((grid.count, plan))
            counts[grid.role] = self._counts(grid.count, plan.output_count)
        plan = PackedPlan(parts)
        if plan.input_count != x.shape[1]:
            raise ValueError(f"Token merging layout does not match the {branch} input")
        if branch == "mlp" and self.mlp_diagnostic:
            # Group count and actual MLP input lengths differ in C and D.
            for role in ("output", "content"):
                if role in counts:
                    n, k = counts[role]["original"], counts[role]["processed"]
                    passes = [k] if self.mlp_diagnostic == "B" else [n]
                    if self.mlp_diagnostic == "D" and plan.output_count < plan.input_count:
                        passes.append(k)
                    counts[role] = dict(original=n, grouped=k, mlp_pass_tokens=passes, processed=sum(passes))
        (self.last_counts if branch == "mlp" else self.last_attn_counts)[layer] = dict(counts)
        plan = plan if plan.output_count < plan.input_count else IdentityPlan(plan.input_count)
        # Counts used to build the attention mask belong to this invocation,
        # not the controller's mutable reporting state (checkpoint-safe).
        plan.role_counts = counts
        return plan

    def apply_mlp(self, x, plan, mlp, layer=None):
        """Evaluate the MLP update before the block's gate and full-length residual."""
        if plan.input_count == plan.output_count or self.mlp_diagnostic == "A":
            return mlp(x)
        if self.mlp_diagnostic is None or self.mlp_diagnostic == "B":
            merged = plan.merge(x)
            update = plan.unmerge(mlp(merged))
            if self.mlp_compensation is not None:
                return self.mlp_compensation.predict(layer, x, plan, merged, update=update)
            return update

        # C and D reuse the plan computed on this layer's modulated INPUT.
        # Never re-match on F(x) or use outputs from a different trajectory.
        full = mlp(x)
        if self.mlp_diagnostic == "C":
            return plan.unmerge(plan.merge(full))

        # D = A - (C - B). Accumulate means and subtract in fp32 before casting back.
        dtype = full.dtype
        full = full.float()
        mean = plan.unmerge(plan.merge(full))
        bias = mean - plan.unmerge(mlp(plan.merge(x)).float())
        offset = 0
        for index, (role, counts) in enumerate(plan.role_counts.items()):
            end = offset + counts["original"]
            part = slice(offset, end)
            if role in ("output", "content"):
                ref = full[:, part]
                within = ref - mean[:, part]
                if self.mlp_observer is not None:
                    # Each callback sees one role, with its own local group indices.
                    self.mlp_observer(layer, role, x[:, part], plan.parts[index][1], within)
                energies = torch.stack((within.square().sum(), bias[:, part].square().sum(), ref.square().sum()))
                self.mlp_errors.setdefault(role, []).append(energies.detach())
            else:
                # In isolated mode keep the exact dense text/style update.
                bias[:, part] = 0
            offset = end
        return (full - bias).to(dtype)


def _dit_forward(self, hidden_states, encoder_hidden_states=None, timestep=None, img_ids=None,
                 txt_ids=None, guidance=None, joint_attention_kwargs=None, kv_cache=None,
                 use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
    controller = self.token_merge
    controller.last_counts = {}
    controller.last_attn_counts = {}
    kwargs = dict(joint_attention_kwargs or {})
    capture = kwargs.get("style_kv_capture") is not None
    # The layout unit creates a fresh dict per input pair. Only the immutable
    # layout reaches checkpointed blocks. Standalone DiT calls get fresh state.
    state = kwargs.pop("token_merge_state", {})
    if capture:
        controller.cached_condition_counts = {}
    # Condition merging must also run during prefill, before the rotated K/V
    # are captured. Warm forwards contain only output/content and use that bank.
    if controller.options["ratio_attn"] or not capture:
        if controller.options["ratio_attn"] and hidden_states.shape[0] != 1:
            raise ValueError("Attention token merging currently supports batch size 1, as does text_style_kvcache")
        step_time = state.get("model_timestep", timestep)
        if controller.per_layer and not capture:
            if "input_layout" not in state:
                state["input_layout"] = _read_layout(img_ids, encoder_hidden_states.shape[1])
                controller.mlp_errors.clear()
            layout = state["input_layout"]
            generator = controller.destination_generator(hidden_states.device, step_time)
            if controller.uses_datme:
                layout = controller.prepare_datme(layout, hidden_states, state, generator)
                controller.last_datme = dict(state["report"])
            else:
                layout = controller.prepare_tomesd(layout, hidden_states.device, generator)
        elif controller.uses_datme and not capture:
            if "layout" not in state:
                layout = _read_layout(img_ids, encoder_hidden_states.shape[1])
                state["layout"] = controller.prepare_datme(layout, hidden_states, state)
            else:
                state["report"]["reused_forwards"] += 1
            controller.last_datme = dict(state["report"])
            layout = state["layout"]
        else:
            layout = _read_layout(img_ids, encoder_hidden_states.shape[1])
        if controller.attn_destination == "cycle" and layout.grids[-1].role == "style":
            layout = controller.prepare_style_tomesd(layout, hidden_states.device, step_time)
        kwargs["token_merge_layout"] = layout
    result = self._token_merge_original_forward(
        hidden_states, encoder_hidden_states=encoder_hidden_states, timestep=timestep,
        img_ids=img_ids, txt_ids=txt_ids, guidance=guidance, joint_attention_kwargs=kwargs,
        kv_cache=kv_cache, use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload)
    if capture:
        controller.cached_condition_counts = {
            layer: {role: dict(counts) for role, counts in roles.items() if role in ("text", "style")}
            for layer, roles in controller.last_attn_counts.items()}
    return result


def _ff_forward(self, x, token_merge_layout=None):
    if token_merge_layout is None:
        return self._token_merge_original_forward(x)
    controller = self._token_merge_controller
    plan = controller.plan(x, token_merge_layout, self._token_merge_layer, with_text=False)
    return controller.apply_mlp(x, plan, self._token_merge_original_forward, self._token_merge_layer)


def _double_attention_forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None,
                              image_rotary_emb=None, kv_cache=None, token_merge_layout=None, **kwargs):
    if token_merge_layout is None:
        return self._token_merge_original_forward(
            hidden_states, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask,
            image_rotary_emb=image_rotary_emb, kv_cache=kv_cache, **kwargs)
    controller, layer = self._token_merge_controller, self._token_merge_layer
    plan = controller.plan(
        hidden_states, token_merge_layout, self._token_merge_layer, with_text=False, branch="attn")
    text_plan = (controller.text_plan(encoder_hidden_states) if encoder_hidden_states is not None
                 else IdentityPlan(0))
    if text_plan.input_count:
        controller.last_attn_counts[layer]["text"] = controller._counts(text_plan.input_count, text_plan.output_count)
    joint_plan = PackedPlan([(text_plan.input_count, text_plan), (plan.input_count, plan)])
    rope = merged_rotary_emb(image_rotary_emb, joint_plan)
    if kwargs.get("style_tokens"):
        kwargs["style_tokens"] = plan.role_counts["style"]["processed"]
        kwargs["text_tokens"] = text_plan.output_count
    result = self._token_merge_original_forward(
        plan.merge(hidden_states),
        encoder_hidden_states=text_plan.merge(encoder_hidden_states) if encoder_hidden_states is not None else None,
        attention_mask=attention_mask,
        image_rotary_emb=rope, kv_cache=kv_cache, **kwargs)
    if encoder_hidden_states is not None:
        image, text = result
        return plan.unmerge(image), text_plan.unmerge(text)
    return plan.unmerge(result)


def _double_forward(self, hidden_states, encoder_hidden_states, temb_mod_params_img,
                    temb_mod_params_txt, image_rotary_emb=None, joint_attention_kwargs=None, kv_cache=None):
    layout = (joint_attention_kwargs or {}).get("token_merge_layout")
    if layout is None or all(g.role == "style" for g in layout.grids):
        return self._token_merge_original_forward(
            hidden_states, encoder_hidden_states, temb_mod_params_img, temb_mod_params_txt,
            image_rotary_emb=image_rotary_emb, joint_attention_kwargs=joint_attention_kwargs, kv_cache=kv_cache)
    (shift_a, scale_a, gate_a), (shift_m, scale_m, gate_m) = temb_mod_params_img
    (tshift_a, tscale_a, tgate_a), (tshift_m, tscale_m, tgate_m) = temb_mod_params_txt
    image_attn, text_attn = self.attn(
        hidden_states=self.norm1(hidden_states) * (1 + scale_a) + shift_a,
        encoder_hidden_states=self.norm1_context(encoder_hidden_states) * (1 + tscale_a) + tshift_a,
        image_rotary_emb=image_rotary_emb, kv_cache=kv_cache, **(joint_attention_kwargs or {}))
    hidden_states = hidden_states + gate_a * image_attn
    hidden_states = hidden_states + gate_m * self.ff(
        self.norm2(hidden_states) * (1 + scale_m) + shift_m, token_merge_layout=layout)
    encoder_hidden_states = encoder_hidden_states + tgate_a * text_attn
    encoder_hidden_states = encoder_hidden_states + tgate_m * self.ff_context(
        self.norm2_context(encoder_hidden_states) * (1 + tscale_m) + tshift_m)
    if encoder_hidden_states.dtype == torch.float16:
        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
    return encoder_hidden_states, hidden_states


def _single_qkv(self, x):
    return sliced_linear(self.to_qkv_mlp_proj, x, rows=slice(0, 3 * self.inner_dim))


def _single_attention_output(self, x):
    return sliced_linear(self.to_out, x, columns=slice(0, self.inner_dim))


def _single_plan(self, x, layout):
    return self._token_merge_controller.plan(x, layout, self._token_merge_layer, with_text=True)


def _single_attn_plan(self, x, layout):
    return self._token_merge_controller.plan(x, layout, self._token_merge_layer, with_text=True, branch="attn")


def _single_mlp(self, x, plan):
    def project(tokens):
        tokens = sliced_linear(self.to_qkv_mlp_proj, tokens, rows=slice(3 * self.inner_dim, None))
        tokens = self.mlp_act_fn(tokens)
        return sliced_linear(self.to_out, tokens, columns=slice(self.inner_dim, None), include_bias=False)

    return self._token_merge_controller.apply_mlp(x, plan, project, self._token_merge_layer)


def _single_forward(self, hidden_states, attention_mask=None, image_rotary_emb=None,
                    kv_cache=None, style_tokens=0, text_tokens=None, style_kv_capture=None,
                    token_merge_layout=None, **kwargs):
    if token_merge_layout is None:
        return self._token_merge_original_forward(
            hidden_states, attention_mask=attention_mask, image_rotary_emb=image_rotary_emb,
            kv_cache=kv_cache, style_tokens=style_tokens, text_tokens=text_tokens,
            style_kv_capture=style_kv_capture, **kwargs)
    mlp_plan = self._token_merge_plan(hidden_states, token_merge_layout)
    attn_plan = self._token_merge_attn_plan(hidden_states, token_merge_layout)
    if mlp_plan.input_count == mlp_plan.output_count and attn_plan.input_count == attn_plan.output_count:
        return self._token_merge_original_forward(
            hidden_states, attention_mask=attention_mask, image_rotary_emb=image_rotary_emb,
            kv_cache=kv_cache, style_tokens=style_tokens, text_tokens=text_tokens,
            style_kv_capture=style_kv_capture, **kwargs)
    image_rotary_emb = merged_rotary_emb(image_rotary_emb, attn_plan)
    q, k, v = self._token_merge_qkv(attn_plan.merge(hidden_states)).chunk(3, dim=-1)
    q = self.norm_q(q.unflatten(-1, (self.heads, -1)))
    k = self.norm_k(k.unflatten(-1, (self.heads, -1)))
    v = v.unflatten(-1, (self.heads, -1))
    if style_tokens:
        if attention_mask is not None or kv_cache is not None:
            raise ValueError("Isolated joint conditions cannot be combined with an external attention mask/KV bank")
        if self._token_merge_controller.options["ratio_attn"]:
            counts = attn_plan.role_counts
            style_tokens = counts["style"]["processed"]
            text_tokens = counts.get("text", {"processed": 0})["processed"]
        output = isolated_attention(self, q, k, v, image_rotary_emb, style_tokens, text_tokens, style_kv_capture)
    else:
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        if kv_cache is not None:
            k, v = torch.cat([k, kv_cache[0]], dim=1), torch.cat([v, kv_cache[1]], dim=1)
        q, k = q.to(v.dtype), k.to(v.dtype)
        output = attention_forward(q, k, v, q_pattern="b s n d", k_pattern="b s n d",
                                   v_pattern="b s n d", out_pattern="b s n d").flatten(2, 3).to(q.dtype)
    return attn_plan.unmerge(self._token_merge_attention_output(output)) + self._token_merge_mlp(hidden_states, mlp_plan)


def attach_token_merge(model, algorithm="tomesd", ratio_mlp=0.0, ratio_attn=0.0, layers="all",
                       *, mlp_destination="fixed", seed=0, mlp_diagnostic=None, mlp_schedule=None,
                       mlp_unmerge="broadcast", attn_destination="fixed", attn_schedule=None, attn_seed=0):
    """Attach after KV isolation and LoRA loading, before optimizer/profiling.

    model can be a pipeline or its DiT. Default covers all double/single blocks.
    Two zero ratios attach nothing. Each zero ratio disables its own branch.
    Attention targets text/style; optional MLP merging targets output/content.
    attn_destination and attn_schedule override style only. Text keeps fixed anchors and ratio_attn.
    Training and inference share one MLP schedule in double then single block order at all timesteps.
    Inference can set mlp_unmerge="local_linear" for signed local interpolation after MLP.
    Inference-only A/B/C/D diagnostics require ToMeSD + cycle and both ratios 0.5.
    Compare fresh model instances; geometry/route state is not part of the checkpoint.
    """
    config = validate_token_merge_options(algorithm, ratio_mlp, ratio_attn, layers, mlp_destination, seed,
                                          mlp_diagnostic=mlp_diagnostic, mlp_schedule=mlp_schedule,
                                          mlp_unmerge=mlp_unmerge, attn_destination=attn_destination,
                                          attn_schedule=attn_schedule, attn_seed=attn_seed)
    if config is None:
        return None
    dit = getattr(model, "dit", model)
    if hasattr(dit, "token_merge"):
        raise ValueError("Token merging is already attached to this model instance")
    if getattr(dit, "_style_kv_cache_controller", None) is None:
        raise ValueError("Attach text_style_kvcache before token merging")
    if hasattr(dit, "token_prune") or hasattr(dit, "layer_prune"):
        raise ValueError("Run token merging separately from token/layer pruning")
    selected = resolve_token_merge_layers(layers, len(dit.transformer_blocks), len(dit.single_transformer_blocks))
    for i, block in enumerate(dit.single_transformer_blocks):
        if f"single_{i}" in selected:
            _validate_linear(block.attn.to_qkv_mlp_proj)
            _validate_linear(block.attn.to_out)
    controller = TokenMerge(config, selected)
    for i, block in enumerate(dit.transformer_blocks):
        if f"double_{i}" not in selected:
            continue
        if ratio_mlp or mlp_schedule is not None:
            block._token_merge_original_forward = block.forward
            block.forward = MethodType(_double_forward, block)
            block.ff._token_merge_original_forward = block.ff.forward
            block.ff._token_merge_controller, block.ff._token_merge_layer = controller, f"double_{i}"
            block.ff.forward = MethodType(_ff_forward, block.ff)
        if ratio_attn:
            attn = block.attn
            attn._token_merge_original_forward = attn.forward
            attn._token_merge_controller, attn._token_merge_layer = controller, f"double_{i}"
            attn.forward = MethodType(_double_attention_forward, attn)
    for i, block in enumerate(dit.single_transformer_blocks):
        if f"single_{i}" not in selected:
            continue
        attn = block.attn
        attn._token_merge_original_forward = attn.forward
        attn._token_merge_controller, attn._token_merge_layer = controller, f"single_{i}"
        attn._token_merge_qkv = MethodType(_single_qkv, attn)
        attn._token_merge_attention_output = MethodType(_single_attention_output, attn)
        attn._token_merge_plan = MethodType(_single_plan, attn)
        attn._token_merge_attn_plan = MethodType(_single_attn_plan, attn)
        attn._token_merge_mlp = MethodType(_single_mlp, attn)
        attn.forward = MethodType(_single_forward, attn)
    dit._token_merge_original_forward = dit.forward
    dit.forward = MethodType(_dit_forward, dit)
    dit.token_merge = controller
    if model is not dit:
        model.token_merge = controller
    if ratio_attn:
        # Previously built full condition banks are incompatible with this graph.
        dit._style_kv_cache_controller.clear()
    return controller
