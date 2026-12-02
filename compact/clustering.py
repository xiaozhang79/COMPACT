"""Position-aware token clustering and prototype construction."""

import math

import torch
import torch.nn.functional as F


def build_3d_grid_positions(
    frame_indices: torch.Tensor,
    tokens_per_frame: int,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build ``[frame, y, x]`` coordinates for square per-frame token grids.

    ``frame_indices`` has one entry per pooled frame or image tile.  Repeated
    values are intentional: InternVL dynamic tiles from one decoded video frame
    must share the same temporal coordinate.
    """

    if frame_indices.ndim != 1:
        raise ValueError("frame_indices must be one-dimensional")
    grid_size = math.isqrt(int(tokens_per_frame))
    if grid_size * grid_size != int(tokens_per_frame):
        raise ValueError(f"Expected a square token grid, got {tokens_per_frame} tokens")
    target_device = device if device is not None else frame_indices.device
    frame_indices = frame_indices.to(device=target_device, dtype=torch.float32)
    rows = torch.arange(grid_size, device=target_device, dtype=torch.float32)
    cols = torch.arange(grid_size, device=target_device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(rows, cols, indexing="ij")
    spatial = torch.stack((grid_y, grid_x), dim=-1).reshape(1, tokens_per_frame, 2)
    temporal = frame_indices.reshape(-1, 1, 1).expand(-1, tokens_per_frame, 1)
    positions = torch.cat((temporal, spatial.expand(frame_indices.numel(), -1, -1)), dim=-1)
    return positions.reshape(1, frame_indices.numel() * tokens_per_frame, 3)


def apply_3d_rope(
    features: torch.Tensor,
    positions: torch.Tensor,
    *,
    rope_theta: float = 10000.0,
) -> torch.Tensor:
    """Apply the InternVL/COMPACT 3D rotary transform to grouping features.

    This is a clustering-only positional transform.  Callers retain the raw
    features separately and aggregate those raw features after assignment.
    """

    if features.ndim != 3:
        raise ValueError(f"Expected features [batch, tokens, hidden], got {tuple(features.shape)}")
    if positions.shape != (*features.shape[:2], 3):
        raise ValueError(
            "3D-RoPE positions must have shape [batch, tokens, 3], "
            f"got features={tuple(features.shape)} positions={tuple(positions.shape)}"
        )
    if float(rope_theta) <= 0:
        raise ValueError("rope_theta must be positive")

    hidden_size = features.shape[-1]
    base_axis_dim, remainder = divmod(hidden_size, 3)
    axis_dims = (base_axis_dim + remainder, base_axis_dim, base_axis_dim)
    axis_starts = (0, axis_dims[0], axis_dims[0] + axis_dims[1])
    output = features.clone()
    positions = positions.to(device=features.device, dtype=torch.float32)

    for axis, (start, axis_dim) in enumerate(zip(axis_starts, axis_dims)):
        rotary_dim = axis_dim - axis_dim % 2
        if rotary_dim == 0:
            continue
        token_slice = output[..., start : start + rotary_dim]
        half_dim = rotary_dim // 2
        inv_freq = 1.0 / (
            float(rope_theta)
            ** (
                torch.arange(half_dim, device=features.device, dtype=torch.float32)
                / max(half_dim, 1)
            )
        )
        angles = positions[..., axis].unsqueeze(-1) * inv_freq
        cos = angles.cos().to(dtype=features.dtype)
        sin = angles.sin().to(dtype=features.dtype)
        even = token_slice[..., 0::2]
        odd = token_slice[..., 1::2]
        rotated = torch.empty_like(token_slice)
        rotated[..., 0::2] = even * cos - odd * sin
        rotated[..., 1::2] = even * sin + odd * cos
        output[..., start : start + rotary_dim] = rotated
    return output


def _initialize(
    tokens: torch.Tensor,
    clusters: int,
    distance_type: str,
    *,
    return_indices: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    batch_size, _, hidden_size = tokens.shape
    batch_indices = torch.arange(batch_size, device=tokens.device)
    indices = torch.empty(batch_size, clusters, dtype=torch.long, device=tokens.device)
    indices[:, 0] = tokens.square().sum(dim=-1).argmax(dim=-1)
    first = tokens[batch_indices, indices[:, 0]]
    if distance_type == "cosine":
        nearest = torch.einsum("bnc,bc->bn", tokens, first)
    else:
        nearest = torch.cdist(tokens, first.unsqueeze(1), p=2).squeeze(-1)
    for cluster_index in range(1, clusters):
        next_indices = nearest.argmin(dim=-1) if distance_type == "cosine" else nearest.argmax(dim=-1)
        indices[:, cluster_index] = next_indices
        centroid = tokens[batch_indices, next_indices]
        if distance_type == "cosine":
            nearest = torch.maximum(nearest, torch.einsum("bnc,bc->bn", tokens, centroid))
        else:
            nearest = torch.minimum(nearest, torch.cdist(tokens, centroid.unsqueeze(1), p=2).squeeze(-1))
    centroids = torch.gather(tokens, 1, indices.unsqueeze(-1).expand(batch_size, clusters, hidden_size))
    return (centroids, indices) if return_indices else centroids


def _assign(tokens: torch.Tensor, centroids: torch.Tensor, distance_type: str) -> tuple[torch.Tensor, torch.Tensor]:
    if distance_type == "cosine":
        scores = torch.bmm(tokens, centroids.transpose(1, 2))
        return scores.argmax(dim=-1), scores
    scores = torch.cdist(tokens, centroids, p=2)
    return scores.argmin(dim=-1), scores


def _update(
    tokens: torch.Tensor,
    centroids: torch.Tensor,
    assignments: torch.Tensor,
    scores: torch.Tensor,
    distance_type: str,
) -> torch.Tensor:
    batch_size, _, hidden_size = tokens.shape
    clusters = centroids.shape[1]
    weights = F.one_hot(assignments, num_classes=clusters).to(dtype=tokens.dtype)
    counts = weights.sum(dim=1)
    sums = torch.einsum("bnk,bnc->bkc", weights, tokens)
    updated = sums / counts.clamp_min(1.0).unsqueeze(-1)
    if distance_type == "cosine":
        updated = F.normalize(updated, dim=-1, eps=1e-6)

    empty = counts == 0
    if empty.any():
        batch_indices = torch.arange(batch_size, device=tokens.device)
        nearest = scores.max(dim=-1).values if distance_type == "cosine" else scores.min(dim=-1).values
        for cluster_index in range(clusters):
            empty_mask = empty[:, cluster_index]
            if not empty_mask.any():
                continue
            replacement = nearest.argmin(dim=-1) if distance_type == "cosine" else nearest.argmax(dim=-1)
            replacement_tokens = tokens[batch_indices, replacement]
            updated[:, cluster_index] = torch.where(
                empty_mask.unsqueeze(-1), replacement_tokens, updated[:, cluster_index]
            )
            if distance_type == "cosine":
                nearest[empty_mask, replacement[empty_mask]] = 1.0
            else:
                nearest[empty_mask, replacement[empty_mask]] = -1.0
    return updated


@torch.no_grad()
def cluster_partition(
    features: torch.Tensor,
    clusters: int,
    distance_type: str,
    max_iters: int = 10,
    grouping_features: torch.Tensor | None = None,
    return_grouping_centroids: bool = False,
    return_seed_indices: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Partition grouping features and average the original visual features."""

    if features.ndim != 3:
        raise ValueError(f"Expected [batch, tokens, hidden], got {tuple(features.shape)}")
    if not 1 <= int(clusters) <= features.shape[1]:
        raise ValueError(f"clusters must be in [1, {features.shape[1]}], got {clusters}")
    if int(max_iters) < 1:
        raise ValueError("max_iters must be positive")
    if grouping_features is not None and grouping_features.shape != features.shape:
        raise ValueError(
            "grouping_features must match features, "
            f"got {tuple(grouping_features.shape)} and {tuple(features.shape)}"
        )
    distance_type = str(distance_type).lower()
    if distance_type == "cosine_similarity":
        distance_type = "cosine"
    if distance_type not in {"l2", "cosine"}:
        raise ValueError("distance_type must be l2 or cosine")

    raw = features.float()
    grouping = raw if grouping_features is None else grouping_features.float()
    work = F.normalize(grouping, dim=-1, eps=1e-6) if distance_type == "cosine" else grouping
    centroids, seed_indices = _initialize(work, int(clusters), distance_type, return_indices=True)
    for _ in range(int(max_iters)):
        assignments, scores = _assign(work, centroids, distance_type)
        updated = _update(work, centroids, assignments, scores, distance_type)
        if torch.allclose(updated, centroids, atol=1e-6, rtol=0.0):
            break
        centroids = updated

    assignments, _ = _assign(work, centroids, distance_type)
    weights = F.one_hot(assignments, num_classes=int(clusters)).to(dtype=raw.dtype)
    counts = weights.sum(dim=1)
    sums = torch.einsum("bnk,bnc->bkc", weights, raw)
    means = (sums / counts.clamp_min(1.0).unsqueeze(-1)).to(dtype=features.dtype)
    if return_grouping_centroids and return_seed_indices:
        return means, assignments, centroids, seed_indices
    if return_grouping_centroids:
        return means, assignments, centroids
    if return_seed_indices:
        return means, assignments, seed_indices
    return means, assignments
