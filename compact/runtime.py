import json
import math
import os
import types
from dataclasses import asdict, dataclass
from functools import wraps
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .clustering import apply_3d_rope, build_3d_grid_positions, cluster_partition
from .ratios import RATIOS

CHECKPOINT_FORMAT = "compact-soft-grouping-mean-v1"
AGGREGATION = "normalized_soft_assignment_weighted_original_features"
BACKBONES = ("llava_onevision", "llava_video", "internvl3")
EVAL_MODES = ("checkpoint", "untrained", "kmeans")


@dataclass
class CompactConfig:
    hidden_size: int
    attention_dim: int = 256
    num_heads: int = 8
    max_kmeans_iters: int = 10
    rope_theta: float = 10000.0
    cosine_prior: float = 20.0

    def __post_init__(self):
        if min(self.hidden_size, self.attention_dim, self.num_heads, self.max_kmeans_iters) < 1:
            raise ValueError("Dimensions and iterations must be positive")
        if self.attention_dim % self.num_heads or self.rope_theta <= 0 or self.cosine_prior <= 0:
            raise ValueError("Invalid head dimension, RoPE or cosine prior")


def config_from_environment(hidden_size):
    return CompactConfig(hidden_size=hidden_size)


class ProjectedAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, query, context):
        def split(x):
            return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)
        q, k, v = split(self.q_proj(query)), split(self.k_proj(context)), split(self.v_proj(context))
        output = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.out_proj(output.transpose(1, 2).reshape_as(query))


class GroupOptimizer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attention = ProjectedAttention(dim, heads)
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.cross_attention = ProjectedAttention(dim, heads)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, prototypes, tokens):
        p, x = prototypes[None], tokens[None]
        normalized = self.self_norm(p)
        p = p + self.self_attention(normalized, normalized)
        context = self.context_norm(x)
        p = p + self.cross_attention(self.query_norm(p), context)
        return (p + self.ffn(self.ffn_norm(p)))[0]


def hard_means(raw, assignment, clusters):
    with torch.autocast(device_type=raw.device.type, enabled=False):
        counts = torch.bincount(assignment, minlength=clusters).float()
        sums = raw.new_zeros((clusters, raw.shape[1]), dtype=torch.float32).index_add(0, assignment, raw.float())
        return (sums / counts[:, None]).to(raw.dtype)


class CompactTokenProcessor(nn.Module):
    def __init__(self, config, *, mode="checkpoint"):
        super().__init__()
        if mode not in EVAL_MODES:
            raise ValueError(f"Unknown evaluation mode: {mode}")
        self.config, self.mode = config, mode
        d, hidden = config.attention_dim, config.hidden_size
        self.group_norm = nn.LayerNorm(hidden)
        self.group_projection = nn.Linear(hidden, d, bias=False)
        self.group_optimizer = GroupOptimizer(d, config.num_heads)
        self.assignment_projection = nn.Linear(hidden, d, bias=False)
        self.audit_path = None
        self.backbone = None

    @staticmethod
    def _canonical_ratio(value):
        ratio = float(value)
        nearest = min(RATIOS, key=lambda candidate: abs(candidate - ratio))
        if abs(nearest - ratio) > 1e-5:
            raise ValueError(f"Unsupported retention ratio: {ratio}")
        return nearest

    @torch.no_grad()
    def initial_partition(self, grouping, clusters):
        _, assignment, centers = cluster_partition(grouping[None], clusters, "cosine",
            self.config.max_kmeans_iters, return_grouping_centroids=True)
        assignment, centers = assignment[0], centers[0]
        counts = torch.bincount(assignment, minlength=clusters)
        for cluster in torch.nonzero(counts == 0, as_tuple=False).flatten().tolist():
            eligible = counts[assignment] > 1
            scores = F.normalize(grouping.float(), dim=-1) @ F.normalize(centers[cluster].float(), dim=-1)
            token = scores.masked_fill(~eligible, -torch.inf).argmax()
            donor = assignment[token].clone()
            assignment[token] = cluster
            counts[donor] -= 1
            counts[cluster] += 1
        earliest = torch.full((clusters,), len(grouping), device=grouping.device, dtype=torch.long)
        earliest.scatter_reduce_(0, assignment, torch.arange(len(grouping), device=grouping.device), reduce="amin")
        return assignment, earliest

    def soft_assignment(self, grouping, prototypes):
        normalized_tokens = self.group_norm(grouping)
        projected = self.group_projection(normalized_tokens)
        centers = self.group_projection(self.group_norm(prototypes))
        refined = self.group_optimizer(centers, projected)
        keys = self.assignment_projection(normalized_tokens)
        with torch.autocast(device_type=grouping.device.type, enabled=False):
            prior = F.normalize(grouping.float(), dim=-1) @ F.normalize(prototypes.float(), dim=-1).T
            scores = self.config.cosine_prior * prior + keys.float() @ refined.float().T / math.sqrt(self.config.attention_dim)
            return F.log_softmax(scores, dim=-1)

    def learned_aggregate(self, raw, log_assignment):
        with torch.autocast(device_type=raw.device.type, enabled=False):
            log_weights = log_assignment - torch.logsumexp(log_assignment, dim=0, keepdim=True)
            weights = log_weights.exp()
            compact = weights.T @ raw.float()
        return compact.to(raw.dtype)

    def aggregate_segment(self, raw_features, *, frame_count, grid_height, grid_width, retention_ratio,
                          grouping_positions=None):
        expected = frame_count * grid_height * grid_width if grouping_positions is None else grouping_positions.shape[1]
        if raw_features.shape != (expected, self.config.hidden_size):
            raise ValueError(f"Expected {(expected, self.config.hidden_size)}, got {tuple(raw_features.shape)}")
        ratio = self._canonical_ratio(retention_ratio)
        clusters = max(1, min(expected, round(expected * ratio)))
        with torch.no_grad(), torch.autocast(device_type=raw_features.device.type, enabled=False):
            positions = grouping_positions
            if positions is None:
                positions = build_3d_grid_positions(torch.arange(frame_count, device=raw_features.device),
                    grid_height * grid_width, device=raw_features.device)
            if positions.shape != (1, expected, 3) or not torch.isfinite(positions).all():
                raise ValueError("Grouping positions must be finite and match all visual tokens")
            grouping = apply_3d_rope(raw_features[None], positions, rope_theta=self.config.rope_theta)[0]
            assignment, earliest = self.initial_partition(grouping, clusters)
            prototypes = hard_means(grouping, assignment, clusters)
            order = torch.argsort(earliest, stable=True)
        if self.mode == "kmeans":
            compact = hard_means(raw_features, assignment, clusters)
        else:
            log_a = self.soft_assignment(grouping, prototypes)
            compact = self.learned_aggregate(raw_features, log_a)
        if self.audit_path is not None:
            record = {"backbone": self.backbone, "ratio": ratio, "input_tokens": expected,
                "visual_tokens": clusters, "format_tokens": frame_count * grid_height if self.backbone == "llava_video" else (2 * frame_count if self.backbone == "internvl3" else 1), "mode": self.mode}
            with Path(self.audit_path).open("a") as handle:
                handle.write(json.dumps(record) + "\n")
        return compact[order], earliest[order]

    def forward(self, raw_features, **kwargs):
        return self.aggregate_segment(raw_features, **kwargs)


def config_payload(processor, base_model, backbone="llava_onevision"):
    if backbone not in BACKBONES:
        raise ValueError(backbone)
    return {"format": CHECKPOINT_FORMAT, "base_model": Path(base_model).name, "backbone": backbone,
            "compact_config": asdict(processor.config), "rounds": 1, "assignment": "continuous_train_and_inference",
            "aggregation": AGGREGATION}


def load_compact_delta(checkpoint_dir, map_location="cpu", *, backbone="llava_onevision", hidden_size=None):
    root = Path(checkpoint_dir)
    payload = json.loads((root / "compact_config.json").read_text())
    if payload.get("format") != CHECKPOINT_FORMAT or payload.get("backbone") != backbone or payload.get("aggregation") != AGGREGATION:
        raise ValueError(f"Expected {CHECKPOINT_FORMAT} for {backbone}; incompatible checkpoint")
    config = CompactConfig(**payload["compact_config"])
    if hidden_size is not None and config.hidden_size != hidden_size:
        raise ValueError("Checkpoint hidden size does not match the base model")
    state = torch.load(root / "compact_delta.pt", map_location=map_location, weights_only=True)
    processor = CompactTokenProcessor(config).to(dtype=state["group_projection.weight"].dtype)
    processor.load_state_dict(state, strict=True)
    return processor


def configure_audit(processor, path, backbone):
    processor.backbone = backbone
    if path:
        root = Path(path)
        root.parent.mkdir(parents=True, exist_ok=True)
        processor.audit_path = root.with_name(f"{root.stem}.rank{os.environ.get('RANK', '0')}{root.suffix}")


def install_compact(model, processor, *, backbone="llava_onevision"):
    if hasattr(model, "compact_token_processor"):
        raise RuntimeError("A token processor is already installed")
    model.add_module("compact_token_processor", processor)
    model._compact_enabled = True
    model._compact_active_ratios = None
    if backbone == "llava_video":
        from .video_layout import install_grid_layout
        install_grid_layout(model)
        return processor
    if backbone != "llava_onevision":
        raise ValueError(backbone)
    original_pool = model.get_2dPool

    @wraps(original_pool)
    def pool_with_compression(self, image_feature, stride=2):
        pooled = original_pool(image_feature, stride=stride)
        if not self._compact_enabled:
            return pooled
        frames, per_frame, hidden = pooled.shape
        side = math.isqrt(per_frame)
        if frames != 32 or side * side != per_frame or stride != 2:
            raise ValueError("OneVision requires 32 frames and stride-2 square pooling")
        active = self._compact_active_ratios
        if active is None or len(active) != 1:
            raise RuntimeError("Exactly one retention ratio is required")
        compact, _ = self.compact_token_processor(pooled.reshape(-1, hidden), frame_count=frames,
            grid_height=side, grid_width=side, retention_ratio=float(active[0]))
        return compact[None]

    model.get_2dPool = types.MethodType(pool_with_compression, model)
    return processor
