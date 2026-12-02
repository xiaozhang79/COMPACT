import hashlib
import json
import os
from pathlib import Path

import torch

from .runtime import AGGREGATION, CHECKPOINT_FORMAT, config_from_environment, load_compact_delta


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_metadata(metadata):
    """Serialize portable provenance, not the submitting machine's directories."""
    result = dict(metadata)
    result["data_manifest"] = Path(result["data_manifest"]).name
    if result.get("initialization_checkpoint"):
        result["initialization_checkpoint"] = "../caption"
    return result


def validate_video_root(manifest, video_root):
    root = Path(video_root).resolve()
    saved_root = manifest.get("video_path_base", ".")
    if saved_root != "." and Path(saved_root).resolve() != root:
        raise ValueError("Video root differs from the prepared data manifest")
    return root


def stage_metadata(data_path, *, backbone="llava_onevision", model_path=None):
    stage = os.environ["TRAINING_STAGE"]
    if stage not in ("caption", "qa"):
        raise ValueError("TRAINING_STAGE must be caption or qa")
    manifest_path = Path(os.environ["TRAINING_DATA_MANIFEST"])
    manifest = json.loads(manifest_path.read_text())
    data_hash = sha256(data_path)
    if manifest["stage"] != stage or manifest["training_sha256"] != data_hash:
        raise ValueError("Training data does not match stage/manifest hash")
    checkpoint = os.environ.get("INITIALIZATION_CHECKPOINT", "")
    if stage == "caption" and checkpoint:
        raise ValueError("Caption stage must start from seeded untrained parameters")
    if stage == "qa" and not checkpoint:
        raise ValueError("QA stage requires a completed caption checkpoint")
    metadata = {
        "stage": stage, "backbone": backbone, "data_manifest": str(manifest_path.resolve()),
        "data_sha256": data_hash, "data_manifest_sha256": sha256(manifest_path),
        "samples": manifest["total"], "retention_counts": manifest["retention_counts"],
        "initialization": "seeded_untrained" if not checkpoint else "caption_checkpoint",
        "optimizer_state_inherited": False, "scheduler_state_inherited": False,
    }
    if model_path is not None:
        metadata["base_model_config_sha256"] = sha256(Path(model_path) / "config.json")
    if checkpoint:
        root = Path(checkpoint)
        payload = json.loads((root / "compact_config.json").read_text())
        if payload.get("format") != CHECKPOINT_FORMAT or payload.get("aggregation") != AGGREGATION:
            raise ValueError("Caption checkpoint does not use this COMPACT mean-aggregation format")
        if payload.get("backbone") != backbone:
            raise ValueError("Caption initialization checkpoint belongs to another backbone")
        if payload.get("two_stage_training", {}).get("stage") != "caption":
            raise ValueError("QA initialization requires a caption-stage checkpoint")
        if payload.get("two_stage_training", {}).get("completed") is not True:
            raise ValueError("QA initialization requires the completed caption stage, not an intermediate save")
        if model_path is not None:
            source_hash = payload["two_stage_training"].get("base_model_config_sha256")
            if source_hash is None:
                raise ValueError("Caption checkpoint is missing its base-model configuration hash")
            if source_hash != metadata["base_model_config_sha256"]:
                raise ValueError("Caption checkpoint was trained with another base model configuration")
        metadata.update(initialization_checkpoint=str(root.resolve()),
                        initialization_sha256=sha256(root / "compact_delta.pt"),
                        initialization_config_sha256=sha256(root / "compact_config.json"))
    return metadata


def load_caption_processor(checkpoint, hidden_size, dtype, *, backbone="llava_onevision"):
    processor = load_compact_delta(checkpoint, backbone=backbone, hidden_size=hidden_size)
    if processor.config != config_from_environment(hidden_size):
        raise ValueError("Caption checkpoint network configuration differs from this experiment")
    processor.to(dtype=dtype)
    expected = torch.load(Path(checkpoint) / "compact_delta.pt", map_location="cpu", weights_only=True)
    for name, value in processor.state_dict().items():
        if not torch.equal(value.detach().cpu(), expected[name].to(dtype=value.dtype)):
            raise ValueError(f"Caption initialization changed tensor {name}")
    return processor
