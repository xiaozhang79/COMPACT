"""OneVision adapter for one-round learned grouping and aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch

from lmms_eval.api.registry import register_model
from lmms_eval.models.simple.llava_onevision import Llava_OneVision


@register_model("llava_onevision_compact")
class LlavaOneVisionCompact(Llava_OneVision):
    """Use a frozen LLaVA base with the independently trained compact delta."""

    def __init__(
        self,
        compact_checkpoint: str = "",
        evaluation_mode: str = "checkpoint",
        retention_ratio: float = 0.25,
        token_audit_path: str = "",
        batch_size: Optional[Union[int, str]] = 1,
        **kwargs,
    ) -> None:
        ratio = float(retention_ratio)
        if ratio not in {0.01, 0.05, 0.10, 0.15, 0.20, 0.25}:
            raise ValueError("retention_ratio must be one of 0.01, 0.05, 0.10, 0.15, 0.20, 0.25")
        from compact.runtime import EVAL_MODES
        if evaluation_mode not in EVAL_MODES:
            raise ValueError(f"evaluation_mode must be one of {EVAL_MODES}")
        checkpoint = Path(compact_checkpoint)
        if evaluation_mode == "checkpoint" and (not compact_checkpoint or not (checkpoint / "compact_delta.pt").is_file()):
            raise FileNotFoundError(f"Missing compact delta: {checkpoint / 'compact_delta.pt'}")
        super().__init__(batch_size=batch_size, **kwargs)

        # Some LLaVA-OneVision checkpoints load their vision tower in FP16 even
        # when the language model/projector requested BF16.  The tower then
        # emits FP16 features into a BF16 mm_projector and fails at the first
        # linear layer.  Keep the complete visual path in the projector's
        # dtype; Llava_OneVision.vision_input_dtype will subsequently feed the
        # matching pixel dtype to this tower as well.
        projector = self.model.get_model().mm_projector
        projector_dtype = next(projector.parameters()).dtype
        vision_tower = self.model.get_vision_tower()
        try:
            vision_dtype = next(vision_tower.parameters()).dtype
        except StopIteration as exc:
            raise RuntimeError("LLaVA vision tower has no parameters to determine its dtype") from exc
        if vision_dtype != projector_dtype:
            vision_tower.to(dtype=projector_dtype)
        if next(vision_tower.parameters()).dtype != projector_dtype:
            raise RuntimeError(
                f"Unable to align vision tower dtype ({vision_dtype}) with mm_projector dtype ({projector_dtype}).")

        if int(self.max_frames_num) != 32:
            raise RuntimeError("COMPACT LLaVA-OneVision evaluation requires exactly 32 uniformly sampled frames")
        if int(self.mm_spatial_pool_stride) != 2 or self.mm_spatial_pool_mode != "bilinear":
            raise RuntimeError("COMPACT evaluation requires stride-2 bilinear visual pooling")
        if getattr(self.model.config, "mm_newline_position", "one_token") != "one_token":
            raise RuntimeError("COMPACT evaluation requires the checkpoint's one_token video newline layout")
        if next(self.model.parameters()).dtype != torch.bfloat16:
            raise RuntimeError("COMPACT evaluation requires BF16 base-model weights")

        from compact.runtime import CompactConfig, CompactTokenProcessor, install_compact, load_compact_delta

        if evaluation_mode == "checkpoint":
            processor = load_compact_delta(checkpoint, backbone="llava_onevision", hidden_size=self.model.config.hidden_size)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1234)
                processor = CompactTokenProcessor(
                    CompactConfig(hidden_size=self.model.config.hidden_size), mode=evaluation_mode,
                )
        dtype = next(self.model.parameters()).dtype
        processor.to(device=self.device, dtype=dtype)
        install_compact(self.model, processor)
        from compact.runtime import configure_audit
        configure_audit(processor, token_audit_path, "llava_onevision")
        self.model.requires_grad_(False)
        self.model._compact_active_ratios = [ratio]
        self.model.eval()
