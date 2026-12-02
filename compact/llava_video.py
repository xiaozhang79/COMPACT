import torch
from lmms_eval.api.registry import register_model
from lmms_eval.models.simple.llava_vid import LlavaVid
from .runtime import CompactConfig, CompactTokenProcessor, configure_audit, install_compact, load_compact_delta


@register_model("llava_video_compact")
class LlavaVideoCompact(LlavaVid):
    def __init__(self, compact_checkpoint="", evaluation_mode="checkpoint", retention_ratio=0.25,
                 token_audit_path="", force_sample=True, **kwargs):
        if not force_sample:
            raise ValueError("COMPACT LLaVA-Video requires force_sample=True, including short videos")
        super().__init__(force_sample=True, **kwargs)
        if (int(self.max_frames_num) != 64 or int(self.mm_spatial_pool_stride) != 2
                or self.mm_spatial_pool_mode != "average" or self.model.config.mm_newline_position != "grid"):
            raise ValueError("LLaVA-Video requires 64 frames, average pooling and grid newline")
        if getattr(self.model.config, "add_faster_video", False):
            raise ValueError("The faster-video branch is not used")
        dtype = next(self.model.parameters()).dtype
        if dtype != torch.bfloat16:
            raise ValueError("Use BF16 model weights")
        self.model.get_vision_tower().to(dtype=next(self.model.get_model().mm_projector.parameters()).dtype)
        if evaluation_mode == "checkpoint":
            processor = load_compact_delta(compact_checkpoint, backbone="llava_video", hidden_size=self.model.config.hidden_size)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1234)
                processor = CompactTokenProcessor(CompactConfig(self.model.config.hidden_size), mode=evaluation_mode)
        processor._canonical_ratio(retention_ratio)
        processor.to(device=self.device, dtype=dtype)
        install_compact(self.model, processor, backbone="llava_video")
        configure_audit(processor, token_audit_path, "llava_video")
        self.model._compact_active_ratios = [float(retention_ratio)]
        self.model.requires_grad_(False)
        self.model.eval()
