import torch

from lmms_eval.api.registry import register_model
from lmms_eval.models.simple.internvl3 import InternVL3
from .runtime import (EVAL_MODES, CompactConfig, CompactTokenProcessor,
                      configure_audit, load_compact_delta)


def check_8b_config(config):
    llm = config.llm_config
    if llm.model_type != "qwen2" or llm.hidden_size != 3584 or llm.num_hidden_layers != 28:
        raise ValueError("This entry requires the InternVL3-8B Qwen2 backbone, not the 2B model")


@register_model("internvl3_compact")
class InternVL3Compact(InternVL3):
    def __init__(self, pretrained, compact_checkpoint="", evaluation_mode="checkpoint", retention_ratio=.25,
                 token_audit_path="", num_frame=32, max_num=12, total_max_num=64, **kwargs):
        if (int(num_frame), int(max_num), int(total_max_num)) != (32, 12, 64):
            raise ValueError("InternVL3-8B uses 32 frames, max_num=12 and total_max_num=64")
        if evaluation_mode not in EVAL_MODES:
            raise ValueError(evaluation_mode)
        self._delta_path, self._evaluation_mode = compact_checkpoint, evaluation_mode
        super().__init__(pretrained=pretrained, num_frame=32, max_num=12, total_max_num=64, **kwargs)
        processor = self.model.compact_token_processor
        processor._canonical_ratio(retention_ratio)
        self.model.compact_target_ratio = float(retention_ratio)
        configure_audit(processor, token_audit_path, "internvl3")
        self.model.requires_grad_(False)
        self.model.eval()

    def _load_model(self, use_flash_attn):
        from .internvl_model import InternVL3CompressedModel
        from internvl.configuration_internvl_chat import InternVLChatConfig
        config = InternVLChatConfig.from_pretrained(self.path)
        check_8b_config(config)
        model = InternVL3CompressedModel.from_pretrained(self.path, config=config, torch_dtype=torch.bfloat16,
                                                        use_flash_attn=use_flash_attn, low_cpu_mem_usage=True)
        if self._evaluation_mode == "checkpoint":
            processor = load_compact_delta(self._delta_path, backbone="internvl3", hidden_size=config.llm_config.hidden_size)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(1234)
                processor = CompactTokenProcessor(CompactConfig(config.llm_config.hidden_size), mode=self._evaluation_mode)
        model.install_processor(processor.to(dtype=torch.bfloat16))
        return model
