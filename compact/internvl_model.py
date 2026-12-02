import math
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast
from internvl.modeling_internvl_chat import InternVLChatModel
from .internvl_layout import compact_inputs
from .runtime import CompactConfig, CompactTokenProcessor
from .supervision import answer_cross_entropy


class InternVL3CompressedModel(InternVLChatModel):
    requires_video_tile_layout = True

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        # Re-enter decoder module hooks so ZeRO-3 gathers frozen parameters on recomputation.
        checkpoint_kwargs = {"use_reentrant": True}
        checkpoint_kwargs.update(gradient_checkpointing_kwargs or {})
        self.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=checkpoint_kwargs)

    def gradient_checkpointing_disable(self):
        self.language_model.gradient_checkpointing_disable()

    def chat(self, *args, video_tile_layouts=None, **kwargs):
        previous = getattr(self, "_video_tile_layouts", None)
        self._video_tile_layouts = video_tile_layouts
        try:
            return super().chat(*args, **kwargs)
        finally:
            self._video_tile_layouts = previous

    def install_processor(self, processor=None):
        if hasattr(self, "compact_token_processor"):
            raise RuntimeError("Processor already installed")
        self.compact_token_processor = processor or CompactTokenProcessor(CompactConfig(self.config.llm_config.hidden_size))
        self.compact_target_ratio = 0.25
        self.answer_eos_id = None
        self.base_model_path = self.config._name_or_path

    def _compressed_inputs(self, pixel_values, input_ids, attention_mask, labels=None,
                           image_flags=None, compact_ratio_index=None, video_tile_layouts=None):
        if pixel_values is None:
            raise ValueError("This experiment requires one video per sample")
        if image_flags is not None:
            pixel_values = pixel_values[image_flags.flatten().bool()]
        layouts = video_tile_layouts if video_tile_layouts is not None else getattr(self, "_video_tile_layouts", None)
        if layouts is None:
            if len(pixel_values) != 32:
                raise ValueError("Dynamic tiles require explicit frame and crop metadata")
            layouts = [{"frame": i, "box": [0., 0., 1., 1.]} for i in range(32)]
        if len(layouts) != len(pixel_values):
            raise ValueError("Tile metadata does not match pixel_values")
        raw = super().extract_feature(pixel_values)
        if raw.shape[1] != self.num_image_token or raw.shape[-1] != self.config.llm_config.hidden_size:
            raise ValueError("Unexpected post-projector InternVL token layout")
        selected = input_ids == self.img_context_token_id
        if input_ids.shape[0] != 1 or int(selected.sum()) != raw.shape[0] * raw.shape[1]:
            raise ValueError("Video placeholders do not match the dense projected tokens; do not truncate the video")
        side = math.isqrt(raw.shape[1])
        if side * side != raw.shape[1]:
            raise ValueError("InternVL frame grid is not square")
        from .ratios import RATIOS
        ratio = self.compact_target_ratio if compact_ratio_index is None else RATIOS[int(compact_ratio_index.item())]
        from .internvl_tiles import tile_positions
        positions = tile_positions(layouts, side, device=raw.device)
        compact, anchors = self.compact_token_processor(raw.reshape(-1, raw.shape[-1]), frame_count=32,
            grid_height=side, grid_width=side, retention_ratio=ratio, grouping_positions=positions)
        embeddings = self.language_model.get_input_embeddings()(input_ids)
        return compact_inputs(embeddings, input_ids, attention_mask, labels, compact, anchors, self.img_context_token_id)

    def forward(self, pixel_values=None, input_ids=None, attention_mask=None, position_ids=None,
                image_flags=None, labels=None, compact_ratio_index=None, video_tile_layouts=None, **kwargs):
        embeds, mask, positions, targets = self._compressed_inputs(pixel_values, input_ids, attention_mask,
            labels, image_flags, compact_ratio_index, video_tile_layouts)
        outputs = self.language_model(inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                                      use_cache=False, return_dict=True)
        loss = None
        if targets is not None:
            if int((targets != -100).sum()) != int((labels != -100).sum()):
                raise ValueError("Visual placeholder compaction changed supervised answer positions")
            if self.answer_eos_id is None:
                raise ValueError("Set the native answer EOS token before training")
            loss = answer_cross_entropy(outputs.logits, targets, self.answer_eos_id)
        return CausalLMOutputWithPast(loss=loss, logits=outputs.logits)

    @torch.no_grad()
    def generate(self, pixel_values=None, input_ids=None, attention_mask=None, generation_config=None,
                 visual_features=None, video_tile_layouts=None, **kwargs):
        if visual_features is not None:
            raise ValueError("Pass original video frames, not precomputed compressed features")
        embeds, mask, _, _ = self._compressed_inputs(pixel_values, input_ids, attention_mask,
                                                   video_tile_layouts=video_tile_layouts)
        kwargs.pop("use_cache", None)
        return self.language_model.generate(inputs_embeds=embeds, attention_mask=mask,
            generation_config=generation_config, use_cache=True, **kwargs)
