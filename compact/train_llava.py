"""Train cluster representations while keeping every MLLM parameter frozen."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from .runtime import (
    CompactTokenProcessor,
    config_from_environment,
    install_compact,
    config_payload,
)

from .ratios import RATIOS
from .supervision import OBJECTIVE, answer_cross_entropy, preprocess_qwen_answer_only
from .checkpointing import save_delta
from .two_stage import load_caption_processor, stage_metadata, validate_video_root

def _ratio_from_index(value: torch.Tensor) -> float:
    if value.numel() != 1:
        raise ValueError("COMPACT training requires per-device batch size 1")
    index = int(value.item())
    if not 0 <= index < len(RATIOS):
        raise ValueError(f"Invalid compact ratio index {index}")
    return RATIOS[index]


def visual_sequence_length(pixel_shape, ratio, backbone):
    frames, _, height, width = pixel_shape
    if backbone not in ("llava_onevision", "llava_video"):
        raise ValueError(backbone)
    if frames != (32 if backbone == "llava_onevision" else 64) or height != width:
        raise ValueError("Unexpected LLaVA frame count or input shape")
    patch_side = height // 14
    side = (patch_side + 1) // 2 if backbone == "llava_onevision" else patch_side // 2
    content = round(frames * side * side * ratio)
    return content + (1 if backbone == "llava_onevision" else frames * side)


def _patch_llava_training() -> None:
    from llava.model.language_model.llava_qwen import LlavaQwenConfig, LlavaQwenForCausalLM
    from llava.train import train as llava_train
    from .video_decode import VideoDecodeError, process_video_or_skip

    llava_train.preprocess_qwen = preprocess_qwen_answer_only
    llava_train.process_video_with_decord = process_video_or_skip

    def getitem_with_ratio(dataset, index):
        for offset in range(len(dataset.list_data_dict)):
            current = (index + offset) % len(dataset.list_data_dict)
            record = dataset.list_data_dict[current]
            try:
                item = dataset._get_item(current)
            except VideoDecodeError as error:
                print("[skip-bad-video] " + json.dumps({"id": record.get("id", current),
                      "video": record["video"], "error": str(error)}), flush=True)
                continue
            if item.get("id") != record.get("id", current):
                raise RuntimeError("Loaded sample ID differs from its video/answer/ratio record")
            item["compact_ratio_index"] = RATIOS.index(float(record["compact_target_ratio"]))
            return item
        raise RuntimeError("No decodable video found in the training dataset")

    llava_train.LazySupervisedDataset.__getitem__ = getitem_with_ratio
    original_collate = llava_train.DataCollatorForSupervisedDataset.__call__

    def collate_with_ratio(collator, instances):
        if len(instances) != 1:
            raise ValueError("COMPACT training requires per-device batch size 1")
        instance = instances[0]
        ratio_index = instance["compact_ratio_index"]
        backbone = os.environ.get("COMPACT_BACKBONE", "llava_onevision")
        visual_length = visual_sequence_length(instance["image"][0][0].shape, RATIOS[ratio_index], backbone)
        expanded_length = instance["input_ids"].numel() - 1 + visual_length
        if expanded_length > collator.tokenizer.model_max_length:
            raise ValueError(f"Sample {instance.get('id')} would truncate supervision: expanded_length={expanded_length}")
        batch = original_collate(collator, instances)
        # Keep the ratio selector integral under BF16.
        batch["compact_ratio_index"] = torch.tensor(
            [instances[0]["compact_ratio_index"]], dtype=torch.long
        )
        return batch

    llava_train.DataCollatorForSupervisedDataset.__call__ = collate_with_ratio
    original_data_module = llava_train.make_supervised_data_module

    def checked_data_module(tokenizer, data_args):
        if Path(data_args.data_path).resolve() != Path(os.environ["TRAINING_DATA_PATH"]).resolve():
            raise ValueError("--data_path differs from the audited training manifest")
        manifest = json.loads(Path(os.environ["TRAINING_DATA_MANIFEST"]).read_text())
        validate_video_root(manifest, data_args.video_folder)
        return original_data_module(tokenizer, data_args)

    llava_train.make_supervised_data_module = checked_data_module

    def get_compact_model(model_args, training_args, bnb_args):
        backbone = os.environ.get("COMPACT_BACKBONE", "llava_onevision")
        if backbone not in ("llava_onevision", "llava_video"):
            raise ValueError("Use a LLaVA backbone with this trainer")
        if backbone == "llava_video" and (
            model_args.mm_spatial_pool_stride, model_args.mm_spatial_pool_mode, model_args.mm_newline_position
        ) != (2, "average", "grid"):
            raise ValueError("LLaVA-Video requires stride-2 average pooling and grid newline")
        metadata = stage_metadata(os.environ["TRAINING_DATA_PATH"], backbone=backbone,
                                  model_path=model_args.model_name_or_path)
        previous_config = Path(training_args.output_dir) / "compact_config.json"
        if previous_config.exists() or list(Path(training_args.output_dir).glob("checkpoint-*")):
            raise ValueError("Use a fresh OUTPUT_DIR; delta-only checkpoints do not support optimizer-state resume")
        if training_args.bits not in (16,):
            raise ValueError("LLaVA-OneVision compact training requires BF16 loading")
        config = LlavaQwenConfig.from_pretrained(model_args.model_name_or_path)
        config.vision_tower_from_checkpoint = True
        if model_args.mm_spatial_pool_stride is not None:
            config.mm_spatial_pool_stride = model_args.mm_spatial_pool_stride
        if model_args.mm_spatial_pool_mode is not None:
            config.mm_spatial_pool_mode = model_args.mm_spatial_pool_mode
        dtype = torch.bfloat16 if training_args.bf16 else torch.float32
        model = LlavaQwenForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=training_args.attn_implementation,
            torch_dtype=dtype,
            low_cpu_mem_usage=False,
            config=config,
            **bnb_args,
        )
        model.name_or_path = model_args.model_name_or_path
        if metadata["stage"] == "qa":
            processor = load_caption_processor(metadata["initialization_checkpoint"], config.hidden_size, dtype,
                                               backbone=backbone)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(training_args.seed)
                processor = CompactTokenProcessor(config_from_environment(config.hidden_size))
        install_compact(model, processor, backbone=os.environ.get("COMPACT_BACKBONE", "llava_onevision"))
        processor.to(dtype=dtype)
        model._two_stage_metadata = metadata
        return model

    llava_train.get_model = get_compact_model
    base_trainer = llava_train.LLaVATrainer

    class CompactTrainer(base_trainer):
        def __init__(self, *args, **kwargs):
            model = kwargs["model"]
            model.requires_grad_(False)
            model.compact_token_processor.requires_grad_(True)
            trainable = [
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            ]
            if not trainable or any(
                not name.startswith("compact_token_processor.") for name in trainable
            ):
                raise RuntimeError(f"Unexpected trainable parameters: {trainable}")
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False
            self.answer_eos_id = self.processing_class.convert_tokens_to_ids("<|im_end|>")
            if int(os.environ.get("RANK", "0")) == 0:
                print("[two-stage-training] " + json.dumps(model._two_stage_metadata), flush=True)
                count = sum(p.numel() for p in model.compact_token_processor.parameters())
                settings = config_payload(model.compact_token_processor, model.name_or_path)["compact_config"]
                print(f"[compact] trainable_parameters={count} config={json.dumps(settings)}", flush=True)
                print("[frozen-base] vision_encoder=True projector=True llm=True", flush=True)
                print(f"[answer-supervision] objective={OBJECTIVE}", flush=True)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            ratio_index = inputs.pop("compact_ratio_index")
            base_model = self.accelerator.unwrap_model(model)
            base_model._compact_enabled = True
            base_model._compact_active_ratios = [_ratio_from_index(ratio_index)]
            # Request logits and expanded labels from the upstream forward.
            supervised_count = (inputs["labels"] != -100).sum().item()
            logits, labels = model(**inputs, dpo_forward=True)
            if (labels != -100).sum().item() != supervised_count:
                raise ValueError("Visual sequence expansion truncated or changed supervised answer tokens")
            loss = answer_cross_entropy(logits, labels, self.answer_eos_id)
            return (loss, {"loss": loss, "logits": logits}) if return_outputs else loss

        def _save_checkpoint(self, model, trial):
            run_dir = self._get_output_dir(trial=trial)
            directory = os.path.join(run_dir, f"checkpoint-{self.state.global_step}")
            save_delta(self, directory)
            if self.args.should_save:
                self.state.save_to_json(os.path.join(directory, "trainer_state.json"))
                self._rotate_checkpoints(use_mtime=False, output_dir=run_dir)

    llava_train.LLaVATrainer = CompactTrainer

    llava_train.safe_save_model_for_hf_trainer = save_delta


def main() -> None:
    _patch_llava_training()
    from llava.train.train import train

    train(attn_implementation="flash_attention_2")


if __name__ == "__main__":
    main()
