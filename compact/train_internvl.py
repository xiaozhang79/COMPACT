import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from decord import DECORDError
from torch.utils.data import Dataset
from transformers import AutoTokenizer, HfArgumentParser, Trainer, TrainingArguments, set_seed

from internvl.conversation import get_conv_template
from internvl.configuration_internvl_chat import InternVLChatConfig
from lmms_eval.models.simple.internvl3 import load_video
from .checkpointing import save_delta
from .internvl3 import check_8b_config
from .internvl_model import InternVL3CompressedModel
from .ratios import RATIOS
from .runtime import CompactConfig, CompactTokenProcessor
from .two_stage import load_caption_processor, stage_metadata, validate_video_root


@dataclass
class ModelDataArguments:
    model_name_or_path: str
    data_path: str
    video_folder: str


def encode_answer(tokenizer, template_name, system_message, turns, num_image_token, patches, retention_ratio=.25):
    conv = get_conv_template(template_name)
    conv.system_message = system_message
    if len(turns) != 2 or turns[0]["from"] != "human" or turns[1]["from"] != "gpt":
        raise ValueError("Expected one full user/assistant pair; do not silently drop caption turns")
    question, answer = turns[0]["value"], turns[1]["value"]
    if question.count("<image>") != 1:
        raise ValueError("Expected exactly one source video placeholder")
    visual = "".join(f"Frame{i + 1}: <image>\n" for i in range(len(patches)))
    question = visual + question.replace("<image>", "", 1).lstrip("\n")
    for count in patches:
        question = question.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (num_image_token * count) + "</img>", 1)
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prefix = conv.get_prompt()
    conv.messages[-1] = (conv.roles[1], answer)
    full = conv.get_prompt()
    if not full.startswith(prefix) or not full[len(prefix):].startswith(answer):
        raise ValueError("Unexpected native InternVL answer template")
    encoded = tokenizer(full, return_offsets_mapping=True, return_tensors="pt", truncation=False)
    ids = encoded["input_ids"][0]
    dense_visual = num_image_token * sum(patches)
    compact_visual = max(1, min(dense_visual, round(dense_visual * retention_ratio)))
    compact_length = len(ids) - dense_visual + compact_visual
    if compact_length > tokenizer.model_max_length:
        raise ValueError("Sample exceeds max sequence length; refusing caption/video truncation")
    eos = tokenizer.convert_tokens_to_ids(conv.sep.strip())
    labels = torch.full_like(ids, -100)
    begin, end = len(prefix), len(prefix) + len(answer)
    content, ends = 0, 0
    for index, ((left, right), token) in enumerate(zip(encoded["offset_mapping"][0].tolist(), ids.tolist())):
        if max(left, begin) < min(right, end):
            labels[index] = token
            content += 1
        elif left == end and token == eos:
            labels[index] = token
            ends += 1
    if not content or ends != 1:
        raise ValueError("Expected complete assistant content and exactly one native EOS label")
    return {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)}


class VideoDataset(Dataset):
    def __init__(self, path, root, tokenizer, model):
        self.rows = json.loads(Path(path).read_text())
        self.root, self.tokenizer = Path(root), tokenizer
        self.template, self.system = model.template, model.system_message
        self.num_image_token = model.num_image_token

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        for offset in range(len(self.rows)):
            row = self.rows[(index + offset) % len(self.rows)]
            try:
                pixels, patches, layouts = load_video(str(self.root / row["video"]), num_segments=32,
                    max_num=max(1, min(12, 64 // 32)), return_tile_layouts=True)
            except (DECORDError, OSError, ValueError, ZeroDivisionError) as error:
                print("[skip-bad-video] " + json.dumps({"id": row["id"], "video": row["video"], "error": str(error)}), flush=True)
                continue
            sample = encode_answer(self.tokenizer, self.template, self.system,
                                   row["conversations"], self.num_image_token, patches,
                                   retention_ratio=float(row["compact_target_ratio"]))
            sample["pixel_values"] = pixels
            sample["video_tile_layouts"] = layouts
            sample["compact_ratio_index"] = torch.tensor(RATIOS.index(float(row["compact_target_ratio"])), dtype=torch.long)
            return sample
        raise RuntimeError("No decodable video found in the training dataset")


def collate(instances):
    if len(instances) != 1:
        raise ValueError("Use per-device batch size 1")
    return {k: v if k in ("pixel_values", "video_tile_layouts") else v.unsqueeze(0)
            for k, v in instances[0].items()}


class InternVLTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        return (outputs.loss, outputs) if return_outputs else outputs.loss

    def save_model(self, output_dir=None, _internal_call=False):
        # All ranks must enter the ZeRO-3 compressor gather, including final save.
        save_delta(self, output_dir or self.args.output_dir, objective="assistant_content_and_native_eos_v1")

    def _save_checkpoint(self, model, trial):
        run = self._get_output_dir(trial=trial)
        root = Path(run) / f"checkpoint-{self.state.global_step}"
        self.save_model(str(root))
        if self.is_world_process_zero():
            self.state.save_to_json(str(root / "trainer_state.json"))
            self._rotate_checkpoints(use_mtime=False, output_dir=run)


def main():
    parser = HfArgumentParser((ModelDataArguments, TrainingArguments))
    data, args = parser.parse_args_into_dataclasses()
    if (Path(args.output_dir) / "compact_config.json").exists() or list(Path(args.output_dir).glob("checkpoint-*")):
        raise ValueError("Use a fresh output directory; delta-only saves do not resume optimizer state")
    if not args.bf16 or args.per_device_train_batch_size != 1:
        raise ValueError("Use BF16 and per-device batch size 1")
    if Path(data.data_path).resolve() != Path(os.environ["TRAINING_DATA_PATH"]).resolve():
        raise ValueError("Data path differs from the audited manifest")
    manifest = json.loads(Path(os.environ["TRAINING_DATA_MANIFEST"]).read_text())
    validate_video_root(manifest, data.video_folder)
    metadata = stage_metadata(data.data_path, backbone="internvl3", model_path=data.model_name_or_path)
    set_seed(args.seed)
    config = InternVLChatConfig.from_pretrained(data.model_name_or_path)
    check_8b_config(config)
    config.vision_config.drop_path_rate = 0.0
    model = InternVL3CompressedModel.from_pretrained(data.model_name_or_path, config=config,
                                                    torch_dtype=torch.bfloat16, use_flash_attn=True)
    if metadata["stage"] == "qa":
        processor = load_caption_processor(metadata["initialization_checkpoint"], config.llm_config.hidden_size,
                                            torch.bfloat16, backbone="internvl3")
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed)
            processor = CompactTokenProcessor(CompactConfig(config.llm_config.hidden_size))
    model.install_processor(processor.to(dtype=torch.bfloat16))
    model._two_stage_metadata = metadata
    model.requires_grad_(False)
    model.compact_token_processor.requires_grad_(True)
    model.language_model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(data.model_name_or_path, trust_remote_code=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Answer-span supervision requires a fast tokenizer")
    tokenizer.model_max_length = 32768
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model.answer_eos_id = tokenizer.convert_tokens_to_ids(get_conv_template(model.template).sep.strip())
    dataset = VideoDataset(data.data_path, data.video_folder, tokenizer, model)
    trainer = InternVLTrainer(model=model, args=args, train_dataset=dataset, data_collator=collate, processing_class=tokenizer)
    if trainer.is_world_process_zero():
        print("[two-stage-training] " + json.dumps(metadata), flush=True)
        print("[frozen-base] vision_encoder=True projector=True llm=True", flush=True)
        print("[trainable-parameters] " + str(sum(p.numel() for p in model.parameters() if p.requires_grad)), flush=True)
    trainer.train()
    trainer.save_state()
    trainer.save_model()


if __name__ == "__main__":
    main()
