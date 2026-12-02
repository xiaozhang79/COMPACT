import json
from pathlib import Path

import torch

from .runtime import config_payload
from .two_stage import checkpoint_metadata


def collect_processor_state(base_model, *, rank_zero):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    named = [(name.removeprefix("compact_token_processor."), parameter)
             for name, parameter in base_model.named_parameters()
             if name.startswith("compact_token_processor.")]
    if not named:
        raise RuntimeError("No compressor parameters to save")
    state, to_gather = {}, []
    for name, parameter in named:
        if not hasattr(parameter, "ds_id"):
            if rank_zero:
                state[name] = parameter.detach().cpu().clone().contiguous()
        elif bool(getattr(parameter, "ds_persist", False)) and parameter.ds_status == ZeroParamStatus.AVAILABLE:
            # Do not re-gather complete ZeRO-3 persistent parameters.
            if rank_zero:
                state[name] = parameter.detach().cpu().clone().contiguous()
        else:
            to_gather.append((name, parameter))
    if to_gather:
        with zero.GatheredParameters([p for _, p in to_gather], modifier_rank=0):
            if rank_zero:
                state.update({name: p.detach().cpu().clone().contiguous() for name, p in to_gather})
    return state


def save_delta(trainer, output_dir, *, objective="assistant_content_and_eos_v1"):
    base = trainer.model
    if not hasattr(base, "compact_token_processor"):
        base = trainer.accelerator.unwrap_model(base)
    rank_zero = trainer.is_world_process_zero()
    trainer.accelerator.wait_for_everyone()
    state = collect_processor_state(base, rank_zero=rank_zero)
    if rank_zero:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        torch.save(state, root / "compact_delta.pt")
        metadata = checkpoint_metadata(base._two_stage_metadata)
        payload = config_payload(base.compact_token_processor, base.name_or_path,
                                 metadata.get("backbone", "llava_onevision"))
        payload["training_objective"] = objective
        payload["two_stage_training"] = {
            **metadata, "completed": trainer.state.global_step >= trainer.state.max_steps,
            "global_step": trainer.state.global_step,
            "optimization": {"learning_rate": trainer.args.learning_rate,
                "num_train_epochs": trainer.args.num_train_epochs, "seed": trainer.args.seed,
                "per_device_train_batch_size": trainer.args.per_device_train_batch_size,
                "gradient_accumulation_steps": trainer.args.gradient_accumulation_steps,
                "world_size": trainer.args.world_size, "weight_decay": trainer.args.weight_decay,
                "warmup_steps": trainer.args.warmup_steps,
                "lr_scheduler_type": trainer.args.lr_scheduler_type.value},
        }
        (root / "compact_config.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved {len(state)} compact processor tensors to {root / 'compact_delta.pt'}", flush=True)
    trainer.accelerator.wait_for_everyone()
