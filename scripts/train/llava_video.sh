#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export PYTHONPATH="$ROOT:$ROOT/LLaVA-NeXT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
GPUS=${GPUS:-8}
MODEL_PATH=${MODEL_PATH:-$ROOT/ckpts/LLaVA-Video-7B}
DATA_ROOT=${DATA_ROOT:-$ROOT/datasets}
VIDEO_R1_ROOT=${VIDEO_R1_ROOT:-$DATA_ROOT/Video-R1-data}
CAPTION_SOURCE=${CAPTION_SOURCE:-$DATA_ROOT/LLaVA-Video-178K/train_caption.json}
PREPARED_DATA_DIR=${PREPARED_DATA_DIR:-$ROOT/datasets}
STAGE=${STAGE:-all}
case "$STAGE" in
  all) STAGES=(caption qa) ;;
  caption|qa) STAGES=("$STAGE") ;;
  *) echo "STAGE must be all, caption or qa" >&2; exit 2 ;;
esac
RUN_DIR=${RUN_DIR:-$ROOT/ckpts/llava_video_two_stage}
export COMPACT_BACKBONE=llava_video
if [[ "$STAGE" == all && ( -n ${OUTPUT_DIR:-} || -n ${INITIALIZATION_CHECKPOINT:-} || -n ${CAPTION_CHECKPOINT:-} ) ]]; then
  echo "Use RUN_DIR for two-stage training; QA loads the Caption checkpoint from the same RUN_DIR." >&2
  exit 2
fi

for STAGE in "${STAGES[@]}"; do
  (
    OUTPUT_DIR=${OUTPUT_DIR:-$RUN_DIR/$STAGE}
    export TRAINING_STAGE=$STAGE
    export TRAINING_DATA_PATH=$PREPARED_DATA_DIR/${STAGE}_train.json
    export TRAINING_DATA_MANIFEST=$PREPARED_DATA_DIR/${STAGE}_manifest.json
    if [[ "$STAGE" == qa ]]; then
      export INITIALIZATION_CHECKPOINT=${CAPTION_CHECKPOINT:-$RUN_DIR/caption}
    elif [[ -n ${INITIALIZATION_CHECKPOINT:-} ]]; then
      echo "Caption stage must not load an initialization checkpoint" >&2
      exit 2
    fi
    MASTER_PORT=${MASTER_PORT:-29577}

    RUN_ID=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%6N)
    mkdir -p "$OUTPUT_DIR" "$ROOT/logs/training/llava_video/$STAGE"
    exec > >(tee "$ROOT/logs/training/llava_video/$STAGE/${RUN_ID}.log") 2>&1
    if [[ ! -s "$TRAINING_DATA_PATH" || ! -s "$TRAINING_DATA_MANIFEST" ]]; then
    python -m compact.prepare_data --stage "$STAGE" \
      --data-root "$DATA_ROOT" --video-r1-root "$VIDEO_R1_ROOT" \
      --caption-source "$CAPTION_SOURCE" --output-dir "$PREPARED_DATA_DIR"
    fi

    python -m torch.distributed.run --nproc_per_node="$GPUS" --master_port="$MASTER_PORT" \
      -m compact.train_llava \
      --deepspeed "$ROOT/scripts/zero3.json" \
      --model_name_or_path "$MODEL_PATH" --version qwen_1_5 \
      --data_path "$TRAINING_DATA_PATH" --video_folder "$DATA_ROOT" \
      --vision_tower google/siglip-so400m-patch14-384 --mm_tunable_parts mm_vision_resampler \
      --image_aspect_ratio anyres_max_9 --mm_patch_merge_type spatial_unpad \
      --mm_newline_position grid --mm_spatial_pool_stride 2 --mm_spatial_pool_mode average \
      --video_fps 1 --frames_upbound 64 --force_sample True --add_time_instruction False \
      --bf16 True --num_train_epochs 1 --seed 1234 \
      --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
      --learning_rate 2e-5 --weight_decay 0.01 --optim adamw_torch \
      --lr_scheduler_type cosine --warmup_steps 12 --max_grad_norm 1.0 \
      --model_max_length 32768 --gradient_checkpointing True --remove_unused_columns False \
      --dataloader_num_workers 4 --lazy_preprocess True --logging_steps 1 \
      --save_steps 1000 --save_strategy steps --save_total_limit 1 \
      --output_dir "$OUTPUT_DIR" --report_to none "$@"
  )
done
