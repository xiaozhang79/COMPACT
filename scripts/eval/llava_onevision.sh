#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export PYTHONPATH="$ROOT:$ROOT/LLaVA-NeXT${PYTHONPATH:+:$PYTHONPATH}"
NUM_PROCESSES=${NUM_PROCESSES:-8}
export DATA_ROOT=${DATA_ROOT:-$ROOT/datasets}
MODEL_PATH=${MODEL_PATH:-$ROOT/ckpts/LLaVA-OneVision-7B}
STAGE=${STAGE:-qa}
case "$STAGE" in caption|qa) ;; *) echo "STAGE must be caption or qa" >&2; exit 2;; esac
RUN_DIR=${RUN_DIR:-$ROOT/ckpts/llava_onevision_two_stage}
COMPACT_CHECKPOINT=${COMPACT_CHECKPOINT:-$RUN_DIR/$STAGE}
EVALUATION_MODE=${EVALUATION_MODE:-checkpoint}
TASKS=${TASKS:-mvbench,egoschema,longvideobench_val_v,videomme,mlvu_dev}
export MLVU_ROOT=${MLVU_ROOT:-$DATA_ROOT/MLVU_dev}
RATIOS=${RATIOS:-"0.01 0.05 0.10 0.15 0.20 0.25"}
MASTER_PORT=${MASTER_PORT:-29576}
RUN_ID=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%6N)
RUN_ROOT="${OUTPUT_DIR:-$ROOT/logs/runs/llava_onevision}/$STAGE/$EVALUATION_MODE/$RUN_ID"
LOG_PATH="$ROOT/logs/performance/llava_onevision/$STAGE/$EVALUATION_MODE/$RUN_ID.log"
mkdir -p "$RUN_ROOT" "$(dirname "$LOG_PATH")"
LAUNCH_ARGS=(--num_processes "$NUM_PROCESSES")
if (( NUM_PROCESSES > 1 )); then LAUNCH_ARGS=(--multi_gpu "${LAUNCH_ARGS[@]}"); fi
LIMIT_ARGS=()
if [[ -n ${LIMIT:-} ]]; then LIMIT_ARGS=(--limit "$LIMIT"); fi
for RATIO in $RATIOS; do
  LABEL=$(python -c 'import sys; print(round(float(sys.argv[1]) * 100))' "$RATIO")
  RATIO_DIR="$RUN_ROOT/evaluation/llava_onevision/r$LABEL"
  mkdir -p "$RATIO_DIR"
  python -m accelerate.commands.launch "${LAUNCH_ARGS[@]}" \
    --main_process_port "$MASTER_PORT" --mixed_precision no \
    -m compact.eval_entry --model llava_onevision_compact \
    --model_args "pretrained=$MODEL_PATH,compact_checkpoint=$COMPACT_CHECKPOINT,evaluation_mode=$EVALUATION_MODE,retention_ratio=$RATIO,token_audit_path=$RATIO_DIR/tokens.jsonl,conv_template=qwen_1_5,model_name=llava_qwen,max_frames_num=32,video_decode_backend=decord,mm_spatial_pool_stride=2,mm_spatial_pool_mode=bilinear,torch_dtype=bfloat16,attn_implementation=flash_attention_2" \
    --tasks "$TASKS" --log_samples --output_path "$RATIO_DIR" "${LIMIT_ARGS[@]}" "$@" \
    2>&1 | tee "$RATIO_DIR/console.log"
  RESULT_JSON=$(find "$RATIO_DIR" -type f -name '*_results.json' -print -quit)
  if [[ -z "$RESULT_JSON" ]]; then
    echo "Evaluation produced no results: $RATIO_DIR/console.log" >&2
    exit 1
  fi
  if [[ -z ${LIMIT:-} && "$TASKS" == mvbench,egoschema,longvideobench_val_v,videomme,mlvu_dev ]]; then
    python -m compact.result_logs --run-root "$RUN_ROOT" --model llava_onevision \
      --ratio-percent "$LABEL" --result-json "$RESULT_JSON" --log-path "$LOG_PATH"
  fi
done
