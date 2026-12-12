#!/usr/bin/env bash
# SFT -> LoRA RL baseline; benchmark larger microbatches before the full run.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$PROJECT_DIR"
CLOUD_ROOT="${CLOUD_ROOT:-/root/rivermind-data}"
PYTHON_BIN="${PYTHON_BIN:-$CLOUD_ROOT/envs/minionerec/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HOME="${HF_HOME:-$CLOUD_ROOT/cache/huggingface}"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled
if [ -z "${MODEL_PATH:-}" ]; then
    TRAIN_RUN="$(cat "$CLOUD_ROOT/runs/latest-sft-a100.path")"
    MODEL_PATH="$($PYTHON_BIN -c 'import json,sys; from pathlib import Path; print(Path(json.loads(Path(sys.argv[1]).read_text())["output_dir"])/"final_checkpoint")' "$TRAIN_RUN/run.json")"
fi
OUTPUT_DIR="${OUTPUT_DIR:-$CLOUD_ROOT/outputs/rl_lora_Industrial_and_Scientific_a100_$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)}"
CATEGORY="${CATEGORY:-Industrial_and_Scientific}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
if [ -z "${MICRO_BATCH_SIZE:-}" ]; then
    exec "$PYTHON_BIN" -u rl_lora_benchmark.py \
        --model "$MODEL_PATH" --output-dir "${OUTPUT_DIR}_tuning" --train-output "$OUTPUT_DIR" \
        --category "$CATEGORY" --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" \
        --learning-rate "$LEARNING_RATE" "$@"
fi
if ! [[ "$MICRO_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    printf 'MICRO_BATCH_SIZE must be a positive integer.\n' >&2
    exit 1
fi
if (( MICRO_BATCH_SIZE % 16 != 0 || 1024 % MICRO_BATCH_SIZE != 0 )); then
    printf 'MICRO_BATCH_SIZE must be a multiple of 16 and divide 1024.\n' >&2
    exit 1
fi
exec "$PYTHON_BIN" -u rl_full.py --lora \
    --model "$MODEL_PATH" --output-dir "$OUTPUT_DIR" --category "$CATEGORY" \
    --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" \
    --train-batch-size "$MICRO_BATCH_SIZE" --eval-batch-size "$MICRO_BATCH_SIZE" \
    --gradient-accumulation-steps "$((1024 / MICRO_BATCH_SIZE))" \
    --sample -1 --num-epochs 2 --num-generations 16 \
    --learning-rate "$LEARNING_RATE" --beta 1e-3 "$@"
