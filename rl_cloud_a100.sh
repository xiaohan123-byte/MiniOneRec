#!/usr/bin/env bash
# Author-default data mixture, full-parameter RL initialized from latest SFT.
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
OUTPUT_DIR="${OUTPUT_DIR:-$CLOUD_ROOT/outputs/rl_Industrial_and_Scientific_a100_$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)}"
exec "$PYTHON_BIN" -u rl_full.py \
    --model "$MODEL_PATH" --output-dir "$OUTPUT_DIR" \
    --category "${CATEGORY:-Industrial_and_Scientific}" \
    --sample -1 --num-epochs 2 --num-generations 16 \
    --train-batch-size 16 --eval-batch-size 16 \
    --gradient-accumulation-steps 64 --learning-rate 1e-5 --beta 1e-3 "$@"
