#!/usr/bin/env bash
# Activate the minionerec environment before running this script.
# For online training curves, run `swanlab login` once before training.
# Usage: bash sft_win_small.sh [model_id_or_local_path] [output_dir]
# Run with the downloaded local model: bash sft_win_small.sh
# Example: bash sft_win_small.sh Qwen/Qwen2.5-0.5B ./outputs/sft_4060_smoke

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR"

BASE_MODEL="${1:-C:/Users/czf/.cache/modelscope/models/Qwen--Qwen2.5-0.5B/snapshots/master}"
OUTPUT_DIR="${2:-./outputs/sft_4060_smoke}"
CATEGORY="Industrial_and_Scientific"

export PYTHONUTF8=1
export WANDB_MODE=disabled
export SWANLAB_MODE=online
# Newer SDKs use SWANLAB_PROJECT for structured settings, not a plain name.
export SWANLAB_PROJ_NAME="${SWANLAB_PROJ_NAME:-${SWANLAB_PROJECT:-minionerec}}"
unset SWANLAB_PROJECT
SWANLAB_RUN_NAME="${SWANLAB_RUN_NAME:-sft-4060-small-$(date +%Y%m%d-%H%M%S)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# --sample applies to each of the three training datasets separately:
# 256 * 3 = 768 training examples, plus 256 validation examples.
# On one GPU, batch_size=8 and micro_batch_size=1 accumulate 8 microbatches.
python -u sft.py \
    --base_model "$BASE_MODEL" \
    --train_file "./data/Amazon/train/${CATEGORY}_5_2016-10-2018-11.csv" \
    --eval_file "./data/Amazon/valid/${CATEGORY}_5_2016-10-2018-11.csv" \
    --sid_index_path "./data/Amazon/index/${CATEGORY}.index.json" \
    --item_meta_path "./data/Amazon/index/${CATEGORY}.item.json" \
    --category "$CATEGORY" \
    --output_dir "$OUTPUT_DIR" \
    --swanlab_project "$SWANLAB_PROJ_NAME" \
    --swanlab_run_name "$SWANLAB_RUN_NAME" \
    --sample 256 \
    --batch_size 8 \
    --micro_batch_size 1 \
    --num_epochs 1 \
    --learning_rate 0.0003 \
    --cutoff_len 256 \
    --freeze_LLM True \
    --train_from_scratch False \
    --seed 42

printf '\nModel and tokenizer saved to: %s/final_checkpoint\n' "$OUTPUT_DIR"
