#!/usr/bin/env bash
#SBATCH --job-name=sft-qwen05b
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/hpc_logs/sft-%j.out
#SBATCH --error=outputs/hpc_logs/sft-%j.err

# Submit from the project root:
#   mkdir -p outputs/hpc_logs
#   sbatch submit_sft_a100.sbatch
# Override paths/settings with exported PYTHON_BIN, BASE_MODEL, CATEGORY,
# or MICRO_BATCH_SIZE before submission. Slurm manages GPU visibility.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$PROJECT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$HOME/envs/minionerec/bin/python}"
BASE_MODEL="${BASE_MODEL:-$PROJECT_DIR/models/Qwen2.5-0.5B}"
CATEGORY="${CATEGORY:-Industrial_and_Scientific}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
OUTPUT_DIR="$PROJECT_DIR/outputs/sft_${CATEGORY}_qwen05b_base_${SLURM_JOB_ID:?Submit using sbatch}"

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export HF_HUB_OFFLINE=1

TRAIN_FILE="./data/Amazon/train/${CATEGORY}_5_2016-10-2018-11.csv"
EVAL_FILE="./data/Amazon/valid/${CATEGORY}_5_2016-10-2018-11.csv"
SID_INDEX="./data/Amazon/index/${CATEGORY}.index.json"
ITEM_META="./data/Amazon/index/${CATEGORY}.item.json"

test -x "$PYTHON_BIN" || { printf 'Python not executable: %s\n' "$PYTHON_BIN" >&2; exit 1; }
for required in "$BASE_MODEL/config.json" "$BASE_MODEL/model.safetensors" \
    "$BASE_MODEL/tokenizer.json" "$BASE_MODEL/tokenizer_config.json" \
    "$TRAIN_FILE" "$EVAL_FILE" "$SID_INDEX" "$ITEM_META"; do
    test -s "$required" || { printf 'Missing or empty file: %s\n' "$required" >&2; exit 1; }
done

printf 'Job: %s\nModel: %s\nCategory: %s\nOutput: %s\n' \
    "$SLURM_JOB_ID" "$BASE_MODEL" "$CATEGORY" "$OUTPUT_DIR"

srun "$PYTHON_BIN" -u sft.py \
    --base_model "$BASE_MODEL" \
    --train_file "$TRAIN_FILE" \
    --eval_file "$EVAL_FILE" \
    --sid_index_path "$SID_INDEX" \
    --item_meta_path "$ITEM_META" \
    --category "$CATEGORY" \
    --output_dir "$OUTPUT_DIR" \
    --sample -1 \
    --batch_size 1024 \
    --micro_batch_size "$MICRO_BATCH_SIZE" \
    --num_epochs 10 \
    --learning_rate 0.0003 \
    --cutoff_len 512 \
    --freeze_LLM False \
    --train_from_scratch False \
    --seed 42

printf '\nFinal checkpoint: %s/final_checkpoint\n' "$OUTPUT_DIR"
