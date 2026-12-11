#!/usr/bin/env bash
# Single GPU by default; use torchrun for distributed training.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
CATEGORY="${CATEGORY:-Industrial_and_Scientific}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-0.5B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/ts_rec_${CATEGORY}_qwen05b_$(date +%Y%m%d-%H%M%S)}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
exec "$PYTHON_BIN" -u ts_rec_sft.py \
    --base_model "$BASE_MODEL" \
    --train_file "data/Amazon/train/${CATEGORY}_5_2016-10-2018-11.csv" \
    --eval_file "data/Amazon/valid/${CATEGORY}_5_2016-10-2018-11.csv" \
    --sid_index_path "data/Amazon/index/${CATEGORY}.index.json" \
    --item_meta_path "data/Amazon/index/${CATEGORY}.item.json" \
    --description_path "${DESCRIPTION_PATH:-ts_rec_data/${CATEGORY}.description_keywords.json}" \
    --category "$CATEGORY" --output_dir "$OUTPUT_DIR" \
    --batch_size 1024 --micro_batch_size "${MICRO_BATCH_SIZE:-4}" \
    --num_epochs 10 --learning_rate 3e-4 --cutoff_len 512 \
    --sample -1 --seed 42 --freeze_LLM False --train_from_scratch False "$@"
