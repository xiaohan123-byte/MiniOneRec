#!/usr/bin/env bash
# Full-data, single-V100 SFT. Start explicitly; setup never starts training.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$PROJECT_DIR"
CLOUD_ROOT="${CLOUD_ROOT:-/root/rivermind-data}"
PYTHON_BIN="${PYTHON_BIN:-$CLOUD_ROOT/envs/minionerec/bin/python}"
BASE_MODEL="${BASE_MODEL:-$CLOUD_ROOT/models/Qwen2.5-0.5B}"
CATEGORY="${CATEGORY:-Industrial_and_Scientific}"
OUTPUT_DIR="${OUTPUT_DIR:-$CLOUD_ROOT/outputs/sft_${CATEGORY}_v100_$(date +%Y%m%d-%H%M%S)}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HOME="${HF_HOME:-$CLOUD_ROOT/cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
for required in "$BASE_MODEL/config.json" "$BASE_MODEL/model.safetensors" \
    "$BASE_MODEL/tokenizer.json" "$BASE_MODEL/tokenizer_config.json" \
    "data/Amazon/train/${CATEGORY}_5_2016-10-2018-11.csv" \
    "data/Amazon/valid/${CATEGORY}_5_2016-10-2018-11.csv" \
    "data/Amazon/index/${CATEGORY}.index.json" "data/Amazon/index/${CATEGORY}.item.json"; do
    test -s "$required" || { printf 'Missing or empty file: %s\n' "$required" >&2; exit 1; }
done
exec "$PYTHON_BIN" -u sft_v100.py \
    --base_model "$BASE_MODEL" \
    --train_file "data/Amazon/train/${CATEGORY}_5_2016-10-2018-11.csv" \
    --eval_file "data/Amazon/valid/${CATEGORY}_5_2016-10-2018-11.csv" \
    --sid_index_path "data/Amazon/index/${CATEGORY}.index.json" \
    --item_meta_path "data/Amazon/index/${CATEGORY}.item.json" \
    --category "$CATEGORY" --output_dir "$OUTPUT_DIR" \
    --sample -1 --batch_size "${BATCH_SIZE:-1024}" \
    --micro_batch_size "${MICRO_BATCH_SIZE:-2}" --num_epochs "${NUM_EPOCHS:-10}" \
    --learning_rate 0.0003 --cutoff_len 512 \
    --gradient_checkpointing True --freeze_LLM False --train_from_scratch False --seed 42 "$@"
