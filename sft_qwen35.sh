#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$PROJECT_DIR"
CLOUD_ROOT="${CLOUD_ROOT:-/root/rivermind-data}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HUB_OFFLINE=1
PROBE=0
for argument in "$@"; do
    if [ "$argument" = --probe ]; then PROBE=1; fi
done
if [ "$PROBE" = 0 ]; then
    # Best/last checkpoints plus an in-progress save can coexist before pruning.
    FREE_BYTES=$(df -PB1 "$CLOUD_ROOT" | awk 'NR==2 {print $4}')
    if [ "$FREE_BYTES" -lt 36507222016 ]; then
        printf 'Need at least 34 GiB free for checkpoint rotation. Archive/remove verified probe checkpoints first; retain probe_report.json.\n' >&2
        exit 1
    fi
fi
exec "${PYTHON_BIN:-$CLOUD_ROOT/envs/qwen35-sft/bin/python}" -u sft_qwen35.py \
    --model "${BASE_MODEL:-$CLOUD_ROOT/models/Qwen3.5-2B-Base}" \
    --output-dir "${OUTPUT_DIR:-$CLOUD_ROOT/outputs/sft_qwen35_2b_$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)}" \
    --category "${CATEGORY:-Industrial_and_Scientific}" \
    --batch-size "${BATCH_SIZE:-1024}" --micro-batch-size "${MICRO_BATCH_SIZE:-2}" \
    --num-epochs "${NUM_EPOCHS:-10}" --learning-rate 0.0003 --cutoff-len 512 "$@"
