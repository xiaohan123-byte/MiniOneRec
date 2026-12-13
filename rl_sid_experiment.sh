#!/usr/bin/env bash
# One GPU per job. Match the Industrial LoRA Beam / E2 settings.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode=${1:?Usage: bash rl_sid_experiment.sh exp3|exp4}
case "$mode" in
    exp3) sampling=(--explore-slots 4) ;;
    exp4) sampling=(--prefix-penalty 0.2 --pair-penalty 0.1) ;;
    *) echo "Expected exp3 or exp4" >&2; exit 2 ;;
esac
export TZ=Asia/Shanghai
root=${CLOUD_ROOT:-/root/rivermind-data}
export PYTHON_BIN=${PYTHON_BIN:-$root/envs/minionerec/bin/python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export HF_HOME=${HF_HOME:-$root/cache/huggingface}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CATEGORY=Industrial_and_Scientific MICRO_BATCH_SIZE=128 LEARNING_RATE=5e-5
export LORA_R=16 LORA_ALPHA=32
name="rl_lora_${mode}_${CATEGORY}_$(date +%Y%m%d-%H%M%S)"
run=${RUN_DIR:-$root/runs/$name}
export OUTPUT_DIR=${OUTPUT_DIR:-$root/outputs/$name}
mkdir -p "$root/runs" "$root/outputs"
mkdir "$run"
exec 9>"$root/runs/sid-gpu-$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || { echo 'GPU already reserved by an SID job' >&2; exit 75; }
trap 'rc=$?; echo "$rc" > "$run/exit_code"; date -Iseconds > "$run/finished_at"' EXIT
echo "$$" > "$run/pid"
date -Iseconds > "$run/started_at"
echo "$OUTPUT_DIR" > "$run/output.path"
echo "$CUDA_VISIBLE_DEVICES" > "$run/gpu"
sha256sum rl_full.py sid_beam.py minionerec_trainer.py data.py evaluate.py calc.py \
    rl_lora_cloud_a100.sh rl_sid_experiment.sh > "$run/code.sha256"
echo "$run"
echo training > "$run/stage"
bash rl_lora_cloud_a100.sh --sampling "$mode" "${sampling[@]}" > "$run/train.log" 2>&1
test -s "$OUTPUT_DIR/final_merged/config.json"
date -Iseconds > "$run/trained_at"
echo evaluating > "$run/stage"
evaluation="$OUTPUT_DIR/evaluation_test_$(date +%Y%m%d-%H%M%S)"
mkdir "$evaluation"
echo "$evaluation" > "$run/evaluation.path"
item="data/Amazon/info/${CATEGORY}_5_2016-10-2018-11.txt"
test_file="data/Amazon/test/${CATEGORY}_5_2016-10-2018-11.csv"
"$PYTHON_BIN" -u evaluate.py --base_model "$OUTPUT_DIR/final_merged" \
    --info_file "$item" --category "$CATEGORY" --test_data_path "$test_file" \
    --result_json_data "$evaluation/predictions.json" --batch_size 4 \
    --num_beams 50 --max_new_tokens 256 --length_penalty 0.0 --seed 42 \
    > "$run/evaluate.log" 2>&1
"$PYTHON_BIN" calc.py --path "$evaluation/predictions.json" --item_path "$item" \
    > "$evaluation/metrics.txt" 2>&1
"$PYTHON_BIN" sid_beam_report.py "$evaluation" "$item" "${BEAM_BASELINE:-}" \
    > "$run/report.log" 2>&1
echo complete > "$run/stage"
