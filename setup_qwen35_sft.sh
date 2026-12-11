#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_ROOT="${CLOUD_ROOT:-/root/rivermind-data}"
BASE_PYTHON="${BASE_PYTHON:-$CLOUD_ROOT/envs/minionerec/bin/python}"
ENV_DIR="${ENV_DIR:-$CLOUD_ROOT/envs/qwen35-sft}"
# Install overrides separately; the base CUDA/PyTorch files remain read-only.
if [ ! -x "$ENV_DIR/bin/python" ]; then
    "$BASE_PYTHON" -m venv --system-site-packages "$ENV_DIR"
fi
"$ENV_DIR/bin/python" -m pip install --no-cache-dir \
    --index-url "${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}" \
    -r "$PROJECT_DIR/requirements-qwen35-sft.txt"
"$ENV_DIR/bin/python" -m pip check
"$ENV_DIR/bin/python" -c 'from transformers import Qwen3_5ForCausalLM; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; import torch; assert torch.cuda.is_bf16_supported(); print(torch.__version__, torch.cuda.get_device_name(0))'
