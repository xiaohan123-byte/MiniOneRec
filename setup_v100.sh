#!/usr/bin/env bash
# Install into the mounted data disk, without changing the base environment.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_ROOT="${CLOUD_ROOT:-/root/rivermind-data}"
ENV_DIR="${ENV_DIR:-$CLOUD_ROOT/envs/minionerec}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$CLOUD_ROOT/cache/pip}"
export HF_HOME="${HF_HOME:-$CLOUD_ROOT/cache/huggingface}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}"
mkdir -p "$CLOUD_ROOT/models" "$PIP_CACHE_DIR" "$HF_HOME"
if [ ! -x "$ENV_DIR/bin/python" ]; then
    conda create --prefix "$ENV_DIR" --override-channels -c conda-forge python=3.11 pip -y
fi
PYTHON="$ENV_DIR/bin/python"
"$PYTHON" -m pip install setuptools==75.8.0 wheel==0.45.1 packaging==24.2 ninja==1.13.0
TORCH_WHEEL_URL="${TORCH_WHEEL_URL:-https://mirrors.aliyun.com/pytorch-wheels/cu118/torch-2.6.0%2Bcu118-cp311-cp311-linux_x86_64.whl#sha256=3e73419aab6dbcd888a3cc6a00d1f52f5950d918d7289ea6aeae751346613edc}"
"$PYTHON" -m pip install "$TORCH_WHEEL_URL"
# Use the same package pins as HPC, retaining the already installed cu118 torch.
# Keep the resolved cloud lock outside the checkout.
"$PYTHON" - "$PROJECT_DIR/requirements-hpc-cu118.lock.txt" "$ENV_DIR/requirements-v100.txt" <<'PY'
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
lines = [line for line in text.splitlines() if not line.startswith(("torch @ ", "ninja=="))]
lines.append("ninja==1.13.0")
Path(sys.argv[2]).write_text("\n".join(lines) + "\n")
PY
DS_BUILD_OPS=0 "$PYTHON" -m pip install --no-build-isolation -r "$ENV_DIR/requirements-v100.txt"
"$PYTHON" -m pip check
"$PYTHON" -c 'import torch; assert torch.__version__ == "2.6.0+cu118"; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); assert "sm_70" in torch.cuda.get_arch_list()'
if [ "${DOWNLOAD_MODEL:-1}" = 1 ]; then
    "$PYTHON" "$PROJECT_DIR/download_qwen_base.py" "$CLOUD_ROOT/models/Qwen2.5-0.5B"
fi
printf '\nEnvironment ready: %s\nModel directory: %s/models/Qwen2.5-0.5B\n' "$ENV_DIR" "$CLOUD_ROOT"
