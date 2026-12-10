# V100 cloud environment

The cloud deployment uses the `main` branch of
`xiaohan123-byte/MiniOneRec`. The existing `sft.py` and A100 Slurm launcher
are unchanged. `sft_v100.py` is an independent entry point for FP16 AMP with
FP32 optimizer parameters and gradient checkpointing. This avoids BF16
operations on V100 and FP16-gradient errors from `GradScaler`.
Its initial gradient scale is 128 (override `--fp16_init_scale` if needed),
preventing the initial FP16 overflow seen with the default scale of 65536.

## Install

```bash
cd /root/rivermind-data/MiniOneRec
bash setup_v100.sh
```

Python 3.11, PyTorch 2.6.0 CUDA 11.8 and the existing HPC dependency lock
are installed in `/root/rivermind-data/envs/minionerec`. The installer
downloads `Qwen/Qwen2.5-0.5B` to the data disk. It defaults to
`https://hf-mirror.com`; set `HF_ENDPOINT=https://huggingface.co` when the
official endpoint is reachable. Set `DOWNLOAD_MODEL=0` to skip the download.
`download_qwen_base.py` verifies every file against the model API's Git/LFS
hashes and records the revision in `download_manifest.json`.
PyPI and the PyTorch wheel default to Aliyun mirrors; override
`PIP_INDEX_URL` and `TORCH_WHEEL_URL` to use another source.
The cloud uses Ninja 1.13.0 because the older 1.11.1.1 wheel's legacy
platform tags fail the current environment's compatibility check. Other
package pins are inherited from the HPC lock, which is unchanged.
The configured instance also has a verified offline wheelhouse. Reinstall
from it without downloading packages:

```bash
PIP_NO_INDEX=1 PIP_FIND_LINKS=/root/rivermind-data/setup/wheels \
TORCH_WHEEL_URL=/root/rivermind-data/setup/torch-2.6.0+cu118-cp311-cp311-linux_x86_64.whl \
DOWNLOAD_MODEL=0 bash setup_v100.sh
```

DeepSpeed extensions are not precompiled (`DS_BUILD_OPS=0`); CUDA extension
workflows that require JIT compilation need a matching CUDA toolkit.

## Train

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate /root/rivermind-data/envs/minionerec
cd /root/rivermind-data/MiniOneRec
bash sft_v100.sh
```

On the configured cloud instance, a new interactive shell also provides the
`minionerec` alias to activate the environment and enter the project.

The launcher uses the full Industrial and Scientific dataset, Qwen2.5-0.5B,
10 epochs, an effective batch of 1024, and a microbatch of 2 on one GPU.
It saves results under `/root/rivermind-data/outputs`, outside the repository.
Override `CATEGORY`, `BASE_MODEL`, `MICRO_BATCH_SIZE`, `BATCH_SIZE`,
`NUM_EPOCHS`, or `OUTPUT_DIR` as needed. Installation does not start training.

To keep training running after disconnecting:

```bash
mkdir -p /root/rivermind-data/logs
nohup bash sft_v100.sh > /root/rivermind-data/logs/sft-v100.log 2>&1 < /dev/null &
tail -f /root/rivermind-data/logs/sft-v100.log
```

## GitHub

The cloud SSH alias `github-minionerec` uses an independent deploy key
restricted to this repository. After read/write authorization it supports:

```bash
git pull --ff-only
git push origin HEAD
```

The remote is `git@github-minionerec:xiaohan123-byte/MiniOneRec.git`.
Private keys stay in `/root/.ssh` and must not be copied into the repository.
The original `evaluate.py`, `rl.py`, and other BF16 entry points are not
adapted by this setup; do not use them directly on V100 without checking
their precision settings. This setup prepares the SID/SFT dependencies;
it does not validate an end-to-end RL experiment.
