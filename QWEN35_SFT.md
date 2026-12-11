# Qwen3.5 text SFT on one A100 40GB

`sft_qwen35.py` loads the text backbone of `Qwen/Qwen3.5-2B-Base`.
The vision tower is unused. All text parameters and the newly added SID
embeddings are trainable. The original `sft.py` and RL environment are unchanged.

## Environment

```bash
bash setup_qwen35_sft.sh
source /root/rivermind-data/envs/qwen35-sft/bin/activate
```

The separate virtual environment installs the pinned Transformers/Hub/FLA
overrides while reusing the base `minionerec` environment's Python 3.11,
PyTorch 2.6.0+cu118, Triton 3.2.0 and data packages read-only. Keep the base
environment in place. This avoids duplicating the large CUDA installation;
installing packages in the new virtual environment does not upgrade the base.
The new environment is for SFT; it is not a validated GRPO environment.

FLA is pinned to 0.3.2. FLA 0.4.1 failed Triton compilation on this stack.
DeltaNet uses the FLA kernel; without the optional `causal-conv1d` extension,
the small convolution uses the PyTorch fallback. A warning about the complete
fast path is therefore expected and does not mean DeltaNet itself is unfused.

## Preflight

```bash
OUTPUT_DIR=/root/rivermind-data/outputs/qwen35_sft_probe \
    bash sft_qwen35.sh --probe
```

The probe uses real rows from the same SID sequence, SID/item alignment and
fused title/SID tasks as `sft.py`: 32 sampled rows per task and 32 validation
rows. It performs four optimizer steps, one separate evaluation and one save.
Input tensors are padded to 512 tokens to exercise the intended maximum
sequence length. It checks finite losses/gradient norms, changes to both a
backbone matrix and the new SID embeddings, and equality of a saved backbone
matrix with the trained matrix.

The learning-rate setting remains **0.0003** and warmup remains **20 steps**.
Consequently the short probe does not finish warmup; the first optimizer step
has zero learning rate, and subsequent steps perform nonzero updates.

To reduce validation cost, probe effective batch size is 8, rather than the
formal run's 1024. GPU peak memory is representative of microbatch 1 at length
512, but probe optimizer-step duration must not be reported as the full run's
optimizer-step duration. Initial kernel compilation is included in the first
step; the report also lists all step times and the mean of the final two.
Checkpoint I/O timing is measured separately.

Results are saved in `probe_report.json`: allocated/reserved CUDA peaks for
training, evaluation and save, phase durations, per-step timings, loss/gradient
logs, parameter changes and the exact configuration. CUDA allocator statistics
do not include every driver/context allocation. The checkpoint also contains
optimizer and scheduler state. It is a preflight artifact, not a trained model
for recommendation-quality comparisons.

## Full-data run

```bash
bash sft_qwen35.sh
```

Defaults: all training/validation rows, 10 epochs, learning rate 0.0003,
effective batch 1024, microbatch 2 (gradient accumulation 512), BF16, gradient checkpointing, cutoff 512,
AdamW and seed 42. Checkpoints are written outside the repository to the data
disk. Set `BASE_MODEL`, `OUTPUT_DIR`, `MICRO_BATCH_SIZE`, `BATCH_SIZE`,
`NUM_EPOCHS` or `CATEGORY` to override the launcher defaults.
Installation and preflight do not start the full-data run.

Monitor available disk space: retaining the best checkpoint with
`save_total_limit=1` can still temporarily retain multiple checkpoints.
The launcher requires 34 GiB free for full-run checkpoint rotation. Archive or
remove the verified probe's checkpoint directory before the full run if needed;
keep its report and logs.

## Measured preflight on cloud-a100-2 (2026-12-11)

The successful report is at
`/root/rivermind-data/outputs/qwen35_sft_probe_20261211_v3/probe_report.json`.
These preflight measurements used microbatch 1. The subsequent full run uses
microbatch 2 at the user's request; the table is not a microbatch-2 benchmark.
Four updates on 96 real task examples, evaluation on 32 validation examples,
model/optimizer/scheduler saving, and canonical text-checkpoint reloading passed.
Both the backbone and SID embedding maximum parameter changes were nonzero.

| Phase | Wall time | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: |
| Training (4 updates) | 30.53 s | 17.55 GiB | 19.77 GiB |
| Evaluation | 2.13 s | 11.73 GiB | 19.77 GiB |
| Save | 18.80 s | 10.54 GiB | 19.77 GiB |

Optimizer steps took 23.58, 2.20, 2.20 and 2.17 seconds. The final-two mean
was 2.18 seconds for an effective batch of 8. At fixed padding 512, simple
microbatch extrapolation to effective batch 1024 is about 4.66 minutes per
update, or about 60.5 hours for 780 updates, excluding evaluation and saves.
This is not a measured full-run ETA: dynamic padding can reduce the real cost.
The original warmup is still active, so this does not establish long-run
numerical stability at the peak learning rate.

Text checkpoints must use `save_original_format=False`. In Transformers 5.2,
reversing the multimodal loading conversion mangled the saved parameter names.
`TextSFTTrainer` applies the canonical format to both probe and full-run saves;
the successful preflight verified a complete reload without missing weights.
