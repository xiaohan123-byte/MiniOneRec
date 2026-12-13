# SFT -> LoRA RL baseline (one 40 GB A100)

`bash rl_lora_cloud_a100.sh` loads the same latest SFT checkpoint as
`rl_cloud_a100.sh`, benchmarks completion microbatches 16/32/64/128/256/512, then
starts two epochs with the fastest measured batch whose PyTorch reserved
memory peak is at most 90% of device capacity. Each candidate runs six
optimizer steps on the full training data mixture, with accumulation 2;
the first step is excluded from throughput timing. Every trial starts
from SFT. OOM ends the increasing-batch sweep; other failures abort it.
Benchmark weights are discarded before full training starts from SFT.

Install the adapter dependency in the existing training environment first:

```bash
/root/rivermind-data/envs/minionerec/bin/python -m pip install -r requirements-rl-lora.txt
bash rl_lora_cloud_a100.sh
```

Set `MODEL_PATH` explicitly to select a particular SFT instead of the latest
SFT pointer. `OUTPUT_DIR`, `CLOUD_ROOT`, `PYTHON_BIN`, `CATEGORY`, `LORA_R`,
`LORA_ALPHA` and `LEARNING_RATE` are configurable. Set `MICRO_BATCH_SIZE`
only after measurement to skip tuning. With automatic tuning, extra CLI
arguments go to `rl_lora_benchmark.py` (e.g. `--steps 8 --batches 16 32 64`).
With `MICRO_BATCH_SIZE` set, they go to `rl_full.py` instead.

The effective batch remains 1,024 completions / 64 prompts per update:

| Completion microbatch | Prompts per microbatch | Accumulation |
| --- | --- | --- |
| 16 | 1 | 64 |
| 32 | 2 | 32 |
| 64 | 4 | 16 |
| 128 | 8 | 8 |
| 256 | 16 | 4 |
| 512 | 32 | 2 |

Larger microbatches are candidates, not a promise of lower runtime. The
short sweep measures sampled training batches; later long prompts can use
more memory. Keep the 10% headroom and inspect the early full-run peak.
Run only when the GPU is free: PyTorch peaks do not count other processes
or all CUDA context/library allocations. Full-run validation uses the same
microbatch as training: its no-gradient path uses less memory and avoids
making frequent full-validation passes a batch-16 bottleneck. Benchmark
trials disable evaluation; verify the validation path before a long run.

LoRA defaults: rank 16, alpha 32, dropout 0, no bias training, all seven
Qwen projection modules (`q/k/v/o_proj`, `gate/up/down_proj`). The SFT
weights, including SID embeddings and the output head, are frozen in
BF16. Only FP32 adapter parameters receive AdamW updates. There is no
quantization. LR is 1e-5; beta is 0.001; generation count is 16.

The data mixture, constrained beam sampling and ranking rewards follow
`RL_FULL.md`. **The LoRA reference is fixed SFT**, obtained by disabling
adapters; it is not periodically synchronized. This saves a separate
reference copy and follows the existing trainer's PEFT path. Full-parameter
RL keeps its synchronized reference. This distinction is recorded in
`run_config.json` and must be stated when comparing the baselines.

Outputs:

- `${OUTPUT_DIR}_tuning/results.json`: timing, memory, commands and logs for each trial.
- `${OUTPUT_DIR}_tuning/selected.json`: selected batch and full training command.
- `${OUTPUT_DIR}/run_config.json`: SFT path, adapter configuration, data counts and effective batch.
- `${OUTPUT_DIR}/performance.json`: memory peaks and training throughput (first update excluded).
- `${OUTPUT_DIR}/final_checkpoint`: adapter weights and tokenizer; loading also requires the original SFT.
- `${OUTPUT_DIR}/final_merged`: standalone FP32 merged policy for `evaluate.py` / `evaluate.sh`.

The SFT checkpoint is never overwritten. Copy it along with adapter-only
checkpoints when moving to HPC, or use `final_merged`. Merging uses FP32
to retain small adapter updates; evaluators that load BF16 still round
the merged weights to BF16. For exact adapter inference, load the SFT
with `PeftModel.from_pretrained(sft_model, adapter_path)` instead.
The cloud launcher
uses cloud paths; HPC can invoke `rl_full.py --lora` directly with one GPU
and the batch/accumulation found by benchmarking that GPU. These scripts
are reusable experiment code; machine logs and checkpoints belong under
ignored `outputs/` locally or the remote data disk.

Checks: `python -m unittest tests.test_rl_full tests.test_rl_lora`.

## E2 independent sampling

Use the measured microbatch to bypass benchmarking. For a second training
stage starting at an existing LoRA policy, keep its original SFT as the
frozen reference and initialize only the adapter weights. The optimizer
and schedule start fresh. Choose a new output directory for each run.

```bash
MODEL_PATH="$SFT" OUTPUT_DIR="$NEW_OUTPUT" MICRO_BATCH_SIZE=128 LEARNING_RATE=5e-5 \
  bash rl_lora_cloud_a100.sh --sampling e2 --init-adapter "$PREVIOUS_RUN/final_checkpoint"
```

Omit `--init-adapter` to compare E2 and beam from the same SFT initialization.
E2 draws 16 independent constrained completions per prompt at temperature 1
with no top-k or top-p truncation. It retains repeats, stably sorts within
each group by summed full-vocabulary log probabilities through the first EOS,
then applies the existing hit and rank rewards. No importance weighting is
used. `categorical_diversity` measures the unique fraction. A group with all
16 answers correct counts as a hit but has zero advantage signal.

References: [PEFT LoRA configuration](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/lora),
[adapter checkpoint format and merging](https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/checkpoint),
[TRL reference synchronization and PEFT](https://github.com/huggingface/trl/issues/3108).

## Hierarchical SID rollouts on two independent A100s

With the same Industrial SFT checkpoint as the LoRA Beam and E2 runs,
start each command in its own session. Set `MODEL_PATH` to the checkpoint
and optionally set `BEAM_BASELINE` to the directory containing the baseline
Beam-50 predictions.json. The launcher defaults to the latest SFT run under
`CLOUD_ROOT` when no checkpoint is specified.

```bash
CUDA_VISIBLE_DEVICES=0 bash rl_sid_experiment.sh exp3
CUDA_VISIBLE_DEVICES=1 bash rl_sid_experiment.sh exp4
```

Both use a width of 16. The first step draws 32 legal first tokens without
replacement and keeps the 16 highest scores. Subsequent selections use all
legal children of the surviving paths. They are deterministic given the
first step, unlike the original stochastic Beam at every step.

* Exp-3 keeps the best 12 second-level paths and reserves four more for
  distinct, previously unrepresented first tokens. At the third step, each
  reserved path keeps its best child and the first 12 paths compete for 12 slots.
* Exp-4 greedily selects each path after subtracting 0.2 per selected sibling
  sharing its first token and, at depth three, another 0.1 per selected sibling
  sharing both tokens. Counts reset at each step.

The selectors never receive the target. Final ranking uses unpenalized
full-vocabulary log probabilities summed through newline and EOS. Training
uses LoRA rank 16, alpha 32, LR 5e-5, batch 128, accumulation 8 and two epochs.
The launcher records logs under `runs`, exports the merged model, evaluates
deterministic Beam-50 and checks the 4,533 Industrial test rows. The optional
comparison pairs rows by test order and checks input and target equality.
