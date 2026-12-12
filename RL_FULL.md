# Single-A100 RL with the author's default data mixture

Run `bash rl_cloud_a100.sh` from the project root after SFT. The launcher
loads the latest SFT `final_checkpoint` from the persistent data disk.
Override `MODEL_PATH`, `OUTPUT_DIR`, `PYTHON_BIN`, or `CLOUD_ROOT` as needed.

For the SFT + LoRA RL baseline with measured microbatch tuning, see
`RL_LORA.md` and `rl_lora_cloud_a100.sh`. Full-parameter mode remains the
default in this entry point and in `rl_cloud_a100.sh`.

`rl_full.py` uses the repository's `ReReTrainer`, constrained beam sampling,
and the original sum of exact-match and normalized ranking rewards. It
updates all parameters, without LoRA. The original `rl.py`, `rl.sh`, SFT
code and HPC configuration are unchanged.

The preset uses two epochs, 16 candidates, learning rate 1e-5, beta
0.001, BF16 forward/backward, FP32 optimizer parameters and gradient
checkpointing. One-GPU batches of 16 with 64 accumulation steps preserve
the original eight-GPU launcher's effective batch: 1,024 completions, or
64 prompts, per optimizer update. The reference is mixed with the policy
every 512 optimizer steps using TRL 0.24's 0.6 mixing coefficient.

With `sample=-1`, SID-history recommendation and item title/description
alignment use all rows, while title-history recommendation samples 10,000
rows, matching the published `rl.py`. The title-history sample uses the
dataset's original seed 0; training/shuffling still use seed 42. This is
the author's code default, not a claim that the paper explicitly specifies
all task sampling ratios. Labels are passed with each row, so repeated
histories with different next-item labels cannot overwrite one another
through a shared history dictionary. Dataset counts, sample seed, settings
and model details are saved in `run_config.json`.

Evaluation uses the complete validation set at approximately 10% step
intervals. It does not use the test set during training. Checkpoint
retention is reduced to two to fit the cloud data disk. The final policy
and tokenizer are saved under `final_checkpoint`; the SFT input is never
overwritten. Logs include both reward components, signal-group fraction,
KL, loss and gradient norm. Invalid generated SIDs abort training.

Run the reward checks with `python -m unittest tests.test_rl_full`.
For a temporary GPU smoke test, use `rl_full.py` with `--sample 8
--max-steps 2 --gradient-accumulation-steps 2 --no-eval --no-save` and a
separate temporary output directory. The launcher defaults to the author's
data mixture and two epochs. The earlier all-title-history run was an
extension experiment and should not be mixed with this default preset.

As in the original implementation, policy checkpoints do not store a
separate synchronized reference-model state. This entry point therefore
does not advertise exact resume across reference synchronization events.
