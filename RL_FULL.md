# Single-A100 full-data RL

Run `bash rl_cloud_a100.sh` from the project root after SFT. The launcher
loads the latest SFT `final_checkpoint` from the persistent data disk.
Override `MODEL_PATH`, `OUTPUT_DIR`, `PYTHON_BIN`, or `CLOUD_ROOT` as needed.

`rl_full.py` uses the repository's `ReReTrainer`, constrained beam sampling,
and the original sum of exact-match and normalized ranking rewards. It
updates all parameters, without LoRA. The original `rl.py`, `rl.sh`, SFT
code and HPC configuration are unchanged.

The full preset uses two epochs, 16 candidates, learning rate 1e-5, beta
0.001, BF16 forward/backward, FP32 optimizer parameters and gradient
checkpointing. One-GPU batches of 16 with 64 accumulation steps preserve
the original eight-GPU launcher's effective batch: 1,024 completions, or
64 prompts, per optimizer update. The reference is mixed with the policy
every 512 optimizer steps using TRL 0.24's 0.6 mixing coefficient.

All three datasets use `sample=-1`: SID-history recommendation, item
title/description-to-SID alignment, and title-history recommendation. The
last task's original 10,000-row cap is removed in this entry point. Labels
are passed with each row, so repeated histories with different next-item
labels cannot overwrite one another through a shared history dictionary.
Dataset counts, settings and model details are saved in `run_config.json`.

Evaluation uses the complete validation set at approximately 10% step
intervals. It does not use the test set during training. Checkpoint
retention is reduced to two to fit the cloud data disk. The final policy
and tokenizer are saved under `final_checkpoint`; the SFT input is never
overwritten. Logs include both reward components, signal-group fraction,
KL, loss and gradient norm. Invalid generated SIDs abort training.

Run the reward checks with `python -m unittest tests.test_rl_full`.
For a temporary GPU smoke test, use `rl_full.py` with `--sample 8
--max-steps 2 --gradient-accumulation-steps 2 --no-eval --no-save` and a
separate temporary output directory. The full launcher always defaults
to every dataset row and two epochs.

As in the original implementation, policy checkpoints do not store a
separate synchronized reference-model state. This entry point therefore
does not advertise exact resume across reference synchronization events.
