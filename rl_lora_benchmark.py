"""Measure LoRA RL microbatches on one GPU, optionally train the fastest safe one."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def choose_batch(results, memory_fraction):
    safe = [row for row in results if row.get('returncode') == 0
            and row.get('completions_per_second', 0) > 0
            and row['peak_reserved_gib'] <= row['gpu_total_gib'] * memory_fraction]
    if not safe:
        raise RuntimeError('No measured microbatch fits the memory budget; inspect benchmark logs.')
    return max(safe, key=lambda row: row['completions_per_second'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-dir', required=True, help='New directory for benchmark logs/results.')
    parser.add_argument('--train-output', help='If set, start full training after tuning, in this separate directory.')
    parser.add_argument('--category', default='Industrial_and_Scientific')
    parser.add_argument('--batches', type=int, nargs='+', default=[16, 32, 64, 128, 256, 512])
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--memory-fraction', type=float, default=0.9)
    parser.add_argument('--effective-batch', type=int, default=1024)
    parser.add_argument('--num-generations', type=int, default=16)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    args = parser.parse_args()
    if args.steps < 2 or not 0 < args.memory_fraction < 1 or args.num_generations < 2:
        parser.error('Need at least 2 steps, num-generations >= 2, and memory-fraction in (0,1).')
    if not args.batches or any(b < args.num_generations or b % args.num_generations
                               or args.effective_batch % b for b in args.batches):
        parser.error('Batches must be multiples of num-generations and divide effective-batch.')
    project = Path(__file__).resolve().parent
    output = Path(args.output_dir).resolve()
    if args.train_output:
        train_output = Path(args.train_output).resolve()
        if output == train_output or output in train_output.parents or train_output in output.parents:
            parser.error('Training and benchmark directories must be separate.')
        if train_output.exists() and any(train_output.iterdir()):
            parser.error('Training output must be empty.')
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled')
    common = [sys.executable, '-u', str(project / 'rl_full.py'), '--lora',
              '--model', str(Path(args.model).resolve()), '--category', args.category,
              '--lora-r', str(args.lora_r), '--lora-alpha', str(args.lora_alpha),
              '--learning-rate', str(args.learning_rate), '--num-generations', str(args.num_generations)]
    results = []
    for batch in sorted(set(args.batches)):
        run = output / f'batch_{batch}'
        log_path = output / f'batch_{batch}.log'
        command = [*common, '--output-dir', str(run), '--train-batch-size', str(batch),
                   '--eval-batch-size', str(args.num_generations), '--gradient-accumulation-steps', '2',
                   '--max-steps', str(args.steps), '--sample', '-1', '--benchmark']
        print('BENCHMARK_START', batch, str(log_path), flush=True)
        start = time.monotonic()
        with log_path.open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT)
        row = {'batch': batch, 'returncode': result.returncode, 'command': command,
               'wall_seconds': time.monotonic() - start, 'log': str(log_path)}
        if result.returncode == 0:
            row.update(json.loads((run / 'performance.json').read_text()))
        else:
            log_text = log_path.read_text(errors='replace').lower()
            if 'out of memory' not in log_text:
                raise RuntimeError(f'Benchmark failed for a reason other than OOM: {log_path}')
            row['oom'] = True
        results.append(row)
        (output / 'results.json').write_text(json.dumps(results, indent=2))
        print('BENCHMARK_RESULT', json.dumps(row), flush=True)
        # Larger batches are not useful after an OOM on this same workload.
        if row.get('oom'):
            break
    selected = choose_batch(results, args.memory_fraction)
    batch = selected['batch']
    command = [*common, '--output-dir', str(train_output) if args.train_output else 'SET_TRAIN_OUTPUT',
               '--train-batch-size', str(batch), '--eval-batch-size', str(batch),
               '--gradient-accumulation-steps', str(args.effective_batch // batch),
               '--num-epochs', '2', '--sample', '-1', '--beta', '0.001']
    selection = {'micro_batch': batch, 'eval_micro_batch': batch,
                 'gradient_accumulation_steps': args.effective_batch // batch,
                 'effective_completion_batch': args.effective_batch,
                 'effective_prompt_batch': args.effective_batch // args.num_generations,
                 'memory_fraction_limit': args.memory_fraction, 'measurement': selected,
                 'train_command': command}
    (output / 'selected.json').write_text(json.dumps(selection, indent=2))
    print('SELECTED_LORA_BATCH', json.dumps(selection), flush=True)
    if args.train_output:
        subprocess.run(command, cwd=project, env=env, check=True)


if __name__ == '__main__':
    main()
