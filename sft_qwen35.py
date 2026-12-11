"""Text-backbone full-parameter SFT and a measured preflight for Qwen3.5."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from safetensors import safe_open
from torch.utils.data import ConcatDataset
from transformers import (
    AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
    Qwen3_5ForCausalLM, Qwen3_5TextConfig, Trainer, TrainerCallback,
    TrainingArguments, set_seed,
)
from transformers.utils.logging import disable_progress_bar

from data import SidSFTDataset, SidItemFeatDataset, FusionSeqRecDataset


class Measurements(TrainerCallback):
    def __init__(self):
        self.seconds = []
        self.logs = []

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.seconds.append(time.perf_counter() - self.started)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'loss' in logs:
            for key in ('loss', 'grad_norm'):
                if key in logs and not math.isfinite(logs[key]):
                    raise RuntimeError(f'Non-finite {key}: {logs[key]}')
            self.logs.append(dict(logs))


class TextSFTTrainer(Trainer):
    def _save(self, output_dir=None, state_dict=None):
        # Loading a multimodal checkpoint uses a key conversion. Reversing
        # that conversion corrupts a newly saved text-only checkpoint in 5.2.
        folder = Path(output_dir or self.args.output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(
            folder, state_dict=state_dict, save_original_format=False,
        )
        if self.processing_class is not None:
            self.processing_class.save_pretrained(folder)
        torch.save(self.args, folder / 'training_args.bin')


def measured(function):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, {
        'seconds': time.perf_counter() - start,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
    }


def main():
    disable_progress_bar()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--category', default='Industrial_and_Scientific')
    parser.add_argument('--micro-batch-size', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--num-epochs', type=float, default=10)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--cutoff-len', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--probe-steps', type=int, default=4)
    parser.add_argument('--probe-batch-size', type=int, default=8)
    parser.add_argument('--probe-sample', type=int, default=32)
    args = parser.parse_args()
    effective_batch = args.probe_batch_size if args.probe else args.batch_size
    if args.micro_batch_size < 1 or effective_batch % args.micro_batch_size:
        parser.error('Effective batch must be divisible by micro batch size.')
    if args.probe and (args.probe_steps < 2 or args.probe_sample < effective_batch):
        parser.error('Probe needs multiple updates and enough real rows.')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This entry point requires a BF16 CUDA GPU.')
    output = Path(args.output_dir).resolve()
    model_path = Path(args.model).resolve()
    if model_path == output or model_path in output.parents or output in model_path.parents:
        raise ValueError('Model input and output must be separate.')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output is not empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    model_config = json.loads((model_path / 'config.json').read_text())
    text_config = Qwen3_5TextConfig(**model_config.get('text_config', model_config))
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        model_path, config=text_config, dtype=torch.bfloat16,
        local_files_only=True, output_loading_info=True,
        key_mapping={r'^model\.language_model\.': 'model.'},
    )
    # All text weights must be loaded. Vision/MTP weights are intentionally unused.
    missing = [k for k in loading.get('missing_keys', []) if k != 'lm_head.weight']
    unexpected = [k for k in loading.get('unexpected_keys', [])
                  if not k.startswith(('model.visual.', 'visual.', 'mtp.'))]
    if missing or unexpected or loading.get('mismatched_keys'):
        raise RuntimeError(f'Checkpoint mapping failed: {loading}')
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    index_path = Path(f'data/Amazon/index/{args.category}.index.json')
    item_path = Path(f'data/Amazon/index/{args.category}.item.json')
    indices = json.loads(index_path.read_text())
    sid_tokens = sorted({token for tokens in indices.values() for token in tokens})
    added = tokenizer.add_tokens(sid_tokens)
    if added:
        model.resize_token_embeddings(len(tokenizer))
    assert model.get_input_embeddings().weight.shape[0] == len(tokenizer)
    assert all(p.requires_grad for p in model.parameters())
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    # Track an actual backbone matrix and SID rows, not only a logged step count.
    tracked_key = next(k for k in model.state_dict() if k.endswith('in_proj_qkv.weight'))
    before = model.state_dict()[tracked_key].detach().cpu().clone() if args.probe else None
    sid_start = len(tokenizer) - added
    sid_before = model.get_input_embeddings().weight[sid_start:].detach().cpu().clone() if args.probe and added else None
    category = {'Industrial_and_Scientific': 'industrial and scientific items',
                'Office_Products': 'office products'}[args.category]
    sample = args.probe_sample if args.probe else -1
    shared = dict(tokenizer=tokenizer, max_len=args.cutoff_len, sample=sample,
                  seed=args.seed, category=category)
    train_file = f'data/Amazon/train/{args.category}_5_2016-10-2018-11.csv'
    valid_file = f'data/Amazon/valid/{args.category}_5_2016-10-2018-11.csv'
    sources = [
        SidSFTDataset(train_file=train_file, **shared),
        SidItemFeatDataset(item_file=str(item_path), index_file=str(index_path), **shared),
        FusionSeqRecDataset(train_file=train_file, item_file=str(item_path),
                            index_file=str(index_path), **shared),
    ]
    training = ConcatDataset(sources)
    validation = SidSFTDataset(train_file=valid_file, **shared)
    if any(not any(v != -100 for v in training[i]['labels']) for i in range(len(training))):
        raise ValueError('Found a training example without supervised labels.')
    measurements = Measurements()
    settings = TrainingArguments(
        output_dir=str(output), per_device_train_batch_size=args.micro_batch_size,
        per_device_eval_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=effective_batch // args.micro_batch_size,
        num_train_epochs=args.num_epochs, max_steps=args.probe_steps if args.probe else -1,
        learning_rate=args.learning_rate, warmup_steps=20, bf16=True, fp16=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        optim='adamw_torch', logging_steps=1, report_to='none',
        eval_strategy='no' if args.probe else 'steps', eval_steps=0.05,
        save_strategy='no' if args.probe else 'steps', save_steps=0.05,
        save_total_limit=1, load_best_model_at_end=not args.probe,
        seed=args.seed, data_seed=args.seed,
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer, padding='max_length' if args.probe else True,
        max_length=args.cutoff_len if args.probe else None,
        pad_to_multiple_of=8, return_tensors='pt',
    )
    trainer = TextSFTTrainer(
        model=model, args=settings, train_dataset=training, eval_dataset=validation,
        data_collator=collator, processing_class=tokenizer,
        callbacks=[measurements] + ([] if args.probe else [EarlyStoppingCallback(early_stopping_patience=3)]),
    )
    manifest = {**vars(args), 'effective_batch': effective_batch,
                'gradient_accumulation_steps': settings.gradient_accumulation_steps,
                'train_rows': len(training), 'eval_rows': len(validation),
                'parameters': sum(p.numel() for p in model.parameters()),
                'added_sid_tokens': added, 'torch': torch.__version__,
                'linear_attention_kernel': model.model.layers[0].linear_attn.chunk_gated_delta_rule.__module__,
                'causal_conv1d_kernel_available': model.model.layers[0].linear_attn.causal_conv1d_fn is not None,
                'gpu': torch.cuda.get_device_name(0)}
    (output / 'run_config.json').write_text(json.dumps(manifest, indent=2))
    print('SFT_CONFIG', json.dumps(manifest), flush=True)
    _, training_metrics = measured(trainer.train)
    if not args.probe:
        trainer.save_model(output / 'final_checkpoint')
        tokenizer.save_pretrained(output / 'final_checkpoint')
        return
    evaluation, eval_metrics = measured(trainer.evaluate)
    if not math.isfinite(evaluation['eval_loss']):
        raise RuntimeError('Evaluation loss is not finite.')
    after = model.state_dict()[tracked_key].detach().cpu()
    backbone_change = (after.float() - before.float()).abs().max().item()
    assert backbone_change > 0, 'Backbone optimizer updates were not effective.'
    sid_change = None
    if sid_before is not None:
        sid_after = model.get_input_embeddings().weight[sid_start:].detach().cpu()
        sid_change = (sid_after.float() - sid_before.float()).abs().max().item()
        assert sid_change > 0, 'New SID embeddings did not update.'
    final = output / 'final_checkpoint'
    def save():
        trainer.save_model(final)
        tokenizer.save_pretrained(final)
        trainer.state.save_to_json(str(final / 'trainer_state.json'))
        torch.save(trainer.optimizer.state_dict(), final / 'optimizer.pt')
        torch.save(trainer.lr_scheduler.state_dict(), final / 'scheduler.pt')
    _, save_metrics = measured(save)
    report = {
        'training': training_metrics, 'evaluation': {**evaluation, **eval_metrics},
        'save': save_metrics, 'optimizer_step_seconds': measurements.seconds,
        'steady_step_seconds': sum(measurements.seconds[-2:]) / len(measurements.seconds[-2:]),
        'optimizer_steps': trainer.state.global_step, 'training_logs': measurements.logs,
        'backbone_max_change': backbone_change, 'sid_max_change': sid_change,
        'saved_backbone_verified': False, 'checkpoint_reloaded': False, 'config': manifest,
        'note': 'Probe pads real data to cutoff_len. Its effective batch is smaller than the full run.',
    }
    (output / 'probe_measurements.json').write_text(json.dumps(report, indent=2))
    with safe_open(final / 'model.safetensors', framework='pt', device='cpu') as f:
        assert torch.equal(f.get_tensor(tracked_key), after)
    reloaded, info = Qwen3_5ForCausalLM.from_pretrained(
        final, dtype=torch.bfloat16, device_map='cpu',
        local_files_only=True, output_loading_info=True,
    )
    assert not info.get('missing_keys') and not info.get('unexpected_keys'), info
    assert torch.equal(reloaded.state_dict()[tracked_key].cpu(), after)
    del reloaded
    report.update(saved_backbone_verified=True, checkpoint_reloaded=True)
    (output / 'probe_report.json').write_text(json.dumps(report, indent=2))
    print('QWEN35_SFT_PROBE_VERIFIED', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
