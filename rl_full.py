"""Single-GPU full-parameter or LoRA RL with the author's data mixture."""
import argparse
from collections import Counter
import json
from importlib.metadata import version
import math
import os
from pathlib import Path
import time


def clean_sid(value):
    return value.strip(' \r\n\t"')


def rank_sampled_sequences(sequences, logits, prompt_length, eos_id, group_size):
    """Sort each intact group by full-vocabulary log P(completion), including first EOS."""
    import torch

    tokens = sequences[:, prompt_length:]
    if len(sequences) % group_size or not logits or len(logits) != tokens.size(1):
        raise ValueError('Expected complete groups with one raw logit tensor per generation step.')
    scores = torch.zeros(len(tokens), dtype=torch.float32, device=tokens.device)
    active = torch.ones_like(scores, dtype=torch.bool)
    for ids, raw in zip(tokens.unbind(1), logits):
        # Sampling masks illegal SID continuations. Ranking, like beam evaluation,
        # uses log_softmax BEFORE that mask, without length normalization.
        logp = raw.float().log_softmax(-1).gather(1, ids[:, None]).squeeze(1)
        scores += logp.masked_fill(~active, 0)
        active = active & ids.ne(eos_id)
    if not torch.isfinite(scores).all():
        raise ValueError('Nonfinite E2 completion score.')
    scores = scores.view(-1, group_size)
    order = scores.argsort(dim=1, descending=True, stable=True)
    offsets = torch.arange(len(scores), device=order.device)[:, None] * group_size
    return sequences.index_select(0, (order + offsets).flatten()), scores, order


def ranking_components(completions, targets, group_size):
    """Return rl.py's exact-match reward and normalized rank penalties."""
    if group_size < 2 or len(completions) != len(targets) or not completions:
        raise ValueError("Expected nonempty, aligned candidate/target groups.")
    if len(completions) % group_size:
        raise ValueError("A candidate group is incomplete.")
    weights = [1 / math.log2(i + 2) for i in range(group_size)]
    normalizer = sum(weights)
    exact, ranking = [], []
    for start in range(0, len(completions), group_size):
        truths = [clean_sid(t) for t in targets[start:start + group_size]]
        if len(set(truths)) != 1:
            raise ValueError("Candidates in one group must share their row target.")
        candidates = [clean_sid(c) for c in completions[start:start + group_size]]
        hits = [c == truths[0] for c in candidates]
        exact.extend(float(hit) for hit in hits)
        ranking.extend(0.0 if hit or not any(hits) else -weights[i] / normalizer
                       for i, hit in enumerate(hits))
    return exact, ranking


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--category', default='Industrial_and_Scientific')
    parser.add_argument('--train-batch-size', type=int, default=16)
    parser.add_argument('--eval-batch-size', type=int, default=16)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=64)
    parser.add_argument('--num-generations', type=int, default=16)
    parser.add_argument('--num-epochs', type=float, default=2)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--beta', type=float, default=1e-3)
    parser.add_argument('--eval-steps', type=float, default=0.0999)
    parser.add_argument('--save-total-limit', type=int, default=2)
    parser.add_argument('--max-prompt-length', type=int, default=512)
    parser.add_argument('--max-completion-length', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sample', type=int, default=-1,
                        help='-1 follows rl.py: full SID/alignment data and 10000 title-history rows.')
    parser.add_argument('--max-steps', type=int, default=-1)
    parser.add_argument('--no-eval', action='store_true')
    parser.add_argument('--no-save', action='store_true')
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--init-adapter', help='Warm start LoRA from a saved adapter, with a new optimizer.')
    parser.add_argument('--sampling', choices=['beam', 'e2', 'exp3', 'exp4'], default='beam',
                        help='E2 independent draws, Exp-3 reserved branches, Exp-4 prefix penalties.')
    parser.add_argument('--explore-slots', type=int, default=4)
    parser.add_argument('--prefix-penalty', type=float, default=0.2)
    parser.add_argument('--pair-penalty', type=float, default=0.1)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--lora-dropout', type=float, default=0.0)
    parser.add_argument('--benchmark', action='store_true',
                        help='Measure training only; skip evaluation and all model/state saves.')
    args = parser.parse_args(argv)
    if args.init_adapter and not args.lora:
        parser.error('--init-adapter requires --lora.')
    if args.sampling == 'exp3' and not 0 < args.explore_slots < args.num_generations:
        parser.error('Reserve at least one branch and leave at least one exploitation slot.')
    if args.sampling == 'exp4' and any(not math.isfinite(x) or x < 0
                                       for x in (args.prefix_penalty, args.pair_penalty)):
        parser.error('Prefix penalties must be finite and nonnegative.')
    if args.num_generations < 2 or any(b < args.num_generations or b % args.num_generations
                                      for b in (args.train_batch_size, args.eval_batch_size)):
        parser.error('Each batch must be a positive multiple of num-generations.')
    if args.gradient_accumulation_steps < 1 or args.sample == 0 or args.sample < -1:
        parser.error('Invalid accumulation or sample value.')
    if args.save_total_limit < 1 or args.num_epochs <= 0 or args.learning_rate <= 0 or args.beta < 0:
        parser.error('Invalid training settings.')
    if args.lora_r < 1 or args.lora_alpha < 1 or not 0 <= args.lora_dropout < 1:
        parser.error('Invalid LoRA settings.')
    if args.benchmark:
        if args.max_steps < 2:
            parser.error('Benchmark requires --max-steps >= 2 (first step is warmup).')
        args.no_eval = args.no_save = True
    return args


def main():
    args = parse_args()
    os.chdir(Path(__file__).resolve().parent)
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

    import npu_support  # noqa: F401
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig
    from data import SidDataset, RLTitle2SidDataset, RLSeqTitle2SidDataset
    from minionerec_trainer import ReReTrainer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one CUDA GPU for this entry point.')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This preset requires native BF16 support.')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('Use rl.py for multi-process experiments.')
    set_seed(args.seed)
    model_path = Path(args.model).resolve()
    output = Path(args.output_dir).resolve()
    if model_path == output or model_path in output.parents or output in model_path.parents:
        raise ValueError('RL output must be separate from the SFT input.')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    category = args.category
    train_file = f'data/Amazon/train/{category}_5_2016-10-2018-11.csv'
    valid_file = f'data/Amazon/valid/{category}_5_2016-10-2018-11.csv'
    info_file = f'data/Amazon/info/{category}_5_2016-10-2018-11.txt'
    item_file = f'data/Amazon/index/{category}.item.json'
    index_file = f'data/Amazon/index/{category}.index.json'
    category_text = {'Industrial_and_Scientific': 'industrial and scientific items',
                     'Office_Products': 'office products'}[category]
    catalog = {line.split('\t')[0].strip() for line in Path(info_file).read_text().splitlines()}
    title_history_sample = args.sample if args.sample > 0 else 10000
    # rl.py leaves this dataset's seed at its default (0), including the
    # pandas random_state used to select the original 10,000-row subset.
    title_history_seed = args.seed if args.sample > 0 else 0
    sources = [
        SidDataset(train_file, category=category_text, sample=args.sample, seed=args.seed),
        RLTitle2SidDataset(item_file, index_file, category=category_text, sample=args.sample, seed=args.seed),
        RLSeqTitle2SidDataset(train_file, category=category_text,
                             sample=title_history_sample, seed=title_history_seed),
    ]
    validation = SidDataset(valid_file, category=category_text, sample=args.sample, seed=args.seed)

    def rows(source):
        for row in source:
            if clean_sid(row['completion']) not in catalog:
                raise ValueError('A dataset target is absent from the SID catalog.')
            # Labels travel with their row, avoiding overwritten history/target
            # dictionaries when identical histories have different next items.
            yield {'prompt': row['prompt'], 'target': row['completion']}

    train_dataset = Dataset.from_list([row for source in sources for row in rows(source)]).shuffle(seed=args.seed)
    eval_dataset = Dataset.from_list(list(rows(validation)))
    counts = {type(source).__name__: len(source) for source in sources}
    counts['total_train'] = len(train_dataset)
    counts['validation'] = len(eval_dataset)
    print('DATASET_COUNTS', json.dumps(counts), flush=True)

    class FullTrainer(ReReTrainer):
        def _generate_independent(self, model, prompt_ids, prompt_mask):
            if args.sampling in ('exp3', 'exp4'):
                from sid_beam import SIDBeam
                if not hasattr(self, 'sid_beam'):
                    self.sid_beam = SIDBeam(self.processing_class, catalog, args, prompt_ids.device)
                g = self.num_generations
                generated, scores = self.sid_beam.generate(model, prompt_ids[::g], prompt_mask[::g])
                if not getattr(self, '_logged_sid_beam', False):
                    print('SID_BEAM_FIRST_GROUP', json.dumps({
                        'sampler': args.sampling, 'logp': scores[0].tolist(),
                        'paths': generated[:g, prompt_ids.size(1):].tolist()}), flush=True)
                    self._logged_sid_beam = True
                return generated
            # The sampler already repeats each prompt G times. Keep all draws, including duplicates.
            generated = model.generate(
                prompt_ids, attention_mask=prompt_mask, generation_config=self.generation_config,
                logits_processor=self.logits_processor, use_model_defaults=False,
                num_beams=1, num_return_sequences=1, do_sample=True, temperature=1.0,
                top_k=0, top_p=1.0, return_dict_in_generate=True, output_logits=True,
            )
            ranked, scores, order = rank_sampled_sequences(
                generated.sequences, generated.logits, prompt_ids.size(1),
                self.processing_class.eos_token_id, self.num_generations)
            if not getattr(self, '_logged_e2', False):
                print('E2_FIRST_GROUP', json.dumps({'logp': scores[0].tolist(),
                                                    'order': order[0].tolist()}), flush=True)
                self._logged_e2 = True
            return ranked

        def _set_signature_columns_if_needed(self):
            self._signature_columns = ['prompt', 'target']

        def _prepare_inputs(self, inputs):
            if args.sampling != 'beam':
                g = self.num_generations
                if len(inputs) % g or any(row != inputs[i - i % g] for i, row in enumerate(inputs)):
                    raise ValueError('Rollouts require contiguous groups for a single prompt and target.')
            was_training = self.model.training
            checkpointing = self.model.is_gradient_checkpointing
            self.model.eval()
            if checkpointing:
                self.model.gradient_checkpointing_disable()
            self.model.config.use_cache = True
            try:
                return super()._prepare_inputs(inputs)
            finally:
                self.model.config.use_cache = False
                if checkpointing:
                    self.model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={'use_reentrant': False})
                self.model.train(was_training)

    class PerformanceCallback(TrainerCallback):
        def __init__(self):
            self.started = None
            self.measured_steps = 0
            self.seconds = 0.0

        def on_train_begin(self, args, state, control, **kwargs):
            torch.cuda.reset_peak_memory_stats()

        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.started = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            # Exclude optimizer initialization / first-generation warmup.
            if state.global_step > 1:
                self.seconds += time.perf_counter() - self.started
                self.measured_steps += 1

        def summary(self):
            completions = self.measured_steps * args.train_batch_size * args.gradient_accumulation_steps
            return {
                'measured_optimizer_steps': self.measured_steps,
                'measured_train_seconds': self.seconds,
                'completions_per_second': completions / self.seconds if self.seconds else None,
                'prompts_per_second': completions / args.num_generations / self.seconds if self.seconds else None,
                'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                'gpu_total_gib': torch.cuda.get_device_properties(0).total_memory / 2**30,
            }

    trainer = None
    telemetry = Counter()

    def rule_reward(prompts, completions, target, **kwargs):
        cleaned = [clean_sid(c) for c in completions]
        if any(c not in catalog for c in cleaned):
            raise RuntimeError('Constrained generation produced an invalid SID.')
        exact, _ = ranking_components(cleaned, target, args.num_generations)
        groups = len(exact) // args.num_generations
        g = args.num_generations
        if args.sampling in ('exp3', 'exp4'):
            for start in range(0, len(cleaned), g):
                group = cleaned[start:start + g]
                if len(set(group)) != g:
                    raise RuntimeError('Duplicate SID in hierarchical beam group.')
                goal = clean_sid(target[start]).split('>')
                parts = [sid.split('>') for sid in group]
                for level in (1, 2):
                    prefixes = {tuple(sid[:level]) for sid in parts}
                    gt = tuple(goal[:level])
                    trainer._metrics[f'unique_prefix_{level}'].append(len(prefixes))
                    trainer._metrics[f'gt_prefix_{level}'].append(float(gt in prefixes))
        counts = [int(sum(exact[i:i + g])) for i in range(0, len(exact), g)]
        hits = sum(k > 0 for k in counts)
        signal = sum(0 < k < g for k in counts)
        telemetry['signal_groups'] += signal
        telemetry.update(f'hits_{k}' for k in counts)
        telemetry['groups'] += groups
        telemetry['hit_groups'] += hits
        telemetry['candidates'] += len(cleaned)
        if trainer is not None:
            trainer._metrics['signal_group_fraction'].append(signal / groups)
            trainer._metrics['hit_group_fraction'].append(hits / groups)
        return exact

    def ndcg_rule_reward(prompts, completions, target, **kwargs):
        return ranking_components(completions, target, args.num_generations)[1]

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left', local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    # Full RL keeps FP32 parameters. LoRA freezes the BF16 SFT base and
    # PEFT promotes trainable adapter weights to FP32 for optimizer updates.
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16 if args.lora else torch.float32,
        local_files_only=True)
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    peft_config = None
    adapter_sha256 = None
    if args.lora:
        from peft import LoraConfig
        peft_config = LoraConfig(
            task_type='CAUSAL_LM', r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, bias='none',
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                            'gate_proj', 'up_proj', 'down_proj'],
        )
        if args.init_adapter:
            import hashlib
            from peft import PeftModel
            adapter = Path(args.init_adapter).resolve()
            saved = LoraConfig.from_pretrained(str(adapter), local_files_only=True)
            if Path(saved.base_model_name_or_path).resolve() != model_path:
                raise ValueError('Adapter and --model must refer to the same SFT checkpoint.')
            for field in ('r', 'lora_alpha', 'lora_dropout', 'target_modules', 'bias'):
                if getattr(saved, field) != getattr(peft_config, field):
                    raise ValueError(f'LoRA adapter mismatch: {field}')
            adapter_sha256 = hashlib.sha256((adapter / 'adapter_model.safetensors').read_bytes()).hexdigest()
            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True, local_files_only=True)
    settings = GRPOConfig(
        output_dir=str(output), seed=args.seed, data_seed=args.seed,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations, num_train_epochs=args.num_epochs,
        max_steps=args.max_steps, max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate, beta=args.beta, temperature=1.0,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        optim='adamw_torch' if args.lora else 'paged_adamw_32bit', weight_decay=0.0, max_grad_norm=0.3,
        warmup_ratio=0.03, lr_scheduler_type='cosine',
        eval_strategy='no' if args.no_eval else 'steps', eval_steps=args.eval_steps,
        save_strategy='no' if args.no_save else 'steps', save_steps=0.1,
        save_total_limit=args.save_total_limit, logging_steps=1, report_to='none',
        remove_unused_columns=False, use_vllm=False, sync_ref_model=not args.lora,
        ref_model_sync_steps=512, ref_model_mixup_alpha=0.6, loss_type='grpo',
    )
    trainer = FullTrainer(
        model=model, base_model=str(model_path), args=settings,
        reward_funcs=[rule_reward, ndcg_rule_reward],
        train_dataset=train_dataset, eval_dataset=eval_dataset,
        processing_class=tokenizer, info_file=info_file,
        beam_search=args.sampling == 'beam', test_during_training=False,
        add_gt=False, dynamic_sampling=False, dapo=False, gspo=False,
        peft_config=None if args.init_adapter else peft_config,
    )
    if args.lora:
        trainable = [name for name, p in trainer.model.named_parameters() if p.requires_grad]
        if not trainable or any('lora_' not in name for name in trainable):
            raise RuntimeError('LoRA baseline must train only adapter parameters.')
        if trainer.ref_model is not None:
            raise RuntimeError('LoRA reference must use the frozen SFT base with adapters disabled.')
        trainer.model.print_trainable_parameters()
    performance = PerformanceCallback()
    trainer.add_callback(performance)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {**vars(args), 'model': str(model_path), 'dataset_counts': counts, 'full_parameter': not args.lora,
                'title_history_sample': title_history_sample,
                'title_history_sample_seed': title_history_seed,
                'effective_completion_batch': args.train_batch_size * args.gradient_accumulation_steps,
                'effective_prompt_batch': args.train_batch_size * args.gradient_accumulation_steps // args.num_generations,
                'trainable_parameters': sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
                'total_parameters': sum(p.numel() for p in trainer.model.parameters()),
                'reference_policy': 'fixed_sft' if args.lora else 'synchronized',
                'init_adapter_sha256': adapter_sha256,
                'reference_sync_steps': None if args.lora else settings.ref_model_sync_steps,
                'lora_target_modules': peft_config.target_modules if peft_config else None,
                'trainable_dtypes': sorted({str(p.dtype) for p in trainer.model.parameters() if p.requires_grad}),
                'transformers': version('transformers'), 'trl': version('trl'),
                'peft': version('peft') if args.lora else None,
                'beam_do_sample': args.sampling != 'e2' and trainer.generation_config.do_sample,
                'temperature': settings.temperature,
                'ranking_order': 'beam' if args.sampling == 'beam' else 'raw_logprob_sum',
                'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)}
    if args.sampling in ('exp3', 'exp4'):
        manifest['beam_stages'] = ['sample_2G_keep_G', args.sampling, args.sampling]
    if peft_config:
        manifest['lora_target_modules'] = sorted(peft_config.target_modules)
    (output / 'run_config.json').write_text(json.dumps(manifest, indent=2))
    print('RL_CONFIG', json.dumps(manifest), flush=True)
    result = trainer.train()
    summary = {**performance.summary(), 'trainer_metrics': result.metrics}
    (output / 'performance.json').write_text(json.dumps(summary, indent=2))
    (output / 'reward_counts.json').write_text(json.dumps(dict(telemetry), indent=2))
    print('RL_PERFORMANCE', json.dumps(summary), flush=True)
    if args.benchmark:
        print('RL_BENCHMARK_COMPLETE', output, flush=True)
        return
    final = output / 'final_checkpoint'
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    trainer.save_state()
    if args.lora:
        # Keep the small adapter checkpoint for reuse, and export a standalone
        # policy compatible with evaluate.py's AutoModelForCausalLM loader.
        # Merge in FP32 so small RL updates are not rounded away in BF16.
        merged = trainer.accelerator.unwrap_model(trainer.model).to(
            device='cpu', dtype=torch.float32).merge_and_unload(safe_merge=True)
        merged.save_pretrained(output / 'final_merged', safe_serialization=True)
        tokenizer.save_pretrained(output / 'final_merged')
    print('RL_TRAINING_COMPLETE', final, flush=True)


if __name__ == '__main__':
    main()
