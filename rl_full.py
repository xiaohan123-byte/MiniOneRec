"""Full-parameter MiniOneRec RL with the author's default data mixture."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path


def clean_sid(value):
    return value.strip(' \r\n\t"')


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


def parse_args():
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
    args = parser.parse_args()
    if args.num_generations < 2 or any(b < args.num_generations or b % args.num_generations
                                      for b in (args.train_batch_size, args.eval_batch_size)):
        parser.error('Each batch must be a positive multiple of num-generations.')
    if args.gradient_accumulation_steps < 1 or args.sample == 0 or args.sample < -1:
        parser.error('Invalid accumulation or sample value.')
    if args.save_total_limit < 1 or args.num_epochs <= 0 or args.learning_rate <= 0 or args.beta < 0:
        parser.error('Invalid training settings.')
    return args


def main():
    args = parse_args()
    os.chdir(Path(__file__).resolve().parent)
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

    import npu_support  # noqa: F401
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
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
        def _set_signature_columns_if_needed(self):
            self._signature_columns = ['prompt', 'target']

        def _prepare_inputs(self, inputs):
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

    trainer = None
    telemetry = Counter()

    def rule_reward(prompts, completions, target, **kwargs):
        cleaned = [clean_sid(c) for c in completions]
        if any(c not in catalog for c in cleaned):
            raise RuntimeError('Constrained generation produced an invalid SID.')
        exact, _ = ranking_components(cleaned, target, args.num_generations)
        groups = len(exact) // args.num_generations
        hits = sum(any(exact[i:i + args.num_generations])
                   for i in range(0, len(exact), args.num_generations))
        telemetry['groups'] += groups
        telemetry['hit_groups'] += hits
        telemetry['candidates'] += len(cleaned)
        if trainer is not None:
            trainer._metrics['signal_group_fraction'].append(hits / groups)
        return exact

    def ndcg_rule_reward(prompts, completions, target, **kwargs):
        return ranking_components(completions, target, args.num_generations)[1]

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left', local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    # FP32 parameters preserve small full-parameter RL optimizer updates;
    # forward/backward use BF16 autocast, just as in the original RL trainer.
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32, local_files_only=True)
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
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
        optim='paged_adamw_32bit', weight_decay=0.0, max_grad_norm=0.3,
        warmup_ratio=0.03, lr_scheduler_type='cosine',
        eval_strategy='no' if args.no_eval else 'steps', eval_steps=args.eval_steps,
        save_strategy='no' if args.no_save else 'steps', save_steps=0.1,
        save_total_limit=args.save_total_limit, logging_steps=1, report_to='none',
        remove_unused_columns=False, use_vllm=False, sync_ref_model=True,
        ref_model_sync_steps=512, ref_model_mixup_alpha=0.6, loss_type='grpo',
    )
    trainer = FullTrainer(
        model=model, base_model=str(model_path), args=settings,
        reward_funcs=[rule_reward, ndcg_rule_reward],
        train_dataset=train_dataset, eval_dataset=eval_dataset,
        processing_class=tokenizer, info_file=info_file,
        beam_search=True, test_during_training=False,
        add_gt=False, dynamic_sampling=False, dapo=False, gspo=False,
    )
    output.mkdir(parents=True, exist_ok=True)
    manifest = {**vars(args), 'dataset_counts': counts, 'full_parameter': True,
                'title_history_sample': title_history_sample,
                'title_history_sample_seed': title_history_seed,
                'effective_completion_batch': args.train_batch_size * args.gradient_accumulation_steps,
                'effective_prompt_batch': args.train_batch_size * args.gradient_accumulation_steps // args.num_generations,
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'reference_sync_steps': settings.ref_model_sync_steps,
                'beam_do_sample': trainer.generation_config.do_sample,
                'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)}
    (output / 'run_config.json').write_text(json.dumps(manifest, indent=2))
    print('RL_CONFIG', json.dumps(manifest), flush=True)
    trainer.train()
    final = output / 'final_checkpoint'
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    trainer.save_state()
    (output / 'reward_counts.json').write_text(json.dumps(dict(telemetry), indent=2))
    print('RL_TRAINING_COMPLETE', final, flush=True)


if __name__ == '__main__':
    main()
