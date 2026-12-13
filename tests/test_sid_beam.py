import importlib.util
import unittest

import torch

from rl_full import parse_args
from sid_beam import SIDBeam, finish_reserved, penalized_indices, reserve_branches


class SelectionTest(unittest.TestCase):
    def test_hard_quota_then_protection(self):
        scores = torch.tensor([[[9., 8.], [7., 6.], [5., 4.], [2., 3.]]])
        # Ordinary top four would only cover the first two roots.
        selection = reserve_branches(scores, 2)
        self.assertEqual(selection.tolist(), [[0, 1, 2, 4]])
        self.assertEqual(finish_reserved(scores, 2).tolist(), [[0, 1, 4, 7]])

    def test_soft_penalty_is_local_and_does_not_mutate_scores(self):
        scores = torch.tensor([[[9., 8.95], [8.90, 4.], [8.82, -torch.inf]]])
        first = torch.tensor([[1, 1, 2]])
        original = scores.clone()
        self.assertEqual(penalized_indices(scores, first, 0., 0.).tolist(), [[0, 1, 2]])
        self.assertEqual(penalized_indices(scores, first, .2, 0.).tolist(), [[0, 4, 1]])
        self.assertEqual(penalized_indices(scores, first, .2, .1).tolist(), [[0, 4, 2]])
        self.assertTrue(torch.equal(original, scores))

    def test_ragged_children_and_group_isolation(self):
        torch.manual_seed(29)
        scores = torch.randn(5, 16, 10)
        scores[:, 2:, 1:] = -torch.inf
        first = torch.randint(1, 10, (5, 16))
        for select in (lambda s, a: reserve_branches(s, 4),
                       lambda s, a: finish_reserved(s, 4),
                       lambda s, a: penalized_indices(s, a, .2, .1)):
            indices = select(scores, first)
            self.assertTrue(scores.flatten(1).gather(1, indices).isfinite().all())
            for i, row in enumerate(indices):
                self.assertEqual(len(row.unique()), 16)
                self.assertTrue(torch.equal(row, select(scores[i:i+1], first[i:i+1])[0]))

    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'requires Transformers')
    def test_cached_decode_matches_full_forward_with_left_padding(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        class Tokenizer:
            eos_token_id = 0

            def __call__(self, catalog, **kwargs):
                return {'input_ids': [[int(x) for x in sid.split()] + [1] for sid in catalog]}

        torch.manual_seed(7)
        model = Qwen2ForCausalLM(Qwen2Config(
            hidden_size=32, intermediate_size=64, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, vocab_size=32)).eval()
        prompts = torch.tensor([[0, 0, 5, 6], [7, 8, 9, 2]])
        mask = prompts.ne(0).long()
        catalog = {f'{a} {b} {c}' for a in range(2, 12) for b in range(12, 12 + a % 4 + 1)
                   for c in range(20, 20 + b % 3 + 1)}
        for mode in ('exp3', 'exp4'):
            args = parse_args(['--model', 'sft', '--output-dir', 'run', '--sampling', mode,
                               '--num-generations', '4', '--explore-slots', '2'])
            beam = SIDBeam(Tokenizer(), catalog, args, prompts.device)
            ids, scores = beam.generate(model, prompts, mask)
            self.assertTrue(torch.equal(ids[:, :4], prompts.repeat_interleave(4, dim=0)))
            self.assertTrue((scores[:, :-1] >= scores[:, 1:]).all())
            for group in ids[:, 4:].reshape(2, 4, 5):
                self.assertEqual(len(group.unique(dim=0)), 4)
                for row in group.tolist():
                    self.assertIn(' '.join(map(str, row[:3])), catalog)
                    self.assertEqual(row[3:], [1, 0])
            full = torch.cat((mask.repeat_interleave(4, dim=0), torch.ones_like(ids[:, 4:])), 1)
            pos = (full.cumsum(-1) - 1).masked_fill(full == 0, 1)
            logits = model(input_ids=ids, attention_mask=full, position_ids=pos).logits
            raw = logits[:, 3:-1].log_softmax(-1).gather(-1, ids[:, 4:, None])
            torch.testing.assert_close(scores.flatten(), raw.sum((1, 2)))
