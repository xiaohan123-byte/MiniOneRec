import math
import unittest

from rl_full import parse_args, rank_sampled_sequences, ranking_components


class SamplingTest(unittest.TestCase):
    def test_sampling_is_opt_in(self):
        argv = ['--model', 'sft', '--output-dir', 'run']
        self.assertEqual(parse_args(argv).sampling, 'beam')
        self.assertEqual(parse_args(argv + ['--sampling', 'e2']).sampling, 'e2')

    def test_independent_temperature(self):
        argv = ['--model', 'sft', '--output-dir', 'run']
        self.assertEqual(parse_args(argv).temperature, 1.0)
        e2 = argv + ['--sampling', 'e2']
        self.assertEqual(parse_args(e2).temperature, 1.0)
        self.assertEqual(parse_args(e2 + ['--temperature', '1.5']).temperature, 1.5)
        for base, value in [(argv, '1.5'), (e2, '0'), (e2, '-1'), (e2, 'inf'), (e2, 'nan')]:
            with self.subTest(value=value), self.assertRaises(SystemExit):
                parse_args(base + ['--temperature', value])

    def test_e2_preserves_groups_duplicates_and_masks_after_eos(self):
        import torch
        ids = torch.tensor([[9, 1, 0, 0], [9, 2, 0, 0], [9, 2, 0, 0],
                            [8, 1, 2, 0], [8, 2, 1, 0], [8, 2, 1, 0]])
        logits = [torch.zeros(6, 3) for _ in range(3)]
        logits[0][:3, 1] = 1
        logits[1][0, 0] = -3  # Including EOS reverses the first-token preference.
        logits[2][1, 0] = -100  # Padding must not affect the score.
        logits[2][3, 0] = 3
        ranked, scores, order = rank_sampled_sequences(ids, logits, 1, 0, 3)
        self.assertEqual(order.tolist(), [[1, 2, 0], [0, 1, 2]])
        self.assertTrue(torch.equal(ranked, ids[[1, 2, 0, 3, 4, 5]]))
        self.assertAlmostEqual(scores[0, 1].item(), -math.log(2 + math.e) - math.log(3), places=5)
        self.assertEqual(scores[0, 1].item(), scores[0, 2].item())


class RankingRewardsTest(unittest.TestCase):
    def test_hit_and_original_rank_penalty(self):
        exact, rank = ranking_components(['<a>\n', '<b>'], ['<a>', '<a>'], 2)
        self.assertEqual(exact, [1.0, 0.0])
        self.assertEqual(rank[0], 0.0)
        self.assertAlmostEqual(rank[1], -(1 / math.log2(3)) / (1 + 1 / math.log2(3)))

    def test_no_hit_has_no_advantage_signal(self):
        self.assertEqual(ranking_components(['<b>', '<c>'], ['<a>', '<a>'], 2),
                         ([0.0, 0.0], [0.0, 0.0]))

    def test_distinct_row_targets_are_not_overwritten(self):
        exact, _ = ranking_components(['<a>', '<b>', '<a>', '<b>'],
                                      ['<a>', '<a>', '<b>', '<b>'], 2)
        self.assertEqual(exact, [1.0, 0.0, 0.0, 1.0])

    def test_misaligned_groups_are_rejected(self):
        for candidates, targets in [(['a'], ['a']), (['a', 'b'], ['a']),
                                    (['a', 'b'], ['a', 'b'])]:
            with self.assertRaises(ValueError):
                ranking_components(candidates, targets, 2)


if __name__ == '__main__':
    unittest.main()
