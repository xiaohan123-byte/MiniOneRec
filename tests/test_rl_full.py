import math
import unittest

from rl_full import ranking_components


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
