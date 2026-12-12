import math
import unittest

from ts_rec_eval import recommendation_metrics


class TopKMetricsTest(unittest.TestCase):
    def test_rank_discount_and_miss(self):
        rows = [{"output": "a\n", "predict": ["a", "b", "c"]},
                {"output": "c", "predict": ["a", "b", "c"]},
                {"output": "d", "predict": ["a", "b", "c"]}]
        result = recommendation_metrics(rows, set("abcd"), (1, 3))
        self.assertEqual(result["metrics"]["1"]["HR"], 1 / 3)
        self.assertEqual(result["metrics"]["3"]["HR"], 2 / 3)
        self.assertAlmostEqual(result["metrics"]["3"]["NDCG"], (1 + 1 / math.log2(4)) / 3)

    def test_validates_all_predictions_after_hit(self):
        result = recommendation_metrics(
            [{"output": "a", "predict": ["a", "a", "unknown"]}], {"a"}, (1, 3))
        self.assertEqual(result["invalid_predictions"], 1)
        self.assertEqual(result["duplicate_predictions"], 1)

    def test_rejects_incomplete_or_unscorable_input(self):
        for rows in ([], [{"output": "b", "predict": ["a"]}],
                     [{"output": "a", "predict": ["a"]}]):
            with self.assertRaises(ValueError):
                recommendation_metrics(rows, {"a"}, (1, 3))


if __name__ == "__main__":
    unittest.main()
