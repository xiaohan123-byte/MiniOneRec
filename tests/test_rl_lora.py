import contextlib
import io
import unittest

from rl_full import parse_args
from rl_lora_benchmark import choose_batch


class LoRABaselineTest(unittest.TestCase):
    def test_benchmark_cannot_save_or_evaluate(self):
        args = parse_args(['--model', 'sft', '--output-dir', 'trial',
                           '--lora', '--benchmark', '--max-steps', '4'])
        self.assertTrue(args.lora and args.no_eval and args.no_save)

    def test_invalid_adapter_or_unmeasurable_benchmark_is_rejected(self):
        for extra in [['--lora-r', '0'], ['--lora-dropout', '1'], ['--benchmark']]:
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(['--model', 'sft', '--output-dir', 'trial', *extra])

    def test_selection_uses_speed_and_memory_headroom(self):
        results = [
            dict(batch=16, returncode=0, completions_per_second=10, peak_reserved_gib=8, gpu_total_gib=40),
            dict(batch=32, returncode=0, completions_per_second=20, peak_reserved_gib=16, gpu_total_gib=40),
            # Larger fits, but is slower.
            dict(batch=64, returncode=0, completions_per_second=18, peak_reserved_gib=26, gpu_total_gib=40),
            # Fastest leaves insufficient headroom.
            dict(batch=128, returncode=0, completions_per_second=30, peak_reserved_gib=38, gpu_total_gib=40),
            dict(batch=256, returncode=1, oom=True),
        ]
        self.assertEqual(choose_batch(results, 0.9)['batch'], 32)

    def test_all_oom_or_over_budget_does_not_launch(self):
        for results in [[], [dict(returncode=1, oom=True)],
                        [dict(returncode=0, completions_per_second=10,
                              peak_reserved_gib=39, gpu_total_gib=40)]]:
            with self.assertRaises(RuntimeError):
                choose_batch(results, 0.9)


if __name__ == '__main__':
    unittest.main()
