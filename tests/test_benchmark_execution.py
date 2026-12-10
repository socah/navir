import unittest

from utils.runtime_measurements import prepare_benchmark_execution


class FakeRunner:
    def __init__(self, fallback=False):
        self.calls = []
        self.fallback = fallback

    @property
    def execution_report(self):
        failed = self.fallback and bool(self.calls)
        return {'mode': 'eager_fallback' if failed else
                'graph_no_meta_optimizer' if len(self.calls) >= 8 else 'parity_check',
                'checked_batches': len(self.calls), 'required_batches': 8,
                'exact_logit_parity': not failed and len(self.calls) >= 8}

    def predict(self, value):
        self.calls.append(value)


class BenchmarkExecutionTests(unittest.TestCase):
    def test_parity_finishes_before_timing_even_with_zero_warmup(self):
        runner = FakeRunner()
        report = prepare_benchmark_execution(runner, [0, 1, 2], require_graph=True)
        self.assertEqual(runner.calls, [0, 1, 2, 0, 1, 2, 0, 1])
        self.assertEqual(report['excluded_preflight_invocations'], 8)
        self.assertEqual(report['after']['mode'], 'graph_no_meta_optimizer')
        self.assertEqual(prepare_benchmark_execution(runner, [0], True)['excluded_preflight_invocations'], 0)

    def test_required_graph_refuses_fallback_without_measuring_it(self):
        runner = FakeRunner(fallback=True)
        with self.assertRaisesRegex(ValueError, 'Required parity-checked'):
            prepare_benchmark_execution(runner, [0], require_graph=True)
        self.assertEqual(runner.calls, [0])

    def test_optional_graph_retains_explicit_eager_fallback(self):
        result = prepare_benchmark_execution(FakeRunner(fallback=True), [0])
        self.assertEqual(result['after']['mode'], 'eager_fallback')

    def test_eager_and_nonkeras_runners_need_no_parity_preflight(self):
        class Eager:
            execution_report = {'mode': 'eager'}
        self.assertEqual(prepare_benchmark_execution(Eager(), [0])['excluded_preflight_invocations'], 0)
        self.assertEqual(prepare_benchmark_execution(object(), [0])['after']['mode'], 'not_reported')
        with self.assertRaises(ValueError):
            prepare_benchmark_execution(Eager(), [0], require_graph=True)


if __name__ == '__main__':
    unittest.main()
