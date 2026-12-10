import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import tensorflow as tf

from utils.inference_backends import KerasRunner, QuantizedGraphForward, create_runner
from utils.experiment_provenance import accuracy_compatible_implementation


class QuantizedGraphInferenceTests(unittest.TestCase):
    def tearDown(self):
        tf.config.run_functions_eagerly(False)

    @staticmethod
    def model(inputs, training=False):
        return tf.round(inputs[0] * 2) + inputs[1]

    def test_exact_parity_and_variable_lengths_reuse_one_trace(self):
        forward = QuantizedGraphForward(self.model, check_samples=2)
        before = tf.config.optimizer.get_experimental_options()
        for windows in (3, 5, 7, 2):
            inputs = (tf.ones((1, windows, 2)), tf.ones((1, windows, 2)))
            np.testing.assert_array_equal(forward(inputs), self.model(inputs))
            self.assertEqual(tf.config.optimizer.get_experimental_options(), before)
        self.assertEqual(forward.function.experimental_get_tracing_count(), 1)
        self.assertEqual(forward.report["mode"], "graph_no_meta_optimizer")
        self.assertTrue(forward.report["exact_logit_parity"])

    def test_mismatch_falls_back_and_stays_eager(self):
        def different(inputs, training=False):
            return inputs if tf.executing_eagerly() else inputs + 1
        forward = QuantizedGraphForward(different, check_samples=1)
        with self.assertWarnsRegex(RuntimeWarning, "not exactly equal"):
            np.testing.assert_array_equal(forward(tf.ones((1, 3))), np.ones((1, 3)))
        np.testing.assert_array_equal(forward(tf.ones((1, 5))), np.ones((1, 5)))
        self.assertEqual(forward.report["mode"], "eager_fallback")

    def test_trace_failure_restores_optimizer_options(self):
        def eager_only(inputs, training=False):
            if not tf.executing_eagerly():
                raise ValueError("eager only")
            return inputs
        forward = QuantizedGraphForward(eager_only)
        before = tf.config.optimizer.get_experimental_options()
        with self.assertWarnsRegex(RuntimeWarning, "eager only"):
            forward(tf.ones((1, 3)))
        self.assertEqual(tf.config.optimizer.get_experimental_options(), before)
        self.assertEqual(forward.report["mode"], "eager_fallback")

    def test_float_runner_stays_eager_and_quantized_runner_can_opt_out(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.keras"
            path.touch()
            runner = KerasRunner(str(path), model=self.model)
            with patch("utils.inference_backends.tf.function", side_effect=AssertionError("must stay eager")):
                runner.predict((tf.ones((1, 3)), tf.ones((1, 3))))
            self.assertEqual(runner.execution_report, {"mode": "eager"})

    def test_compatibility_requires_all_exact_hashes(self):
        manifest = {"current": {"runner": "new", "provenance": "newp"},
                    "baseline": {"runner": "old", "provenance": "oldp"}}
        sources = {"runner": "new", "provenance": "newp", "decoder": "science"}
        self.assertEqual(accuracy_compatible_implementation(sources, manifest),
                         {"runner": "old", "provenance": "oldp", "decoder": "science"})
        sources["runner"] = "later edit"
        self.assertEqual(accuracy_compatible_implementation(sources, manifest), sources)

    def test_only_quantized_keras_selects_graph_and_eager_opt_out(self):
        recipe = {"model": {"_target_": "models.modular_model.ModularModel"}}
        for quantized, graph, expected in ((True, True, True), (True, False, False), (False, True, False)):
            with self.subTest(quantized=quantized, graph=graph), patch(
                    "utils.inference_backends._reconstruct_modular_runner") as reconstruct:
                create_runner("checkpoint", recipe=recipe, vocab_size=3,
                              use_quantized_model=quantized, quantized_graph=graph)
                self.assertEqual(reconstruct.call_args.kwargs["quantized_graph"], expected)

    def test_host_snn_keeps_eager_reference(self):
        recipe = {"model": {"_target_": "models.modular_model.ModularModel"}}
        with patch("utils.inference_backends._reconstruct_modular_runner", return_value=Mock()) as reconstruct, \
                patch("utils.akida_evaluation.GuardedQuantizedRunner"):
            create_runner("checkpoint", recipe=recipe, vocab_size=3,
                          use_quantized_model=True, quantized_backend="auto")
        self.assertFalse(reconstruct.call_args.kwargs["quantized_graph"])



if __name__ == "__main__":
    unittest.main()
