import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tensorflow as tf
import tf_keras

from utils.word_error_rate_callback import WERWithNoDuplicatesCallback
from utils.wer_metrics import word_error_statistics


class RecordingWER:
    def __init__(self):
        self.calls = []

    def compute(self, predictions, references):
        self.calls.append((list(references), list(predictions)))
        return word_error_statistics(references, predictions)["corpus_wer"]


class TinyQuantizedModel(tf_keras.Model):
    def __init__(self, mode="quantized", mismatch=False):
        super().__init__()
        self.mode = mode
        self.mismatch = mismatch
        self.kernel = self.add_weight(shape=(2, 3), initializer="ones", name="kernel")
        self.bn = tf_keras.layers.BatchNormalization()
        self.predict_calls = 0

    def call(self, inputs, training=False):
        x = tf.reshape(inputs[0], (-1, 2))
        output = tf.matmul(self.bn(x, training=training), self.kernel)
        return output + 1 if self.mismatch and not tf.executing_eagerly() else output

    def predict(self, inputs, verbose=0):
        self.predict_calls += 1
        return self.call(inputs, training=False).numpy()


class QATWERCallbackTests(unittest.TestCase):
    def batches(self):
        result = []
        for windows in (2, 3, 4, 2, 3, 4, 2, 3, 4, 2):
            x = (tf.ones((1, windows, 2)), tf.zeros((1, 0)))
            result.append((x, tf.constant([[0, 0, 1, windows]], tf.int32)))
        return result

    def callback(self, model, **kwargs):
        metric = RecordingWER()
        with patch("utils.word_error_rate_callback.evaluate.load", return_value=metric):
            callback = WERWithNoDuplicatesCallback(self.batches(), blank_index=2, **kwargs)
        with patch("models.modular_model.ModularModel", TinyQuantizedModel):
            callback.set_model(model)
        return callback, metric

    def test_graph_and_original_predictions_and_wer_are_identical(self):
        model = TinyQuantizedModel()
        original, a = self.callback(model, quantized_execution="eager")
        graph, b = self.callback(model)
        original.on_epoch_end(0)
        before = [v.numpy().copy() for v in model.variables]
        options = tf.config.optimizer.get_experimental_options()
        graph.on_epoch_end(0)
        self.assertEqual(a.calls, b.calls)
        self.assertEqual(graph.last_profile["execution"]["mode"], "graph_no_meta_optimizer")
        self.assertEqual(graph.last_profile["execution"]["traces"], 1)
        self.assertEqual(options, tf.config.optimizer.get_experimental_options())
        for value, variable in zip(before, model.variables):
            np.testing.assert_array_equal(value, variable.numpy())

    def test_current_weights_and_parity_rechecked_without_retracing(self):
        model = TinyQuantizedModel()
        graph, metric = self.callback(model)
        graph.on_epoch_end(0)
        first = list(metric.calls)
        function = graph._graph_forward.function
        model.kernel.assign([[0, 4, 0], [0, 4, 0]])
        original, baseline = self.callback(model, quantized_execution="eager")
        original.on_epoch_end(1)
        graph.on_epoch_end(1)
        self.assertEqual(metric.calls[2:], baseline.calls)
        self.assertNotEqual(first, baseline.calls)
        self.assertIs(function, graph._graph_forward.function)
        self.assertEqual(graph._graph_forward.checked, 8)
        self.assertEqual(function.experimental_get_tracing_count(), 1)

    def test_mismatch_permanently_falls_back(self):
        model = TinyQuantizedModel(mismatch=True)
        graph, metric = self.callback(model)
        with self.assertWarnsRegex(RuntimeWarning, "not exactly equal"):
            graph.on_epoch_end(0)
        self.assertEqual(graph.last_profile["execution"]["mode"], "eager_fallback")
        graph.on_epoch_end(1)
        self.assertEqual(graph.last_profile["execution"]["mode"], "eager_fallback")
        self.assertEqual(metric.calls[:2], metric.calls[2:])

    def test_next_wer_pass_rechecks_parity_and_preserves_training_logs(self):
        model = TinyQuantizedModel()
        callback, _ = self.callback(model)
        callback.on_epoch_end(0)
        original = callback._graph_forward.function
        changed = Mock(side_effect=lambda inputs: original(inputs) + 1)
        changed.experimental_get_tracing_count.return_value = original.experimental_get_tracing_count()
        callback._graph_forward.function = changed
        logs = {"val_loss": 1.25}
        with self.assertWarnsRegex(RuntimeWarning, "not exactly equal"):
            callback.on_epoch_end(1, logs)
        self.assertEqual(callback.last_profile["execution"]["mode"], "eager_fallback")
        self.assertEqual(logs, {"val_loss": 1.25})

    def test_float_opt_out_frequency_and_profile(self):
        for mode, execution in (("normal", "graph"), ("quantized", "eager")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                model = TinyQuantizedModel(mode=mode)
                callback, _ = self.callback(model, compute_every=5, quantized_execution=execution, log_dir=directory)
                callback.on_epoch_end(3)
                self.assertEqual(model.predict_calls, 0)
                callback.on_epoch_end(4)
                self.assertEqual(model.predict_calls, 10)
                self.assertIsNone(callback._graph_forward)
                report = json.loads((Path(directory) / "execution/epoch_0004.json").read_text())
                self.assertEqual(report["batches"], 10)
                self.assertEqual(report["samples"], 10)
                self.assertEqual(report["execution"]["mode"], "model_predict")

    def test_callback_does_not_change_following_training_step(self):
        model, control = TinyQuantizedModel(), TinyQuantizedModel()
        x = self.batches()[0][0]
        for current in (model, control):
            current(x)
            current.compile(optimizer=tf_keras.optimizers.SGD(0.01), loss="mse")
            current.train_on_batch(x, tf.zeros((1, 2, 3)))
        callback, _ = self.callback(model)
        function = model.train_function
        before = [v.numpy().copy() for v in model.variables + model.optimizer.variables()]
        callback.on_epoch_end(0)
        self.assertIs(function, model.train_function)
        for value, variable in zip(before, model.variables + model.optimizer.variables()):
            np.testing.assert_array_equal(value, variable.numpy())
        for current in (model, control):
            current.train_on_batch(x, tf.zeros((1, 2, 3)))
        for a, b in zip(model.variables + model.optimizer.variables(), control.variables + control.optimizer.variables()):
            np.testing.assert_array_equal(a.numpy(), b.numpy())


if __name__ == "__main__":
    unittest.main()
