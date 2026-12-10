import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf
import tf_keras

from utils.custom_ctc_loss import BatchUnsqueezeCTCLoss, ctc_feasible_mask
from utils.ctc_training import CTCFeasibilityTrainingMixin, CTCFeasibilityLogger
from utils.temporal_windowing import window_geometry, tf_window_geometry, frame_video


@tf_keras.utils.register_keras_serializable(package="navir_test")
class TinyCTCModel(CTCFeasibilityTrainingMixin, tf_keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bn = tf_keras.layers.BatchNormalization()
        self.head = tf_keras.layers.Dense(3)

    def call(self, inputs, training=False):
        output = self.head(self.bn(inputs, training=training))
        return tf.reshape(output, [-1, 3])


def labels(tokens, steps):
    return tokens + [0] * (10 - len(tokens)) + [len(tokens), steps]


class NavirTailMaskPolicyTests(unittest.TestCase):
    def model(self):
        model = TinyCTCModel()
        model(tf.zeros([1, 3, 2]))
        model.compile(optimizer=tf_keras.optimizers.AdamW(0.01, weight_decay=0.1),
                      loss=BatchUnsqueezeCTCLoss(blank_index=2, mask_infeasible=True))
        return model

    def test_minimal_padding_and_short_clips(self):
        for frames in range(1, 200):
            windows, padding = window_geometry(frames, 18, 6, True)
            tf_windows, tf_padding = tf_window_geometry(frames, 18, 6, True)
            self.assertEqual((int(tf_windows), int(tf_padding)), (windows, padding))
            self.assertLessEqual(padding, 5 if frames >= 18 else 17)
            self.assertEqual(frames + padding, 18 + (windows - 1) * 6)
        self.assertEqual(window_geometry(53, 18, 6, True), (7, 1))
        self.assertEqual(window_geometry(54, 18, 6, True), (7, 0))
        self.assertEqual(window_geometry(1, 18, 6, True), (1, 17))
        with self.assertRaises(ValueError):
            window_geometry(0, 18, 6, True)

    def test_masked_compile_explicitly_disables_weighted_metrics(self):
        model = self.model()
        self.assertEqual(model.get_compile_config()["weighted_metrics"], [])

    def test_padding_repeats_last_frame_and_adds_only_one_window(self):
        source = tf.range(53)
        windows = frame_video(source, 18, 6, True).numpy()
        self.assertEqual(windows.shape, (7, 18))
        np.testing.assert_array_equal(windows[-1], np.r_[np.arange(36, 53), 52])

    def test_loss_filters_before_ctc_including_adjacent_repeats(self):
        y = tf.constant([labels([0], 2), labels([0, 1, 0], 2), labels([0, 0], 2)])
        logits = tf.Variable(tf.zeros([6, 3]))
        loss = BatchUnsqueezeCTCLoss(blank_index=2, mask_infeasible=True)
        original = tf.nn.ctc_loss
        with patch("utils.custom_ctc_loss.tf.nn.ctc_loss", wraps=original) as compute:
            with tf.GradientTape() as tape:
                values = loss.call(y, logits)
            gradient = tape.gradient(values, logits).numpy()
        self.assertEqual(compute.call_args.kwargs["labels"].shape[0], 1)
        np.testing.assert_array_equal(ctc_feasible_mask(y), [True, False, False])
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_array_equal(values.numpy()[1:], [0, 0])
        np.testing.assert_array_equal(gradient[2:], np.zeros((4, 3)))

    def test_all_invalid_batch_skips_forward_optimizer_decay_and_bn(self):
        model = self.model()
        initial = [value.numpy().copy() for value in model.weights]
        step = tf.function(model.train_step)
        result = step((tf.ones([2, 2, 2]), tf.constant([labels([0, 0], 2), labels([0, 1, 0], 2)])))
        self.assertEqual(int(model.optimizer.iterations), 0)
        self.assertEqual(float(result["ctc_excluded_examples"]), 2)
        self.assertEqual(float(result["ctc_skipped_batches"]), 1)
        for before, after in zip(initial, model.weights):
            np.testing.assert_array_equal(before, after.numpy())

    def test_validation_loss_averages_examples_not_batches(self):
        model = self.model()
        loss = model.loss
        x1 = tf.ones([2, 2, 2])
        y1 = tf.constant([labels([0], 2), labels([0, 0], 2)])
        x2 = tf.zeros([2, 2, 2])
        y2 = tf.constant([labels([0], 2), labels([1], 2)])
        expected = np.r_[loss.call(y1, model(x1)).numpy()[:1], loss.call(y2, model(x2)).numpy()].mean()
        model.test_step((x1, y1))
        result = model.test_step((x2, y2))
        self.assertAlmostEqual(float(result["loss"]), float(expected), places=5)
        self.assertEqual(float(result["ctc_feasible_examples"]), 3)
        self.assertEqual(float(result["ctc_excluded_examples"]), 1)

    def test_train_step_updates_and_checkpoint_round_trips_masked_loss(self):
        model = self.model()
        count = model.count_params()
        model.train_on_batch(tf.ones([1, 3, 2]), tf.constant([labels([0, 1], 3)]))
        self.assertEqual(int(model.optimizer.iterations), 1)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.keras")
            model.save(path)
            restored = tf_keras.saving.load_model(path)
            self.assertTrue(restored.loss.mask_infeasible)
            self.assertEqual(restored.count_params(), count)
            self.assertEqual(restored(tf.ones([1, 3, 2])).shape, (3, 3))

    def test_recording_epoch_log_and_all_invalid_validation_guard(self):
        class Dataset:
            sample_idxs = [{"speaker": "private", "sample": "clip", "words": [0, 0], "word_seq_len": 2}]
        with tempfile.TemporaryDirectory() as directory:
            logger = CTCFeasibilityLogger(directory, Dataset(), Dataset())
            logger.on_epoch_begin(0)
            logger.record_batch("train", tf.constant([0]), tf.constant([3]), tf.constant([3]),
                                tf.constant([2]), tf.constant([False]))
            logger.record_batch("val", tf.constant([0]), tf.constant([2]), tf.constant([3]),
                                tf.constant([2]), tf.constant([False]))
            with self.assertRaisesRegex(ValueError, "No CTC-feasible"):
                logger.on_epoch_end(0)
            import json
            report = json.loads((Path(directory) / "epoch_0000.json").read_text())
            self.assertEqual(report["splits"]["train"]["recordings"][0]["augmentation_induced"], 1)
            self.assertEqual(report["splits"]["val"]["recordings"][0]["baseline_infeasible"], 1)

    def test_fit_with_metadata_logs_each_recording_and_preserves_evaluation(self):
        class Dataset:
            sample_idxs = [{"speaker": "private", "sample": str(i), "words": [0, 0], "word_seq_len": 2} for i in range(2)]
        x = tf.ones([2, 3, 2])
        y = tf.constant([labels([0], 3), labels([0, 0], 2)])
        metadata = {"record_index": tf.constant([0, 1]), "baseline_steps": tf.constant([3, 3])}
        data = tf.data.Dataset.from_tensors((x, y, metadata))
        with tempfile.TemporaryDirectory() as directory:
            model = self.model()
            model.fit(data, validation_data=data, epochs=2, verbose=0,
                      callbacks=[CTCFeasibilityLogger(directory, Dataset(), Dataset())])
            self.assertEqual(int(model.optimizer.iterations), 2)
            import json
            for epoch in range(2):
                report = json.loads((Path(directory) / f"epoch_{epoch:04d}.json").read_text())
                self.assertEqual(report["splits"]["train"]["presentations"], 2)
                self.assertEqual(report["splits"]["val"]["excluded_presentations"], 1)
                self.assertEqual(report["splits"]["train"]["recordings"][0]["sample"]["sample"], "1")
            # Recognition still forwards both rows; loss masking does not filter inputs.
            self.assertEqual(model(x, training=False).shape, (6, 3))


if __name__ == "__main__":
    unittest.main()
