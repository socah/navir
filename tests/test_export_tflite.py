import argparse
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf
import tf_keras

from models.modular_model import ModularModel
from scripts.deployment.export_tflite import convert_model, main
from tests.test_modular_model_fusion import module_params
from utils.inference_backends import TFLiteRunner


class ModularTFLiteTests(unittest.TestCase):
    def test_export_uses_uncached_training_split_and_records_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            recipe = os.path.join(directory, "recipe.yaml")
            with open(recipe, "w") as output:
                output.write("model:\n  _target_: models.modular_model.ModularModel\ndata_params:\n  use_video: false\n  use_audio: true\n  audio_memory_cache_fraction: 0.75\n  noise_memory_cache_clips: 100\n")
            args = argparse.Namespace(recipe=recipe, checkpoint=directory, precision="int8",
                                      representative_batches=3, output=os.path.join(directory, "model.tflite"))
            inputs = (tf.zeros((1, 0)), tf.zeros((1, 1, 2, 2, 1)))
            audit = {"io_precision": "int8", "internal_precision": "mixed_float_integer"}
            with patch("scripts.deployment.export_tflite.SentenceDataset") as dataset, \
                 patch("scripts.deployment.export_tflite.checkpoint_model_path", return_value="fixture.keras"), \
                 patch("scripts.deployment.export_tflite.tf_keras.saving.load_model"), \
                 patch("scripts.deployment.export_tflite.convert_model", return_value=(b"fixture", {"audio": [None, None, 2, 2, 1]})), \
                 patch("scripts.deployment.export_tflite.tf.lite.Interpreter"), \
                 patch("scripts.deployment.export_tflite.audit_tflite_precision", return_value=audit):
                dataset.return_value.create_tf_dataset.return_value = [(inputs, tf.zeros((1, 1)))]
                main(args)
                params = dataset.call_args.kwargs
                self.assertEqual(params["split"], "train")
                self.assertEqual(params["audio_memory_cache_fraction"], 0)
                self.assertEqual(params["noise_memory_cache_clips"], 0)
                self.assertEqual(params["noise_aug_ratio"], 0)
            with open(args.output + ".json") as source:
                metadata = json.load(source)
            self.assertEqual(metadata["execution_precision_audit"], audit)
            self.assertEqual(metadata["calibration_split"], "train")

    def test_float_and_int8_exports_for_all_modalities(self):
        rng = np.random.default_rng(42)
        for video, audio in ((True, False), (False, True), (True, True)):
            with self.subTest(video=video, audio=audio):
                params = module_params(image=video, audio=audio)
                if video and audio:
                    params["video_enc"] = {"type": "cnn", "cnn": {
                        "_target_": "tests.test_modular_model_fusion.make_encoder", "output_size": 3,
                    }}
                model = ModularModel(7, n_frames=2, module_params=params)
                inputs = (
                    tf.constant(rng.uniform(0, 1, (1, 2, 2, 2, 2)), tf.float32) if video else tf.zeros((1, 0)),
                    tf.constant(rng.uniform(0, 1, (1, 2, 2, 2, 1)), tf.float32) if audio else tf.zeros((1, 0)),
                )
                expected = model(inputs, training=False).numpy()
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = os.path.join(directory, "model.keras")
                    model.save(checkpoint)
                    restored = tf_keras.saving.load_model(checkpoint, compile=False)
                    for precision in ("fp32", "int8"):
                        converted, specs = convert_model(restored, inputs, video, audio, precision,
                                                         [inputs] * 3, representative_batches=3)
                        path = os.path.join(directory, f"model_{precision}.tflite")
                        with open(path, "wb") as output:
                            output.write(converted)
                        runner = TFLiteRunner(path)
                        actual = runner.predict(inputs)
                        self.assertEqual(actual.shape, expected.shape)
                        self.assertTrue(np.all(np.isfinite(actual)))
                        self.assertEqual(set(specs), {name for name, enabled in (("video", video), ("audio", audio)) if enabled})
                        self.assertEqual(runner.precision, precision)
                        self.assertFalse(any(op["op_name"].startswith("Flex") for op in runner.interpreter._get_ops_details()))
                        if precision == "fp32":
                            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
                        else:
                            self.assertEqual(runner.precision_audit["internal_precision"], "int8")
                            np.testing.assert_allclose(actual, expected, rtol=0.1, atol=0.1)
                        # Both a full cached utterance and a single-window invocation work.
                        window = tuple(value[:, :1] if enabled else value for value, enabled in zip(inputs, (video, audio)))
                        self.assertEqual(runner.predict(window).shape, (1, 7))

    def test_rejects_non_float_path_and_missing_calibration(self):
        model = ModularModel(7, n_frames=2, module_params=module_params(image=False))
        inputs = (tf.zeros((1, 0)), tf.zeros((1, 1, 2, 2, 1)))
        with self.assertRaisesRegex(ValueError, "calibration"):
            convert_model(model, inputs, False, True, "int8")
        model.mode = "quantized"
        with self.assertRaisesRegex(ValueError, "float model"):
            convert_model(model, inputs, False, True)


if __name__ == "__main__":
    unittest.main()
