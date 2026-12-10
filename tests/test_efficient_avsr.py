import os
import json
import tempfile
import unittest

import numpy as np
import tensorflow as tf
import tf_keras

from models.efficient_avsr import EfficientAVSR
from scripts.deployment.export_tflite import resolve_recipe
from utils.custom_ctc_loss import BatchUnsqueezeCTCLoss
from utils.inference_backends import KerasRunner, TFLiteRunner


class EfficientAVSRTests(unittest.TestCase):
    @staticmethod
    def inputs(use_video=True, use_audio=True):
        video = tf.zeros((1, 2, 32, 64, 4)) if use_video else tf.zeros((1, 0))
        audio = tf.zeros((1, 2, 112, 112, 1)) if use_audio else tf.zeros((1, 0))
        return video, audio

    def build_model(self, **kwargs):
        return EfficientAVSR(
            vocab_size=8, n_frames=4, temporal_filters=8,
            temporal_dilations=(1,), audio_output_dim=8,
            predictor_hidden=8, **kwargs,
        )

    def test_backbones_and_fusions_emit_one_logit_per_window(self):
        for backbone in ("shufflenet_v2", "mobilenet_v2"):
            for fusion in ("concat", "sum", "gated"):
                with self.subTest(backbone=backbone, fusion=fusion):
                    output = self.build_model(visual_backbone=backbone, fusion=fusion)(self.inputs())
                    self.assertEqual(output.shape, (2, 8))

    def test_single_modality_models(self):
        for use_video, use_audio in ((True, False), (False, True)):
            with self.subTest(video=use_video, audio=use_audio):
                model = self.build_model(use_video=use_video, use_audio=use_audio)
                self.assertEqual(model(self.inputs(use_video, use_audio)).shape, (2, 8))

    def test_audio_only_restored_runner_accepts_thirteen_windows(self):
        model = self.build_model(use_video=False, use_audio=True, audio_width_mult=.125)
        inputs = (tf.zeros((1, 0)), tf.random.stateless_uniform((1, 13, 112, 112, 1), (42, 1), maxval=255.))
        expected = np.asarray(model(inputs, training=False))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.keras')
            model.save(path)
            runner = KerasRunner(path)
            actual = runner.predict(inputs)
            self.assertEqual(actual.shape, (13, 8))
            np.testing.assert_array_equal(actual, expected)
            for windows in (1, 3):
                values = (tf.zeros((1, 0)), inputs[1][:, :windows])
                self.assertEqual(runner.predict(values).shape, (windows, 8))

    def test_audio_only_graph_with_dynamic_feature_shape(self):
        model = self.build_model(use_video=False, use_audio=True, audio_width_mult=.125)
        inputs = self.inputs(False, True)
        expected = np.asarray(model(inputs, training=False))
        @tf.function(input_signature=[tf.TensorSpec((None, 0), tf.float32),
                                      tf.TensorSpec((None, None, None, None, 1), tf.float32)])
        def forward(video, audio):
            return model((video, audio), training=False)
        np.testing.assert_allclose(forward(*inputs), expected, rtol=1e-5, atol=1e-6)

    def test_audio_only_rejects_malformed_audio_not_disabled_video(self):
        model = self.build_model(use_video=False, use_audio=True, audio_width_mult=.125)
        with self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
            model((tf.zeros((1, 0)), tf.zeros((1, 13))), training=False)

    def test_compiled_serialization_and_ctc_training(self):
        model = self.build_model()
        inputs = self.inputs()
        model(inputs)
        model.compile(
            optimizer=tf_keras.optimizers.AdamW(3e-4, weight_decay=1e-2),
            loss=BatchUnsqueezeCTCLoss(time_dim=2, blank_index=7),
        )
        labels = np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2]], dtype=np.int32)
        loss = model.train_on_batch(inputs, labels)
        self.assertTrue(np.isfinite(loss))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.keras")
            model.save(path)
            restored = tf_keras.saving.load_model(path)
            self.assertEqual(restored(inputs).shape, (2, 8))

    def test_full_int8_tflite_supports_dynamic_sentence_lengths(self):
        model = self.build_model()
        model(self.inputs())

        @tf.function(input_signature=[
            tf.TensorSpec((None, None, 32, 64, 4), tf.float32, name="video"),
            tf.TensorSpec((None, None, 112, 112, 1), tf.float32, name="audio"),
        ])
        def serving(video, audio):
            return {"logits": model((video, audio), training=False)}

        converter = tf.lite.TFLiteConverter.from_concrete_functions(
            [serving.get_concrete_function()], model
        )
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: iter([
            [np.zeros((1, 2, 32, 64, 4), np.float32), np.zeros((1, 2, 112, 112, 1), np.float32)]
        ])
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.int8.tflite")
            with open(path, "wb") as model_file:
                model_file.write(converter.convert())
            runner = TFLiteRunner(path)
            for windows in (2, 3):
                inputs = (
                    np.zeros((1, windows, 32, 64, 4), np.float32),
                    np.zeros((1, windows, 112, 112, 1), np.float32),
                )
                self.assertEqual(runner.predict(inputs).shape, (windows, 8))

    def test_tflite_recipe_sidecar_resolves_after_relocation(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = os.path.join(directory, "model.tflite")
            recipe_name = "model.tflite.recipe.yaml"
            recipe_path = os.path.join(directory, recipe_name)
            open(model_path, "wb").close()
            with open(recipe_path, "w", encoding="utf-8") as recipe_file:
                recipe_file.write("data_params: {}\n")
            with open(model_path + ".json", "w", encoding="utf-8") as metadata_file:
                json.dump({"recipe": recipe_name}, metadata_file)
            self.assertEqual(resolve_recipe(model_path), recipe_path)


if __name__ == "__main__":
    unittest.main()
