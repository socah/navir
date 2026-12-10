import os
import tempfile
import unittest
import argparse
import json
from unittest.mock import patch

import numpy as np
import tensorflow as tf
import tf_keras
from omegaconf import OmegaConf
from pathlib import Path

from models.audio_backbones import AudioResidualBlock, FrequencyPreservingPooling, SubSpectralNormalization, VGGAudioEncoder
from models.efficient_avsr import EfficientAVSR
from utils.custom_ctc_loss import BatchUnsqueezeCTCLoss
from utils.inference_backends import TFLiteRunner
from scripts.deployment.export_tflite import main as export_tflite


class AudioBackboneTests(unittest.TestCase):
    @staticmethod
    def inputs(windows=2):
        return tf.zeros((1, 0)), tf.random.uniform((1, windows, 112, 112, 1), maxval=255.0)

    @staticmethod
    def model(backbone):
        return EfficientAVSR(
            vocab_size=8, use_video=False, audio_backbone=backbone,
            audio_pooling="frequency_preserving" if backbone == "mobile" else "global_average",
            audio_width_mult=0.125, audio_base_channels=8, audio_output_dim=16,
            predictor_hidden_sizes=[16, 8],
        )

    def test_pooling_preserves_frequency_position(self):
        inputs = np.arange(2 * 4 * 3 * 2, dtype=np.float32).reshape(2, 4, 3, 2)
        expected = inputs.mean(axis=1).reshape(2, 6)
        np.testing.assert_allclose(FrequencyPreservingPooling()(inputs).numpy(), expected)
        shifted = np.roll(inputs, 1, axis=2)
        self.assertFalse(np.array_equal(FrequencyPreservingPooling()(shifted).numpy(), expected))

    def test_subspectral_normalization_matches_reference_channel_band_order(self):
        inputs = np.arange(2 * 8 * 3 * 2, dtype=np.float32).reshape(2, 8, 3, 2)
        layer = SubSpectralNormalization(groups=2)
        layer(inputs)
        layer.norm.moving_mean.assign([1, 2, 3, 4])
        layer.norm.moving_variance.assign([2, 3, 4, 5])
        layer.norm.gamma.assign([1, 2, 3, 4])
        layer.norm.beta.assign([4, 3, 2, 1])
        # Reference PyTorch folds N,C,F,T into N,C*groups,F/groups,T.
        folded = inputs.transpose(0, 3, 1, 2).reshape(2, 4, 4, 3)
        expected = (folded - np.array([1, 2, 3, 4])[None, :, None, None])
        expected /= np.sqrt(np.array([2, 3, 4, 5])[None, :, None, None] + 1e-5)
        expected = expected * np.array([1, 2, 3, 4])[None, :, None, None] + np.array([4, 3, 2, 1])[None, :, None, None]
        expected = expected.reshape(2, 2, 8, 3).transpose(0, 2, 3, 1)
        np.testing.assert_allclose(layer(inputs).numpy(), expected, rtol=1e-5)
        with self.assertRaises(ValueError):
            SubSpectralNormalization(groups=5)(tf.zeros((1, 14, 4, 2)))

    def test_residual_path_restores_identity_when_convolutions_are_zero(self):
        inputs = tf.ones((2, 8, 8, 4))
        layer = AudioResidualBlock(4)
        layer(inputs)
        layer.conv1.kernel.assign(tf.zeros_like(layer.conv1.kernel))
        layer.conv2.kernel.assign(tf.zeros_like(layer.conv2.kernel))
        np.testing.assert_allclose(layer(inputs).numpy(), inputs.numpy())

    def test_subspectral_dynamic_batch_time_and_gradients(self):
        layer = SubSpectralNormalization(groups=2)
        layer(tf.zeros((1, 8, 3, 2)))
        @tf.function(input_signature=[tf.TensorSpec((None, 8, None, 2), tf.float32)])
        def forward(inputs):
            return layer(inputs, training=False)
        for batch, time in ((1, 3), (13, 7)):
            inputs = tf.random.stateless_uniform((batch, 8, time, 2), (42, time))
            np.testing.assert_allclose(forward(inputs), layer(inputs, training=False), rtol=1e-5, atol=1e-6)
        with tf.GradientTape() as tape:
            inputs = tf.Variable(tf.ones((2, 8, 3, 2)))
            loss = tf.reduce_sum(layer(inputs, training=True))
        self.assertIsNotNone(tape.gradient(loss, inputs))

    def test_subspectral_shape_metadata_does_not_use_strided_slice(self):
        layer = SubSpectralNormalization(groups=2)
        layer(tf.zeros((1, 8, 3, 2)))
        @tf.function(input_signature=[tf.TensorSpec((None, 8, None, 2), tf.float32)])
        def forward(inputs):
            return layer(inputs, training=False)
        operations = forward.get_concrete_function().graph.get_operations()
        self.assertFalse(any(operation.type == 'StridedSlice' for operation in operations))
        unpack = [operation for operation in operations if operation.type == 'Unpack']
        self.assertTrue(unpack)
        self.assertTrue(all('CPU:0' in operation.device for operation in unpack))

    def test_bcresnet_thirteen_window_audio_only_roundtrip(self):
        model = self.model('bcresnet')
        inputs = self.inputs(windows=13)
        expected = np.asarray(model(inputs, training=False))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.keras')
            model.save(path)
            restored = tf_keras.saving.load_model(path, compile=False)
            np.testing.assert_array_equal(restored(inputs, training=False), expected)
            self.assertEqual(restored(self.inputs(windows=3)).shape, (3, 8))

    def test_backbones_train_and_roundtrip_compiled_checkpoints(self):
        for backbone in ("mobile", "bcresnet", "resnet18", "vgg"):
            with self.subTest(backbone=backbone):
                tf_keras.backend.clear_session()
                tf_keras.utils.set_random_seed(42)
                inputs = self.inputs()
                model = self.model(backbone)
                model(inputs)
                model.compile(optimizer=tf_keras.optimizers.Adam(1e-3),
                              loss=BatchUnsqueezeCTCLoss(blank_index=7))
                labels = np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2]], dtype=np.int32)
                before = model.audio_encoder.trainable_variables[0].numpy().copy()
                self.assertTrue(np.isfinite(model.train_on_batch(inputs, labels)))
                self.assertFalse(np.array_equal(before, model.audio_encoder.trainable_variables[0].numpy()))
                expected = model(inputs).numpy()
                with tempfile.TemporaryDirectory() as directory:
                    path = os.path.join(directory, "model.keras")
                    model.save(path)
                    restored = tf_keras.saving.load_model(path)
                    np.testing.assert_allclose(restored(inputs).numpy(), expected, rtol=1e-5, atol=1e-6)
                    self.assertEqual(restored(self.inputs(windows=3)).shape, (3, 8))

    def test_backbones_export_native_full_int8_with_dynamic_window_count(self):
        for backbone in ("mobile", "bcresnet", "resnet18", "vgg"):
            with self.subTest(backbone=backbone):
                tf_keras.backend.clear_session()
                model = self.model(backbone)
                model(self.inputs())

                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = os.path.join(directory, "model.keras")
                    model.save(checkpoint)
                    recipe = os.path.join(directory, "recipe.yaml")
                    Path(recipe).write_text("data_params:\n  use_video: false\n  use_audio: true\n")
                    for precision in ("fp32", "int8"):
                        path = os.path.join(directory, f"model_{precision}.tflite")
                        with patch("scripts.deployment.export_tflite.SentenceDataset") as dataset:
                            dataset.return_value.create_tf_dataset.return_value = [(self.inputs(), None)]
                            export_tflite(argparse.Namespace(checkpoint=checkpoint, recipe=recipe, output=path,
                                                            precision=precision, representative_batches=1))
                        self.assertEqual(set(json.loads(Path(path + ".json").read_text())["input_specs"]), {"audio"})
                        runner = TFLiteRunner(path)
                        self.assertEqual(runner.precision, precision)
                        for windows in (2, 3):
                            inputs = self.inputs(windows)
                            output = runner.predict(inputs)
                            self.assertEqual(output.shape, (windows, 8))
                            self.assertTrue(np.all(np.isfinite(output)))
                            if precision == "fp32":
                                np.testing.assert_allclose(output, model(inputs).numpy(), rtol=1e-4, atol=1e-5)

    def test_resnet_and_akidanet18_controls_match_projection_and_head(self):
        from models.modular_model import ModularModel
        root = Path(__file__).resolve().parents[1]
        config = OmegaConf.merge(
            OmegaConf.load(root / "recipes/paper/grid_unseen.yaml"),
            OmegaConf.load(root / "recipes/paper/modalities/noisy_audio.yaml"),
            OmegaConf.load(root / "recipes/resubmission/akida/audio_akidanet18.yaml"),
        )
        model = ModularModel(vocab_size=8, n_frames=15, module_params=config.model.module_params)
        self.assertEqual(model.spec_encoder.output_shape, (None, 512))
        self.assertEqual(model(self.inputs()).shape, (2, 8))
        dense_widths = [layer.units for layer in model.predictor.layers if isinstance(layer, tf_keras.layers.Dense)]
        self.assertEqual(dense_widths, [512, 256, 8])

    def test_video_only_export_omits_inactive_audio(self):
        model = EfficientAVSR(vocab_size=8, n_frames=4, use_audio=False,
                              temporal_filters=8, temporal_dilations=(1,), predictor_hidden=8)
        inputs = (tf.zeros((1, 2, 32, 64, 4)), tf.zeros((1, 0)))
        model(inputs)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = os.path.join(directory, "model.keras")
            model.save(checkpoint)
            recipe = os.path.join(directory, "recipe.yaml")
            Path(recipe).write_text("data_params:\n  use_video: true\n  use_audio: false\n")
            output = os.path.join(directory, "model.tflite")
            with patch("scripts.deployment.export_tflite.SentenceDataset") as dataset:
                dataset.return_value.create_tf_dataset.return_value = [(inputs, None)]
                export_tflite(argparse.Namespace(checkpoint=checkpoint, recipe=recipe, output=output,
                                                precision="int8", representative_batches=1))
            metadata = json.loads(Path(output + ".json").read_text())
            self.assertEqual(set(metadata["input_specs"]), {"video"})
            runner = TFLiteRunner(output)
            self.assertEqual(runner.precision, "int8")
            self.assertEqual(runner.predict(inputs).shape, (2, 8))

    def test_vgg_matches_actual_akidanet_v1_block_geometry_and_pooling(self):
        from models.modular_model import ModularModel
        root = Path(__file__).resolve().parents[1]
        config = OmegaConf.merge(OmegaConf.load(root / "recipes/paper/grid_unseen.yaml"),
                                OmegaConf.load(root / "recipes/paper/modalities/noisy_audio.yaml"))
        reference = ModularModel(vocab_size=8, n_frames=15, module_params=config.model.module_params)
        encoder = VGGAudioEncoder()
        encoder(tf.zeros((1, 112, 112, 1)))
        reference_blocks = [layer for layer in reference.spec_encoder.layers
                            if isinstance(layer, (tf_keras.layers.Conv2D, tf_keras.layers.SeparableConv2D))]
        vgg_blocks = [layer for layer in encoder.encoder.layers if isinstance(layer, tf_keras.layers.Conv2D)]
        self.assertEqual(len(reference_blocks), 14)
        self.assertEqual(len(vgg_blocks), 14)
        for original, conventional in zip(reference_blocks, vgg_blocks):
            self.assertEqual(original.filters, conventional.filters)
            self.assertEqual(original.strides, conventional.strides)
            self.assertEqual(original.kernel_size, conventional.kernel_size)
            self.assertEqual(original.padding, conventional.padding)
            self.assertEqual(original.output_shape[1:], conventional.output_shape[1:])
        layers = encoder.encoder.layers
        last_conv = layers.index(vgg_blocks[-1])
        self.assertIsInstance(layers[last_conv + 1], tf_keras.layers.GlobalAveragePooling2D)
        self.assertIsInstance(layers[last_conv + 2], tf_keras.layers.BatchNormalization)
        self.assertIsNone(layers[last_conv + 3].max_value)
        self.assertEqual(len(encoder.encoder.output_shape), 2)
        self.assertEqual(encoder.encoder.output_shape[-1], 512)
        model = self.model("vgg")
        activations = [layer for layer in model.audio_encoder.encoder.layers + model.predictor.layers
                       if isinstance(layer, tf_keras.layers.ReLU)]
        self.assertEqual(len(activations), 17)  # 14 trunk, one projection, two head layers.
        for layer in activations:
            self.assertIsNone(layer.max_value)
            np.testing.assert_array_equal(layer(tf.constant([-1.0, 12.0])).numpy(), [0.0, 12.0])


if __name__ == "__main__":
    unittest.main()
