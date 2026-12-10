import os
import tempfile
import unittest

import numpy as np
import tensorflow as tf
import tf_keras

from models.modular_model import ModularModel


def make_encoder(input_shape, output_size):
    inputs = tf_keras.Input(shape=input_shape)
    outputs = tf_keras.layers.Dense(output_size)(tf_keras.layers.Flatten()(inputs))
    return tf_keras.Model(inputs, outputs)


def module_params(image=True, audio=True):
    def encoder(shape, size):
        return {
            "_target_": "tests.test_modular_model_fusion.make_encoder",
            "input_shape": shape,
            "output_size": size,
        }

    return {
        "image_enc": encoder([2, 2, 1], 3) if image else None,
        "spec_enc": encoder([2, 2, 1], 4) if audio else None,
        "video_enc": {"type": "flatten", "cnn": None},
        "predictor_head": {"hidden_sizes": [5], "activation_max_value": 6.0},
    }


class ModularModelFusionTests(unittest.TestCase):
    @staticmethod
    def inputs():
        return (
            tf.zeros((2, 2, 2, 2, 2)),
            tf.zeros((2, 2, 2, 2, 1)),
        )

    def test_concat_preserves_original_predictor_architecture(self):
        implicit = ModularModel(vocab_size=7, n_frames=2, module_params=module_params())
        explicit = ModularModel(
            vocab_size=7,
            n_frames=2,
            module_params=module_params(),
            fusion_mode="concat",
        )

        for model in (implicit, explicit):
            self.assertEqual(model.predictor.input_shape, (None, 10))
            self.assertEqual(model.predictor.count_params(), 97)
            self.assertEqual(
                [type(layer) for layer in model.predictor.layers],
                [
                    tf_keras.layers.InputLayer,
                    tf_keras.layers.Dense,
                    tf_keras.layers.ReLU,
                    tf_keras.layers.Dense,
                ],
            )

    def test_sum_and_gated_fusion_shapes(self):
        for fusion_mode in ("sum", "gated"):
            with self.subTest(fusion_mode=fusion_mode):
                model = ModularModel(
                    vocab_size=7,
                    n_frames=2,
                    module_params=module_params(),
                    fusion_mode=fusion_mode,
                    fusion_dim=8,
                )
                outputs, inputs = model(self.inputs(), return_module_inputs=True)
                self.assertEqual(outputs.shape, (4, 7))
                self.assertEqual(len(model.predictor.inputs), 2)
                self.assertEqual(inputs["predictor"][0].shape, (4, 6))
                self.assertEqual(inputs["predictor"][1].shape, (4, 4))
                self.assertEqual(model.predictor.get_layer("fusion").output_shape, (None, 8))

    def test_fusion_config_validation(self):
        with self.assertRaisesRegex(ValueError, "Unsupported fusion_mode"):
            ModularModel(7, module_params=module_params(), fusion_mode="attention")
        for fusion_dim in (None, 0, -1, 1.5, True):
            with self.subTest(fusion_dim=fusion_dim):
                with self.assertRaisesRegex(ValueError, "fusion_dim"):
                    ModularModel(
                        7,
                        module_params=module_params(),
                        fusion_mode="sum",
                        fusion_dim=fusion_dim,
                    )
        with self.assertRaisesRegex(ValueError, "requires both encoders"):
            ModularModel(
                7,
                module_params=module_params(audio=False),
                fusion_mode="gated",
                fusion_dim=8,
            )

    def test_config_and_saved_model_round_trip(self):
        model = ModularModel(
            vocab_size=7,
            n_frames=2,
            module_params=module_params(),
            fusion_mode="gated",
            fusion_dim=8,
        )
        inputs = self.inputs()
        expected = model(inputs).numpy()
        config = model.get_config()
        self.assertEqual(config["fusion_mode"], "gated")
        self.assertEqual(config["fusion_dim"], 8)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.keras")
            model.save(path)
            restored = tf_keras.saving.load_model(path)

        self.assertEqual(restored.fusion_mode, "gated")
        self.assertEqual(restored.fusion_dim, 8)
        np.testing.assert_allclose(restored(inputs).numpy(), expected, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
