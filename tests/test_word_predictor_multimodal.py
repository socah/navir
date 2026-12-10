import inspect
import unittest
from unittest import mock
import numpy as np

from models import word_predictor_multimodal as module


class WordPredictorMMModelHelpersTest(unittest.TestCase):
    def make_model(self, execution_mode, cpu_backend="legacy"):
        model = module.WordPredictorMMModel.__new__(module.WordPredictorMMModel)
        model.execution_mode = execution_mode
        model.cpu_backend = cpu_backend
        model._prefer_snn_cpu_backend = (
            execution_mode == "cpu" and cpu_backend == "legacy"
        )
        return model

    def test_constructor_signature_is_preserved(self):
        parameters = list(inspect.signature(module.WordPredictorMMModel).parameters)
        self.assertEqual(
            parameters,
            [
                "model_path",
                "image_enc_dev",
                "spec_enc_dev",
                "predictor_dev",
                "video_enc_dev",
                "execution_mode",
                "tf_device",
                "cpu_backend",
            ],
        )

    def test_legacy_cpu_requires_keras_source_for_scale_correct_conversion(self):
        model = self.make_model("cpu")
        snn_model = object()

        with (
            mock.patch.object(module.os.path, "exists", return_value=True),
            mock.patch.object(module.akida, "Model", return_value=snn_model) as load_snn,
            mock.patch.object(module, "_custom_objects") as custom_objects,
            mock.patch.object(module.tf_keras.models, "load_model") as load_keras,
        ):
            loaded = model._load_component(
                "/models", "predictor", "predictor_q", "cnn2snn", required=True
            )

        self.assertIs(loaded, load_keras.return_value)
        load_snn.assert_not_called()
        load_keras.assert_called_once()
        custom_objects.assert_called_once_with('cnn2snn')

    def test_keras_cpu_prefers_keras_when_both_artifacts_exist(self):
        model = self.make_model("cpu", cpu_backend="keras")
        keras_model = object()

        with (
            mock.patch.object(module.os.path, "exists", return_value=True),
            mock.patch.object(module, "_custom_objects", return_value={"layer": object()}),
            mock.patch.object(
                module.tf_keras.models, "load_model", return_value=keras_model
            ) as load_keras,
            mock.patch.object(module.akida, "Model") as load_snn,
        ):
            loaded = model._load_component(
                "/models", "spec encoder", "spec_encoder_q", "quantizeml"
            )

        self.assertIs(loaded, keras_model)
        load_keras.assert_called_once_with(
            "/models/spec_encoder_q.keras", custom_objects={"layer": mock.ANY}, compile=False
        )
        load_snn.assert_not_called()

    def test_keras_mode_refuses_uncontracted_snn_fallback(self):
        model = self.make_model("gpu", cpu_backend="keras")
        snn_model = object()

        def artifact_exists(path):
            return path.endswith(".snn")

        with (
            mock.patch.object(module.os.path, "exists", side_effect=artifact_exists),
            mock.patch.object(module.akida, "Model", return_value=snn_model) as load_snn,
            mock.patch.object(module.tf_keras.models, "load_model") as load_keras,
        ):
            with self.assertRaisesRegex(ValueError, 'component-unit contract'):
                model._load_component(
                    "/models", "image encoder", "image_encoder_q", "quantizeml"
                )

        load_snn.assert_not_called()
        load_keras.assert_not_called()

    def test_mapping_only_occurs_in_akida_mode(self):
        mapped_model = mock.Mock()
        mapped_model.sequences = [object(), object()]

        akida_model = self.make_model("akida")
        self.assertEqual(akida_model._map_component(mapped_model, "device", "predictor"), 2)
        mapped_model.map.assert_called_once_with("device")

        mapped_model.reset_mock()
        cpu_model = self.make_model("cpu")
        self.assertEqual(cpu_model._map_component(mapped_model, "device", "predictor"), 0)
        mapped_model.map.assert_not_called()

    def test_keras_path_keeps_fractional_sensor_and_feature_values(self):
        tfk = module.tf_keras
        image_input = tfk.Input(shape=(1, 1, 1))
        image = tfk.Model(image_input, tfk.layers.Flatten()(image_input) * .5)
        temporal_input = tfk.Input(shape=(2, 1, 1))
        temporal = tfk.Model(temporal_input, tfk.layers.Flatten()(temporal_input))
        head_input = tfk.Input(shape=(2,))
        head = tfk.Model(head_input, head_input * 2)
        model = self.make_model('cpu', 'keras')
        model.tf_device = '/CPU:0'
        model.image_encoder, model.video_encoder, model.spec_encoder, model.predictor = image, temporal, None, head
        np.testing.assert_array_equal(np.asarray(model.predict_preprocessed(np.full((1, 1, 2), .5), None)), [[.5, .5]])

    def test_uncontracted_component_is_not_forwarded(self):
        model = self.make_model('cpu')
        with self.assertRaisesRegex(TypeError, 'Uncontracted component'):
            model._run_model(mock.Mock(), np.ones((1, 2)))

    def test_native_transposed_keras_temporal_layout(self):
        tfk = module.tf_keras
        image_input = tfk.Input(shape=(1, 1, 1))
        image = tfk.Model(image_input, tfk.layers.Flatten()(image_input))
        temporal_input = tfk.Input(shape=(1, 2, 1))
        temporal = tfk.Model(temporal_input, tfk.layers.Flatten()(temporal_input))
        head_input = tfk.Input(shape=(2,))
        model = self.make_model('cpu', 'keras')
        model.tf_device = '/CPU:0'
        model.image_encoder, model.video_encoder, model.spec_encoder = image, temporal, None
        model.predictor = tfk.Model(head_input, head_input * 2)
        np.testing.assert_array_equal(np.asarray(model.predict_preprocessed(np.full((1, 1, 2), .5), None)), [[1., 1.]])


if __name__ == "__main__":
    unittest.main()
