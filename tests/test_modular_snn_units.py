import types
import unittest
from unittest.mock import Mock

import numpy as np
import tf_keras

from models.modular_model import ModularModel, VideoEncoder


class ModularSNNUnitTests(unittest.TestCase):
    def test_temporal_snn_path_keeps_real_fractional_features(self):
        inputs = tf_keras.Input(shape=(2, 1, 1))
        source = tf_keras.Model(inputs, tf_keras.layers.Flatten()(inputs))
        layer = VideoEncoder(mode='cnn', encoder=source)
        layer.encoder_snn = Mock(predict=Mock(return_value=np.array([[.4, 1.2]], np.float32)))
        layer(np.array([[[.5], [1.5]]], np.float32), run_mode='snn')
        np.testing.assert_equal(layer.encoder_snn.predict.call_args.args[0].ravel(), [.5, 1.5])

    def test_modular_snn_head_receives_real_features(self):
        head = Mock(predict=Mock(return_value=np.array([[2., 3.]])))
        fake = types.SimpleNamespace(mode='snn', predictor_snn=head,
            _unpack_inputs=lambda inputs: inputs,
            _encode_video_features=Mock(return_value=np.array([[.4]])),
            _encode_spec_features=Mock(return_value=np.array([[.25]])),
            _prepare_predictor_inputs=lambda video, audio: np.concatenate((video, audio), axis=-1))
        ModularModel.call(fake, (None, None))
        np.testing.assert_equal(head.predict.call_args.args[0], [[.4, .25]])

    def test_temporal_snn_respects_already_transposed_source_layout(self):
        inputs = tf_keras.Input(shape=(1, 2, 1))
        source = tf_keras.Model(inputs, tf_keras.layers.Flatten()(inputs))
        layer = VideoEncoder(mode='cnn', encoder=source)
        layer.encoder_snn = Mock(source_input_shape=(None, 1, 2, 1),
            predict=Mock(return_value=np.array([[.4, 1.2]], np.float32)))
        layer(np.array([[[.5], [1.5]]], np.float32), run_mode='snn')
        self.assertEqual(layer.encoder_snn.predict.call_args.args[0].shape, (1, 1, 2, 1))

    def test_modular_hybrid_head_is_called_as_keras_not_predict(self):
        inputs = tf_keras.Input(shape=(2,))
        head = tf_keras.Model(inputs, inputs * 2)
        fake = types.SimpleNamespace(mode='snn', predictor_snn=head,
            _unpack_inputs=lambda inputs: inputs,
            _encode_video_features=Mock(return_value=np.array([[.4]], np.float32)),
            _encode_spec_features=Mock(return_value=np.array([[.25]], np.float32)),
            _prepare_predictor_inputs=lambda video, audio: np.concatenate((video, audio), axis=-1))
        actual = ModularModel.call(fake, (None, None))
        np.testing.assert_allclose(actual, [[.8, .5]])
