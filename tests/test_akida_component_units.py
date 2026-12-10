import unittest
import ast
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from utils.akida_component_units import output_unit, encode_features, RealUnitSNN, convert_component_set


class ComponentUnitTests(unittest.TestCase):

    def quantized(self, frac=1, signed=False):
        quantizer = type('Quantizer', (), {'frac_bits': np.asarray(frac), 'signed': signed})()
        layer = type('QuantizedReLU', (), {'out_quantizer': quantizer})()
        return Mock(layers=[layer])

    def snn(self, output):
        model = Mock()
        model.to_dict.return_value = {'layers': [{'parameters': {'input_bits': 4}}]}
        model.forward.return_value = np.asarray(output, dtype=np.uint8)
        model.predict.return_value = np.asarray(output, dtype=np.float32)
        return model

    def test_units_come_from_quantizers_not_dtype(self):
        self.assertEqual(output_unit(self.quantized(1)), .5)
        self.assertEqual(output_unit(self.quantized(2)), .25)
        last = type('QuantizedReLU', (), {'max_value_': 6., 'bitwidth': 4})()
        self.assertEqual(output_unit(Mock(layers=[last])), .4)
        for model in (self.quantized([1, 2]), self.quantized(1, signed=True), Mock(layers=[object()])):
            with self.assertRaises(ValueError):
                output_unit(model)

    def test_encoder_dequantizes_and_temporal_reencodes_without_truncating(self):
        image_model = self.snn([[[[8]]], [[[4]]]])
        image = RealUnitSNN(image_model, output_step=.5)
        real = image.predict(np.zeros((2, 2, 2, 1)))
        np.testing.assert_equal(real, [[4.], [2.]])
        temporal_model = self.snn([[[[3]]]])
        temporal = RealUnitSNN(temporal_model, input_unit=.5, output_step=.4, transpose=True)
        result = temporal.predict(real.reshape(1, 2, 1, 1))
        values = temporal_model.forward.call_args.args[0]
        self.assertEqual(values.shape, (1, 1, 2, 1))
        np.testing.assert_equal(values.ravel(), [8, 4])
        np.testing.assert_allclose(result, [[1.2]])

    def test_legacy_unit_preserves_the_stored_float32_step(self):
        last = type('QuantizedReLU', (), {'max_value_': 6., 'bitwidth': 4,
                                         'step': np.float32(.4)})()
        self.assertEqual(output_unit(Mock(layers=[last])), float(np.float32(.4)))

    def test_head_uses_sdk_predict_not_raw_potentials(self):
        model = self.snn([[2, 5]])
        component = RealUnitSNN(model, input_unit=.4)
        component.predict([[.4, 1.2]])
        np.testing.assert_equal(model.predict.call_args.args[0], [[1, 3]])
        model.forward.assert_not_called()

    def test_feature_overflow_off_grid_and_nonfinite_values_fail(self):
        for values in ([.3], [-.4], [6.4], [np.nan], [np.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                encode_features(values, .4, maximum=15)
        np.testing.assert_equal(encode_features(np.array([1.2], np.float32), .4, 15), [3])

    def test_mixed_grids_keep_real_keras_head_without_audio_rounding(self):
        models = {'image_encoder_q': self.quantized(1), 'spec_encoder_q': self.quantized(2),
                  'predictor_q': object()}
        with patch('utils.akida_component_units.convert_in_real_units') as convert:
            with self.assertWarnsRegex(RuntimeWarning, 'hybrid'):
                components, contract = convert_component_set(models)
        self.assertIs(components['predictor_q'], models['predictor_q'])
        self.assertEqual(contract['head_runtime'], 'keras_qat')
        self.assertEqual(convert.call_count, 2)

    def test_audio_only_and_flatten_video_scale_predictor(self):
        for name in ('spec_encoder_q', 'image_encoder_q'):
            models = {name: self.quantized(2), 'predictor_q': object()}
            with patch('utils.akida_component_units.convert_in_real_units') as convert:
                _, contract = convert_component_set(models)
            self.assertEqual(contract['head_runtime'], 'snn')
            self.assertEqual(convert.call_args.args, (models['predictor_q'], .25))


if __name__ == '__main__':
    unittest.main()
