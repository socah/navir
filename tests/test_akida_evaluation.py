import unittest
from unittest.mock import Mock, patch

import numpy as np

from utils.akida_evaluation import HostSNNRunner, GuardedQuantizedRunner


class AkidaEvaluationTests(unittest.TestCase):
    def reference(self):
        return Mock(backend="keras_modular_qat", model_size_bytes=10, parameter_count=2,
                    predict=Mock(return_value=np.array([[[1., 2.], [3., 4.]]])))

    def test_sentence_adapter_preserves_batch_window_frame_order_and_audio_fusion(self):
        runner = HostSNNRunner.__new__(HostSNNRunner)
        runner.video, runner.audio, runner.frames, runner.temporal = True, True, 2, "cnn"
        image = Mock(forward=Mock(side_effect=lambda values: values))
        temporal = Mock(forward=Mock(side_effect=lambda values: values.sum(axis=1)))
        spec = Mock(forward=Mock(side_effect=lambda values: values))
        head = Mock(predict=Mock(side_effect=lambda values: values.sum(axis=-1, keepdims=True).astype(float)))
        runner.components = {"image_encoder_q": image, "video_encoder_q": temporal,
                             "spec_encoder_q": spec, "predictor_q": head}
        runner.input_scales = {"predictor_q": 1}
        runner.output_units = {name: (1, None) for name in runner.components}
        video = np.arange(12).reshape(2, 3, 1, 1, 2)
        audio = np.full((2, 3, 1, 1, 1), 10)
        actual = runner.predict((video, audio))
        np.testing.assert_equal(actual[:, :, 0], video.sum(axis=(2, 3, 4)) + 10)
        np.testing.assert_equal(image.forward.call_args.args[0].ravel(), np.arange(12))
        self.assertEqual(actual.shape, (2, 3, 1))
        head.forward.assert_not_called()  # Raw potentials must not be CTC logits.
        with self.assertRaisesRegex(ValueError, "matching"):
            runner.predict((video, audio[:, :2]))
        with self.assertRaisesRegex(ValueError, "frame count"):
            runner.predict((video[..., :1], audio))

    def test_audio_only_flatten_and_input_validation(self):
        runner = HostSNNRunner.__new__(HostSNNRunner)
        runner.video, runner.audio, runner.frames, runner.temporal = False, True, 2, "flatten"
        runner.components = {"spec_encoder_q": Mock(forward=lambda value: value),
                             "predictor_q": Mock(predict=lambda value: value.astype(float))}
        runner.input_scales = {"predictor_q": 1}
        runner.output_units = {"spec_encoder_q": (1, None)}
        inputs = (np.zeros((1, 0)), np.ones((1, 4, 1, 1, 1)))
        self.assertEqual(runner.predict(inputs).shape, (1, 4, 1))
        for value in (-1, 256, np.nan):
            with self.assertRaisesRegex(ValueError, "uint8 range"):
                HostSNNRunner._uint8(np.array([value]))

    def test_quantizer_units_and_fractional_feature_encoding(self):
        qml_relu = type("QuantizedReLU", (), {"max_value": 6.0,
                        "out_quantizer": type("Quantizer", (), {"frac_bits": np.array(1), "signed": False})()})()
        legacy_relu = type("QuantizedReLU", (), {"max_value_": 6.0, "bitwidth": 4})()
        self.assertEqual(HostSNNRunner._output_units(Mock(layers=[qml_relu])), (0.5, 6.0))
        self.assertEqual(HostSNNRunner._output_units(Mock(layers=[legacy_relu])), (0.4, 6.0))
        runner = HostSNNRunner.__new__(HostSNNRunner)
        component = Mock(forward=Mock(side_effect=lambda value: value))
        runner.components = {"encoder": component}
        runner.input_scales, runner.output_units = {"encoder": 2.5}, {"encoder": (0.4, 6.0)}
        np.testing.assert_allclose(runner._features("encoder", np.array([0.4, 1.2])), [0.4, 1.2])
        np.testing.assert_equal(component.forward.call_args.args[0], [1, 3])

    def test_auto_chooses_host_only_after_parity_and_speed_advantage(self):
        for host_seconds, expected in ((1, "akida_host_snn"), (4, "keras_modular_qat")):
            reference = self.reference()
            host = Mock(backend="akida_host_snn", predict=Mock(return_value=reference.predict.return_value.copy()))
            # Constructor timing, then reference and host forward timings.
            times = [0, 0.1, 1, 3, 4, 4 + host_seconds]
            with patch("utils.akida_evaluation.time.perf_counter", side_effect=times):
                runner = GuardedQuantizedRunner(reference, lambda: host, samples=1)
                runner.decoder_check = lambda a, b: True
                runner.predict(None)
            self.assertEqual(runner.backend, expected)
            self.assertTrue(runner.validation_report["parity_passed"])
            self.assertEqual(runner.validation_report["checked_samples"], 1)

    def test_mismatch_and_conversion_failure_fall_back_or_raise(self):
        for policy in ("auto", "host-snn"):
            for failure in ("conversion", "logits", "decoder", "state"):
                with self.subTest(policy=policy, failure=failure):
                    reference = self.reference()
                    host = Mock(backend="akida_host_snn")
                    value = reference.predict.return_value.copy()
                    host.predict.return_value = value + (10 if failure == "logits" else 0)
                    if failure == "state":
                        host.predict.side_effect = [value, value + 1e-6]
                    factory = Mock(side_effect=ValueError("unsupported conversion")) if failure == "conversion" else lambda: host
                    def run():
                        runner = GuardedQuantizedRunner(reference, factory, policy, samples=1)
                        runner.decoder_check = lambda a, b: failure != "decoder"
                        result = runner.predict(None)
                        self.assertEqual(runner.backend, "keras_modular_qat")
                        self.assertFalse(runner.validation_report["parity_passed"])
                        self.assertIsNotNone(runner.validation_report["failure"])
                        np.testing.assert_equal(result, value)
                    if policy == "host-snn":
                        with self.assertRaises(ValueError):
                            run()
                    else:
                        run()

    def test_insufficient_prefix_does_not_authorize_host_backend(self):
        reference = self.reference()
        host = Mock(backend="akida_host_snn", predict=Mock(return_value=reference.predict.return_value.copy()))
        runner = GuardedQuantizedRunner(reference, lambda: host, samples=2)
        runner.predict(None)
        self.assertEqual(runner.backend, "keras_modular_qat")
        self.assertFalse(runner.validation_report["parity_passed"])


if __name__ == "__main__":
    unittest.main()
