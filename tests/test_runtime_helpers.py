import unittest
from unittest.mock import Mock
import numpy as np

from tests.compat import REPRO_ROOT, load_functions_from_source


BENCHMARK_HELPERS = load_functions_from_source(
    REPRO_ROOT / "benchmarking" / "benchmark_runtime.py",
    ["make_window_inputs"],
)
BACKEND_HELPERS = load_functions_from_source(
    REPRO_ROOT / "utils" / "inference_backends.py",
    ["is_modular_recipe", "audit_tflite_precision"],
)


class FakeTensor:
    def __init__(self, shape, selection=None):
        self.shape = shape
        self.selection = selection

    def __getitem__(self, selection):
        shape = tuple(
            1
            if isinstance(item, slice)
            and item.start is not None
            and item.stop == item.start + 1
            else size
            for size, item in zip(self.shape, selection)
        )
        return FakeTensor(shape, selection)


class RuntimeHelperTests(unittest.TestCase):
    def test_int8_io_does_not_hide_float_conv3d_execution(self):
        audit = BACKEND_HELPERS["audit_tflite_precision"]
        audit.__globals__["np"] = np
        interpreter = Mock()
        interpreter.get_tensor_details.return_value = [
            {"index": 0, "dtype": np.int8}, {"index": 1, "dtype": np.float32},
            {"index": 2, "dtype": np.float32}, {"index": 3, "dtype": np.int8},
        ]
        interpreter._get_ops_details.return_value = [
            {"op_name": "DEQUANTIZE", "inputs": [0], "outputs": [1]},
            {"op_name": "CONV_3D", "inputs": [1, -1], "outputs": [2]},
            {"op_name": "QUANTIZE", "inputs": [2], "outputs": [3]},
            {"op_name": "DELEGATE", "inputs": [1], "outputs": [2]},
        ]
        report = audit(interpreter, "int8")
        self.assertEqual(report["internal_precision"], "mixed_float_integer")
        self.assertEqual([op["operator"] for op in report["floating_point_operators"]],
                         ["DEQUANTIZE", "CONV_3D", "QUANTIZE"])
        interpreter.get_tensor_details.return_value = [{"index": 0, "dtype": np.int8}]
        interpreter._get_ops_details.return_value = [{"op_name": "CONV_2D", "inputs": [0], "outputs": [0]}]
        self.assertEqual(audit(interpreter, "int8")["internal_precision"], "int8")

    def test_multimodal_window_inputs_contain_exactly_one_window(self):
        video = FakeTensor((1, 3, 2))
        audio = FakeTensor((1, 3, 4))

        windows = BENCHMARK_HELPERS["make_window_inputs"]((video, audio), 2)

        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0][0].shape, (1, 1, 2))
        self.assertEqual(windows[0][1].shape, (1, 1, 4))
        self.assertEqual(windows[1][0].selection[1], slice(1, 2))

    def test_concatenated_window_inputs_slice_the_leading_time_axis(self):
        inputs = FakeTensor((3, 2))

        windows = BENCHMARK_HELPERS["make_window_inputs"](
            inputs, 3, concat_modalities=True
        )

        self.assertEqual([window.shape for window in windows], [(1, 2)] * 3)
        self.assertEqual(windows[2].selection[0], slice(2, 3))

    def test_modular_recipe_detection_is_specific_to_model_target(self):
        is_modular = BACKEND_HELPERS["is_modular_recipe"]

        self.assertTrue(is_modular({"model": {"_target_": "models.modular_model.ModularModel"}}))
        self.assertFalse(is_modular({"model": {"_target_": "models.efficient_avsr.EfficientAVSR"}}))
        self.assertFalse(is_modular(None))


if __name__ == "__main__":
    unittest.main()
