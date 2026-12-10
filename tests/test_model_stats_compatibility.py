import types
import unittest

from tests.compat import (
    ORIGINAL_AVAILABLE,
    ORIGINAL_ROOT,
    REPRO_ROOT,
    load_functions_from_source,
    load_module,
)


class Conv2D:
    pass


class BatchNormalization:
    pass


class Dense:
    pass


class Unsupported:
    pass


def fake_tf_keras():
    layers = types.SimpleNamespace(
        Conv2D=Conv2D,
        BatchNormalization=BatchNormalization,
        Dense=Dense,
        TimeDistributed=type("TimeDistributed", (), {}),
        Conv3D=type("Conv3D", (), {}),
        DepthwiseConv2D=type("DepthwiseConv2D", (), {}),
        SeparableConv2D=type("SeparableConv2D", (), {}),
        Conv1D=type("Conv1D", (), {}),
        Bidirectional=type("Bidirectional", (), {}),
        GRU=type("GRU", (), {}),
        LSTM=type("LSTM", (), {}),
        DepthwiseConv1D=type("DepthwiseConv1D", (), {}),
        MultiHeadAttention=type("MultiHeadAttention", (), {}),
        Embedding=type("Embedding", (), {}),
    )
    module = types.ModuleType("tf_keras")
    module.layers = layers
    module.Model = type("Model", (), {})
    return module


def make_layer(layer_type, **attributes):
    layer = layer_type()
    for name, value in attributes.items():
        setattr(layer, name, value)
    return layer


class FlopHelperCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        replacements = {
            "tf_keras": fake_tf_keras(),
            "quantizeml": types.ModuleType("quantizeml"),
            "quantizeml.layers": types.ModuleType("quantizeml.layers"),
        }
        cls.repro = load_module(REPRO_ROOT, "utils/flops.py", "flops_repro", replacements)
        cls.original = (
            load_module(ORIGINAL_ROOT, "utils/flops.py", "flops_original", replacements)
            if ORIGINAL_AVAILABLE
            else None
        )

    def assert_flops(self, layer, expected_flops, description_fragment):
        actual = self.repro.layer_flops(layer)
        if self.original:
            self.assertEqual(actual, self.original.layer_flops(layer))
        self.assertEqual(actual[0], expected_flops)
        self.assertIn(description_fragment, actual[1])

    def test_grouped_conv2d_formula(self):
        layer = make_layer(
            Conv2D,
            kernel_size=(3, 3),
            groups=2,
            input_shape=(None, 8, 8, 4),
            output_shape=(None, 6, 6, 10),
        )
        self.assert_flops(layer, 2 * 3 * 3 * 2 * 10 * 6 * 6, "Conv2D")

    def test_dense_formula_preserves_spatial_steps(self):
        layer = make_layer(Dense, input_shape=(None, 5, 7), units=3)
        self.assert_flops(layer, 2 * 7 * 3 * 5, "Dense")

    def test_batch_norm_treats_dynamic_dimensions_as_one(self):
        layer = make_layer(BatchNormalization, output_shape=(None, None, 4, 3))
        self.assert_flops(layer, 2 * 1 * 4 * 3, "BatchNorm")

    def test_unsupported_layer_returns_zero(self):
        self.assertEqual(self.repro.layer_flops(Unsupported()), (0, ""))
        if self.original:
            self.assertEqual(
                self.repro.layer_flops(Unsupported()), self.original.layer_flops(Unsupported())
            )


class FormattingHelperCompatibilityTests(unittest.TestCase):
    FUNCTION_NAMES = {"_fmt_flops", "_fmt_energy", "_fmt_params"}
    SCRIPTS = (
        "compute_hlr_net_stats.py",
        "compute_landmark_lip_reading_stats.py",
        "compute_lipnet_stats.py",
    )

    def test_formatting_boundaries_are_portable_and_match_original(self):
        cases = {
            "_fmt_flops": [(999, "999 FLOPs"), (1_000, "1.000 KFLOPs"), (1e6, "1.000 MFLOPs")],
            "_fmt_energy": [(999, "999.0 pJ"), (1_000, "1.000 nJ"), (1e6, "1.000 µJ")],
            "_fmt_params": [(999, "999"), (1_000, "1.00 K"), (1e6, "1.00 M")],
        }
        for script in self.SCRIPTS:
            repro = load_functions_from_source(
                REPRO_ROOT / "scripts" / "paper" / script, self.FUNCTION_NAMES
            )
            original = (
                load_functions_from_source(
                    ORIGINAL_ROOT / "scripts" / script, self.FUNCTION_NAMES
                )
                if ORIGINAL_AVAILABLE
                else None
            )
            for function_name, values in cases.items():
                for value, expected in values:
                    with self.subTest(script=script, function=function_name, value=value):
                        self.assertEqual(repro[function_name](value), expected)
                        if original:
                            self.assertEqual(
                                repro[function_name](value), original[function_name](value)
                            )


class OperationWeightingTests(unittest.TestCase):
    def test_syops_are_weighted_by_each_layers_macs(self):
        helper = load_functions_from_source(
            REPRO_ROOT / "scripts" / "paper" / "compute_sparsity.py",
            {"_operation_estimates"},
        )["_operation_estimates"]
        macs, syops = helper(
            {"large": 198.0, "small": 2.0, "batch_norm": 50.0},
            {"large": 0.9, "small": 0.1},
        )
        self.assertEqual(macs, {"large": 99.0, "small": 1.0})
        self.assertAlmostEqual(sum(syops.values()), 89.2)

    def test_separable_convolution_is_split_into_synaptic_stages(self):
        class SeparableConv2D:
            name = "separable"
            output_shape = (None, 4, 5, 8)
            input_shape = (None, 8, 10, 3)
            kernel_size = (3, 3)
            depth_multiplier = 2

        helper = load_functions_from_source(
            REPRO_ROOT / "scripts" / "paper" / "compute_sparsity.py",
            {"_expanded_synaptic_flops"},
        )["_expanded_synaptic_flops"]
        helper.__globals__["tf_keras"] = types.SimpleNamespace(
            layers=types.SimpleNamespace(
                BatchNormalization=BatchNormalization,
                SeparableConv2D=SeparableConv2D,
            )
        )
        layer = SeparableConv2D()
        total_flops = 2 * (3 * 3 * 3 * 2 + 3 * 2 * 8) * 4 * 5
        expanded = helper(types.SimpleNamespace(layers=[layer]), {layer.name: total_flops})
        self.assertEqual(expanded["separable/depthwise"], 2 * 3 * 3 * 3 * 2 * 4 * 5)
        self.assertEqual(sum(expanded.values()), total_flops)


if __name__ == "__main__":
    unittest.main()
