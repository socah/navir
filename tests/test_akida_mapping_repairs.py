import copy
import ast
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from utils.akida_mapping_repairs import dead_input_channels, legalize_dead_thresholds, transpose_temporal


class ArrayLayer:
    def __init__(self, threshold):
        self.threshold = np.array(threshold, dtype=np.int32)

    def get_variable(self, name):
        return self.threshold

    def set_variable(self, name, value):
        self.threshold = value


class FakeModel:
    def __init__(self, data):
        self.data = data
        self.layer = ArrayLayer(data['layers'][0]['variables']['threshold']['data'])

    def to_dict(self):
        return copy.deepcopy(self.data)

    def get_layer(self, name):
        return self.layer


class AkidaMappingRepairTests(unittest.TestCase):
    def test_repair_entry_points_parse_without_loading_hardware(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / 'scripts').glob('*akida*repair*.py'):
            with self.subTest(path=path.name):
                ast.parse(path.read_text(), filename=str(path))

    def model_data(self):
        # Channel 0 has zero depthwise weights; channel 1 has zero pointwise weights.
        return {'layers': [
            {'name': 'bad', 'parameters': {'layer_type': 'Convolutional'}, 'inbounds': [],
             'variables': {'threshold': {'data': [-800000, -900000, 42]}}},
            {'name': 'next', 'parameters': {'layer_type': 'SeparableConvolutional'}, 'inbounds': ['bad'],
             'variables': {'weights': {'data': np.array([0, 2, 3]).reshape(1, 1, 3, 1).tolist()},
                           'weights_pw': {'data': np.array([4, 0, 5]).reshape(1, 1, 3, 1).tolist()}}}]}

    def test_both_depthwise_and_pointwise_dead_channels_are_proven(self):
        data = self.model_data()
        self.assertEqual(dead_input_channels(data['layers'][1]).tolist(), [True, True, False])
        model = FakeModel(data)
        edits = legalize_dead_thresholds(model)
        self.assertEqual(edits[0]['channels'], [0, 1])
        self.assertEqual(model.layer.threshold.tolist(), [-524288, -524288, 42])

    def test_live_channel_and_branch_refused_before_any_mutation(self):
        for branch in (False, True):
            data = self.model_data()
            consumer = copy.deepcopy(data['layers'][1])
            consumer['name'] = 'another'
            consumer['variables']['weights']['data'] = np.ones((1, 1, 3, 1), dtype=int).tolist()
            consumer['variables']['weights_pw']['data'] = np.ones((1, 1, 3, 1), dtype=int).tolist()
            if branch:
                data['layers'].append(consumer)
            else:
                data['layers'][1] = consumer
            model = FakeModel(data)
            with self.assertRaisesRegex(ValueError, 'live channels'):
                legalize_dead_thresholds(model)
            self.assertEqual(model.layer.threshold.tolist(), [-800000, -900000, 42])

    def test_illegal_output_channel_is_not_blindly_clipped(self):
        data = self.model_data()
        data['layers'].pop()
        with self.assertRaisesRegex(ValueError, 'output thresholds'):
            legalize_dead_thresholds(FakeModel(data))

    def test_transpose_updates_shape_kernel_and_stride(self):
        data = {'output_shape': [1, 1, 8], 'layers': [
            {'parameters': {'layer_type': 'InputData', 'input_width': 18, 'input_height': 1}, 'variables': {}},
            {'parameters': {'layer_type': 'Convolutional', 'pool_type': 2,
                            'kernel_width': 3, 'kernel_height': 1, 'stride_x': 2, 'stride_y': 1},
             'variables': {'weights': {'data': np.arange(3).reshape(3, 1, 1, 1).tolist(), 'shape': [3, 1, 1, 1]}}}]}
        class Model:
            def to_dict(self):
                return copy.deepcopy(data)
        class Akida:
            class Model:
                @staticmethod
                def from_dict(value):
                    return value
        result = transpose_temporal(Model(), Akida)
        self.assertEqual(result['layers'][0]['parameters']['input_height'], 18)
        self.assertEqual(result['layers'][1]['parameters']['stride_y'], 2)
        self.assertEqual(result['layers'][1]['variables']['weights']['shape'], [1, 3, 1, 1])
        self.assertEqual(data['layers'][0]['parameters']['input_height'], 1)







if __name__ == '__main__':
    unittest.main()
