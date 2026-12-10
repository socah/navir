import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from scripts.deployment.convert_pi_components import export_components
from utils.akida_component_units import RealUnitSNN


class ComponentUnitExportTests(unittest.TestCase):
    def test_mixed_head_export_records_units_and_keeps_keras_head(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory/'image_encoder_q.keras').write_bytes(b'image-source')
            (directory/'predictor_q.keras').write_bytes(b'head-source')
            raw = Mock()
            raw.to_dict.return_value = {'layers': [{'parameters': {'input_bits': 8}}]}
            raw.save.side_effect = lambda path: Path(path).write_bytes(b'derived-snn')
            image = RealUnitSNN(raw, output_step=.5)
            model = types.SimpleNamespace(image_encoder=image, video_encoder=None, spec_encoder=None,
                predictor=object(), component_contract={'head_runtime': 'keras_qat'})
            with patch('scripts.deployment.convert_pi_components.WordPredictorMMModel', return_value=model):
                export_components(directory)
            manifest = json.loads((directory/'component_units.json').read_text())
            self.assertEqual(manifest['models']['image_encoder_q']['output_unit'], .5)
            self.assertEqual(manifest['models']['predictor_q']['runtime'], 'keras_qat')
            self.assertFalse((directory/'predictor_q.snn').exists())
            self.assertEqual((directory/'predictor_q.keras').read_bytes(), b'head-source')

    def test_existing_snn_is_rejected_before_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'image_encoder_q.snn'
            path.write_bytes(b'original')
            with patch('scripts.deployment.convert_pi_components.WordPredictorMMModel') as constructor:
                with self.assertRaisesRegex(ValueError, 'Refusing existing'):
                    export_components(folder)
                constructor.assert_not_called()
            self.assertEqual(path.read_bytes(), b'original')
