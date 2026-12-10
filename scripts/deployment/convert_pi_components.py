"""Convert quantized component checkpoints on the workstation, for inspection and deployment.

Runtime inference converts from the Keras sources again, so these .snn files document the
deployed models (and their units, in component_units.json) rather than being loaded directly.
"""
import argparse
from pathlib import Path
import sys
import hashlib
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.word_predictor_multimodal import WordPredictorMMModel
from utils.akida_component_units import RealUnitSNN


def export_components(checkpoint):
    """Export only into a prepared copy; never overwrite existing SNN evidence."""
    checkpoint = Path(checkpoint)
    manifest_path = checkpoint / 'component_units.json'
    if manifest_path.exists() or list(checkpoint.glob('*.snn')):
        raise ValueError('Refusing existing SNNs/unit manifest; use a fresh copy of the Keras components')
    model = WordPredictorMMModel(str(checkpoint), None, None, None,
                                execution_mode='cpu', cpu_backend='legacy')
    manifest = {'schema': 1, 'contract': model.component_contract, 'models': {},
                'source_keras': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in checkpoint.glob('*_q.keras')},
                'loader': 'WordPredictorMMModel freshly converts the matching Keras sources; '
                          'raw exported SNN files require the declared unit adapters, never blind chaining.'}
    for name, component in (("predictor_q", model.predictor), ("image_encoder_q", model.image_encoder),
                            ("spec_encoder_q", model.spec_encoder), ("video_encoder_q", model.video_encoder)):
        if component is None:
            continue
        if isinstance(component, RealUnitSNN):
            output = checkpoint / f'{name}.snn'
            component.model.save(str(output))
            manifest['models'][name] = {'file': output.name, 'runtime': 'snn',
                'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                'input_unit': component.input_unit, 'output_unit': component.output_step,
                'transpose_input': component.transpose, 'temporal_minimal504': component.temporal,
                'output_api': 'predict' if component.output_step is None else 'forward_then_dequantize'}
        else:
            manifest['models'][name] = {'file': f'{name}.keras', 'runtime': 'keras_qat',
                'sha256': manifest['source_keras'][f'{name}.keras']}
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Saved scale-aware component export: {manifest_path}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    export_components(args.checkpoint)
