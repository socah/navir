"""Convert quantized Keras components to Akida while preserving their real-valued units.

Design notes
------------
The modular model is trained in Keras, where every component exchanges real-valued
features. An Akida model instead consumes and produces integers, each with an implicit
scale set by the final quantizer of the layer that produced it. Chaining converted
components naively (raw output codes into the next model's input) silently changes the
scale of the features and destroys accuracy. RealUnitSNN therefore makes every converted
component look like its Keras source:

* Output: `model.forward` returns integer potentials, which are multiplied by the output
  step of the source's final quantizer to recover real units. The output step comes from
  the Keras source (`output_unit`), so an unknown scale raises an error instead of guessing.
* Sensor input (frames, spectrograms): truncated to uint8, as the Akida input layer expects.
* Feature input (video encoder, predictor): encoded on the input grid of the receiving
  model. `encode_features` raises if values are not exactly representable, because rounding
  here would be a silent change of model behaviour.

Why AV predictors stay on the CPU: audio-visual fusion concatenates video and audio
features, whose quantization steps differ (for example 0.4 and 0.25). One integer predictor
input cannot represent both without requantizing one branch, which would change the model.
`convert_component_set` keeps the Keras QAT predictor in that case and reports the hybrid
execution in its contract. Video-only predictors have one grid and run on the chip.

Components are always converted fresh from their Keras sources, never loaded from an
unverified .snn file, so the scales and weights are known to match.

The Akida software runtime is not guaranteed to equal the chip: an encoder can differ
repeatably between them on some checkpoints. Measure on-chip accuracy on the device
(scripts/evaluation/evaluate_on_akd1000.py).
"""
import warnings

import numpy as np


def output_unit(model):
    layers = [layer for layer in model.layers if type(layer).__name__ != 'Dequantizer']
    last = layers[-1]
    quantizer = getattr(last, 'out_quantizer', None)
    if quantizer is not None and hasattr(quantizer, 'frac_bits'):
        frac = np.asarray(quantizer.frac_bits)
        if frac.size != 1 or getattr(quantizer, 'signed', False):
            raise ValueError('Only unsigned per-tensor component output units are supported')
        unit = float(2.0 ** -float(frac.item()))
    elif type(last).__name__ == 'QuantizedReLU':
        maximum = getattr(last, 'max_value_', None)
        if maximum is None:
            raise ValueError('Cannot establish legacy quantized activation range')
        step = getattr(last, 'step', None)
        unit = (float(np.asarray(step)) if step is not None else
                float(np.asarray(maximum)) / (2 ** int(last.bitwidth) - 1))
    else:
        raise ValueError('Cannot establish component output unit from its final quantizer')
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError('Component output unit must be finite and positive')
    return unit


def encode_features(values, unit, maximum=255):
    """Encode real features without silently truncating, wrapping or clipping."""
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError('Invalid component input unit')
    values = np.asarray(values, dtype=np.float64) / unit
    codes = np.rint(values)
    if (not np.all(np.isfinite(values)) or np.any(codes < 0) or np.any(codes > maximum)
            or not np.allclose(values, codes, rtol=0, atol=1e-5)):
        raise ValueError('Features are not representable on the declared unsigned component input grid')
    return codes.astype(np.uint8)


class RealUnitSNN:
    """SNN inference with real feature inputs/outputs, never raw head potentials."""
    def __init__(self, model, input_unit=None, output_step=None, transpose=False, temporal=False):
        self.model = model
        self.input_unit = input_unit
        self.output_step = output_step
        self.transpose = transpose
        self.temporal = temporal or transpose
        bits = model.to_dict()['layers'][0]['parameters'].get('input_bits', 8)
        self.input_maximum = min(255, (1 << bits)-1)

    def predict(self, inputs):
        if self.input_unit is None:
            # External image/audio ABI retains the existing finite uint8 sensor
            # quantization. This is not allowed for internal feature interfaces.
            values = np.asarray(inputs)
            if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 255):
                raise ValueError('Sensor input is outside finite uint8 range')
            values = values.astype(np.uint8)
        else:
            values = encode_features(inputs, self.input_unit, self.input_maximum)
        if self.transpose:
            values = values.swapaxes(1, 2).copy()
        if self.output_step is None:
            result = self.model.predict(values)
        else:
            result = self.model.forward(values).astype(np.float32) * self.output_step
        return np.asarray(result).reshape(len(values), -1)

    def map(self, device):
        if device is None:
            return self.model.map(None)
        if self.temporal:
            # The default mapper leaves part of the temporal stack in software. Minimal mode
            # with at most 504 filters per NP places the whole stack on the chip.
            import akida
            constraints = akida.MapConstraints(device)
            constraints.cnp_max_filters = 504
            return self.model.map(device, mode=akida.MapMode.Minimal, constraints=constraints)
        return self.model.map(device)

    @property
    def sequences(self):
        return self.model.sequences

    def summary(self):
        return self.model.summary()


def convert_in_real_units(model, input_unit=None, output_step=None, temporal=False):
    """Convert one component for Akida 1.0. See the module notes for the unit handling."""
    import cnn2snn
    import tf_keras
    from utils.akida_mapping_repairs import legalize_dead_thresholds, transpose_temporal

    # Never modify the source quantized Keras model (it may still be training).
    rescalings = [layer for layer in model.layers if isinstance(layer, tf_keras.layers.Rescaling)]
    scaling = None
    if input_unit is not None:
        if rescalings:
            if len(rescalings) != 1 or model.layers.index(rescalings[0]) > 1:
                raise ValueError('Unsupported internal rescaling placement')
            def clone(layer):
                config = layer.get_config()
                if isinstance(layer, tf_keras.layers.Rescaling):
                    config['scale'] = np.asarray(config['scale']).item() * input_unit
                return type(layer).from_config(config)
            source = tf_keras.models.clone_model(model, clone_function=clone)
            source.set_weights(model.get_weights())
        else:
            source = model
            scaling = (1 / input_unit, 0)
    else:
        source = model
    with cnn2snn.set_akida_version(cnn2snn.AkidaVersion.v1):
        converted = cnn2snn.convert(source, input_scaling=scaling)
    # Conversion can yield thresholds beyond the hardware's signed 20-bit range; see the function.
    legalize_dead_thresholds(converted)
    # Keras temporal encoders are (time, 1, features). The chip maps (1, time, features) better,
    # so kernels and inputs are transposed together, which preserves the computation.
    transpose = False
    if temporal:
        spatial = tuple(model.input_shape[1:3])
        if spatial[1] == 1 and spatial[0] != 1:
            converted = transpose_temporal(converted)
            transpose = True
        elif spatial[0] != 1 or spatial[1] == 1:
            raise ValueError('Temporal encoder needs one non-singleton time axis and one singleton spatial axis')
    result = RealUnitSNN(converted, input_unit, output_step, transpose=transpose, temporal=temporal)
    result.source_input_shape = tuple(model.input_shape)
    return result


def convert_component_set(models):
    """Convert concat-fusion components; retain Keras head for unequal grids.

Returned components all accept/return real values, including image flatten and
audio-only paths. Caller must report/map only actual SNN wrappers.
    """
    if models.get('predictor_q') is None:
        raise ValueError('Predictor is required')
    result, units = {}, {}
    for name in ('image_encoder_q', 'spec_encoder_q'):
        if models.get(name) is not None:
            units[name] = output_unit(models[name])
            result[name] = convert_in_real_units(models[name], output_step=units[name])
    if models.get('video_encoder_q') is not None:
        if 'image_encoder_q' not in units:
            raise ValueError('Temporal encoder requires an image encoder')
        name = 'video_encoder_q'
        units[name] = output_unit(models[name])
        result[name] = convert_in_real_units(models[name], units['image_encoder_q'], units[name], temporal=True)
    sources = (['video_encoder_q' if 'video_encoder_q' in units else 'image_encoder_q']
               if 'image_encoder_q' in units else [])
    if 'spec_encoder_q' in units:
        sources.append('spec_encoder_q')
    if not sources:
        raise ValueError('At least one encoder is required')
    steps = [units[name] for name in sources]
    if all(np.isclose(step, steps[0], rtol=1e-7, atol=0) for step in steps):
        result['predictor_q'] = convert_in_real_units(models['predictor_q'], steps[0])
        head = 'snn'
    else:
        warnings.warn('Encoder output grids differ: retaining Keras-QAT predictor in real units; '
                      'this is hybrid execution, not an all-SNN head.', RuntimeWarning)
        result['predictor_q'] = models['predictor_q']
        head = 'keras_qat'
    return result, {'abi': 'real_features_scaled_logits_v1', 'output_units': units, 'head_runtime': head,
                    'conversion_source': 'quantized Keras components; existing unmanifested SNNs not reused',
                    'sensor_policy': 'SNN sensor inputs truncate finite values in [0,255]; Keras sensor inputs remain float'}
