"""Make a converted Akida 1.0 model mappable without changing what it computes.

Both edits apply to the in-memory converted model, never to the Keras source or the SDK.

* `legalize_dead_thresholds`: trained channels that never contribute can get thresholds outside
  the signed 20-bit range the hardware accepts, which blocks mapping. Clipping is safe only for a
  channel that no consumer depends on (all its outgoing weights are zero), so the function proves
  that first and raises otherwise.
* `transpose_temporal`: moves a temporal encoder's time axis from height to width, together with its
  kernels. The caller must transpose inputs too (RealUnitSNN does).
"""
import numpy as np

SIGNED20_MIN = -(1 << 19)
SIGNED20_MAX = (1 << 19) - 1


def dead_input_channels(layer_dict):
    """Return channels with zero contribution through a supported linear consumer."""
    variables = layer_dict['variables']
    kind = layer_dict['parameters']['layer_type']
    if kind not in ('Convolutional', 'SeparableConvolutional', 'FullyConnected'):
        raise ValueError(f'Cannot prove channel independence for {kind}')
    weights = np.asarray(variables['weights']['data'])
    if weights.ndim != 4:
        raise ValueError('Expected SDK four-dimensional weight layout')
    dead = np.all(weights == 0, axis=(0, 1, 3))
    if kind == 'SeparableConvolutional':
        pointwise = np.asarray(variables['weights_pw']['data'])
        if pointwise.ndim != 4 or pointwise.shape[2] != len(dead):
            raise ValueError('Unexpected separable weight layout')
        dead |= np.all(pointwise == 0, axis=(0, 1, 3))
    return dead


def legalize_dead_thresholds(model):
    """Clip illegal thresholds only when their output cannot affect any consumer.

    Proof concerns this converted SNN, not equivalence to its Keras/QAT source.
    Validate all edits before applying any, including branched consumers.
    """
    data = model.to_dict()
    edits = []
    for layer in data['layers']:
        variable = layer['variables'].get('threshold')
        if variable is None:
            continue
        values = np.asarray(variable['data'], dtype=np.int32)
        bad = np.flatnonzero((values < SIGNED20_MIN) | (values > SIGNED20_MAX))
        if not len(bad):
            continue
        consumers = [other for other in data['layers'] if layer['name'] in other.get('inbounds', [])]
        if not consumers:
            raise ValueError(f"Illegal output thresholds cannot be safely clipped: {layer['name']}")
        for consumer in consumers:
            if len(consumer.get('inbounds', [])) != 1:
                raise ValueError('Multi-input consumer needs a separate proof')
            dead = dead_input_channels(consumer)
            if len(dead) != len(values) or not np.all(dead[bad]):
                raise ValueError(f"Illegal thresholds feed live channels: {layer['name']} -> {consumer['name']}")
        edits.append({'layer': layer['name'], 'channels': bad.tolist(),
                      'old_values': values[bad].tolist(),
                      'new_values': np.clip(values[bad], SIGNED20_MIN, SIGNED20_MAX).tolist(),
                      'consumers': [c['name'] for c in consumers],
                      'proof': 'Each edited channel has zero depthwise/conv weights or zero downstream pointwise weights in every consumer.'})
    for edit in edits:
        layer = model.get_layer(edit['layer'])
        values = layer.get_variable('threshold').copy()
        values[edit['channels']] = edit['new_values']
        layer.set_variable('threshold', values)
    return edits


def transpose_temporal(model, akida_module=None):
    """Transpose a supported temporal convolution stack, its kernels and input ABI."""
    if akida_module is None:
        import akida as akida_module
    data = model.to_dict()
    first = data['layers'][0]['parameters']
    if first['layer_type'] != 'InputData' or first['input_height'] != 1:
        raise ValueError('Expected original [time,1,channels] temporal InputData')
    if data['output_shape'][:2] != [1, 1]:
        raise ValueError('Expected pooled temporal output')
    first['input_width'], first['input_height'] = first['input_height'], first['input_width']
    for layer in data['layers'][1:]:
        p = layer['parameters']
        if p['layer_type'] not in ('Convolutional', 'FullyConnected'):
            raise ValueError('Unsupported temporal layer type')
        if p['layer_type'] == 'Convolutional':
            if p['pool_type'] not in (0, 2):
                raise ValueError('Only absent or global average pooling is supported')
            for a, b in (('kernel_width', 'kernel_height'), ('stride_x', 'stride_y')):
                p[a], p[b] = p[b], p[a]
            variable = layer['variables']['weights']
            weights = np.asarray(variable['data']).swapaxes(0, 1)
            variable.update(data=weights.tolist(), shape=list(weights.shape))
    return akida_module.Model.from_dict(data)
