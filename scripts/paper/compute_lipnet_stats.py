"""
Compute parameters, FLOPs, and estimated energy consumption for LipNet.

Uses the same Horowitz 2014 methodology (45nm CMOS) as compute_sparsity.py
so that results are directly comparable with the project's modular SNN model.

FLOPs are reported as 2 × MACs (full floating-point operations).

Supported layer types:
  Conv3D, MaxPooling3D, GRU (via Bidirectional wrapper), Dense,
  BatchNormalization, ReLU, Softmax, Reshape, Dropout.

Usage:
    python scripts/paper/compute_lipnet_stats.py
"""

import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

script_path = os.path.abspath(__file__)
sys.path.append(os.path.join(os.path.dirname(script_path), '..', '..'))

from models.lipnet import build_lipnet
from utils.flops import layer_flops

# ---------------------------------------------------------------------------
# Energy constants — Horowitz 2014, 45nm CMOS technology
# (identical to compute_sparsity.py)
# ---------------------------------------------------------------------------

E_MAC_PJ = 3.7   # picojoules per 32-bit floating-point multiply-accumulate
E_AC_PJ  = 0.9   # picojoules per 32-bit floating-point accumulate (add)


# ---------------------------------------------------------------------------
# Formatting helpers (same as compute_sparsity.py)
# ---------------------------------------------------------------------------

def _fmt_flops(n):
    if n >= 1e12:
        return f'{n / 1e12:.3f} TFLOPs'
    if n >= 1e9:
        return f'{n / 1e9:.3f} GFLOPs'
    if n >= 1e6:
        return f'{n / 1e6:.3f} MFLOPs'
    if n >= 1e3:
        return f'{n / 1e3:.3f} KFLOPs'
    return f'{int(n)} FLOPs'


def _fmt_energy(pj):
    if pj >= 1e9:
        return f'{pj / 1e9:.3f} mJ'
    if pj >= 1e6:
        return f'{pj / 1e6:.3f} \u00b5J'
    if pj >= 1e3:
        return f'{pj / 1e3:.3f} nJ'
    return f'{pj:.1f} pJ'


def _fmt_params(n):
    if n >= 1e6:
        return f'{n / 1e6:.2f} M'
    if n >= 1e3:
        return f'{n / 1e3:.2f} K'
    return str(int(n))


# ---------------------------------------------------------------------------
# TF Profiler FLOPs
# ---------------------------------------------------------------------------

def _profile_model_flops(model, input_shape):
    """Return total FLOPs via tf.compat.v1.profiler on a frozen graph.

    Uses a single dummy sample (batch_size=1).  Returns None on failure.
    Same approach as compute_sparsity.py ``_profile_module_flops``.
    """
    try:
        dummy = np.random.randn(1, *input_shape).astype(np.float32)

        @tf.function
        def _forward(x):
            return model(x, training=False)

        concrete = _forward.get_concrete_function(
            tf.TensorSpec(dummy.shape, dtype=tf.float32))
        frozen = convert_variables_to_constants_v2(concrete)
        graph_def = frozen.graph.as_graph_def()

        with tf.Graph().as_default() as g:
            tf.graph_util.import_graph_def(graph_def, name='')
            run_meta = tf.compat.v1.RunMetadata()
            opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            prof = tf.compat.v1.profiler.profile(
                g, run_meta=run_meta, cmd='op', options=opts)
            return prof.total_float_ops
    except Exception as e:
        print(f'  [TF profiler] failed: {e}')
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print('=' * 70)
    print('LipNet — Architecture Statistics')
    print('=' * 70)

    input_shape = (75, 50, 100, 3)
    model = build_lipnet(input_shape=input_shape)

    # ── Parameters ─────────────────────────────────────────────────
    total_params = model.count_params()
    trainable_params = sum(
        int(np.prod(w.shape)) for w in model.trainable_weights
    )
    non_trainable_params = total_params - trainable_params

    print(f'\nTotal parameters:       {_fmt_params(total_params):>12s}  ({total_params:,})')
    print(f'Trainable parameters:   {_fmt_params(trainable_params):>12s}  ({trainable_params:,})')
    print(f'Non-trainable params:   {_fmt_params(non_trainable_params):>12s}  ({non_trainable_params:,})')

    # ── Per-layer FLOPs ────────────────────────────────────────────
    print(f'\n{"Layer":<40s}  {"Params":>12s}  {"FLOPs":>14s}  Description')
    print('-' * 100)

    layer_flops_dict = {}
    layer_params = {}
    for layer in model.layers:
        flops, desc = layer_flops(layer)
        n_params = layer.count_params()
        if flops > 0 or n_params > 0:
            layer_flops_dict[layer.name] = flops
            layer_params[layer.name] = n_params
            print(f'{layer.name:<40s}  {_fmt_params(n_params):>12s}  {_fmt_flops(flops):>14s}  {desc}')

    total_flops = sum(layer_flops_dict.values())
    total_macs = total_flops // 2

    print('-' * 100)
    print(f'{"TOTAL":<40s}  {_fmt_params(total_params):>12s}  {_fmt_flops(total_flops):>14s}')

    # ── TF Profiler FLOPs ─────────────────────────────────────────
    print(f'\nRunning TF profiler on frozen graph ...')
    profiler_flops = _profile_model_flops(model, input_shape)
    if profiler_flops is not None:
        ratio = profiler_flops / total_flops if total_flops > 0 else float('nan')
        print(f'TF Profiler FLOPs:      {_fmt_flops(profiler_flops):>14s}  ({profiler_flops:,})')
        print(f'Manual estimate FLOPs:  {_fmt_flops(total_flops):>14s}  ({total_flops:,})')
        print(f'Ratio (Profiler/Manual): {ratio:.2f}×')
        if ratio < 1.0:
            print(f'  (Ratio < 1: the TF profiler under-counts recurrent layers (GRU/LSTM)')
            print(f'   because it cannot fully trace the unrolled graph.  The manual')
            print(f'   estimate is more accurate for models with RNN components.)')
        else:
            print(f'  (Profiler counts all graph ops including activations and bias adds,')
            print(f'   so ratio > 1 is expected.)')
    else:
        print('TF Profiler:            N/A')

    # ── Energy estimation (Horowitz 2014, 45nm CMOS) ───────────────
    energy_ann_pj = total_macs * E_MAC_PJ
    energy_snn_pj = total_macs * E_AC_PJ

    print(f'\n{"=" * 70}')
    print('Energy Estimation (Horowitz 2014, 45nm CMOS)')
    print(f'{"=" * 70}')
    print(f'Total MACs:             {total_macs:>14,}')
    print(f'Total FLOPs (2×MACs):   {total_flops:>14,}')
    if profiler_flops is not None:
        print(f'TF Profiler FLOPs:      {profiler_flops:>14,}')
    print()
    print(f'ANN energy (MACs × {E_MAC_PJ} pJ):   {_fmt_energy(energy_ann_pj):>12s}')
    print(f'All-active AC proxy (MACs × {E_AC_PJ} pJ): '
          f'{_fmt_energy(energy_snn_pj):>12s}  (100% firing, 0% sparsity)')
    print(f'MAC / AC arithmetic ratio:      {energy_ann_pj / energy_snn_pj:.2f}×')

    # ── Per-component breakdown ────────────────────────────────────
    stcnn_layers = [n for n in layer_flops_dict if n.startswith('stcnn')]
    gru_layers = [n for n in layer_flops_dict if 'gru' in n.lower() or 'bigru' in n.lower()]
    dense_layers = [n for n in layer_flops_dict if 'dense' in n.lower()]

    stcnn_flops = sum(layer_flops_dict[n] for n in stcnn_layers)
    gru_flops = sum(layer_flops_dict[n] for n in gru_layers)
    dense_flops = sum(layer_flops_dict[n] for n in dense_layers)

    stcnn_params = sum(layer_params.get(n, 0) for n in stcnn_layers)
    gru_params = sum(layer_params.get(n, 0) for n in gru_layers)
    dense_params = sum(layer_params.get(n, 0) for n in dense_layers)

    print(f'\n{"=" * 70}')
    print('Component Breakdown')
    print(f'{"=" * 70}')
    print(f'{"Component":<20s}  {"Params":>12s}  {"FLOPs":>14s}  {"% FLOPs":>8s}  {"ANN Energy":>12s}')
    print('-' * 70)
    for comp_name, comp_flops, comp_params in [
        ('STCNN (3 blocks)', stcnn_flops, stcnn_params),
        ('Bi-GRU (2 layers)', gru_flops, gru_params),
        ('Dense output', dense_flops, dense_params),
    ]:
        pct = 100 * comp_flops / total_flops if total_flops > 0 else 0
        comp_energy = (comp_flops // 2) * E_MAC_PJ
        print(f'{comp_name:<20s}  {_fmt_params(comp_params):>12s}  '
              f'{_fmt_flops(comp_flops):>14s}  {pct:>7.1f}%  {_fmt_energy(comp_energy):>12s}')

    print('-' * 70)
    print(f'{"TOTAL":<20s}  {_fmt_params(total_params):>12s}  '
          f'{_fmt_flops(total_flops):>14s}  {"100.0%":>8s}  {_fmt_energy(energy_ann_pj):>12s}')
    print()

    # ── Note on comparison ─────────────────────────────────────────
    print('NOTE: LipNet is a monolithic ANN with Conv3D + BiGRU (non-convertible')
    print('to SNN).  The AC-only figure above is an all-active arithmetic proxy,')
    print('not an SNN inference estimate for this architecture.')
    print('In practice, the BiGRU layers are not SNN-convertible, so the full')
    print('ANN energy figure is the relevant comparison baseline.')


if __name__ == '__main__':
    main()
