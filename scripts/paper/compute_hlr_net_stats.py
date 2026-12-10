"""
Compute parameters, FLOPs, and estimated energy consumption for HLR-Net.

Reference:
    S. Sarhan, N. El-Shennawy, and D. Ibrahim, "HLR-Net: A Hybrid
    Lip-Reading Model Based on Deep Convolutional Neural Networks",
    Computers, Materials & Continua, Vol. 68, No. 2, 2021.
    https://www.techscience.com/cmc/v68n2/42177/html

The upstream HLR-Net repository ships two model
files:
    model3.py — HLR-Net (Inception + ResNet front-end + Bi-GRU back-end)
    model2.py — original LipNet (Assael et al. 2016) with BatchNorm
This script computes stats for both, and additionally compares against the
canonical LipNet build in models/lipnet.py to validate the FLOP estimator.

Methodology mirrors compute_lipnet_stats.py / compute_sparsity.py:
  - FLOPs reported as 2 x MACs.
  - Energy uses Horowitz 2014 (45nm CMOS) constants.

Usage:
    python scripts/paper/compute_hlr_net_stats.py
"""

import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

script_path = os.path.abspath(__file__)
sys.path.append(os.path.join(os.path.dirname(script_path), '..', '..'))

from models.hlr_net import build_hlr_net, build_lipnet_hlr_paper
from models.lipnet import build_lipnet
from utils.flops import layer_flops

# ---------------------------------------------------------------------------
# Energy constants — Horowitz 2014, 45nm CMOS
# ---------------------------------------------------------------------------

E_MAC_PJ = 3.7
E_AC_PJ  = 0.9


# ---------------------------------------------------------------------------
# Formatting helpers (kept identical to compute_lipnet_stats.py)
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
        return f'{pj / 1e6:.3f} µJ'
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
# TF Profiler FLOPs (frozen graph, batch=1)
# ---------------------------------------------------------------------------

def _profile_model_flops(model, input_shape):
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
# Per-model analysis
# ---------------------------------------------------------------------------

def _analyse_model(model, input_shape, label, group_filters=None,
                   show_layers=True):
    """Print a full breakdown for `model`.  Returns (total_params, total_flops,
    layer_flops_dict, layer_params_dict) so the caller can build cross-model
    summaries.
    """
    print('=' * 100)
    print(f'{label} — Architecture Statistics')
    print('=' * 100)

    total_params = model.count_params()
    trainable_params = sum(
        int(np.prod(w.shape)) for w in model.trainable_weights)
    non_trainable_params = total_params - trainable_params

    print(f'\nInput shape:            {input_shape}')
    print(f'Total parameters:       {_fmt_params(total_params):>12s}  ({total_params:,})')
    print(f'Trainable parameters:   {_fmt_params(trainable_params):>12s}  ({trainable_params:,})')
    print(f'Non-trainable params:   {_fmt_params(non_trainable_params):>12s}  ({non_trainable_params:,})')

    layer_flops_dict = {}
    layer_params = {}

    if show_layers:
        print(f'\n{"Layer":<45s}  {"Params":>12s}  {"FLOPs":>14s}  Description')
        print('-' * 110)

    for layer in model.layers:
        flops, desc = layer_flops(layer)
        n_params = layer.count_params()
        if flops > 0 or n_params > 0:
            layer_flops_dict[layer.name] = flops
            layer_params[layer.name] = n_params
            if show_layers:
                print(f'{layer.name:<45s}  {_fmt_params(n_params):>12s}  '
                      f'{_fmt_flops(flops):>14s}  {desc}')

    total_flops = sum(layer_flops_dict.values())
    total_macs = total_flops // 2

    if show_layers:
        print('-' * 110)
        print(f'{"TOTAL":<45s}  {_fmt_params(total_params):>12s}  '
              f'{_fmt_flops(total_flops):>14s}')

    # ── TF Profiler check ─────────────────────────────────────────
    print(f'\nRunning TF profiler on frozen graph ...')
    profiler_flops = _profile_model_flops(model, input_shape)
    if profiler_flops is not None:
        ratio = profiler_flops / total_flops if total_flops > 0 else float('nan')
        print(f'TF Profiler FLOPs:       {_fmt_flops(profiler_flops):>14s}  ({profiler_flops:,})')
        print(f'Manual estimate FLOPs:   {_fmt_flops(total_flops):>14s}  ({total_flops:,})')
        print(f'Ratio (Profiler/Manual): {ratio:.2f}x')
        if ratio < 1.0:
            print('  (Ratio < 1: TF profiler under-counts recurrent layers (GRU/LSTM)')
            print('   because it cannot fully trace the unrolled graph.  The manual')
            print('   estimate is more accurate for models with RNN components.)')
    else:
        print('TF Profiler:            N/A')

    # ── Energy estimation ─────────────────────────────────────────
    energy_ann_pj = total_macs * E_MAC_PJ
    energy_snn_pj = total_macs * E_AC_PJ

    print(f'\nEnergy Estimation (Horowitz 2014, 45nm CMOS)')
    print(f'Total MACs:             {total_macs:>14,}')
    print(f'Total FLOPs (2xMACs):   {total_flops:>14,}')
    if profiler_flops is not None:
        print(f'TF Profiler FLOPs:      {profiler_flops:>14,}')
    print(f'ANN energy (MACs x {E_MAC_PJ} pJ):   {_fmt_energy(energy_ann_pj):>12s}')
    print(f'All-active AC proxy (MACs x {E_AC_PJ} pJ): '
          f'{_fmt_energy(energy_snn_pj):>12s}  (100% firing, 0% sparsity)')
    print(f'MAC / AC arithmetic ratio:      {energy_ann_pj / energy_snn_pj:.2f}x')

    # ── Component breakdown ───────────────────────────────────────
    if group_filters is not None:
        print(f'\nComponent Breakdown')
        print(f'{"Component":<28s}  {"Params":>12s}  {"FLOPs":>14s}  '
              f'{"% FLOPs":>8s}  {"ANN Energy":>12s}')
        print('-' * 85)
        seen = set()
        for comp_name, predicate in group_filters:
            comp_layers = [n for n in layer_flops_dict
                           if predicate(n) and n not in seen]
            seen.update(comp_layers)
            comp_flops = sum(layer_flops_dict[n] for n in comp_layers)
            comp_params = sum(layer_params.get(n, 0) for n in comp_layers)
            pct = 100 * comp_flops / total_flops if total_flops > 0 else 0
            comp_energy = (comp_flops // 2) * E_MAC_PJ
            print(f'{comp_name:<28s}  {_fmt_params(comp_params):>12s}  '
                  f'{_fmt_flops(comp_flops):>14s}  {pct:>7.1f}%  '
                  f'{_fmt_energy(comp_energy):>12s}')
        # Anything unaccounted for
        missed = [n for n in layer_flops_dict if n not in seen]
        if missed:
            mflops = sum(layer_flops_dict[n] for n in missed)
            mparams = sum(layer_params.get(n, 0) for n in missed)
            pct = 100 * mflops / total_flops if total_flops > 0 else 0
            print(f'{"(other)":<28s}  {_fmt_params(mparams):>12s}  '
                  f'{_fmt_flops(mflops):>14s}  {pct:>7.1f}%  '
                  f'{_fmt_energy((mflops // 2) * E_MAC_PJ):>12s}')
        print('-' * 85)
        print(f'{"TOTAL":<28s}  {_fmt_params(total_params):>12s}  '
              f'{_fmt_flops(total_flops):>14s}  {"100.0%":>8s}  '
              f'{_fmt_energy(energy_ann_pj):>12s}')

    return total_params, total_flops, layer_flops_dict, layer_params


# ---------------------------------------------------------------------------
# Group predicates
# ---------------------------------------------------------------------------

def _hlr_net_groups():
    return [
        ('Stage 1 (Inception, base=32)',
         lambda n: n.startswith('inception1')),
        ('Stage 2 (Inception, base=64)',
         lambda n: n.startswith('inception2')),
        ('Stage 3 (Inception, base=96)',
         lambda n: n.startswith('inception3')),
        ('Stage 4 (Identity x2)',
         lambda n: 'IBlock4' in n),
        ('Bi-GRU (2 layers)',
         lambda n: ('gru' in n.lower()) or ('bigru' in n.lower())),
        ('Dense output',
         lambda n: n == 'dense1' or n == 'softmax'),
    ]


def _lipnet_groups():
    # 'gru' substring also matches 'bigru' so the Bi-GRU group must be
    # checked first via the seen-set in _analyse_model.
    stcnn_prefixes = ('zero', 'conv', 'batc', 'actv', 'drop', 'max')
    return [
        ('Bi-GRU (2 layers)',
         lambda n: ('gru' in n.lower()) or ('bigru' in n.lower())),
        ('STCNN (3 blocks)',
         lambda n: any(n.startswith(p) for p in stcnn_prefixes)),
        ('Dense output',
         lambda n: n == 'dense1' or n == 'softmax'),
    ]


def _lipnet_canonical_groups():
    return [
        ('Bi-GRU (2 layers)',
         lambda n: ('gru' in n.lower()) or ('bigru' in n.lower())),
        ('STCNN (3 blocks)',
         lambda n: n.startswith('stcnn')),
        ('Dense / Softmax',
         lambda n: n.startswith('output')),
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    input_shape = (75, 50, 100, 3)

    # ── HLR-Net ───────────────────────────────────────────────────
    hlr_net = build_hlr_net(input_shape=input_shape)
    hlr_p, hlr_f, _, _ = _analyse_model(
        hlr_net, input_shape,
        'HLR-Net (Sarhan et al., 2021)',
        group_filters=_hlr_net_groups())

    print('\nNOTE: HLR-Net keeps padding=\'same\' inside the Inception blocks,')
    print('so each ZeroPadding3D pad of (1,*,*) on the temporal axis is not')
    print('absorbed by the convolutions.  As a result, the output sequence')
    print('length grows from T=75 (input) to T=81 (after stage 3).  This is')
    print('faithful to the published model3.py implementation.')

    print()

    # ── LipNet (HLR-Net repo, model2.py) ──────────────────────────
    lp_paper = build_lipnet_hlr_paper(input_shape=input_shape)
    lp_p, lp_f, _, _ = _analyse_model(
        lp_paper, input_shape,
        'LipNet — HLR-Net repo (model2.py, with BatchNorm)',
        group_filters=_lipnet_groups())

    print()

    # ── LipNet (canonical build_lipnet) ───────────────────────────
    lp_canon = build_lipnet(input_shape=input_shape)
    lc_p, lc_f, _, _ = _analyse_model(
        lp_canon, input_shape,
        'LipNet — canonical (models/lipnet.py, no BatchNorm)',
        group_filters=_lipnet_canonical_groups())

    # ── Cross-reference summary ───────────────────────────────────
    print()
    print('=' * 100)
    print('Cross-Reference Summary  (input shape = {}, vocab = 28)'.format(input_shape))
    print('=' * 100)
    print(f'{"Model":<55s}  {"Params":>12s}  {"FLOPs":>14s}  {"ANN energy":>12s}')
    print('-' * 100)
    for label, p, f in [
        ('HLR-Net (Sarhan et al., 2021)', hlr_p, hlr_f),
        ('LipNet — HLR-Net model2.py (with BN)', lp_p, lp_f),
        ('LipNet — canonical build_lipnet (no BN)', lc_p, lc_f),
    ]:
        e = (f // 2) * E_MAC_PJ
        print(f'{label:<55s}  {_fmt_params(p):>12s}  {_fmt_flops(f):>14s}  '
              f'{_fmt_energy(e):>12s}')
    print('-' * 100)

    # Same-architecture sanity check
    delta_params = lp_p - lc_p
    delta_flops = lp_f - lc_f
    print()
    print('Sanity check — the HLR-repository LipNet adds BatchNorm:')
    print(f'  Param delta (model2.py - canonical): {delta_params:+,} '
          f'(expected: small positive due to BN gamma/beta/moving_*)')
    print(f'  FLOP delta  (model2.py - canonical): {delta_flops:+,} '
          f'(expected: small positive due to BN scale+shift ops)')
    print()
    print('NOTE: HLR-Net adds an Inception+ResNet front-end before the same')
    print('2 x Bi-GRU + Dense back-end.  The dominant FLOPs come from the')
    print('Inception blocks (especially stage 1, where spatial dims are largest)')
    print('and the back-end Bi-GRU layers.')


if __name__ == '__main__':
    main()
