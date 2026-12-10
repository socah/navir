"""
Compute parameters, FLOPs, and estimated energy consumption for the
Landmark-Guided Cross-Speaker Lip Reading model (Wu et al., 2024).

Uses the same Horowitz 2014 methodology (45nm CMOS) as compute_sparsity.py
so that results are directly comparable with the project's modular SNN model.

FLOPs are reported as 2 x MACs (full floating-point operations).

Usage:
    python scripts/paper/compute_landmark_lip_reading_stats.py
"""

import os
import sys

import numpy as np

script_path = os.path.abspath(__file__)
sys.path.append(os.path.join(os.path.dirname(script_path), '..', '..'))

from models.landmark_lip_reading import build_landmark_lip_reading
from utils.flops import layer_flops as _layer_flops_fn

# ---------------------------------------------------------------------------
# Energy constants — Horowitz 2014, 45nm CMOS technology
# (identical to compute_sparsity.py)
# ---------------------------------------------------------------------------

E_MAC_PJ = 3.7   # picojoules per 32-bit floating-point multiply-accumulate
E_AC_PJ  = 0.9   # picojoules per 32-bit floating-point accumulate (add)


# ---------------------------------------------------------------------------
# Formatting helpers (same as compute_sparsity.py / compute_lipnet_stats.py)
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
# Per-module analysis
# ---------------------------------------------------------------------------

def _analyse_module(model, module_name, num_instances=1):
    """Compute per-layer FLOPs and params for a single sub-model.

    Parameters
    ----------
    model : tf_keras.Model
        The sub-model to analyse.
    module_name : str
        Display name for the module header.
    num_instances : int
        If the module is applied K times (e.g. patch encoder per landmark),
        multiply the totals accordingly.

    Returns
    -------
    module_flops : int
        Total FLOPs for a single instance.
    module_params : int
        Total parameters (shared across instances).
    """
    print(f'\n  --- {module_name} ---')
    if num_instances > 1:
        print(f'  (shared weights, applied {num_instances}x — '
              f'FLOPs shown per instance, multiplied in total)')
    print(f'  {"Layer":<45s}  {"Params":>10s}  {"FLOPs":>14s}  Description')
    print(f'  {"-" * 90}')

    module_flops = 0
    for layer in model.layers:
        flops, desc = _layer_flops_fn(layer)
        n_params = layer.count_params()
        if flops > 0 or n_params > 0:
            print(f'  {layer.name:<45s}  {_fmt_params(n_params):>10s}  '
                  f'{_fmt_flops(flops):>14s}  {desc}')
            module_flops += flops

    module_params = model.count_params()
    effective_flops = module_flops * num_instances
    print(f'  {"-" * 90}')
    print(f'  {"SUBTOTAL":<45s}  {_fmt_params(module_params):>10s}  '
          f'{_fmt_flops(module_flops):>14s}')
    if num_instances > 1:
        print(f'  {"EFFECTIVE (x" + str(num_instances) + ")":<45s}  '
              f'{_fmt_params(module_params):>10s}  '
              f'{_fmt_flops(effective_flops):>14s}')

    return effective_flops, module_params


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Paper defaults
    NUM_LANDMARKS = 20
    NUM_FRAMES = 75

    print('=' * 80)
    print('Landmark-Guided Cross-Speaker Lip Reading — Architecture Statistics')
    print('Wu et al., 2024 (arXiv:2403.16071v2)')
    print('=' * 80)

    modules = build_landmark_lip_reading(
        num_frames=NUM_FRAMES,
        num_landmarks=NUM_LANDMARKS,
    )

    # ── Per-module analysis ───────────────────────────────────────
    module_results = {}

    # Patch encoder: shared weights across K landmarks
    flops, params = _analyse_module(
        modules['patch_encoder'], 'Patch Encoder (3D Conv)',
        num_instances=NUM_LANDMARKS)
    module_results['Patch Encoder'] = (flops, params)

    # Relative position MLP
    flops, params = _analyse_module(
        modules['relpos_mlp'], 'Relative Position MLP')
    module_results['Rel. Position MLP'] = (flops, params)

    # Intra-frame fusion
    flops, params = _analyse_module(
        modules['intra_fusion'], 'Intra-Frame Attentive Fusion')
    module_results['Intra-Frame Fusion'] = (flops, params)

    # Motion module
    flops, params = _analyse_module(
        modules['motion_module'], 'Inter-Frame Motion Module')
    module_results['Motion Module'] = (flops, params)

    # Conformer encoder
    flops, params = _analyse_module(
        modules['conformer_encoder'], 'Conformer Encoder')
    module_results['Conformer Encoder'] = (flops, params)

    # CTC head
    flops, params = _analyse_module(
        modules['ctc_head'], 'CTC Head')
    module_results['CTC Head'] = (flops, params)

    # Transformer decoder
    flops, params = _analyse_module(
        modules['transformer_decoder'], 'Transformer Decoder')
    module_results['Transformer Decoder'] = (flops, params)

    # Speaker ID head (training only)
    flops, params = _analyse_module(
        modules['speaker_id_head'], 'Speaker ID Head (train only)')
    module_results['Speaker ID'] = (flops, params)

    # ── Grand totals ──────────────────────────────────────────────
    total_flops = sum(f for f, _ in module_results.values())
    total_params = sum(p for _, p in module_results.values())
    # Inference-only totals (exclude speaker ID)
    inference_flops = total_flops - module_results['Speaker ID'][0]
    inference_params = total_params - module_results['Speaker ID'][1]
    inference_macs = inference_flops // 2

    print(f'\n{"=" * 80}')
    print('Module Summary')
    print(f'{"=" * 80}')
    print(f'{"Module":<25s}  {"Params":>12s}  {"FLOPs":>14s}  '
          f'{"% FLOPs":>8s}  {"ANN Energy":>12s}')
    print('-' * 80)
    for comp_name, (comp_flops, comp_params) in module_results.items():
        pct = 100 * comp_flops / total_flops if total_flops > 0 else 0
        comp_energy = (comp_flops // 2) * E_MAC_PJ
        print(f'{comp_name:<25s}  {_fmt_params(comp_params):>12s}  '
              f'{_fmt_flops(comp_flops):>14s}  {pct:>7.1f}%  '
              f'{_fmt_energy(comp_energy):>12s}')
    print('-' * 80)
    print(f'{"TOTAL (all)":<25s}  {_fmt_params(total_params):>12s}  '
          f'{_fmt_flops(total_flops):>14s}  {"100.0%":>8s}  '
          f'{_fmt_energy((total_flops // 2) * E_MAC_PJ):>12s}')
    print(f'{"TOTAL (inference)":<25s}  {_fmt_params(inference_params):>12s}  '
          f'{_fmt_flops(inference_flops):>14s}')

    # ── Energy estimation ─────────────────────────────────────────
    energy_ann_pj = inference_macs * E_MAC_PJ

    print(f'\n{"=" * 80}')
    print('Energy Estimation (Horowitz 2014, 45nm CMOS)')
    print(f'{"=" * 80}')
    print(f'Inference MACs:         {inference_macs:>14,}')
    print(f'Inference FLOPs:        {inference_flops:>14,}')
    print()
    print(f'ANN energy (MACs x {E_MAC_PJ} pJ):   {_fmt_energy(energy_ann_pj):>12s}')

    # ── Front-end vs Back-end breakdown ───────────────────────────
    frontend_keys = ['Patch Encoder', 'Rel. Position MLP',
                     'Intra-Frame Fusion', 'Motion Module']
    backend_keys = ['Conformer Encoder', 'CTC Head', 'Transformer Decoder']

    frontend_flops = sum(module_results[k][0] for k in frontend_keys)
    frontend_params = sum(module_results[k][1] for k in frontend_keys)
    backend_flops = sum(module_results[k][0] for k in backend_keys)
    backend_params = sum(module_results[k][1] for k in backend_keys)

    print(f'\n{"=" * 80}')
    print('Front-end vs Back-end Breakdown')
    print(f'{"=" * 80}')
    print(f'{"Component":<25s}  {"Params":>12s}  {"FLOPs":>14s}  {"% FLOPs":>8s}')
    print('-' * 65)
    for comp_name, comp_flops, comp_params in [
        ('Visual Front-end', frontend_flops, frontend_params),
        ('Back-end (Conf+Dec)', backend_flops, backend_params),
        ('Speaker ID (train)', module_results['Speaker ID'][0],
         module_results['Speaker ID'][1]),
    ]:
        pct = 100 * comp_flops / total_flops if total_flops > 0 else 0
        print(f'{comp_name:<25s}  {_fmt_params(comp_params):>12s}  '
              f'{_fmt_flops(comp_flops):>14s}  {pct:>7.1f}%')
    print('-' * 65)
    print(f'{"TOTAL":<25s}  {_fmt_params(total_params):>12s}  '
          f'{_fmt_flops(total_flops):>14s}  {"100.0%":>8s}')
    print()

    print('NOTE: This is a full ANN model (Conformer + Transformer). The patch')
    print('encoder weights are shared across all K landmarks, but FLOPs scale')
    print('linearly with K since each landmark patch is processed independently.')
    print('The Speaker ID branch is only active during training and is excluded')
    print('from the inference parameter, FLOP, and energy totals.')


if __name__ == '__main__':
    main()
