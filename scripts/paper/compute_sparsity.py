"""
Compute sparsity, FLOPs, and energy consumption of all sequential
ModularModel components.

For each active module (image_encoder, spec_encoder,
video_encoder CNN, predictor) the script:
  1. Runs a forward pass of the complete pipeline with return_module_inputs=True
     to collect per-module input tensors without double computation.
  2. Concatenates inputs collected across batches into a numpy array.
  3. Calls akida_models.sparsity.compute_sparsity(module_model, inputs).
  4. Estimates FLOPs analytically per layer from layer type and output shapes.
  5. Measures the input firing rate of each synaptic layer and estimates energy
     consumption using the Horowitz 2014 methodology:
       - ANN energy  = MACs × E_MAC  (3.7 pJ per 32-bit FP MAC, 45nm CMOS)
       - SNN energy  = SyOps × E_AC  (0.9 pJ per 32-bit FP AC,  45nm CMOS)
       where SyOps = Σ(layer MACs × layer input firing rate)
  6. Writes a markdown report with embedded per-module bar charts and a summary
     chart next to the checkpoint directory.

FLOPs are reported as multiply-accumulate operations × 2 (i.e. full
floating-point operations) for Conv2D, DepthwiseConv2D, Conv1D, Dense,
LSTM, GRU, and BatchNormalization layers.  Unknown layer types contribute 0.

Usage:
    python scripts/paper/compute_sparsity.py \\
        --checkpoint path/to/checkpoint_dir \\
        [--recipe path/to/recipe.yaml] \\
        [--use-quantized-model] \\
        [--n-batches N] \\
        [--save-sample-dir path/to/output_dir]
"""

import argparse
import datetime
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tf_keras
import zarr
from tqdm import tqdm
from akida_models.sparsity import compute_sparsity
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
import hydra

script_path = os.path.abspath(__file__)
sys.path.append(os.path.join(os.path.dirname(script_path), '..', '..'))

from dataset.dataset_sentence import SentenceDataset
from utils import general_utils
from utils.flops import layer_flops

# ---------------------------------------------------------------------------
# Energy constants — Horowitz 2014, 45nm CMOS technology
# ---------------------------------------------------------------------------

E_MAC_PJ = 3.7   # picojoules per 32-bit floating-point multiply-accumulate
E_AC_PJ  = 0.9   # picojoules per 32-bit floating-point accumulate (add)


# ---------------------------------------------------------------------------
# Sparsity helpers
# ---------------------------------------------------------------------------

def _sparsity_target_types():
    """Tuple of layer types that carry sparsity-relevant activations.

    Includes tf_keras.layers.ReLU plus QuantizedReLU from quantizeml and
    cnn2snn (neither inherits from ReLU nor exposes out_quantizer, so the
    default logic in akida_models.sparsity misses them).
    """
    types = [tf_keras.layers.ReLU]
    try:
        from quantizeml.layers import QuantizedReLU
        types.append(QuantizedReLU)
    except ImportError:
        pass
    try:
        from cnn2snn import QuantizedReLU as CnnQuantizedReLU
        types.append(CnnQuantizedReLU)
    except ImportError:
        pass
    return tuple(types)


def _compute_sparsity_single_layer_fallback(module_model, samples):
    """Fallback for models with a single target layer.

    akida_models.sparsity._compute_sparsity_tf has a bug where it double-wraps
    the outputs list when len(target_layers) == 1, producing a nested list that
    causes an AttributeError when .values is accessed.  This function replicates
    the same layer selection and sparsity formula without the wrapping issue.
    """
    target_layers = [
        layer for layer in module_model.layers
        if isinstance(layer, _sparsity_target_types())
        or (hasattr(layer, 'out_quantizer') and layer.out_quantizer)
    ]
    results = {}
    for layer in target_layers:
        probe = tf_keras.Model(inputs=module_model.inputs, outputs=layer.output,
                               name='sparsity_probe')
        out = probe(samples, training=False)
        if isinstance(out, tf.Tensor):
            results[layer.name] = float(np.sum(out.numpy() == 0) / out.numpy().size)
        else:
            results[layer.name] = float(np.sum(out.values.numpy() == 0) / np.prod(out.shape))
    return results


def _compute_input_firing_rates(module_model, samples, layer_flops_dict,
                                probe_batch_size=128):
    """Measure nonzero input rates for layers that perform synaptic operations."""
    probe_names = []
    probe_outputs = []
    for layer in module_model.layers:
        if layer_flops_dict.get(layer.name, 0) <= 0:
            continue
        if isinstance(layer, tf_keras.layers.BatchNormalization):
            continue
        if isinstance(layer.input, (tuple, list)):
            raise ValueError(
                f'Cannot estimate firing rate for multi-input layer {layer.name}'
            )
        if isinstance(layer, tf_keras.layers.SeparableConv2D):
            probe_names.extend([
                f'{layer.name}/depthwise',
                f'{layer.name}/pointwise',
            ])
            probe_outputs.extend([
                layer.input,
                tf.nn.depthwise_conv2d(
                    layer.input,
                    layer.depthwise_kernel,
                    strides=(1, *layer.strides, 1),
                    padding=layer.padding.upper(),
                    data_format='NHWC',
                    dilations=layer.dilation_rate,
                ),
            ])
        else:
            probe_names.append(layer.name)
            probe_outputs.append(layer.input)

    if not probe_names:
        return {}

    probe = tf_keras.Model(
        inputs=module_model.inputs,
        outputs=probe_outputs,
        name='input_firing_probe',
    )
    nonzero_counts = {name: 0 for name in probe_names}
    element_counts = {name: 0 for name in probe_names}
    for start in range(0, len(samples), probe_batch_size):
        outputs = probe(samples[start:start + probe_batch_size], training=False)
        if len(probe_names) == 1 and not isinstance(outputs, (tuple, list)):
            outputs = [outputs]
        for name, output in zip(probe_names, outputs):
            values = output.values if hasattr(output, 'values') else output
            values = _to_numpy(values)
            nonzero_counts[name] += int(np.count_nonzero(values))
            element_counts[name] += int(values.size)

    return {
        name: nonzero_counts[name] / element_counts[name]
        for name in probe_names
    }


def _expanded_synaptic_flops(module_model, layer_flops_dict):
    """Split compound separable convolutions into depthwise/pointwise stages."""
    expanded = {}
    for layer in module_model.layers:
        flops = layer_flops_dict.get(layer.name, 0)
        if flops <= 0 or isinstance(layer, tf_keras.layers.BatchNormalization):
            continue
        if isinstance(layer, tf_keras.layers.SeparableConv2D):
            output_shape = layer.output_shape
            output_height, output_width = output_shape[1], output_shape[2]
            input_channels = layer.input_shape[-1]
            kernel_height, kernel_width = layer.kernel_size
            depthwise_flops = (
                2 * kernel_height * kernel_width * input_channels
                * layer.depth_multiplier * output_height * output_width
            )
            expanded[f'{layer.name}/depthwise'] = depthwise_flops
            expanded[f'{layer.name}/pointwise'] = flops - depthwise_flops
        else:
            expanded[layer.name] = flops
    return expanded


def _operation_estimates(layer_flops_dict, input_firing_rates):
    """Return per-layer potential MACs and activity-weighted estimated SyOps."""
    layer_macs = {
        name: flops / 2.0
        for name, flops in layer_flops_dict.items()
        if name in input_firing_rates
    }
    layer_syops = {
        name: macs * input_firing_rates[name]
        for name, macs in layer_macs.items()
    }
    return layer_macs, layer_syops


def _get_module_map(model, quantized):
    """Return {name: sequential_model} for all active modules."""
    if quantized:
        return {
            'image_encoder':    model.image_encoder_q    if model.has_image_enc    else None,
            'spec_encoder':     model.spec_encoder_q     if model.has_spec_enc     else None,
            'video_encoder':    model.video_encoder_q    if model.has_video_enc_cnn else None,
            'predictor':        model.predictor_q,
        }
    return {
        'image_encoder':    model.image_encoder          if model.has_image_enc    else None,
        'spec_encoder':     model.spec_encoder           if model.has_spec_enc     else None,
        'video_encoder':    model.video_encoder.encoder  if model.has_video_enc_cnn else None,
        'predictor':        model.predictor,
    }


# ---------------------------------------------------------------------------
# Full-video estimation helpers
# ---------------------------------------------------------------------------

# Modules that run once per frame; everything else runs once per window.
PER_FRAME_MODULES = {'image_encoder'}


def _compute_num_windows(num_frames, window_size, window_overlap):
    """Number of sliding windows that fit in *num_frames* frames."""
    stride = window_size - window_overlap
    if stride <= 0:
        raise ValueError(f'window_overlap ({window_overlap}) must be '
                         f'< window_size ({window_size})')
    return max(1, (num_frames - window_size) // stride + 1)


def _compute_full_video_estimates(
    module_flops_manual, module_energy_ann, module_energy_snn,
    num_frames, window_size, window_overlap,
):
    """Scale per-module single-pass figures to a full video sample.

    image_encoder runs once per frame (×num_frames).
    All other modules run once per window (×num_windows).

    Returns
    -------
    num_windows : int
    video_flops : dict   {module_name: scaled_flops}
    video_energy_ann : dict
    video_energy_snn : dict
    """
    num_windows = _compute_num_windows(num_frames, window_size, window_overlap)

    video_flops = {}
    video_energy_ann = {}
    video_energy_snn = {}
    for name in module_flops_manual:
        n = num_frames if name in PER_FRAME_MODULES else num_windows
        video_flops[name] = module_flops_manual[name] * n
        video_energy_ann[name] = module_energy_ann[name] * n
        video_energy_snn[name] = module_energy_snn[name] * n

    return num_windows, video_flops, video_energy_ann, video_energy_snn


def _to_numpy(x):
    """Convert tensors/arrays to numpy arrays."""
    return x.numpy() if hasattr(x, 'numpy') else np.asarray(x)


def _select_sample(arr, sample_index):
    """Select one sample from a batched tensor/array."""
    if arr.ndim == 0:
        raise ValueError('Cannot select a sample from a scalar input.')
    if sample_index < 0 or sample_index >= arr.shape[0]:
        raise IndexError(
            f'sample_index={sample_index} is out of bounds for batch size {arr.shape[0]}')
    return arr[sample_index]


def _extract_frames_and_spec(model_inputs):
    """Extract (frames, spec) arrays from model input containers."""
    if isinstance(model_inputs, (tuple, list)):
        if len(model_inputs) < 2:
            raise ValueError('Expected at least 2 inputs: (frames, spec).')
        return model_inputs[0], model_inputs[1]

    if isinstance(model_inputs, dict):
        frames_key_candidates = ('frames', 'video', 'images', 'image')
        spec_key_candidates = ('spec', 'spectrogram', 'audio_spec', 'audio')

        frames = next((model_inputs[k] for k in frames_key_candidates if k in model_inputs), None)
        spec = next((model_inputs[k] for k in spec_key_candidates if k in model_inputs), None)

        if frames is None or spec is None:
            raise ValueError(
                'Could not infer frames/spec keys from model input dict. '
                f'Available keys: {list(model_inputs.keys())}')
        return frames, spec

    raise TypeError(
        f'Unsupported model input type: {type(model_inputs)}. '
        'Expected tuple/list or dict.')


def _save_single_sample(model_inputs, out_dir, sample_index,
                        frames_filename='benchmark_frames.npy',
                        spec_filename='benchmark_spec.npy'):
    """Save one sample of (frames, spec) as .npy files."""
    frames, spec = _extract_frames_and_spec(model_inputs)
    frames_np = _to_numpy(frames)
    spec_np = _to_numpy(spec)

    frames_sample = _select_sample(frames_np, sample_index)
    spec_sample = _select_sample(spec_np, sample_index)

    os.makedirs(out_dir, exist_ok=True)
    frames_path = os.path.join(out_dir, frames_filename)
    spec_path = os.path.join(out_dir, spec_filename)

    np.save(frames_path, frames_sample, allow_pickle=False)
    np.save(spec_path, spec_sample, allow_pickle=False)

    print('Saved benchmark sample inputs:')
    print(f'  frames -> {frames_path}  shape={frames_sample.shape} dtype={frames_sample.dtype}')
    print(f'  spec   -> {spec_path}  shape={spec_sample.shape} dtype={spec_sample.dtype}')


# ---------------------------------------------------------------------------
# FLOPs helpers
# ---------------------------------------------------------------------------

def _fmt_energy(pj):
    """Human-readable energy string from picojoules."""
    if pj >= 1e9:
        return f'{pj / 1e9:.3f} mJ'
    if pj >= 1e6:
        return f'{pj / 1e6:.3f} µJ'
    if pj >= 1e3:
        return f'{pj / 1e3:.3f} nJ'
    return f'{pj:.1f} pJ'


def _fmt_flops(n):
    """Human-readable FLOPs string."""
    if n >= 1e12:
        return f'{n / 1e12:.3f} TFLOPs'
    if n >= 1e9:
        return f'{n / 1e9:.3f} GFLOPs'
    if n >= 1e6:
        return f'{n / 1e6:.3f} MFLOPs'
    if n >= 1e3:
        return f'{n / 1e3:.3f} KFLOPs'
    return f'{int(n)} FLOPs'


def _fmt_ops(n, unit):
    """Human-readable operation count with a caller-provided unit."""
    for scale, prefix in ((1e12, 'T'), (1e9, 'G'), (1e6, 'M'), (1e3, 'K')):
        if n >= scale:
            return f'{n / scale:.3f} {prefix}{unit}'
    return f'{int(n)} {unit}'


def _fmt_params(n):
    """Human-readable parameter count string."""
    if n >= 1e9:
        return f'{n / 1e9:.3f}B'
    if n >= 1e6:
        return f'{n / 1e6:.3f}M'
    if n >= 1e3:
        return f'{n / 1e3:.3f}K'
    return f'{int(n)}'


def _layer_flops_estimate(layer):
    """Estimate FLOPs (2 x MACs) for a single Keras layer.

    Thin wrapper around the shared ``layer_flops`` utility that returns
    only the numeric value (dropping the description string) so that
    existing call sites remain unchanged.
    """
    flops, _ = layer_flops(layer)
    return flops


def _compute_module_parameters(module_model):
    """Return ({layer_name: params}, module_total) for a module."""
    layer_params = {}
    for layer in module_model.layers:
        p = layer.count_params()
        if p > 0:
            layer_params[layer.name] = p
    return layer_params, sum(layer_params.values())


def _compute_module_flops(module_model):
    """Return ({layer_name: flops}, module_total) via manual estimation."""
    layer_flops = {}
    for layer in module_model.layers:
        f = _layer_flops_estimate(layer)
        if f > 0:
            layer_flops[layer.name] = f
    return layer_flops, sum(layer_flops.values())


def _profile_module_flops(module_model, sample):
    """Return total FLOPs via tf.compat.v1.profiler on a frozen graph.

    Uses a single sample (batch_size=1) so the result is per-inference FLOPs.
    Returns None if profiling fails.
    """
    try:
        one = sample[0:1]

        @tf.function
        def _forward(x):
            return module_model(x, training=False)

        concrete = _forward.get_concrete_function(
            tf.TensorSpec(one.shape, dtype=tf.as_dtype(one.dtype)))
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
        print(f'  [profiler] failed: {e}')
        return None


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_module(name, layer_sparsity, out_path):
    """Bar chart of per-layer sparsity for one module. Returns the saved path."""
    layers = list(layer_sparsity.keys())
    values = [float(v) for v in layer_sparsity.values()]
    mean_val = float(np.mean(values))

    fig, ax = plt.subplots(figsize=(max(5, len(layers) * 0.55 + 1.5), 4))
    ax.bar(range(len(layers)), values, color='steelblue', zorder=2)
    ax.axhline(mean_val, color='tomato', linewidth=1.4, linestyle='--',
               label=f'mean = {mean_val:.3f}', zorder=3)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels(layers, rotation=45, ha='right', fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Sparsity')
    ax.set_title(name)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.35, zorder=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_summary(module_means, model_mean, out_path):
    """Bar chart of mean sparsity per module."""
    names = list(module_means.keys())
    values = [float(v) for v in module_means.values()]

    fig, ax = plt.subplots(figsize=(max(5, len(names) * 0.9 + 1.5), 4))
    ax.bar(names, values, color='steelblue', zorder=2)
    ax.axhline(model_mean, color='tomato', linewidth=1.4, linestyle='--',
               label=f'weighted mean = {model_mean:.3f}', zorder=3)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Mean sparsity')
    ax.set_title('Module sparsity summary')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.35, zorder=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_module_parameters(name, layer_params, out_path):
    """Bar chart of per-layer parameters for one module."""
    layers = list(layer_params.keys())
    values = [float(v) for v in layer_params.values()]
    total = sum(values)
    if not layers:
        return
    # Scale to a readable unit
    scale, unit = (1e9, 'B') if total >= 1e9 else (1e6, 'M') if total >= 1e6 else (1e3, 'K') if total >= 1e3 else (1, '')
    scaled = [v / scale for v in values]

    fig, ax = plt.subplots(figsize=(max(5, len(layers) * 0.55 + 1.5), 4))
    ax.bar(range(len(layers)), scaled, color='mediumvioletred', zorder=2)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels(layers, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel(f'Parameters ({unit})' if unit else 'Parameters')
    ax.set_title(f'{name} — Parameters per layer  (total: {_fmt_params(total)})')
    ax.grid(axis='y', alpha=0.35, zorder=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_module_flops(name, layer_flops, out_path):
    """Bar chart of per-layer FLOPs for one module (manual estimate)."""
    layers = list(layer_flops.keys())
    values = [float(v) for v in layer_flops.values()]
    total = sum(values)
    if not layers:
        return
    # Scale to a readable unit
    scale, unit = (1e9, 'GFLOPs') if total >= 1e9 else (1e6, 'MFLOPs') if total >= 1e6 else (1e3, 'KFLOPs') if total >= 1e3 else (1, 'FLOPs')
    scaled = [v / scale for v in values]

    fig, ax = plt.subplots(figsize=(max(5, len(layers) * 0.55 + 1.5), 4))
    ax.bar(range(len(layers)), scaled, color='darkorange', zorder=2)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels(layers, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel(unit)
    ax.set_title(f'{name} — FLOPs per layer  (total: {_fmt_flops(total)})')
    ax.grid(axis='y', alpha=0.35, zorder=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_parameters_summary(module_params, out_path):
    """Bar chart of mean parameters per module."""
    names = list(module_params.keys())
    values = [float(v) for v in module_params.values()]
    max_val = max(values)

    scale, unit = (1e9, 'B') if max_val >= 1e9 else (1e6, 'M') if max_val >= 1e6 else (1e3, 'K') if max_val >= 1e3 else (1, '')
    scaled = [v / scale for v in values]

    fig, ax = plt.subplots(figsize=(max(5, len(names) * 0.9 + 1.5), 4))
    ax.bar(names, scaled, color='mediumvioletred', zorder=2)
    ax.set_ylabel(f'Parameters ({unit})' if unit else 'Parameters')
    ax.set_title('Module parameters summary')
    ax.grid(axis='y', alpha=0.35, zorder=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_flops_summary(module_flops_manual, module_flops_profiler, out_path):
    """Grouped bar chart comparing manual vs profiler FLOPs per module."""
    names = list(module_flops_manual.keys())
    manual_vals = [float(module_flops_manual[n]) for n in names]
    profiler_vals = [module_flops_profiler.get(n) for n in names]
    has_profiler = any(v is not None for v in profiler_vals)

    max_val = max(v for v in manual_vals + [v for v in profiler_vals if v is not None])
    scale, unit = (1e9, 'GFLOPs') if max_val >= 1e9 else (1e6, 'MFLOPs') if max_val >= 1e6 else (1e3, 'KFLOPs') if max_val >= 1e3 else (1, 'FLOPs')

    x = np.arange(len(names))
    width = 0.35 if has_profiler else 0.6

    fig, ax = plt.subplots(figsize=(max(5, len(names) * 1.1 + 1.5), 4))
    ax.bar(x - width / 2 if has_profiler else x,
           [v / scale for v in manual_vals],
           width, label='Manual estimate', color='darkorange', zorder=2)
    if has_profiler:
        prof_scaled = [v / scale if v is not None else 0 for v in profiler_vals]
        ax.bar(x + width / 2, prof_scaled, width,
               label='TF Profiler', color='steelblue', zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(unit)
    ax.set_title('Module FLOPs summary')
    if has_profiler:
        ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.35, zorder=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_energy_summary(module_energy_ann, module_energy_snn, out_path):
    """Grouped bar chart of ANN vs SNN energy per module."""
    names = list(module_energy_ann.keys())
    ann_vals = [module_energy_ann[n] for n in names]
    snn_vals = [module_energy_snn[n] for n in names]

    max_val = max(max(ann_vals), max(snn_vals))
    # Display in µJ (1e6 pJ) or mJ (1e9 pJ)
    scale, unit = (1e9, 'mJ') if max_val >= 1e9 else (1e6, 'µJ') if max_val >= 1e6 else (1e3, 'nJ') if max_val >= 1e3 else (1, 'pJ')

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(5, len(names) * 1.1 + 1.5), 4))
    bars_ann = ax.bar(x - width / 2, [v / scale for v in ann_vals],
                      width, label='ANN (MAC)', color='coral', zorder=2)
    bars_snn = ax.bar(x + width / 2, [v / scale for v in snn_vals],
                      width, label='SNN (AC × firing rate)', color='mediumseagreen', zorder=2)

    # Annotate ratio on each pair
    for i in range(len(names)):
        if snn_vals[i] > 0:
            ratio = ann_vals[i] / snn_vals[i]
            y_pos = max(ann_vals[i], snn_vals[i]) / scale
            ax.text(x[i], y_pos * 1.02, f'{ratio:.1f}×', ha='center',
                    fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(f'Energy ({unit})')
    ax.set_title('Energy consumption — ANN vs SNN (Horowitz 2014, 45nm)')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.35, zorder=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _write_report(report_path, plot_dir, checkpoint, mode, n_batches,
                   all_results, module_means, model_mean,
                   module_layer_params, module_params,
                   module_layer_flops, module_flops_manual, module_flops_profiler,
                   module_input_firing, module_layer_macs, module_layer_syops,
                   module_operation_rates, module_energy_ann, module_energy_snn,
                  num_frames=75, window_size=16, window_overlap=8,
                  num_windows=None,
                  video_flops=None, video_energy_ann=None,
                  video_energy_snn=None):
    """Write a markdown report embedding all generated plots."""
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    rel = lambda p: os.path.relpath(p, os.path.dirname(report_path))

    lines = [
        '# Parameters, FLOPs, Sparsity & Energy Report',
        '',
        f'**Checkpoint:** `{checkpoint}`  ',
        f'**Mode:** {mode}  ',
        f'**Batches processed:** {n_batches}  ',
        f'**Generated:** {timestamp}',
        '',
        '---',
        '',
        '## Summary',
        '',
        '### Parameters',
        '',
        f'![Parameters summary]({rel(os.path.join(plot_dir, "summary_parameters.png"))})',
        '',
        '| Module | Parameters |',
        '|--------|-----------|',
    ]
    total_params = sum(module_params.values())
    for name, params in module_params.items():
        lines.append(f'| {name} | {_fmt_params(params)} ({int(params):,} parameters) |')
    lines += [
        '',
        f'**Model total parameters: {_fmt_params(total_params)} ({int(total_params):,} parameters)**',
        '',
        '### FLOPs',
        '',
        f'![FLOPs summary]({rel(os.path.join(plot_dir, "summary_flops.png"))})',
        '',
        '> FLOPs = 2 × MACs (manual estimate). '
        'Profiler counts all graph ops including activations and bias adds, '
        'so the ratio > 1 is expected.',
        '',
        '| Module | Manual FLOPs | Profiler FLOPs | Ratio (P/M) |',
        '|--------|-------------|---------------|-------------|',
    ]
    total_manual = sum(module_flops_manual.values())
    total_profiler_vals = [module_flops_profiler.get(n) for n in module_flops_manual]
    total_profiler = sum(v for v in total_profiler_vals if v is not None) or None
    for name in module_flops_manual:
        m = module_flops_manual[name]
        p = module_flops_profiler.get(name)
        ratio = f'{p / m:.2f}' if (p is not None and m > 0) else 'N/A'
        p_str = _fmt_flops(p) if p is not None else 'N/A'
        lines.append(f'| {name} | {_fmt_flops(m)} | {p_str} | {ratio} |')
    lines += [
        '',
        f'**Model total (manual): {_fmt_flops(total_manual)}**  ',
        f'**Model total (profiler): {_fmt_flops(total_profiler) if total_profiler is not None else "N/A"}**',
        '',
        '### Sparsity',
        '',
        f'![Sparsity summary]({rel(os.path.join(plot_dir, "summary_sparsity.png"))})',
        '',
        '| Module | Mean sparsity | Layers |',
        '|--------|--------------|--------|',
    ]
    for name, mean in module_means.items():
        n_layers = len(all_results[name])
        lines.append(f'| {name} | {mean:.4f} | {n_layers} |')
    lines += [
        '',
        f'**Model weighted mean sparsity (by layer count): {model_mean:.4f}**',
        '',
        '### Energy Consumption (Horowitz 2014, 45nm CMOS)',
        '',
        f'![Energy summary]({rel(os.path.join(plot_dir, "summary_energy.png"))})',
        '',
        '> ANN energy = synaptic MACs × 3.7 pJ (32-bit FP MAC).  ',
        '> SNN energy = Σ(layer MACs × layer input firing rate) × 0.9 pJ '
        '(32-bit FP AC).  ',
        '> This is a theoretical arithmetic-energy proxy. It excludes memory, '
        'routing, control, leakage, host/device transfers, event multiplicity, '
        'zero-weight connectivity, and hardware mapping effects.',
        '',
        '| Module | Op-weighted firing | ANN Energy | SNN Energy | Ratio (ANN/SNN) |',
        '|--------|-------------------:|-----------:|-----------:|----------------:|',
    ]
    total_ann = sum(module_energy_ann.values())
    total_snn = sum(module_energy_snn.values())
    total_macs = sum(sum(values.values()) for values in module_layer_macs.values())
    total_syops = sum(sum(values.values()) for values in module_layer_syops.values())
    effective_firing = total_syops / total_macs if total_macs else 0.0
    for name in module_energy_ann:
        e_ann = module_energy_ann[name]
        e_snn = module_energy_snn[name]
        ratio = f'{e_ann / e_snn:.2f}×' if e_snn > 0 else 'N/A'
        lines.append(
            f'| {name} | {module_operation_rates[name]:.4f} | '
            f'{_fmt_energy(e_ann)} | {_fmt_energy(e_snn)} | {ratio} |'
        )
    total_ratio = f'{total_ann / total_snn:.2f}×' if total_snn > 0 else 'N/A'
    lines += [
        '',
        f'**Model total ANN energy: {_fmt_energy(total_ann)}**  ',
        f'**Model total SNN energy: {_fmt_energy(total_snn)}**  ',
        f'**Model operation-weighted input firing rate: {effective_firing:.4f}**  ',
        f'**Overall energy ratio (ANN/SNN): {total_ratio}**',
        '',
    ]

    # ── Full-video estimation ──────────────────────────────────────
    if video_flops is not None:
        stride = window_size - window_overlap
        lines += [
            '### Full-Video Estimation',
            '',
            f'Assuming a **{num_frames}-frame** video sample with '
            f'window size **{window_size}**, overlap **{window_overlap}** '
            f'(stride {stride}) → **{num_windows} windows**.',
            '',
            f'- Per-frame modules (×{num_frames}): '
            f'{", ".join(n for n in video_flops if n in PER_FRAME_MODULES) or "none"}',
            f'- Per-window modules (×{num_windows}): '
            f'{", ".join(n for n in video_flops if n not in PER_FRAME_MODULES) or "none"}',
            '',
            '| Module | × | FLOPs | ANN Energy | SNN Energy | ANN/SNN |',
            '|--------|--:|------:|-----------:|-----------:|--------:|',
        ]
        for name in video_flops:
            n = num_frames if name in PER_FRAME_MODULES else num_windows
            r = (f'{video_energy_ann[name] / video_energy_snn[name]:.2f}×'
                 if video_energy_snn[name] > 0 else 'N/A')
            lines.append(
                f'| {name} | {n} | {_fmt_flops(video_flops[name])} | '
                f'{_fmt_energy(video_energy_ann[name])} | '
                f'{_fmt_energy(video_energy_snn[name])} | {r} |')
        v_total_flops = sum(video_flops.values())
        v_total_ann = sum(video_energy_ann.values())
        v_total_snn = sum(video_energy_snn.values())
        v_ratio = f'{v_total_ann / v_total_snn:.2f}×' if v_total_snn > 0 else 'N/A'
        v_effective_firing = (
            (v_total_snn / E_AC_PJ) / (v_total_ann / E_MAC_PJ)
            if v_total_ann > 0 else 0.0
        )
        lines += [
            '',
            f'**Video total FLOPs: {_fmt_flops(v_total_flops)}**  ',
            f'**Video total ANN energy: {_fmt_energy(v_total_ann)}**  ',
            f'**Video total SNN energy: {_fmt_energy(v_total_snn)}**  ',
            f'**Video operation-weighted input firing rate: {v_effective_firing:.4f}**  ',
            f'**Video energy ratio (ANN/SNN): {v_ratio}**',
            '',
        ]

    for name in all_results:
        layer_sparsity = all_results[name]
        params_plot = os.path.join(plot_dir, f'{name}_parameters.png')
        flops_plot = os.path.join(plot_dir, f'{name}_flops.png')
        sparsity_plot = os.path.join(plot_dir, f'{name}_sparsity.png')
        lp = module_layer_params.get(name, {})
        p_total = module_params.get(name, 0)
        lf = module_layer_flops.get(name, {})
        m_total = module_flops_manual.get(name, 0)
        p_total_flop = module_flops_profiler.get(name)
        e_ann = module_energy_ann.get(name, 0)
        e_snn = module_energy_snn.get(name, 0)
        e_ratio = f'{e_ann / e_snn:.2f}×' if e_snn > 0 else 'N/A'
        lines += [
            '---',
            '',
            f'## {name}',
            '',
            '### Parameters',
            '',
            f'![{name} parameters]({rel(params_plot)})',
            '',
            f'**Module total parameters: {_fmt_params(p_total)} ({int(p_total):,})**',
            '',
            '| Layer | Parameters |',
            '|-------|-----------|',
        ]
        for layer, params in lp.items():
            lines.append(f'| `{layer}` | {_fmt_params(params)} ({int(params):,}) |')

        lines += [
            '',
            '### FLOPs',
            '',
            f'![{name} FLOPs]({rel(flops_plot)})',
            '',
            f'**Module total (manual): {_fmt_flops(m_total)}**  ',
            f'**Module total (profiler): {_fmt_flops(p_total_flop) if p_total_flop is not None else "N/A"}**',
            '',
            '| Layer | FLOPs (manual) |',
            '|-------|--------------|',
        ]
        for layer, f in lf.items():
            lines.append(f'| `{layer}` | {_fmt_flops(f)} |')

        lines += [
            '',
            '### Sparsity',
            '',
            f'![{name} sparsity]({rel(sparsity_plot)})',
            '',
            '| Layer | Sparsity |',
            '|-------|---------|',
        ]
        for layer, val in layer_sparsity.items():
            lines.append(f'| `{layer}` | {float(val):.4f} |')
        lines += [
            '',
            '### Synaptic Operations',
            '',
            '| Layer | Input firing rate | Potential MACs | Estimated SyOps |',
            '|-------|------------------:|---------------:|----------------:|',
        ]
        for layer, macs in module_layer_macs.get(name, {}).items():
            lines.append(
                f'| `{layer}` | {module_input_firing[name][layer]:.4f} | '
                f'{_fmt_ops(macs, "MACs")} | '
                f'{_fmt_ops(module_layer_syops[name][layer], "SyOps")} |'
            )
        lines += [
            '',
            '### Energy',
            '',
            f'**ANN energy: {_fmt_energy(e_ann)}**  ',
            f'**SNN energy: {_fmt_energy(e_snn)}**  ',
            f'**Ratio (ANN/SNN): {e_ratio}**',
            '',
        ]

    with open(report_path, 'w') as f:
        f.write('\n'.join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    if args.recipe is None:
        potential = os.path.join(args.checkpoint, '..', '..', 'recipe.yaml')
        if os.path.exists(potential):
            print(f'Found recipe at {potential}')
            args.recipe = potential
        else:
            raise ValueError('No recipe provided and none found relative to the checkpoint directory.')

    recipe = general_utils.yaml_to_dict(args.recipe)

    def _infer_vocab_size(_recipe):
        zarr_dataset = zarr.open(_recipe['data_params']['zarr_data_path'], mode='r')
        return len(zarr_dataset.attrs['vocabulary'])

    def _instantiate_model_from_recipe(_recipe, vocab_size):
        if 'model' not in _recipe:
            raise ValueError('Recipe does not contain a model section required to rebuild a quantized checkpoint.')

        return hydra.utils.instantiate(
            _recipe['model'],
            vocab_size=vocab_size,
            n_frames=_recipe['data_params']['video_window_size'],
            _recursive_=False,
        )

    dataset_class = SentenceDataset(
        file_index='read',
        split='test',
        shuffle=False,
        **recipe['data_params'],
    )
    dataset = dataset_class.create_tf_dataset()

    # --- Load model ---
    checkpoint = args.checkpoint
    checkpoint_dir = checkpoint if os.path.isdir(checkpoint) else os.path.dirname(checkpoint)
    filepath = os.path.join(checkpoint, 'model.keras') if os.path.isdir(checkpoint) else checkpoint

    if args.use_quantized_model:
        has_quantized_artifacts = os.path.exists(os.path.join(checkpoint_dir, 'predictor_q.keras'))
        if not has_quantized_artifacts:
            raise ValueError(
                f'Quantized checkpoint artifacts were not found in {checkpoint_dir}. '
                'Expected predictor_q.keras (and related *_q.keras files).'
            )

        vocab_size = _infer_vocab_size(recipe)
        model = _instantiate_model_from_recipe(recipe, vocab_size=vocab_size)
        model.load_quantized_model(checkpoint_dir)
        model.set_mode('quantized')
        mode_label = 'quantized'
        print('Using quantized model for sparsity measurement.')
    else:
        model = tf_keras.saving.load_model(filepath)
        mode_label = 'float'
        print('Using float model for sparsity measurement.')

    # --- Build module map (skip None entries) ---
    module_map = {
        name: mod
        for name, mod in _get_module_map(model, args.use_quantized_model).items()
        if mod is not None
    }
    print(f'Active modules: {list(module_map.keys())}')

    # --- Collect module inputs over the dataset ---
    collected = {name: [] for name in module_map}

    n_batches = 0
    saved_sample = False
    for batch in tqdm(dataset, desc='Collecting module inputs'):
        model_inputs = batch[0] if isinstance(batch, (tuple, list)) else batch

        if args.save_sample_dir and not saved_sample:
            _save_single_sample(
                model_inputs=model_inputs,
                out_dir=args.save_sample_dir,
                sample_index=args.save_sample_index,
                frames_filename=args.save_frames_filename,
                spec_filename=args.save_spec_filename,
            )
            saved_sample = True

        _, batch_module_inputs = model(model_inputs, training=False, return_module_inputs=True)

        for name in module_map:
            if name not in batch_module_inputs:
                continue
            arr = batch_module_inputs[name]
            if hasattr(arr, 'numpy'):
                arr = arr.numpy()
            collected[name].append(arr)

        n_batches += 1
        if args.n_batches is not None and n_batches >= args.n_batches:
            break

    print(f'Processed {n_batches} batch(es).')

    # --- Compute sparsity per module ---
    all_results = {}
    for name, module_model in module_map.items():
        arrays = collected.get(name, [])
        if not arrays:
            print(f'{name}: no input samples collected, skipping.')
            continue

        samples = np.concatenate(arrays, axis=0)
        print(f'[{name}]  input shape: {samples.shape}')
        try:
            result = compute_sparsity(module_model, samples=samples,
                                      layer_types=_sparsity_target_types())
        except AttributeError:
            # akida_models bug: single-target-layer models cause a double-wrapped
            # list that triggers "'list' object has no attribute 'values'".
            result = _compute_sparsity_single_layer_fallback(module_model, samples)
        all_results[name] = result

    # --- Output directory next to the checkpoint ---
    base_dir = checkpoint if os.path.isdir(checkpoint) else os.path.dirname(checkpoint)
    suffix = f'_sparsity_{mode_label}'
    report_dir = args.report_dir or (base_dir.rstrip('/\\') + suffix)
    plot_dir = os.path.join(report_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    # --- Compute parameters per module ---
    module_layer_params = {}  # {module_name: {layer_name: params}}
    module_params = {}        # {module_name: total_params}

    for name, module_model in module_map.items():
        layer_params, param_total = _compute_module_parameters(module_model)
        module_layer_params[name] = layer_params
        module_params[name] = param_total
        print(f'[{name}]  Parameters: {_fmt_params(param_total)} ({int(param_total):,})')

    # --- Compute FLOPs per module ---
    module_layer_flops = {}   # {module_name: {layer_name: flops}}
    module_flops_manual = {}  # {module_name: total_flops}
    module_flops_profiler = {}

    for name, module_model in module_map.items():
        layer_flops, manual_total = _compute_module_flops(module_model)
        module_layer_flops[name] = layer_flops
        module_flops_manual[name] = manual_total
        print(f'[{name}]  FLOPs (manual): {_fmt_flops(manual_total)}')

        arrays = collected.get(name, [])
        if arrays:
            samples_for_profile = np.concatenate(arrays, axis=0)
            prof_total = _profile_module_flops(module_model, samples_for_profile)
            module_flops_profiler[name] = prof_total
            if prof_total is not None:
                ratio = prof_total / manual_total if manual_total > 0 else float('nan')
                print(f'[{name}]  FLOPs (profiler): {_fmt_flops(prof_total)}  ratio={ratio:.2f}')

    # --- Measure the activity that drives each synaptic layer ---
    module_input_firing = {}
    module_layer_macs = {}
    module_layer_syops = {}
    module_operation_rates = {}
    for name, module_model in module_map.items():
        arrays = collected.get(name, [])
        if not arrays:
            continue
        samples = np.concatenate(arrays, axis=0)
        synaptic_flops = _expanded_synaptic_flops(
            module_model, module_layer_flops[name]
        )
        firing_rates = _compute_input_firing_rates(
            module_model, samples, module_layer_flops[name]
        )
        layer_macs, layer_syops = _operation_estimates(
            synaptic_flops, firing_rates
        )
        potential_macs = sum(layer_macs.values())
        estimated_syops = sum(layer_syops.values())
        module_input_firing[name] = firing_rates
        module_layer_macs[name] = layer_macs
        module_layer_syops[name] = layer_syops
        module_operation_rates[name] = (
            estimated_syops / potential_macs if potential_macs else 0.0
        )
        print(
            f'[{name}]  Operation-weighted input firing rate: '
            f'{module_operation_rates[name]:.4f}'
        )

    # --- Generate plots ---
    module_means = {}
    for name, layer_sparsity in all_results.items():
        values = [float(v) for v in layer_sparsity.values()]
        module_means[name] = float(np.mean(values))
        _plot_module(name, layer_sparsity, os.path.join(plot_dir, f'{name}_sparsity.png'))
        _plot_module_parameters(name, module_layer_params.get(name, {}),
                               os.path.join(plot_dir, f'{name}_parameters.png'))
        _plot_module_flops(name, module_layer_flops.get(name, {}),
                           os.path.join(plot_dir, f'{name}_flops.png'))

    # Weight each module's mean by its number of layers
    total_layers = sum(len(all_results[n]) for n in module_means)
    model_mean = sum(module_means[n] * len(all_results[n]) for n in module_means) / total_layers
    print(f'Model weighted mean sparsity: {model_mean:.4f}  (over {total_layers} layers)')

    # --- Compute theoretical arithmetic energy (Horowitz 2014, 45nm CMOS) ---
    # ANN: every potential synaptic MAC costs E_MAC.
    # SNN: each estimated synaptic operation costs E_AC. This excludes memory,
    # routing, control, leakage, transfers, and hardware mapping effects.
    module_energy_ann = {}
    module_energy_snn = {}
    for name in module_layer_macs:
        macs = sum(module_layer_macs[name].values())
        syops = sum(module_layer_syops[name].values())
        e_ann = macs * E_MAC_PJ
        e_snn = syops * E_AC_PJ
        module_energy_ann[name] = e_ann
        module_energy_snn[name] = e_snn

        ratio = e_ann / e_snn if e_snn > 0 else float('inf')
        print(f'[{name}]  Energy — ANN: {_fmt_energy(e_ann)}, '
              f'SNN: {_fmt_energy(e_snn)}, ratio: {ratio:.2f}×')

    total_ann = sum(module_energy_ann.values())
    total_snn = sum(module_energy_snn.values())
    total_macs = sum(sum(values.values()) for values in module_layer_macs.values())
    total_syops = sum(sum(values.values()) for values in module_layer_syops.values())
    effective_firing = total_syops / total_macs if total_macs else 0.0
    total_ratio = total_ann / total_snn if total_snn > 0 else float('inf')
    print(f'Model total energy — ANN: {_fmt_energy(total_ann)}, '
          f'SNN: {_fmt_energy(total_snn)}, '
          f'op-weighted firing: {effective_firing:.4f}, ratio: {total_ratio:.2f}×')

    # --- Full-video estimation ---
    num_frames = args.video_frames
    data_params = recipe.get('data_params', {})
    window_size = data_params.get('video_window_size', 16)
    window_overlap = data_params.get('video_frame_overlap', 8)

    num_windows, video_flops, video_energy_ann, video_energy_snn = \
        _compute_full_video_estimates(
            module_flops_manual, module_energy_ann, module_energy_snn,
            num_frames, window_size, window_overlap)

    print(f'\n{"=" * 70}')
    print(f'Full-Video Estimation ({num_frames} frames, '
          f'window={window_size}, overlap={window_overlap}, '
          f'{num_windows} windows)')
    print(f'{"=" * 70}')
    print(f'  Per-frame modules  (×{num_frames}): '
          f'{[n for n in module_flops_manual if n in PER_FRAME_MODULES]}')
    print(f'  Per-window modules (×{num_windows}): '
          f'{[n for n in module_flops_manual if n not in PER_FRAME_MODULES]}')
    print()
    print(f'  {"Module":<20s}  {"×":>4s}  {"FLOPs":>14s}  '
          f'{"ANN Energy":>12s}  {"SNN Energy":>12s}  {"ANN/SNN":>8s}')
    print(f'  {"-" * 80}')
    for name in video_flops:
        n = num_frames if name in PER_FRAME_MODULES else num_windows
        ratio = (video_energy_ann[name] / video_energy_snn[name]
                 if video_energy_snn[name] > 0 else float('inf'))
        print(f'  {name:<20s}  {n:>4d}  {_fmt_flops(video_flops[name]):>14s}  '
              f'{_fmt_energy(video_energy_ann[name]):>12s}  '
              f'{_fmt_energy(video_energy_snn[name]):>12s}  '
              f'{ratio:>7.2f}×')
    print(f'  {"-" * 80}')
    v_total_flops = sum(video_flops.values())
    v_total_ann = sum(video_energy_ann.values())
    v_total_snn = sum(video_energy_snn.values())
    v_total_ratio = v_total_ann / v_total_snn if v_total_snn > 0 else float('inf')
    v_effective_firing = (
        (v_total_snn / E_AC_PJ) / (v_total_ann / E_MAC_PJ)
        if v_total_ann > 0 else 0.0
    )
    print(f'  {"TOTAL":<20s}  {"":>4s}  {_fmt_flops(v_total_flops):>14s}  '
          f'{_fmt_energy(v_total_ann):>12s}  '
          f'{_fmt_energy(v_total_snn):>12s}  '
          f'{v_total_ratio:>7.2f}×')
    print(f'  Operation-weighted input firing rate: {v_effective_firing:.4f}')
    print()

    _plot_summary(module_means, model_mean, os.path.join(plot_dir, 'summary_sparsity.png'))
    _plot_parameters_summary(module_params, os.path.join(plot_dir, 'summary_parameters.png'))
    _plot_flops_summary(module_flops_manual, module_flops_profiler,
                        os.path.join(plot_dir, 'summary_flops.png'))
    _plot_energy_summary(module_energy_ann, module_energy_snn,
                         os.path.join(plot_dir, 'summary_energy.png'))

    # --- Write markdown report ---
    report_path = os.path.join(report_dir, 'sparsity_report.md')
    _write_report(report_path, plot_dir, checkpoint, mode_label, n_batches,
                   all_results, module_means, model_mean,
                   module_layer_params, module_params,
                   module_layer_flops, module_flops_manual, module_flops_profiler,
                   module_input_firing, module_layer_macs, module_layer_syops,
                   module_operation_rates, module_energy_ann, module_energy_snn,
                  num_frames, window_size, window_overlap, num_windows,
                  video_flops, video_energy_ann, video_energy_snn)
    print(f'\nReport written to: {report_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Compute sparsity of each ModularModel sequential component.'
    )
    parser.add_argument('--checkpoint', '-c', type=str, required=True,
                        help='Path to a checkpoint directory (containing model.keras) or a .keras file.')
    parser.add_argument('--recipe', '-r', type=str, default=None,
                        help='Path to the recipe YAML used for training (auto-detected if omitted).')
    parser.add_argument('--use-quantized-model', action='store_true',
                        help='Load and use quantized sub-models from the checkpoint directory.')
    parser.add_argument('--n-batches', type=int, default=None,
                        help='Maximum number of dataset batches to process (default: all).')
    parser.add_argument('--video-frames', type=int, default=75,
                        help='Number of frames in a full video sample (default: 75).')
    parser.add_argument('--report-dir', type=str, default=None,
                        help='Override the generated report directory')
    parser.add_argument('--save-sample-dir', type=str, default=None,
                        help='Optional directory to save one sample as .npy files '
                             '(frames + spectrogram) from the first processed batch.')
    parser.add_argument('--save-sample-index', type=int, default=0,
                        help='Sample index inside the selected batch for --save-sample-dir '
                             '(default: 0).')
    parser.add_argument('--save-frames-filename', type=str, default='benchmark_frames.npy',
                        help='Output filename for saved frames sample (default: benchmark_frames.npy).')
    parser.add_argument('--save-spec-filename', type=str, default='benchmark_spec.npy',
                        help='Output filename for saved spectrogram sample (default: benchmark_spec.npy).')
    args = parser.parse_args()
    main(args)
