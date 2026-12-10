"""
Shared FLOPs estimation for Keras layers.

Estimates FLOPs (2 x MACs) per layer from layer type and output shapes.
Supports standard Keras layers and quantizeml temporal/recurrent layers.

Used by compute_sparsity.py and compute_lipnet_stats.py.
"""

import tf_keras

# Optional quantizeml layer types — not available in all environments.
try:
    from quantizeml.layers import (BufferTempConv, DepthwiseBufferTempConv,
                                    StatefulRecurrent)
except ImportError:
    BufferTempConv = None
    DepthwiseBufferTempConv = None
    StatefulRecurrent = None


def _layer_flops_from_shapes(layer, in_shape, out_shape):
    """Estimate FLOPs for a layer given explicit input/output shapes.

    Used for layers inside TimeDistributed where the inner layer may not
    have its own input_shape/output_shape properties set.
    """
    try:
        if isinstance(layer, tf_keras.layers.Conv2D):
            oh, ow = out_shape[1] or 1, out_shape[2] or 1
            kh, kw = layer.kernel_size
            groups = getattr(layer, 'groups', 1) or 1
            cin = in_shape[-1] // groups
            cout = out_shape[-1]
            return 2 * kh * kw * cin * cout * oh * ow

        if isinstance(layer, tf_keras.layers.BatchNormalization):
            n = 1
            for d in out_shape[1:]:
                n *= (d or 1)
            return 2 * n

        if isinstance(layer, tf_keras.layers.Dense):
            cin = in_shape[-1]
            spatial = 1
            for d in in_shape[1:-1]:
                spatial *= (d or 1)
            return 2 * cin * layer.units * spatial
    except Exception:
        pass
    return 0


def layer_flops(layer):
    """Estimate FLOPs (2 x MACs) for a single Keras layer.

    None dimensions in output/input shapes are treated as 1.

    Returns (flops, description_string).  Returns (0, '') for unsupported
    or negligible layer types.
    """
    try:
        # ---- TimeDistributed ----
        # Wraps an inner layer and applies it independently per timestep.
        # Total FLOPs = inner_layer_flops × T.
        if isinstance(layer, tf_keras.layers.TimeDistributed):
            inner = layer.layer
            out_shape = layer.output_shape   # (batch, T, ...)
            t = out_shape[1] or 1

            # If the inner object is a Model (sub-model), sum its layers'
            # FLOPs.  Otherwise try to compute FLOPs for the single layer
            # by reconstructing its shapes from the TD wrapper's shapes.
            if isinstance(inner, tf_keras.Model):
                inner_flops = sum(
                    layer_flops(sl)[0] for sl in inner.layers)
                inner_desc = inner.name
            else:
                # For simple layers (Conv2D, BN, etc.) the inner layer
                # may not have input_shape/output_shape set.  Build a
                # temporary version from the TD wrapper's shapes.
                td_in = layer.input_shape    # (batch, T, ...)
                td_out = layer.output_shape  # (batch, T, ...)
                # Inner shapes: strip the T dimension
                inner_in = (td_in[0],) + td_in[2:]
                inner_out = (td_out[0],) + td_out[2:]
                inner_flops = _layer_flops_from_shapes(
                    inner, inner_in, inner_out)
                inner_desc = inner.__class__.__name__
            flops = inner_flops * t
            return flops, f'TD({inner_desc}) x{t}'

        # ---- Conv3D ----
        if isinstance(layer, tf_keras.layers.Conv3D):
            out = layer.output_shape          # (batch, T, H, W, C_out)
            ot = out[1] or 1
            oh = out[2] or 1
            ow = out[3] or 1
            cout = out[4]
            kt, kh, kw = layer.kernel_size
            cin = layer.input_shape[-1]
            groups = getattr(layer, 'groups', 1) or 1
            cin_per_group = cin // groups
            flops = 2 * kt * kh * kw * cin_per_group * cout * ot * oh * ow
            return flops, f'Conv3D {cin}->{cout} k={layer.kernel_size} s={layer.strides}'

        # ---- DepthwiseConv2D (must come before Conv2D) ----
        if isinstance(layer, tf_keras.layers.DepthwiseConv2D):
            out = layer.output_shape
            oh, ow = out[1] or 1, out[2] or 1
            kh, kw = layer.kernel_size
            cin = layer.input_shape[-1]
            flops = 2 * kh * kw * cin * oh * ow
            return flops, f'DepthwiseConv2D {cin} k={layer.kernel_size}'

        # ---- SeparableConv2D (must come before Conv2D) ----
        if isinstance(layer, tf_keras.layers.SeparableConv2D):
            out = layer.output_shape
            oh, ow = out[1] or 1, out[2] or 1
            kh, kw = layer.kernel_size
            cin = layer.input_shape[-1]
            dm = layer.depth_multiplier
            cout = out[-1]
            depthwise = 2 * kh * kw * cin * oh * ow
            pointwise = 2 * (cin * dm) * cout * oh * ow
            flops = depthwise + pointwise
            return flops, f'SeparableConv2D {cin}->{cout} k={layer.kernel_size}'

        # ---- Conv2D ----
        if isinstance(layer, tf_keras.layers.Conv2D):
            out = layer.output_shape
            oh, ow = out[1] or 1, out[2] or 1
            kh, kw = layer.kernel_size
            groups = getattr(layer, 'groups', 1) or 1
            cin = layer.input_shape[-1] // groups
            cout = out[-1]
            flops = 2 * kh * kw * cin * cout * oh * ow
            return flops, f'Conv2D {cin}->{cout} k={layer.kernel_size}'

        # ---- Conv1D ----
        if isinstance(layer, tf_keras.layers.Conv1D):
            out = layer.output_shape
            t = out[1] or 1
            k = layer.kernel_size[0]
            groups = getattr(layer, 'groups', 1) or 1
            cin = layer.input_shape[-1] // groups
            cout = out[-1]
            flops = 2 * k * cin * cout * t
            return flops, f'Conv1D {cin}->{cout} k={k}'

        # ---- Dense ----
        if isinstance(layer, tf_keras.layers.Dense):
            in_shape = layer.input_shape
            cin = in_shape[-1]
            spatial = 1
            for d in in_shape[1:-1]:
                spatial *= (d or 1)
            flops = 2 * cin * layer.units * spatial
            return flops, f'Dense {cin}->{layer.units} x{spatial} steps'

        # ---- Bidirectional wrapper ----
        if isinstance(layer, tf_keras.layers.Bidirectional):
            in_shape = layer.input_shape          # (batch, T, input_dim)
            t = in_shape[1] or 1
            input_dim = in_shape[-1]
            inner = layer.forward_layer
            units = inner.units
            if isinstance(inner, tf_keras.layers.GRU):
                n_gates = 3
                kind = 'GRU'
            elif isinstance(inner, tf_keras.layers.LSTM):
                n_gates = 4
                kind = 'LSTM'
            else:
                return 0, ''
            one_dir = 2 * n_gates * (input_dim + units) * units * t
            return 2 * one_dir, f'Bi-{kind} in={input_dim} h={units} T={t}'

        # ---- GRU ----
        if isinstance(layer, tf_keras.layers.GRU):
            in_shape = layer.input_shape
            t = in_shape[1] or 1
            input_dim = in_shape[-1]
            units = layer.units
            flops = 2 * 3 * (input_dim + units) * units * t
            return flops, f'GRU in={input_dim} h={units} T={t}'

        # ---- LSTM ----
        if isinstance(layer, tf_keras.layers.LSTM):
            in_shape = layer.input_shape
            t = in_shape[1] or 1
            input_dim = in_shape[-1]
            units = layer.units
            flops = 2 * 4 * (input_dim + units) * units * t
            return flops, f'LSTM in={input_dim} h={units} T={t}'

        # ---- DepthwiseConv1D ----
        if isinstance(layer, tf_keras.layers.DepthwiseConv1D):
            out = layer.output_shape          # (batch, T, C)
            t = out[1] or 1
            cin = layer.input_shape[-1]
            k = layer.kernel_size[0] if isinstance(layer.kernel_size, tuple) else layer.kernel_size
            dm = getattr(layer, 'depth_multiplier', 1) or 1
            flops = 2 * k * cin * dm * t
            return flops, f'DepthwiseConv1D cin={cin} k={k}'

        # ---- MultiHeadAttention ----
        if isinstance(layer, tf_keras.layers.MultiHeadAttention):
            # Q, K, V projections + attention scores + output projection
            # Input shapes may vary; use the layer's config
            num_heads = layer._num_heads
            key_dim = layer._key_dim
            value_dim = getattr(layer, '_value_dim', key_dim) or key_dim
            # Get sequence lengths from input/output shapes
            # input_shape can be a list of shapes for (query, value[, key])
            in_shape = layer.input_shape
            if isinstance(in_shape, list):
                q_shape = in_shape[0]
                kv_shape = in_shape[1]
            else:
                q_shape = in_shape
                kv_shape = in_shape
            seq_q = q_shape[1] or 1
            seq_kv = kv_shape[1] or 1
            d_in_q = q_shape[-1]
            d_in_kv = kv_shape[-1]
            # Q projection: seq_q * d_in_q * (num_heads * key_dim)
            # K projection: seq_kv * d_in_kv * (num_heads * key_dim)
            # V projection: seq_kv * d_in_kv * (num_heads * value_dim)
            proj_q = 2 * seq_q * d_in_q * num_heads * key_dim
            proj_k = 2 * seq_kv * d_in_kv * num_heads * key_dim
            proj_v = 2 * seq_kv * d_in_kv * num_heads * value_dim
            # Attention scores: num_heads * seq_q * seq_kv * key_dim
            attn = 2 * num_heads * seq_q * seq_kv * key_dim
            # Weighted sum: num_heads * seq_q * seq_kv * value_dim
            weighted = 2 * num_heads * seq_q * seq_kv * value_dim
            # Output projection: seq_q * (num_heads * value_dim) * d_out
            d_out = layer.output_shape[-1]
            proj_out = 2 * seq_q * num_heads * value_dim * d_out
            flops = proj_q + proj_k + proj_v + attn + weighted + proj_out
            return flops, (f'MHA h={num_heads} kd={key_dim} '
                           f'Tq={seq_q} Tkv={seq_kv}')

        # ---- Embedding ----
        if isinstance(layer, tf_keras.layers.Embedding):
            # Embedding lookup: no multiply-accumulates, just indexing
            return 0, 'Embedding (lookup only)'

        # ---- BatchNormalization ----
        if isinstance(layer, tf_keras.layers.BatchNormalization):
            out = layer.output_shape
            n = 1
            for d in out[1:]:
                n *= (d or 1)
            return 2 * n, f'BatchNorm elems={n}'

        # ---- quantizeml: DepthwiseBufferTempConv ----
        if DepthwiseBufferTempConv is not None and isinstance(layer, DepthwiseBufferTempConv):
            out = layer.output_shape            # (batch, H, W, C_in)
            h, w = out[1] or 1, out[2] or 1
            cin = layer.input_shape[-1]
            flops = 2 * layer.kernel_size * cin * h * w
            return flops, f'DepthwiseBufferTempConv cin={cin} k={layer.kernel_size}'

        # ---- quantizeml: BufferTempConv ----
        if BufferTempConv is not None and isinstance(layer, BufferTempConv):
            out = layer.output_shape            # (batch, H, W, filters)
            h, w = out[1] or 1, out[2] or 1
            cin = layer.input_shape[-1]
            flops = 2 * layer.kernel_size * cin * layer.filters * h * w
            return flops, f'BufferTempConv {cin}->{layer.filters} k={layer.kernel_size}'

        # ---- quantizeml: StatefulRecurrent ----
        if StatefulRecurrent is not None and isinstance(layer, StatefulRecurrent):
            in_shape = layer.input_shape        # (batch, T, C)
            t = in_shape[1] or 1
            c = in_shape[-1]
            flops = 7 * t * c
            return flops, f'StatefulRecurrent T={t} C={c}'

    except Exception:
        pass
    return 0, ''
