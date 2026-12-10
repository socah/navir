"""
Landmark-Guided Cross-Speaker Lip Reading with Mutual Information Regularization.

Architecture from Wu et al. (2024), arXiv:2403.16071v2.

Visual Front-end:
  - 3D Patch Encoding module (Conv3D + MaxPool3D + 2×Conv2D + AvgPool)
    applied independently per landmark
  - Intra-frame relative position encoding via MLP on pairwise distances
  - Intra-frame attentive fusion (L_f MHSA layers + GAP)
  - Inter-frame lip motion features via 1D convolution

Back-end:
  - Conformer encoder (L_b blocks)
  - CTC linear head
  - Transformer decoder (L_d layers)

Speaker identification branch (training only):
  - GAP → MLP → classifier

Reference:
    L. Wu, X. Zhang, Y. Zhang, C. Zheng, T. Liu, L. Xie, Y. Yan, E. Yin,
    "Landmark-Guided Cross-Speaker Lip Reading with Mutual Information
     Regularization", arXiv:2403.16071v2, 2024.
"""

import math

import tensorflow as tf
import tf_keras
from tf_keras import layers


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _swish(x):
    return tf_keras.activations.swish(x)


class Swish(layers.Layer):
    """Swish activation as a named layer."""
    def call(self, x):
        return tf_keras.activations.swish(x)


class GLU(layers.Layer):
    """Gated Linear Unit along the last axis."""
    def call(self, x):
        a, b = tf_keras.backend.int_shape(x)[-1] // 2, tf_keras.backend.int_shape(x)[-1] // 2
        return x[..., :a] * tf_keras.activations.sigmoid(x[..., a:])


# ---------------------------------------------------------------------------
# 3D Patch Encoding Module  (Table 2)
# ---------------------------------------------------------------------------

def _build_patch_encoder(patch_hw, d_model, num_frames=None,
                         name_prefix="patch_enc"):
    """Encode a single landmark tubelet (T, H, W, 1) → (T, d_model).

    Architecture (Table 2 of the paper):
        Conv3D  5×3×3, 64   + BN + Swish   (spatial stride 2)
        MaxPool3D 1×3×3                       (spatial stride 2)
        Conv2D  3×3, 128    + BN + Swish   (spatial stride 2, per-frame)
        Conv2D  3×3, 256    + BN + Swish   (spatial stride 2)
        GlobalAvgPool per frame → (T, 256)

    Parameters
    ----------
    patch_hw : int
        Spatial size of each landmark-centered patch (paper default: 24).
    d_model : int
        Output feature dimension (paper default: 256).
    """
    inp = layers.Input(shape=(num_frames, patch_hw, patch_hw, 1),
                       name=f"{name_prefix}_input")
    # Conv3D block
    x = layers.Conv3D(64, (5, 3, 3), strides=(1, 2, 2), padding="same",
                      name=f"{name_prefix}_conv3d")(inp)
    x = layers.BatchNormalization(name=f"{name_prefix}_conv3d_bn")(x)
    x = Swish(name=f"{name_prefix}_conv3d_swish")(x)
    x = layers.MaxPooling3D((1, 3, 3), strides=(1, 2, 2), padding="same",
                            name=f"{name_prefix}_maxpool3d")(x)

    # Apply Conv2D per frame using TimeDistributed to preserve the T dimension
    # in layer shapes (important for accurate FLOPs estimation).

    # Conv2D block 1
    x = layers.TimeDistributed(
        layers.Conv2D(128, (3, 3), strides=2, padding="same"),
        name=f"{name_prefix}_conv2d_1")(x)
    x = layers.TimeDistributed(
        layers.BatchNormalization(),
        name=f"{name_prefix}_conv2d_1_bn")(x)
    x = Swish(name=f"{name_prefix}_conv2d_1_swish")(x)

    # Conv2D block 2
    x = layers.TimeDistributed(
        layers.Conv2D(d_model, (3, 3), strides=2, padding="same"),
        name=f"{name_prefix}_conv2d_2")(x)
    x = layers.TimeDistributed(
        layers.BatchNormalization(),
        name=f"{name_prefix}_conv2d_2_bn")(x)
    x = Swish(name=f"{name_prefix}_conv2d_2_swish")(x)

    # Global average pooling per frame → (B, T, d_model)
    x = layers.TimeDistributed(
        layers.GlobalAveragePooling2D(),
        name=f"{name_prefix}_gap")(x)

    return tf_keras.Model(inputs=inp, outputs=x,
                          name=f"{name_prefix}_model")


# ---------------------------------------------------------------------------
# Relative Position MLP  (Eq. 1)
# ---------------------------------------------------------------------------

def _build_relative_position_mlp(num_landmarks, d_model, num_frames=None,
                                 name_prefix="relpos"):
    """MLP( {p_i - p_j}_{j!=i} ) → (T, K, d_model).

    Input: landmark coordinates (B, T, K, 2).
    For each landmark i, compute differences to all other K-1 landmarks,
    flatten to (K-1)*2 and project via 2-layer MLP to d_model.
    """
    inp = layers.Input(shape=(num_frames, num_landmarks, 2),
                       name=f"{name_prefix}_input")

    # Compute pairwise differences: (B, T, K, K, 2)
    # expanded_i: (B, T, K, 1, 2),  expanded_j: (B, T, 1, K, 2)
    expanded_i = layers.Lambda(
        lambda x: tf_keras.backend.expand_dims(x, axis=3),
        name=f"{name_prefix}_expand_i"
    )(inp)
    expanded_j = layers.Lambda(
        lambda x: tf_keras.backend.expand_dims(x, axis=2),
        name=f"{name_prefix}_expand_j"
    )(inp)
    diffs = layers.Subtract(name=f"{name_prefix}_diff")([expanded_i, expanded_j])
    # diffs shape: (B, T, K, K, 2)

    # Remove the diagonal p_i - p_i terms required to be absent by Eq. 1.
    off_diagonal = ~tf.eye(num_landmarks, dtype=tf.bool)
    x = layers.Lambda(
        lambda values: tf.boolean_mask(values, off_diagonal, axis=2),
        name=f"{name_prefix}_exclude_self",
    )(diffs)
    x = layers.Reshape(
        (-1, num_landmarks, (num_landmarks - 1) * 2),
        name=f"{name_prefix}_flatten",
    )(x)

    # 2-layer MLP
    x = layers.Dense(d_model, activation="relu",
                     name=f"{name_prefix}_fc1")(x)
    x = layers.Dense(d_model, name=f"{name_prefix}_fc2")(x)

    return tf_keras.Model(inputs=inp, outputs=x,
                          name=f"{name_prefix}_model")


# ---------------------------------------------------------------------------
# Intra-Frame Attentive Fusion  (Eq. 2)
# ---------------------------------------------------------------------------

def _build_per_frame_attention(num_landmarks, d_model, num_heads, num_layers,
                               ff_dim, dropout_rate, name_prefix="frame_attn"):
    """Per-frame MHSA encoder over K landmark tokens → single vector.

    Input:  (K, d_model) — landmark features for one frame
    Output: (d_model,)   — aggregated visual feature for that frame
    """
    inp = layers.Input(shape=(num_landmarks, d_model),
                       name=f"{name_prefix}_input")
    x = inp

    for l in range(num_layers):
        # Pre-LN MHSA
        residual = x
        x = layers.LayerNormalization(
            name=f"{name_prefix}_ln1_{l}")(x)
        x = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads,
            dropout=dropout_rate,
            name=f"{name_prefix}_mhsa_{l}")(x, x)
        x = layers.Dropout(dropout_rate,
                           name=f"{name_prefix}_mhsa_drop_{l}")(x)
        x = layers.Add(name=f"{name_prefix}_mhsa_res_{l}")([residual, x])

        # Pre-LN FFN
        residual = x
        x = layers.LayerNormalization(
            name=f"{name_prefix}_ln2_{l}")(x)
        x = layers.Dense(ff_dim, activation="relu",
                         name=f"{name_prefix}_ff1_{l}")(x)
        x = layers.Dropout(dropout_rate,
                           name=f"{name_prefix}_ff_drop_{l}")(x)
        x = layers.Dense(d_model,
                         name=f"{name_prefix}_ff2_{l}")(x)
        x = layers.Dropout(dropout_rate,
                           name=f"{name_prefix}_ff2_drop_{l}")(x)
        x = layers.Add(name=f"{name_prefix}_ff_res_{l}")([residual, x])

    x = layers.LayerNormalization(name=f"{name_prefix}_final_ln")(x)

    # GAP over landmarks: (K, d) → (d,)
    x = layers.GlobalAveragePooling1D(name=f"{name_prefix}_gap")(x)

    return tf_keras.Model(inputs=inp, outputs=x,
                          name=f"{name_prefix}_model")


def _build_intra_frame_fusion(num_landmarks, d_model, num_heads, num_layers,
                              ff_dim, dropout_rate, num_frames=None,
                              name_prefix="intra_fusion"):
    """L_f-layer MHSA encoder over K landmark tokens per frame + GAP.

    Uses TimeDistributed to apply per-frame attention independently,
    preserving the T dimension in layer shapes for accurate FLOPs.

    Input: (B, T, K, d_model)   — position-aware tubelet features u_i^t
    Output: (B, T, d_model)     — per-frame visual feature f_t
    """
    inp = layers.Input(shape=(num_frames, num_landmarks, d_model),
                       name=f"{name_prefix}_input")

    # Build the per-frame attention sub-model and wrap in TimeDistributed
    frame_attn = _build_per_frame_attention(
        num_landmarks, d_model, num_heads, num_layers,
        ff_dim, dropout_rate, name_prefix=f"{name_prefix}_frame")

    x = layers.TimeDistributed(frame_attn,
                               name=f"{name_prefix}_td")(inp)

    return tf_keras.Model(inputs=inp, outputs=x,
                          name=f"{name_prefix}_model")


# ---------------------------------------------------------------------------
# Inter-Frame Motion Module
# ---------------------------------------------------------------------------

def _build_motion_module(motion_dim, d_model, num_frames=None,
                         name_prefix="motion"):
    """1D conv on inter-frame lip motion features → (B, T, d_model).

    Input motion features per frame: (B, T, motion_dim)
    where motion_dim = K * 6 (dx, dy, outer_h, outer_w, inner_h, inner_w per landmark).
    """
    inp = layers.Input(shape=(num_frames, motion_dim),
                       name=f"{name_prefix}_input")
    x = layers.Conv1D(d_model, kernel_size=3, padding="same",
                      name=f"{name_prefix}_conv1d")(inp)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn")(x)
    x = Swish(name=f"{name_prefix}_swish")(x)

    return tf_keras.Model(inputs=inp, outputs=x,
                          name=f"{name_prefix}_model")


# ---------------------------------------------------------------------------
# Conformer Block  (Gulati et al., 2020 — macaron structure)
# ---------------------------------------------------------------------------

def _conformer_block(x, d_model, ff_dim, num_heads, conv_kernel_size,
                     dropout_rate, idx):
    """Single conformer block: FFN → MHSA → Conv → FFN."""
    pfx = f"conformer_{idx}"

    # ---- First FFN (half-step) ----
    residual = x
    x = layers.LayerNormalization(name=f"{pfx}_ffn1_ln")(x)
    x = layers.Dense(ff_dim, activation="swish", name=f"{pfx}_ffn1_dense1")(x)
    x = layers.Dropout(dropout_rate, name=f"{pfx}_ffn1_drop")(x)
    x = layers.Dense(d_model, name=f"{pfx}_ffn1_dense2")(x)
    x = layers.Dropout(dropout_rate, name=f"{pfx}_ffn1_drop2")(x)
    x = layers.Lambda(lambda t: t * 0.5, name=f"{pfx}_ffn1_scale")(x)
    x = layers.Add(name=f"{pfx}_ffn1_res")([residual, x])

    # ---- MHSA ----
    residual = x
    x = layers.LayerNormalization(name=f"{pfx}_mhsa_ln")(x)
    x = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads,
        dropout=dropout_rate,
        name=f"{pfx}_mhsa")(x, x)
    x = layers.Dropout(dropout_rate, name=f"{pfx}_mhsa_drop")(x)
    x = layers.Add(name=f"{pfx}_mhsa_res")([residual, x])

    # ---- Convolution module ----
    residual = x
    x = layers.LayerNormalization(name=f"{pfx}_conv_ln")(x)
    # Pointwise conv (expand to 2*d for GLU)
    x = layers.Dense(2 * d_model, name=f"{pfx}_conv_pw1")(x)
    x = GLU(name=f"{pfx}_conv_glu")(x)
    # Depthwise conv
    x = layers.DepthwiseConv1D(
        kernel_size=conv_kernel_size, padding="same",
        name=f"{pfx}_conv_dw")(x)
    x = layers.BatchNormalization(name=f"{pfx}_conv_bn")(x)
    x = Swish(name=f"{pfx}_conv_swish")(x)
    # Pointwise conv (project back)
    x = layers.Dense(d_model, name=f"{pfx}_conv_pw2")(x)
    x = layers.Dropout(dropout_rate, name=f"{pfx}_conv_drop")(x)
    x = layers.Add(name=f"{pfx}_conv_res")([residual, x])

    # ---- Second FFN (half-step) ----
    residual = x
    x = layers.LayerNormalization(name=f"{pfx}_ffn2_ln")(x)
    x = layers.Dense(ff_dim, activation="swish", name=f"{pfx}_ffn2_dense1")(x)
    x = layers.Dropout(dropout_rate, name=f"{pfx}_ffn2_drop")(x)
    x = layers.Dense(d_model, name=f"{pfx}_ffn2_dense2")(x)
    x = layers.Dropout(dropout_rate, name=f"{pfx}_ffn2_drop2")(x)
    x = layers.Lambda(lambda t: t * 0.5, name=f"{pfx}_ffn2_scale")(x)
    x = layers.Add(name=f"{pfx}_ffn2_res")([residual, x])

    # ---- Final LN ----
    x = layers.LayerNormalization(name=f"{pfx}_final_ln")(x)

    return x


# ---------------------------------------------------------------------------
# Transformer Decoder  (Section 2.1.3)
# ---------------------------------------------------------------------------

def _build_transformer_decoder(d_model, num_heads, ff_dim, num_layers,
                               vocab_size, max_target_len, dropout_rate,
                               enc_seq_len=None, dec_seq_len=None,
                               name_prefix="decoder"):
    """Standard autoregressive transformer decoder.

    Inputs:
        encoder_out: (B, T_enc, d_model)
        target_tokens: (B, T_dec)  — integer token indices (prefixes)
    Output:
        logits: (B, T_dec, vocab_size)

    Parameters enc_seq_len and dec_seq_len can be set to concrete values
    for accurate FLOPs estimation (otherwise shapes contain None).
    """
    enc_inp = layers.Input(shape=(enc_seq_len, d_model),
                           name=f"{name_prefix}_enc_input")
    tgt_inp = layers.Input(shape=(dec_seq_len,), dtype="int32",
                           name=f"{name_prefix}_tgt_input")

    # Token embedding + sinusoidal positional encoding
    x = layers.Embedding(vocab_size, d_model,
                         name=f"{name_prefix}_tok_embed")(tgt_inp)
    # Learnable positional embedding (simpler than sinusoidal, same capacity)
    x = x + layers.Embedding(max_target_len, d_model,
                             name=f"{name_prefix}_pos_embed")(
        tf_keras.backend.arange(0, tf_keras.backend.shape(tgt_inp)[1])
    )
    x = layers.Dropout(dropout_rate, name=f"{name_prefix}_embed_drop")(x)

    for l in range(num_layers):
        # Masked self-attention
        residual = x
        x = layers.LayerNormalization(
            name=f"{name_prefix}_sa_ln_{l}")(x)
        x = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads,
            dropout=dropout_rate,
            name=f"{name_prefix}_sa_{l}")(x, x, use_causal_mask=True)
        x = layers.Dropout(dropout_rate,
                           name=f"{name_prefix}_sa_drop_{l}")(x)
        x = layers.Add(name=f"{name_prefix}_sa_res_{l}")([residual, x])

        # Cross-attention
        residual = x
        x = layers.LayerNormalization(
            name=f"{name_prefix}_ca_ln_{l}")(x)
        x = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads,
            dropout=dropout_rate,
            name=f"{name_prefix}_ca_{l}")(x, enc_inp)
        x = layers.Dropout(dropout_rate,
                           name=f"{name_prefix}_ca_drop_{l}")(x)
        x = layers.Add(name=f"{name_prefix}_ca_res_{l}")([residual, x])

        # FFN
        residual = x
        x = layers.LayerNormalization(
            name=f"{name_prefix}_ff_ln_{l}")(x)
        x = layers.Dense(ff_dim, activation="relu",
                         name=f"{name_prefix}_ff1_{l}")(x)
        x = layers.Dropout(dropout_rate,
                           name=f"{name_prefix}_ff_drop_{l}")(x)
        x = layers.Dense(d_model,
                         name=f"{name_prefix}_ff2_{l}")(x)
        x = layers.Dropout(dropout_rate,
                           name=f"{name_prefix}_ff2_drop_{l}")(x)
        x = layers.Add(name=f"{name_prefix}_ff_res_{l}")([residual, x])

    x = layers.LayerNormalization(name=f"{name_prefix}_final_ln")(x)
    logits = layers.Dense(vocab_size, name=f"{name_prefix}_output")(x)

    return tf_keras.Model(inputs=[enc_inp, tgt_inp], outputs=logits,
                          name=f"{name_prefix}_model")


# ---------------------------------------------------------------------------
# Speaker Identification Branch  (Eq. 8)
# ---------------------------------------------------------------------------

def _build_speaker_id_head(d_model, num_speakers, num_frames=None,
                           name_prefix="speaker_id"):
    """GAP → BN → ReLU → FC → FC(num_speakers) → softmax.

    Input: front-end features (B, T, d_model) — H^(0) before conformer.
    """
    inp = layers.Input(shape=(num_frames, d_model),
                       name=f"{name_prefix}_input")
    x = layers.GlobalAveragePooling1D(name=f"{name_prefix}_gap")(inp)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn")(x)
    x = layers.ReLU(name=f"{name_prefix}_relu")(x)
    x = layers.Dense(d_model, name=f"{name_prefix}_fc1")(x)
    x = layers.Dense(num_speakers, activation="softmax",
                     name=f"{name_prefix}_classifier")(x)

    return tf_keras.Model(inputs=inp, outputs=x,
                          name=f"{name_prefix}_model")


# ---------------------------------------------------------------------------
# Full Model Builder
# ---------------------------------------------------------------------------

def build_landmark_lip_reading(
    num_frames=75,
    num_landmarks=20,
    patch_hw=24,
    motion_dim_per_landmark=6,
    d_model=256,
    ff_dim=1024,
    num_heads=8,
    num_frontend_layers=3,
    num_conformer_blocks=3,
    num_decoder_layers=3,
    conv_kernel_size=31,
    vocab_size=28,
    max_target_len=80,
    num_speakers=34,
    dropout_rate=0.1,
    name="LandmarkLipReading",
):
    """Build the Landmark-Guided Lip Reading model (Wu et al., 2024).

    Parameters
    ----------
    num_frames : int
        Number of video frames T (paper: ~75 at 25fps for 3s clips).
    num_landmarks : int
        Number of lip landmarks K (paper: 20).
    patch_hw : int
        Spatial size of each landmark-centered patch (paper: 24).
    motion_dim_per_landmark : int
        Motion feature dimension per landmark (paper: 6 — dx, dy,
        outer_h, outer_w, inner_h, inner_w).
    d_model : int
        Hidden dimension throughout the model (paper: 256).
    ff_dim : int
        Feed-forward expansion dimension (paper: 1024).
    num_heads : int
        Number of attention heads (paper: 8).
    num_frontend_layers : int
        L_f — number of MHSA layers in intra-frame fusion (paper: 3).
    num_conformer_blocks : int
        L_b — number of conformer blocks (paper: 3).
    num_decoder_layers : int
        L_d — number of transformer decoder layers (paper: 3).
    conv_kernel_size : int
        Depthwise conv kernel size in conformer (paper: 31).
    vocab_size : int
        Output vocabulary size including CTC blank (paper: 28).
    max_target_len : int
        Maximum target sequence length for the decoder.
    num_speakers : int
        Number of speaker classes for the ID branch (GRID: 34).
    dropout_rate : float
        Dropout rate (paper: 0.1).

    Returns
    -------
    dict of tf_keras.Model
        Keys: 'patch_encoder', 'relpos_mlp', 'intra_fusion',
              'motion_module', 'conformer_encoder', 'ctc_head',
              'transformer_decoder', 'speaker_id_head'.
        Each is a standalone Functional model for independent
        parameter/FLOPs accounting.
    """
    # --- Sub-models ---
    patch_encoder = _build_patch_encoder(patch_hw, d_model,
                                         num_frames=num_frames)
    relpos_mlp = _build_relative_position_mlp(num_landmarks, d_model,
                                               num_frames=num_frames)
    intra_fusion = _build_intra_frame_fusion(
        num_landmarks, d_model, num_heads, num_frontend_layers,
        ff_dim, dropout_rate, num_frames=num_frames)
    motion_module = _build_motion_module(
        num_landmarks * motion_dim_per_landmark, d_model,
        num_frames=num_frames)

    # --- Conformer encoder (Functional) ---
    conformer_inp = layers.Input(shape=(num_frames, d_model * 2),
                                 name="conformer_input")
    # Project concatenated front-end features to d_model
    cx = layers.Dense(d_model, name="conformer_proj")(conformer_inp)
    for i in range(num_conformer_blocks):
        cx = _conformer_block(cx, d_model, ff_dim, num_heads,
                              conv_kernel_size, dropout_rate, idx=i)
    conformer_encoder = tf_keras.Model(
        inputs=conformer_inp, outputs=cx, name="conformer_encoder")

    # --- CTC head ---
    ctc_inp = layers.Input(shape=(num_frames, d_model), name="ctc_input")
    ctc_out = layers.Dense(vocab_size, name="ctc_linear")(ctc_inp)
    ctc_head = tf_keras.Model(inputs=ctc_inp, outputs=ctc_out,
                              name="ctc_head")

    # --- Transformer decoder ---
    # Use concrete sequence lengths for accurate FLOPs estimation.
    # GRID sentences average ~50 characters; use max_target_len for worst case.
    transformer_decoder = _build_transformer_decoder(
        d_model, num_heads, ff_dim, num_decoder_layers,
        vocab_size, max_target_len, dropout_rate,
        enc_seq_len=num_frames, dec_seq_len=max_target_len)

    # --- Speaker ID ---
    speaker_id_head = _build_speaker_id_head(d_model, num_speakers,
                                              num_frames=num_frames)

    return {
        "patch_encoder": patch_encoder,
        "relpos_mlp": relpos_mlp,
        "intra_fusion": intra_fusion,
        "motion_module": motion_module,
        "conformer_encoder": conformer_encoder,
        "ctc_head": ctc_head,
        "transformer_decoder": transformer_decoder,
        "speaker_id_head": speaker_id_head,
    }
