"""
LipNet: End-to-End Sentence-level Lipreading.

Architecture from Assael et al. (2016), Table 3 / Appendix A.2.

  3 × (SpatioTemporal Conv3D  +  ReLU  +  MaxPool3D  +  Dropout)
  → Reshape to (T, features)
  → 2 × Bidirectional GRU  +  Dropout
  → Dense(V)  +  Softmax

Trained with CTC loss on character sequences.

Reference:
    Y. M. Assael, B. Shillingford, S. Whiteson, N. de Freitas,
    "LipNet: End-to-End Sentence-level Lipreading", arXiv:1611.01599, 2016.
"""

import tf_keras
from tf_keras import layers


def build_lipnet(
    input_shape=(75, 50, 100, 3),
    vocab_size=28,
    dropout_rate=0.5,
    gru_units=256,
    name="LipNet",
):
    """Build the LipNet model as a tf_keras Functional model.

    Parameters
    ----------
    input_shape : tuple
        (T, H, W, C) — number of frames, height, width, channels.
        Paper default: (75, 50, 100, 3).
    vocab_size : int
        Output vocabulary size including the CTC blank token.
        Paper default: 28  (26 letters + space + blank).
    dropout_rate : float
        Channel-wise (spatial) dropout probability after each pooling layer
        and after each GRU layer.  Paper default: 0.5.
    gru_units : int
        Hidden units per direction in each Bi-GRU layer.  Paper default: 256.
    name : str
        Model name.

    Returns
    -------
    tf_keras.Model
        Functional model  input → (T, vocab_size) log-probabilities.
    """

    inputs = layers.Input(shape=input_shape, name="video_input")
    # Input: (batch, T, H, W, C)

    # ── STCNN block 1 ──────────────────────────────────────────────
    # Conv3D: 3→32, kernel (3,5,5), strides (1,2,2), padding 'same' on T,
    # 'same' approximation on H,W via explicit padding handled by 'same'.
    # Paper: stride (1,2,2) on first conv only; rest stride (1,1,1).
    x = layers.Conv3D(
        filters=32,
        kernel_size=(3, 5, 5),
        strides=(1, 2, 2),
        padding="same",
        use_bias=True,
        name="stcnn1_conv",
    )(inputs)
    x = layers.ReLU(name="stcnn1_relu")(x)
    x = layers.MaxPool3D(
        pool_size=(1, 2, 2),
        strides=(1, 2, 2),
        padding="valid",
        name="stcnn1_pool",
    )(x)
    x = layers.SpatialDropout3D(dropout_rate, name="stcnn1_drop")(x)

    # ── STCNN block 2 ──────────────────────────────────────────────
    x = layers.Conv3D(
        filters=64,
        kernel_size=(3, 5, 5),
        strides=(1, 1, 1),
        padding="same",
        use_bias=True,
        name="stcnn2_conv",
    )(x)
    x = layers.ReLU(name="stcnn2_relu")(x)
    x = layers.MaxPool3D(
        pool_size=(1, 2, 2),
        strides=(1, 2, 2),
        padding="valid",
        name="stcnn2_pool",
    )(x)
    x = layers.SpatialDropout3D(dropout_rate, name="stcnn2_drop")(x)

    # ── STCNN block 3 ──────────────────────────────────────────────
    x = layers.Conv3D(
        filters=96,
        kernel_size=(3, 3, 3),
        strides=(1, 1, 1),
        padding="same",
        use_bias=True,
        name="stcnn3_conv",
    )(x)
    x = layers.ReLU(name="stcnn3_relu")(x)
    x = layers.MaxPool3D(
        pool_size=(1, 2, 2),
        strides=(1, 2, 2),
        padding="valid",
        name="stcnn3_pool",
    )(x)
    x = layers.SpatialDropout3D(dropout_rate, name="stcnn3_drop")(x)

    # ── Reshape: (batch, T, H', W', C') → (batch, T, H'*W'*C') ───
    # After 3 spatial pools of (2,2) with initial stride-2 conv:
    #   H: 50 → 25 → 12 → 6 → 3
    #   W: 100 → 50 → 25 → 12 → 6
    # Feature dim = 96 * 3 * 6 = 1728
    x = layers.Reshape(
        (input_shape[0], -1),
        name="flatten_spatiotemporal",
    )(x)

    # ── Bi-GRU block 1 ─────────────────────────────────────────────
    x = layers.Bidirectional(
        layers.GRU(gru_units, return_sequences=True, reset_after=False,
                   name="gru1"),
        name="bigru1",
    )(x)
    x = layers.Dropout(dropout_rate, name="bigru1_drop")(x)

    # ── Bi-GRU block 2 ─────────────────────────────────────────────
    x = layers.Bidirectional(
        layers.GRU(gru_units, return_sequences=True, reset_after=False,
                   name="gru2"),
        name="bigru2",
    )(x)
    x = layers.Dropout(dropout_rate, name="bigru2_drop")(x)

    # ── Output: Dense + Softmax per time-step ──────────────────────
    x = layers.Dense(vocab_size, name="output_dense")(x)
    outputs = layers.Softmax(name="output_softmax")(x)

    return tf_keras.Model(inputs=inputs, outputs=outputs, name=name)


if __name__ == "__main__":
    model = build_lipnet()
    model.summary()
