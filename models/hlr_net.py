"""
HLR-Net: lip reading with Inception + ResNet front-end and BiGRU back-end.

Reference:
    S. Sarhan, N. El-Shennawy, and D. Ibrahim, "HLR-Net: A Hybrid
    Lip-Reading Model Based on Deep Convolutional Neural Networks",
    Computers, Materials & Continua, Vol. 68, No. 2, 2021.
    https://www.techscience.com/cmc/v68n2/42177/html

Source-of-truth implementation:
    the upstream HLR-NET `model3.py` file (LipNet class, confusingly
    named, but it is the HLR-Net architecture).
The same repository also ships the original LipNet (Assael et al. 2016)
in the upstream HLR-NET `model2.py` file; that variant is exposed
here as `build_lipnet_hlr_paper` so its FLOPs/params can be cross-referenced
against the project's own `models.lipnet.build_lipnet`.

Architecture (HLR-Net):

  Input (T, H, W, C)
    -> ZeroPad3D + Inception block 1 (s=2, base=32)  + MaxPool3D
    -> ZeroPad3D + Inception block 2 (s=1, base=64)  + MaxPool3D
    -> ZeroPad3D + Inception block 3 (s=1, base=96)  + MaxPool3D
    -> Identity block 4a + Identity block 4b + MaxPool3D
    -> TimeDistributed(Flatten)
    -> Bi-GRU(256) + Bi-GRU(256)
    -> Dense(V) + Softmax  (CTC loss in original training)

Each Inception block has four parallel branches (1x1, 3x3, 5x5, max-pool)
whose outputs are concatenated along the channel axis.  Each Identity
block follows the standard ResNet-50 bottleneck pattern adapted to 3D
(1x1 -> 3x3x3 -> 1x1 + skip).
"""

import tf_keras
from tf_keras import layers


# ---------------------------------------------------------------------------
# Inception block (4 parallel branches, concatenated along channels)
# ---------------------------------------------------------------------------

def _inception_block(x, stage, s, base, dropout_rate=0.5):
    """Inception block matching HLR-NET/src/model3.py:Inception_block.

    Channel widths are derived from `base` (the 1x1 branch width):
      1x1 branch:      base                 (k=1, stride=(1,s,s))
      3x3 branch:      1.5*base -> 2*base   (k=1 reduce + k=3 main, stride=(1,s,s))
      5x5 branch:      0.25*base -> 0.5*base
      maxpool branch:  0.5*base             (3x3 maxpool stride=(1,s,s) + k=1)
    """
    name = "inception"
    c_1x1 = base
    c_3x3r = int(base * 1.5)
    c_3x3 = int(base * 2)
    c_5x5r = int(base * 0.25)
    c_5x5 = int(base * 0.5)
    c_mp = int(base * 0.5)

    # 1x1 branch
    b1 = layers.Conv3D(c_1x1, (1, 1, 1), strides=(1, s, s), padding="same",
                       kernel_initializer="he_normal",
                       name=f"{name}{stage}_1x1conv")(x)
    b1 = layers.BatchNormalization(name=f"{name}{stage}_1x1batc")(b1)
    b1 = layers.Activation("relu", name=f"{name}{stage}_1x1actv")(b1)
    b1 = layers.SpatialDropout3D(dropout_rate, name=f"{name}{stage}_1x1drop")(b1)

    # 3x3 branch (1x1 reduce -> 3x3x3 main)
    b3 = layers.Conv3D(c_3x3r, (1, 1, 1), strides=(1, 1, 1), padding="same",
                       activation="relu", kernel_initializer="he_normal",
                       name=f"{name}{stage}_3x3rconv")(x)
    b3 = layers.Conv3D(c_3x3, (3, 3, 3), strides=(1, s, s), padding="same",
                       kernel_initializer="he_normal",
                       name=f"{name}{stage}_3x3conv")(b3)
    b3 = layers.BatchNormalization(name=f"{name}{stage}_3x3batc")(b3)
    b3 = layers.Activation("relu", name=f"{name}{stage}_3x3actv")(b3)
    b3 = layers.SpatialDropout3D(dropout_rate, name=f"{name}{stage}_3x3drop")(b3)

    # 5x5 branch (1x1 reduce -> 5x5x5 main)
    b5 = layers.Conv3D(c_5x5r, (1, 1, 1), strides=(1, 1, 1), padding="same",
                       activation="relu", kernel_initializer="he_normal",
                       name=f"{name}{stage}_5x5rconv")(x)
    b5 = layers.Conv3D(c_5x5, (5, 5, 5), strides=(1, s, s), padding="same",
                       kernel_initializer="he_normal",
                       name=f"{name}{stage}_5x5conv")(b5)
    b5 = layers.BatchNormalization(name=f"{name}{stage}_5x5batc")(b5)
    b5 = layers.Activation("relu", name=f"{name}{stage}_5x5actv")(b5)
    b5 = layers.SpatialDropout3D(dropout_rate, name=f"{name}{stage}_5x5drop")(b5)

    # MaxPool branch (3x3 maxpool with stride s -> 1x1 conv)
    bm = layers.MaxPool3D(pool_size=(1, 3, 3), strides=(1, s, s),
                          padding="same",
                          name=f"{name}{stage}_maxp")(x)
    bm = layers.Conv3D(c_mp, (1, 1, 1), strides=(1, 1, 1), padding="same",
                       kernel_initializer="he_normal",
                       name=f"{name}{stage}_maxpconv")(bm)
    bm = layers.BatchNormalization(name=f"{name}{stage}_maxpbatc")(bm)
    bm = layers.Activation("relu", name=f"{name}{stage}_maxpactv")(bm)
    bm = layers.SpatialDropout3D(dropout_rate, name=f"{name}{stage}_maxpdrop")(bm)

    return layers.Concatenate(axis=-1, name=f"{name}{stage}")([b1, b3, b5, bm])


# ---------------------------------------------------------------------------
# Identity block (ResNet bottleneck adapted to 3D)
# ---------------------------------------------------------------------------

def _identity_block(x, f, filters, stage, block):
    """Identity block matching HLR-NET/src/model3.py:identity_block.

    The original code uses `axis=1` for BatchNormalization, which under
    channels_last normalises along the time axis.  This is reproduced
    verbatim here for fidelity with the published implementation; it
    affects parameter count slightly (BN learns gamma/beta of size T
    instead of size C) but has no effect on FLOPs.
    """
    F1, F2, F3 = filters
    conv = f"conv_IBlock{stage}{block}"
    bn = f"batc_IBlock{stage}{block}"
    actv = f"actv_IBlock{stage}{block}"

    shortcut = x

    # unit 1: 1x1x1 conv -> BN -> ReLU
    x = layers.Conv3D(F1, (1, 1, 1), strides=(1, 1, 1), padding="valid",
                      kernel_initializer="he_normal", name=f"{conv}_a")(x)
    x = layers.BatchNormalization(axis=1, name=f"{bn}_a")(x)
    x = layers.Activation("relu", name=f"{actv}_a")(x)

    # unit 2: 3xfxf conv -> BN -> ReLU  (f=3 in the paper -> 3x3x3)
    x = layers.Conv3D(F2, (3, f, f), strides=(1, 1, 1), padding="same",
                      kernel_initializer="he_normal", name=f"{conv}_b")(x)
    x = layers.BatchNormalization(axis=1, name=f"{bn}_b")(x)
    x = layers.Activation("relu", name=f"{actv}_b")(x)

    # unit 3: 1x1x1 conv -> BN
    x = layers.Conv3D(F3, (1, 1, 1), strides=(1, 1, 1), padding="valid",
                      kernel_initializer="he_normal", name=f"{conv}_c")(x)
    x = layers.BatchNormalization(axis=1, name=f"{bn}_c")(x)

    # Skip connection + ReLU
    x = layers.Add(name=f"add_IBlock{stage}{block}")([x, shortcut])
    x = layers.Activation("relu", name=f"actv{stage}block{block}")(x)
    return x


# ---------------------------------------------------------------------------
# HLR-Net (Sarhan et al., 2021)
# ---------------------------------------------------------------------------

def build_hlr_net(
    input_shape=(75, 50, 100, 3),
    vocab_size=28,
    dropout_rate=0.5,
    gru_units=256,
    name="HLR-Net",
):
    """Build HLR-Net as a tf_keras Functional model.

    Parameters
    ----------
    input_shape : tuple
        (T, H, W, C).  Default (75, 50, 100, 3) — same as LipNet.
    vocab_size : int
        Output vocabulary size including the CTC blank token.
        Default 28 (26 letters + space + blank).
    dropout_rate : float
        SpatialDropout3D rate after each Inception branch.  Paper: 0.5.
    gru_units : int
        Hidden units per direction in each Bi-GRU.  Paper: 256.
    """
    inputs = layers.Input(shape=input_shape, name="video_input")

    # Stage 1: Inception, base=32, spatial stride 2
    x = layers.ZeroPadding3D(padding=(1, 2, 2), name="zero1")(inputs)
    x = _inception_block(x, stage=1, s=2, base=32, dropout_rate=dropout_rate)
    x = layers.MaxPool3D(pool_size=(1, 2, 2), strides=(1, 2, 2), name="max1")(x)

    # Stage 2: Inception, base=64, spatial stride 1 (pool reduces spatial)
    x = layers.ZeroPadding3D(padding=(1, 2, 2), name="zero2")(x)
    x = _inception_block(x, stage=2, s=1, base=64, dropout_rate=dropout_rate)
    x = layers.MaxPool3D(pool_size=(1, 2, 2), strides=(1, 2, 2), name="max2")(x)

    # Stage 3: Inception, base=96
    x = layers.ZeroPadding3D(padding=(1, 1, 1), name="zero3")(x)
    x = _inception_block(x, stage=3, s=1, base=96, dropout_rate=dropout_rate)
    x = layers.MaxPool3D(pool_size=(1, 2, 2), strides=(1, 2, 2), name="max3")(x)

    # Stage 4: two ResNet identity blocks, then spatial collapse
    x = _identity_block(x, f=3, filters=[96, 96, 384], stage=4, block="a")
    x = _identity_block(x, f=3, filters=[96, 96, 384], stage=4, block="b")
    x = layers.MaxPool3D(pool_size=(1, 3, 3), strides=(1, 3, 3), name="max4")(x)

    # Flatten spatial dims per timestep
    x = layers.TimeDistributed(layers.Flatten(), name="td_flatten")(x)

    # Back-end: 2 x Bi-GRU
    x = layers.Bidirectional(
        layers.GRU(gru_units, return_sequences=True, reset_after=False,
                   kernel_initializer="orthogonal", name="gru1"),
        merge_mode="concat",
        name="bigru1",
    )(x)
    x = layers.Bidirectional(
        layers.GRU(gru_units, return_sequences=True, reset_after=False,
                   kernel_initializer="orthogonal", name="gru2"),
        merge_mode="concat",
        name="bigru2",
    )(x)

    # Output head
    x = layers.Dense(vocab_size, kernel_initializer="he_normal",
                     name="dense1")(x)
    outputs = layers.Softmax(name="softmax")(x)

    return tf_keras.Model(inputs=inputs, outputs=outputs, name=name)


# ---------------------------------------------------------------------------
# LipNet variant from HLR-NET/src/model2.py — used purely for cross-reference
# ---------------------------------------------------------------------------

def build_lipnet_hlr_paper(
    input_shape=(75, 50, 100, 3),
    vocab_size=28,
    dropout_rate=0.5,
    gru_units=256,
    name="LipNet_HLR_repo",
):
    """LipNet implementation as shipped alongside HLR-Net.

    Differs from `models.lipnet.build_lipnet` in two minor respects:
      1. Uses ZeroPadding3D + valid Conv3D rather than padding='same'
         (produces identical output shapes for these specific kernels).
      2. Adds BatchNormalization after each Conv3D.

    These differences should result in only a small parameter / FLOP delta
    versus the canonical build_lipnet, which is what makes this useful as
    a cross-reference for the HLR-Net stats.
    """
    inputs = layers.Input(shape=input_shape, name="video_input")

    # Block 1
    x = layers.ZeroPadding3D(padding=(1, 2, 2), name="zero1")(inputs)
    x = layers.Conv3D(32, (3, 5, 5), strides=(1, 2, 2),
                      kernel_initializer="he_normal", name="conv1")(x)
    x = layers.BatchNormalization(name="batc1")(x)
    x = layers.Activation("relu", name="actv1")(x)
    x = layers.SpatialDropout3D(dropout_rate, name="drop1")(x)
    x = layers.MaxPool3D(pool_size=(1, 2, 2), strides=(1, 2, 2), name="max1")(x)

    # Block 2
    x = layers.ZeroPadding3D(padding=(1, 2, 2), name="zero2")(x)
    x = layers.Conv3D(64, (3, 5, 5), strides=(1, 1, 1),
                      kernel_initializer="he_normal", name="conv2")(x)
    x = layers.BatchNormalization(name="batc2")(x)
    x = layers.Activation("relu", name="actv2")(x)
    x = layers.SpatialDropout3D(dropout_rate, name="drop2")(x)
    x = layers.MaxPool3D(pool_size=(1, 2, 2), strides=(1, 2, 2), name="max2")(x)

    # Block 3
    x = layers.ZeroPadding3D(padding=(1, 1, 1), name="zero3")(x)
    x = layers.Conv3D(96, (3, 3, 3), strides=(1, 1, 1),
                      kernel_initializer="he_normal", name="conv3")(x)
    x = layers.BatchNormalization(name="batc3")(x)
    x = layers.Activation("relu", name="actv3")(x)
    x = layers.SpatialDropout3D(dropout_rate, name="drop3")(x)
    x = layers.MaxPool3D(pool_size=(1, 2, 2), strides=(1, 2, 2), name="max3")(x)

    x = layers.TimeDistributed(layers.Flatten(), name="td_flatten")(x)

    x = layers.Bidirectional(
        layers.GRU(gru_units, return_sequences=True, reset_after=False,
                   kernel_initializer="orthogonal", name="gru1"),
        merge_mode="concat",
        name="bigru1",
    )(x)
    x = layers.Bidirectional(
        layers.GRU(gru_units, return_sequences=True, reset_after=False,
                   kernel_initializer="orthogonal", name="gru2"),
        merge_mode="concat",
        name="bigru2",
    )(x)

    x = layers.Dense(vocab_size, kernel_initializer="he_normal",
                     name="dense1")(x)
    outputs = layers.Softmax(name="softmax")(x)

    return tf_keras.Model(inputs=inputs, outputs=outputs, name=name)


if __name__ == "__main__":
    print("=== HLR-Net ===")
    build_hlr_net().summary()
    print("\n=== LipNet (HLR-Net repo, model2.py) ===")
    build_lipnet_hlr_paper().summary()
