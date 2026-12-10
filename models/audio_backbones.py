"""Window-level acoustic encoders for conventional edge/architecture comparisons.

Inputs follow SentenceDataset: NHWC with time on axis 1 and mel frequency on
axis 2. BC-ResNet transposes these axes internally to match the reference.
"""

import tensorflow as tf
import tf_keras

serializable = tf_keras.utils.register_keras_serializable(package="navir")


@serializable
class FrequencyPreservingPooling(tf_keras.layers.Layer):
    """Average time, retaining absolute frequency and channel positions."""

    def call(self, inputs):
        pooled = tf.reduce_mean(inputs, axis=1)
        return tf.reshape(pooled, [tf.shape(inputs)[0], inputs.shape[2] * inputs.shape[3]])

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2] * input_shape[3])


@serializable
class SubSpectralNormalization(tf_keras.layers.Layer):
    """Per-channel/per-frequency-band BN, equivalent to reference SubSpectralNorm.

    BC-ResNet adaptation: Copyright (c) 2023 Qualcomm Technologies, Inc.
    All Rights Reserved. See models/BCRESNET_LICENSE.txt for redistribution terms.
    """

    def __init__(self, groups=2, **kwargs):
        super().__init__(**kwargs)
        self.groups = int(groups)
        if self.groups < 1:
            raise ValueError("Subspectral groups must be positive")
        self.norm = tf_keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)

    def build(self, input_shape):
        self.frequency, self.channels = int(input_shape[1]), int(input_shape[3])
        if self.frequency % self.groups:
            raise ValueError(f"Frequency size {self.frequency} must be divisible by {self.groups} subspectral groups")
        self.norm.build((None, self.frequency // self.groups, input_shape[2], self.channels * self.groups))
        super().build(input_shape)

    def call(self, inputs, training=False):
        # Shape bookkeeping must not launch GPU scalar StridedSlice kernels.
        # Eager inputs already carry their dimensions; symbolic inputs need
        # only a four-element shape-vector transfer, not a CPU feature tensor.
        dynamic_shape = None if inputs.shape.is_fully_defined() else tf.shape(inputs)
        with tf.device('/CPU:0'):
            shape = (tf.constant(inputs.shape.as_list(), dtype=tf.int32)
                     if dynamic_shape is None else tf.identity(dynamic_shape))
            batch, _, time, _ = tf.unstack(shape, num=4)
        x = tf.reshape(inputs, [batch, self.groups, self.frequency // self.groups, time, self.channels])
        x = tf.transpose(x, [0, 2, 3, 4, 1])
        x = tf.reshape(x, [batch, self.frequency // self.groups, time, self.channels * self.groups])
        x = self.norm(x, training=training)
        x = tf.reshape(x, [batch, self.frequency // self.groups, time, self.channels, self.groups])
        x = tf.transpose(x, [0, 4, 1, 2, 3])
        return tf.ensure_shape(tf.reshape(x, shape), inputs.shape)

    def get_config(self):
        return {**super().get_config(), "groups": self.groups}


def _bc_bn():
    return tf_keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)


@serializable
class FrequencySubsample(tf_keras.layers.Layer):
    """Equivalent to frequency-only convolution stride, supported by TF CPU."""

    def call(self, inputs):
        return inputs[:, ::2, :, :]


@serializable
class BroadcastResidualBlock(tf_keras.layers.Layer):
    """Port of Qualcomm BCResBlock; frequency-local plus broadcast temporal path.

    Copyright (c) 2023 Qualcomm Technologies, Inc. All Rights Reserved.
    See models/BCRESNET_LICENSE.txt.
    """

    def __init__(self, filters, stage=0, stride=1, groups=2, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.filters, self.stage, self.stride = int(filters), int(stage), int(stride)
        self.groups, self.dropout = int(groups), float(dropout)

    def build(self, input_shape):
        self.transition = int(input_shape[-1]) != self.filters
        if self.stride != 1 and not self.transition:
            raise ValueError("Frequency downsampling requires a transition block")
        self.projection = tf_keras.Sequential([
            tf_keras.layers.Conv2D(self.filters, 1, use_bias=False), _bc_bn(), tf_keras.layers.ReLU(),
        ]) if self.transition else None
        # Explicit symmetric padding reproduces PyTorch stride-2 indexing.
        self.frequency_path = tf_keras.Sequential([
            tf_keras.layers.ZeroPadding2D(((1, 1), (0, 0))),
            tf_keras.layers.DepthwiseConv2D((3, 1), padding="valid", use_bias=False),
            *([FrequencySubsample()] if self.stride == 2 else []),
            SubSpectralNormalization(self.groups),
        ])
        self.temporal_path = tf_keras.Sequential([
            tf_keras.layers.DepthwiseConv2D((1, 3), dilation_rate=(1, 2 ** self.stage), padding="same", use_bias=False),
            _bc_bn(), tf_keras.layers.Activation("swish"),
            tf_keras.layers.Conv2D(self.filters, 1, use_bias=False),
            tf_keras.layers.SpatialDropout2D(self.dropout),
        ])
        super().build(input_shape)

    def call(self, inputs, training=False):
        x = self.projection(inputs, training=training) if self.transition else inputs
        frequency = self.frequency_path(x, training=training)
        temporal = self.temporal_path(tf.reduce_mean(frequency, axis=1, keepdims=True), training=training)
        output = frequency + temporal
        if not self.transition:
            output = output + inputs
        return tf.nn.relu(output)

    def get_config(self):
        return {**super().get_config(), "filters": self.filters, "stage": self.stage,
                "stride": self.stride, "groups": self.groups, "dropout": self.dropout}


@serializable
class BCResNetAudioEncoder(tf_keras.layers.Layer):
    """BC-ResNet feature trunk with a CTC-window embedding instead of a KWS head.

    Copyright (c) 2023 Qualcomm Technologies, Inc. All Rights Reserved.
    See models/BCRESNET_LICENSE.txt.
    """

    def __init__(self, base_channels=16, output_dim=128, groups=2, input_scale=255.0, **kwargs):
        super().__init__(**kwargs)
        self.base_channels, self.output_dim = int(base_channels), int(output_dim)
        self.groups, self.input_scale = int(groups), float(input_scale)
        if self.base_channels < 2 or self.base_channels % 2:
            raise ValueError("BC-ResNet base_channels must be a positive even integer")
        widths = [self.base_channels * 2, self.base_channels, self.base_channels * 3 // 2,
                  self.base_channels * 2, self.base_channels * 5 // 2, self.base_channels * 4]
        self.stem = tf_keras.Sequential([
            tf_keras.layers.ZeroPadding2D(2),
            tf_keras.layers.Conv2D(widths[0], 5, strides=(2, 1), padding="valid", use_bias=False),
            _bc_bn(), tf_keras.layers.ReLU(),
        ])
        self.blocks = [BroadcastResidualBlock(
            widths[stage + 1], stage, 2 if stage in (1, 2) and index == 0 else 1,
            self.groups, name=f"bc_stage{stage}_block{index}",
        ) for stage, repeats in enumerate((2, 2, 4, 4)) for index in range(repeats)]
        self.tail = tf_keras.Sequential([
            tf_keras.layers.ZeroPadding2D(((0, 0), (2, 2))),
            tf_keras.layers.DepthwiseConv2D(5, padding="valid", use_bias=False),
            tf_keras.layers.Conv2D(widths[-1], 1, use_bias=False), _bc_bn(), tf_keras.layers.ReLU(),
            tf_keras.layers.GlobalAveragePooling2D(),
            tf_keras.layers.Dense(self.output_dim), tf_keras.layers.ReLU(max_value=6.0),
        ])

    def call(self, inputs, training=False):
        x = tf.transpose(tf.cast(inputs, self.compute_dtype) / self.input_scale, [0, 2, 1, 3])
        x = self.stem(x, training=training)
        for block in self.blocks:
            x = block(x, training=training)
        return self.tail(x, training=training)

    def get_config(self):
        return {**super().get_config(), "base_channels": self.base_channels, "output_dim": self.output_dim,
                "groups": self.groups, "input_scale": self.input_scale}


@serializable
class AudioResidualBlock(tf_keras.layers.Layer):
    def __init__(self, filters, stride=1, l2=4e-5, **kwargs):
        super().__init__(**kwargs)
        self.filters, self.stride, self.l2 = int(filters), int(stride), float(l2)

    def build(self, input_shape):
        regularizer = tf_keras.regularizers.l2(self.l2)
        self.conv1 = tf_keras.layers.Conv2D(self.filters, 3, strides=self.stride, padding="same",
                                          use_bias=False, kernel_regularizer=regularizer)
        self.conv2 = tf_keras.layers.Conv2D(self.filters, 3, padding="same", use_bias=False, kernel_regularizer=regularizer)
        self.bn1, self.bn2 = tf_keras.layers.BatchNormalization(), tf_keras.layers.BatchNormalization()
        self.shortcut = tf_keras.Sequential([
            tf_keras.layers.Conv2D(self.filters, 1, strides=self.stride, use_bias=False, kernel_regularizer=regularizer),
            tf_keras.layers.BatchNormalization(),
        ]) if self.stride != 1 or int(input_shape[-1]) != self.filters else None
        self.activation = tf_keras.layers.ReLU(max_value=7.5)
        super().build(input_shape)

    def call(self, inputs, training=False):
        x = self.activation(self.bn1(self.conv1(inputs), training=training))
        x = self.bn2(self.conv2(x), training=training)
        shortcut = self.shortcut(inputs, training=training) if self.shortcut is not None else inputs
        return self.activation(x + shortcut)

    def get_config(self):
        return {**super().get_config(), "filters": self.filters, "stride": self.stride, "l2": self.l2}


@serializable
class ResNetAudioEncoder(tf_keras.layers.Layer):
    """ResNet-18-depth trunk with the AkidaNet18 4x4/4 stem and stage dimensions.

    Two basic residual blocks per stage versus four sequential AkidaNet18
    convolutions. Standard convolutions and residual connections are restored.
    """

    def __init__(self, width_mult=0.5, output_dim=512, input_scale=256.0, l2=4e-5, **kwargs):
        super().__init__(**kwargs)
        self.width_mult, self.output_dim = float(width_mult), int(output_dim)
        self.input_scale, self.l2 = float(input_scale), float(l2)
        widths = [max(1, int(width * self.width_mult)) for width in (64, 128, 256, 512)]
        self.stem = tf_keras.Sequential([
            tf_keras.layers.Conv2D(widths[0], 4, strides=4, padding="same", use_bias=False,
                                 kernel_regularizer=tf_keras.regularizers.l2(self.l2)),
            tf_keras.layers.BatchNormalization(), tf_keras.layers.ReLU(max_value=7.5),
        ])
        self.blocks = [AudioResidualBlock(
            width, 2 if stage > 0 and index == 0 else 1, self.l2,
            name=f"res_stage{stage}_block{index}",
        ) for stage, width in enumerate(widths) for index in range(2)]
        self.head = tf_keras.Sequential([
            tf_keras.layers.GlobalAveragePooling2D(),
            tf_keras.layers.Dense(self.output_dim), tf_keras.layers.ReLU(max_value=6.0),
        ])

    def call(self, inputs, training=False):
        x = self.stem(tf.cast(inputs, self.compute_dtype) / self.input_scale, training=training)
        for block in self.blocks:
            x = block(x, training=training)
        return self.head(x, training=training)

    def get_config(self):
        return {**super().get_config(), "width_mult": self.width_mult, "output_dim": self.output_dim,
                "input_scale": self.input_scale, "l2": self.l2}


@serializable
class VGGAudioEncoder(tf_keras.layers.Layer):
    """AkidaNet-shaped VGG-style trunk with full rather than separable convolutions.

    Match original AkidaNet v1's 14 block widths/strides, including pooling
    before the last BN/activation, but use unbounded ReLU throughout.
    This is not stock VGG16/VGG19.
    """

    WIDTHS = (32, 64, 128, 128, 256, 256, 512, 512, 512, 512, 512, 512, 1024, 1024)
    DOWNSAMPLE_BLOCKS = (0, 2, 4, 6, 12)

    def __init__(self, width_mult=0.5, output_dim=512, input_scale=256.0, l2=4e-5, **kwargs):
        super().__init__(**kwargs)
        self.width_mult, self.output_dim = float(width_mult), int(output_dim)
        self.input_scale, self.l2 = float(input_scale), float(l2)
        if self.width_mult <= 0 or self.output_dim <= 0 or self.input_scale <= 0:
            raise ValueError("VGG width_mult, output_dim, and input_scale must be positive")
        layers = []
        for index, width in enumerate(self.WIDTHS):
            layers.append(tf_keras.layers.Conv2D(
                max(1, int(width * self.width_mult)), 3,
                strides=2 if index in self.DOWNSAMPLE_BLOCKS else 1,
                padding="same", use_bias=False,
                kernel_regularizer=tf_keras.regularizers.l2(self.l2), name=f"vgg_conv_{index}",
            ))
            if index == len(self.WIDTHS) - 1:
                layers.append(tf_keras.layers.GlobalAveragePooling2D(name="vgg_global_avg"))
            layers.extend([tf_keras.layers.BatchNormalization(name=f"vgg_bn_{index}"),
                           tf_keras.layers.ReLU(name=f"vgg_relu_{index}")])
        layers.extend([tf_keras.layers.Dense(self.output_dim), tf_keras.layers.ReLU()])
        self.encoder = tf_keras.Sequential(layers, name="vgg_audio_encoder")

    def call(self, inputs, training=False):
        return self.encoder(tf.cast(inputs, self.compute_dtype) / self.input_scale, training=training)

    def get_config(self):
        return {**super().get_config(), "width_mult": self.width_mult, "output_dim": self.output_dim,
                "input_scale": self.input_scale, "l2": self.l2}


def akidanet18_audio_encoder(input_shape=(112, 112, 1), alpha=0.5, classes=1000,
                            output_dim=512, input_scaling=(256, 0)):
    """Correct feature-only AkidaNet18 control for ModularModel.

    Avoid ModularModel's legacy remove-last-three-layers logic, which assumes
    the original AkidaNet classifier includes a dropout layer.
    """
    from akida_models import akidanet18_imagenet

    dimensions = tuple(max(1, int(width * alpha)) for width in (64, 128, 256, 512))
    backbone = akidanet18_imagenet(input_shape=input_shape, include_top=False, pooling="avg",
                                  dimensions=dimensions, input_scaling=input_scaling, classes=classes)
    x = tf_keras.layers.Dense(output_dim)(backbone.output)
    x = tf_keras.layers.ReLU(max_value=6.0)(x)
    return tf_keras.Model(backbone.input, x, name="akidanet18_audio_encoder")
