"""Conventional efficient ANN baselines for windowed audio-visual CTC.

The visual path follows Ma et al., "Towards Practical Lipreading with
Distilled and Efficient Models": a 3-D stem, ShuffleNetV2 frame trunk and a
temporal convolutional head. Standard TensorFlow operations keep the model
deployable through TensorFlow Lite without a Flex delegate.
"""

import tensorflow as tf
import tf_keras
from utils.ctc_training import CTCFeasibilityTrainingMixin
from models.audio_backbones import BCResNetAudioEncoder, FrequencyPreservingPooling, ResNetAudioEncoder, VGGAudioEncoder


serializable = tf_keras.utils.register_keras_serializable(package="navir")


@serializable
class ChannelShuffle(tf_keras.layers.Layer):
    def __init__(self, groups=2, **kwargs):
        super().__init__(**kwargs)
        self.groups = int(groups)

    def call(self, inputs):
        shape = tf.shape(inputs)
        channels = shape[-1]
        x = tf.reshape(inputs, [shape[0], shape[1], shape[2], self.groups, channels // self.groups])
        x = tf.transpose(x, [0, 1, 2, 4, 3])
        return tf.reshape(x, shape)

    def get_config(self):
        return {**super().get_config(), "groups": self.groups}


def _pointwise(filters, name=None, activate=True):
    layers = [
        tf_keras.layers.Conv2D(filters, 1, use_bias=False),
        tf_keras.layers.BatchNormalization(),
    ]
    if activate:
        layers.append(tf_keras.layers.ReLU(max_value=6.0))
    return tf_keras.Sequential(layers, name=name)


@serializable
class ShuffleNetUnit(tf_keras.layers.Layer):
    def __init__(self, out_channels, stride=1, **kwargs):
        super().__init__(**kwargs)
        if stride not in (1, 2) or out_channels % 2:
            raise ValueError("ShuffleNet unit requires stride 1/2 and an even output width")
        self.out_channels = int(out_channels)
        self.stride = int(stride)

    def build(self, input_shape):
        input_channels = int(input_shape[-1])
        branch_channels = self.out_channels // 2
        if self.stride == 1 and input_channels != self.out_channels:
            raise ValueError("Stride-1 ShuffleNet units require equal input/output widths")
        self.branch1 = None
        if self.stride == 2:
            self.branch1 = tf_keras.Sequential([
                tf_keras.layers.DepthwiseConv2D(3, strides=2, padding="same", use_bias=False),
                tf_keras.layers.BatchNormalization(),
                _pointwise(branch_channels),
            ], name="branch1")
        self.branch2 = tf_keras.Sequential([
            _pointwise(branch_channels),
            tf_keras.layers.DepthwiseConv2D(3, strides=self.stride, padding="same", use_bias=False),
            tf_keras.layers.BatchNormalization(),
            _pointwise(branch_channels),
        ], name="branch2")
        self.shuffle = ChannelShuffle(2)
        super().build(input_shape)

    def call(self, inputs, training=False):
        if self.stride == 1:
            first, second = tf.split(inputs, 2, axis=-1)
            output = tf.concat([first, self.branch2(second, training=training)], axis=-1)
        else:
            output = tf.concat([
                self.branch1(inputs, training=training),
                self.branch2(inputs, training=training),
            ], axis=-1)
        return self.shuffle(output)

    def get_config(self):
        return {**super().get_config(), "out_channels": self.out_channels, "stride": self.stride}


@serializable
class InvertedResidual2D(tf_keras.layers.Layer):
    def __init__(self, out_channels, stride=1, expansion=4, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = int(out_channels)
        self.stride = int(stride)
        self.expansion = int(expansion)

    def build(self, input_shape):
        input_channels = int(input_shape[-1])
        hidden = input_channels * self.expansion
        self.expand = _pointwise(hidden)
        self.depthwise = tf_keras.Sequential([
            tf_keras.layers.DepthwiseConv2D(3, strides=self.stride, padding="same", use_bias=False),
            tf_keras.layers.BatchNormalization(),
            tf_keras.layers.ReLU(max_value=6.0),
        ])
        self.project = _pointwise(self.out_channels, activate=False)
        self.use_residual = self.stride == 1 and input_channels == self.out_channels
        super().build(input_shape)

    def call(self, inputs, training=False):
        output = self.project(self.depthwise(self.expand(inputs, training=training), training=training), training=training)
        return inputs + output if self.use_residual else output

    def get_config(self):
        return {
            **super().get_config(),
            "out_channels": self.out_channels,
            "stride": self.stride,
            "expansion": self.expansion,
        }


@serializable
class EfficientVisualEncoder(tf_keras.layers.Layer):
    SHUFFLENET_WIDTHS = {
        0.5: (48, 96, 192, 1024),
        1.0: (116, 232, 464, 1024),
        1.5: (176, 352, 704, 1024),
        2.0: (244, 488, 976, 2048),
    }

    def __init__(self, backbone="shufflenet_v2", width_mult=0.5, input_scale=255.0, **kwargs):
        super().__init__(**kwargs)
        self.backbone = backbone
        self.width_mult = float(width_mult)
        self.input_scale = float(input_scale)
        self.stem = tf_keras.Sequential([
            tf_keras.layers.Conv3D(24, (5, 7, 7), strides=(1, 2, 2), padding="same", use_bias=False),
            tf_keras.layers.BatchNormalization(),
            tf_keras.layers.ReLU(max_value=6.0),
        ], name="visual_3d_stem")
        # Equivalent to MaxPool3D((1, 3, 3)); unlike MaxPool3D this is a native
        # TFLite builtin after time is folded into the batch axis.
        self.stem_pool = tf_keras.layers.MaxPool2D(3, strides=2, padding="same")

        blocks = []
        if backbone == "shufflenet_v2":
            if self.width_mult not in self.SHUFFLENET_WIDTHS:
                raise ValueError(f"Unsupported ShuffleNetV2 width: {self.width_mult}")
            stage_widths = self.SHUFFLENET_WIDTHS[self.width_mult]
            for stage, (repeats, width) in enumerate(zip((4, 8, 4), stage_widths[:3]), 2):
                blocks.append(ShuffleNetUnit(width, stride=2, name=f"stage{stage}_0"))
                blocks.extend(ShuffleNetUnit(width, name=f"stage{stage}_{index}") for index in range(1, repeats))
            final_width = stage_widths[-1]
        elif backbone == "mobilenet_v2":
            stage_widths = [max(8, int(width * self.width_mult)) for width in (32, 48, 64, 96)]
            for stage, (repeats, width) in enumerate(zip((2, 3, 3, 2), stage_widths), 1):
                blocks.extend(
                    InvertedResidual2D(
                        width,
                        stride=2 if index == 0 and stage < 4 else 1,
                        name=f"mobile_stage{stage}_{index}",
                    )
                    for index in range(repeats)
                )
            final_width = max(128, int(256 * self.width_mult))
        else:
            raise ValueError(f"Unsupported visual backbone: {backbone}")
        self.frame_blocks = blocks
        self.final_conv = _pointwise(final_width, name="visual_final_conv")
        self.pool = tf_keras.layers.GlobalAveragePooling2D()

    def call(self, inputs, training=False):
        x = tf.cast(inputs, self.compute_dtype) / self.input_scale
        x = self.stem(x, training=training)
        shape = tf.shape(x)
        x = tf.reshape(x, [-1, shape[2], shape[3], shape[4]])
        x = self.stem_pool(x)
        for block in self.frame_blocks:
            x = block(x, training=training)
        x = self.pool(self.final_conv(x, training=training))
        return tf.reshape(x, [shape[0], shape[1], tf.shape(x)[-1]])

    def get_config(self):
        return {
            **super().get_config(),
            "backbone": self.backbone,
            "width_mult": self.width_mult,
            "input_scale": self.input_scale,
        }


@serializable
class TemporalResidualBlock(tf_keras.layers.Layer):
    def __init__(self, filters, kernel_size=3, dilation_rate=1, depthwise=True, dropout=0.2, **kwargs):
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.kernel_size = int(kernel_size)
        self.dilation_rate = int(dilation_rate)
        self.depthwise = bool(depthwise)
        self.dropout = float(dropout)

    def _conv(self):
        if self.depthwise:
            layers = [
                tf_keras.layers.DepthwiseConv2D(
                    (self.kernel_size, 1), dilation_rate=(self.dilation_rate, 1),
                    padding="same", use_bias=False,
                ),
                tf_keras.layers.BatchNormalization(),
                tf_keras.layers.ReLU(max_value=6.0),
                tf_keras.layers.Conv2D(self.filters, 1, use_bias=False),
                tf_keras.layers.BatchNormalization(),
                tf_keras.layers.ReLU(max_value=6.0),
            ]
        else:
            layers = [
                tf_keras.layers.Conv2D(
                    self.filters, (self.kernel_size, 1), dilation_rate=(self.dilation_rate, 1),
                    padding="same", use_bias=False,
                ),
                tf_keras.layers.BatchNormalization(),
                tf_keras.layers.ReLU(max_value=6.0),
            ]
        return tf_keras.Sequential([*layers, tf_keras.layers.Dropout(self.dropout)])

    def build(self, input_shape):
        self.conv1 = self._conv()
        self.conv2 = self._conv()
        self.residual = None if int(input_shape[-1]) == self.filters else _pointwise(self.filters, activate=False)
        self.activation = tf_keras.layers.ReLU(max_value=6.0)
        super().build(input_shape)

    def call(self, inputs, training=False):
        output = self.conv2(self.conv1(inputs, training=training), training=training)
        residual = inputs if self.residual is None else self.residual(inputs, training=training)
        return self.activation(output + residual)

    def get_config(self):
        return {
            **super().get_config(), "filters": self.filters, "kernel_size": self.kernel_size,
            "dilation_rate": self.dilation_rate, "depthwise": self.depthwise, "dropout": self.dropout,
        }


@serializable
class TemporalEncoder(tf_keras.layers.Layer):
    def __init__(self, filters=256, kernel_size=3, dilations=(1, 2, 4, 8), depthwise=True, dropout=0.2, **kwargs):
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(int(value) for value in dilations)
        self.depthwise = bool(depthwise)
        self.dropout = float(dropout)
        self.blocks = [TemporalResidualBlock(
            self.filters, self.kernel_size, dilation, self.depthwise, self.dropout,
            name=f"temporal_block_{index}",
        ) for index, dilation in enumerate(self.dilations)]

    def call(self, inputs, training=False):
        x = tf.expand_dims(inputs, axis=2)
        for block in self.blocks:
            x = block(x, training=training)
        return tf.reduce_mean(x, axis=[1, 2])

    def get_config(self):
        return {
            **super().get_config(), "filters": self.filters, "kernel_size": self.kernel_size,
            "dilations": self.dilations, "depthwise": self.depthwise, "dropout": self.dropout,
        }


@serializable
class EfficientAudioEncoder(tf_keras.layers.Layer):
    def __init__(self, width_mult=0.5, output_dim=128, input_scale=255.0, pooling="global_average", **kwargs):
        super().__init__(**kwargs)
        self.width_mult = float(width_mult)
        self.output_dim = int(output_dim)
        self.input_scale = float(input_scale)
        if pooling not in ("global_average", "frequency_preserving"):
            raise ValueError("Unsupported audio pooling: " + pooling)
        self.pooling = pooling
        layers = []
        for index, width in enumerate(max(8, int(value * self.width_mult)) for value in (32, 64, 128, 192)):
            if index == 0:
                layers.extend([
                    tf_keras.layers.Conv2D(width, 3, strides=2, padding="same", use_bias=False),
                    tf_keras.layers.BatchNormalization(), tf_keras.layers.ReLU(max_value=6.0),
                ])
            else:
                layers.extend([
                    tf_keras.layers.DepthwiseConv2D(3, strides=2, padding="same", use_bias=False),
                    tf_keras.layers.BatchNormalization(), tf_keras.layers.ReLU(max_value=6.0),
                    tf_keras.layers.Conv2D(width, 1, use_bias=False),
                    tf_keras.layers.BatchNormalization(), tf_keras.layers.ReLU(max_value=6.0),
                ])
        layers.extend([
            FrequencyPreservingPooling() if pooling == "frequency_preserving" else tf_keras.layers.GlobalAveragePooling2D(),
            tf_keras.layers.Dense(self.output_dim), tf_keras.layers.ReLU(max_value=6.0),
        ])
        self.encoder = tf_keras.Sequential(layers, name="audio_mobile_encoder")

    def call(self, inputs, training=False):
        return self.encoder(tf.cast(inputs, self.compute_dtype) / self.input_scale, training=training)

    def get_config(self):
        return {
            **super().get_config(), "width_mult": self.width_mult,
            "output_dim": self.output_dim, "input_scale": self.input_scale, "pooling": self.pooling,
        }


@serializable
class EfficientAVSR(CTCFeasibilityTrainingMixin, tf_keras.Model):
    """Emit one flattened CTC logit vector per aligned input window."""

    def __init__(
        self, vocab_size, n_frames=15, use_video=True, use_audio=True,
        visual_backbone="shufflenet_v2", visual_width_mult=0.5,
        temporal_type="depthwise_tcn", temporal_filters=256,
        temporal_kernel_size=3, temporal_dilations=(1, 2, 4, 8), temporal_dropout=0.2,
        audio_width_mult=0.5, audio_output_dim=128,
        fusion="concat", fusion_dim=128, predictor_hidden=256,
        input_scale=255.0, audio_backbone="mobile", audio_pooling="global_average",
        audio_base_channels=16, audio_subspectral_groups=2, audio_l2=4e-5,
        predictor_hidden_sizes=None, **kwargs,
    ):
        super().__init__(**kwargs)
        if not (use_video or use_audio):
            raise ValueError("At least one modality must be enabled")
        if fusion not in ("concat", "sum", "gated"):
            raise ValueError("fusion must be concat, sum, or gated")
        if temporal_type not in ("tcn", "depthwise_tcn"):
            raise ValueError("temporal_type must be tcn or depthwise_tcn")
        if audio_backbone not in ("mobile", "bcresnet", "resnet18", "vgg"):
            raise ValueError("audio_backbone must be mobile, bcresnet, resnet18, or vgg")
        if audio_backbone != "mobile" and audio_pooling != "global_average":
            raise ValueError("audio_pooling is configurable only for the mobile audio backbone")
        self.vocab_size = int(vocab_size)
        self.conventional_baseline = True
        self.n_frames = int(n_frames)
        self.use_video, self.use_audio = bool(use_video), bool(use_audio)
        self.visual_backbone, self.visual_width_mult = visual_backbone, float(visual_width_mult)
        self.temporal_type, self.temporal_filters = temporal_type, int(temporal_filters)
        self.temporal_kernel_size = int(temporal_kernel_size)
        self.temporal_dilations = tuple(int(value) for value in temporal_dilations)
        self.temporal_dropout = float(temporal_dropout)
        self.audio_width_mult, self.audio_output_dim = float(audio_width_mult), int(audio_output_dim)
        self.fusion, self.fusion_dim = fusion, int(fusion_dim)
        self.predictor_hidden, self.input_scale = int(predictor_hidden), float(input_scale)
        self.audio_backbone, self.audio_pooling = audio_backbone, audio_pooling
        self.audio_base_channels, self.audio_subspectral_groups = int(audio_base_channels), int(audio_subspectral_groups)
        self.audio_l2 = float(audio_l2)
        self.predictor_hidden_sizes = None if predictor_hidden_sizes is None else [int(value) for value in predictor_hidden_sizes]
        if self.predictor_hidden_sizes is not None and any(value <= 0 for value in self.predictor_hidden_sizes):
            raise ValueError("predictor_hidden_sizes must contain positive widths")

        self.visual_encoder = self.temporal_encoder = None
        if self.use_video:
            self.visual_encoder = EfficientVisualEncoder(
                self.visual_backbone, self.visual_width_mult, self.input_scale, name="visual_encoder"
            )
            self.temporal_encoder = TemporalEncoder(
                self.temporal_filters, self.temporal_kernel_size, self.temporal_dilations,
                self.temporal_type == "depthwise_tcn", self.temporal_dropout, name=self.temporal_type,
            )
        self.audio_encoder = None
        if self.use_audio:
            if self.audio_backbone == "mobile":
                self.audio_encoder = EfficientAudioEncoder(
                    self.audio_width_mult, self.audio_output_dim, self.input_scale,
                    pooling=self.audio_pooling, name="audio_encoder",
                )
            elif self.audio_backbone == "bcresnet":
                self.audio_encoder = BCResNetAudioEncoder(
                    self.audio_base_channels, self.audio_output_dim, self.audio_subspectral_groups,
                    self.input_scale, name="audio_encoder",
                )
            else:
                encoder_class = VGGAudioEncoder if self.audio_backbone == "vgg" else ResNetAudioEncoder
                self.audio_encoder = encoder_class(
                    self.audio_width_mult, self.audio_output_dim, self.input_scale,
                    self.audio_l2, name="audio_encoder",
                )
        self.visual_projection = self.audio_projection = self.gate = None
        if self.use_video and self.use_audio and self.fusion != "concat":
            self.visual_projection = tf_keras.layers.Dense(self.fusion_dim, name="visual_projection")
            self.audio_projection = tf_keras.layers.Dense(self.fusion_dim, name="audio_projection")
            if self.fusion == "gated":
                self.gate = tf_keras.layers.Dense(self.fusion_dim, activation="sigmoid", name="fusion_gate")
        hidden_sizes = [self.predictor_hidden] if self.predictor_hidden_sizes is None else self.predictor_hidden_sizes
        predictor_layers = []
        for units in hidden_sizes:
            predictor_layers.extend([
                tf_keras.layers.Dense(units),
                tf_keras.layers.ReLU(max_value=None if self.audio_backbone == "vgg" else 6.0),
            ])
        self.predictor = tf_keras.Sequential([
            *predictor_layers, tf_keras.layers.Dense(self.vocab_size),
        ], name="ctc_predictor")

    def call(self, inputs, training=False):
        if not isinstance(inputs, (tuple, list)) or len(inputs) != 2:
            raise ValueError("EfficientAVSR expects (video, audio)")
        frames, spectrograms = inputs
        features = []
        if self.use_video:
            shape = tf.shape(frames)
            video = tf.transpose(frames, [0, 1, 4, 2, 3])
            video = tf.reshape(video, [-1, shape[4], shape[2], shape[3], 1])
            features.append(self.temporal_encoder(self.visual_encoder(video, training=training), training=training))
        if self.use_audio:
            # The dataset supplies [batch, windows, height, width, channels],
            # including an empty *video* placeholder for audio-only models.
            # Prefer static feature dimensions: indexing three scalar values
            # from a GPU shape tensor is unnecessary for the usual fixed-size
            # spectrograms. Gather the tail as a vector for dynamic signatures.
            spectrograms = tf.ensure_shape(spectrograms, [None, None, None, None, None])
            feature_shape = spectrograms.shape.as_list()[2:]
            if all(value is not None for value in feature_shape):
                audio_shape = [-1, *feature_shape]
            else:
                audio_shape = tf.concat([
                    tf.constant([-1], dtype=tf.int32),
                    tf.gather(tf.shape(spectrograms), [2, 3, 4]),
                ], axis=0)
            audio = tf.reshape(spectrograms, audio_shape)
            features.append(self.audio_encoder(audio, training=training))
        if len(features) == 1:
            fused = features[0]
        elif self.fusion == "concat":
            fused = tf.concat(features, axis=-1)
        else:
            visual, audio = self.visual_projection(features[0]), self.audio_projection(features[1])
            if self.fusion == "sum":
                fused = visual + audio
            else:
                gate = self.gate(tf.concat([visual, audio], axis=-1))
                fused = gate * visual + (1.0 - gate) * audio
        return self.predictor(fused, training=training)

    def predict(self, inputs, verbose=0):
        output = self(inputs, training=False)
        return output.numpy() if hasattr(output, "numpy") else output

    def get_config(self):
        return {
            **super().get_config(), "vocab_size": self.vocab_size, "n_frames": self.n_frames,
            "use_video": self.use_video, "use_audio": self.use_audio,
            "visual_backbone": self.visual_backbone, "visual_width_mult": self.visual_width_mult,
            "temporal_type": self.temporal_type, "temporal_filters": self.temporal_filters,
            "temporal_kernel_size": self.temporal_kernel_size,
            "temporal_dilations": self.temporal_dilations, "temporal_dropout": self.temporal_dropout,
            "audio_width_mult": self.audio_width_mult, "audio_output_dim": self.audio_output_dim,
            "fusion": self.fusion, "fusion_dim": self.fusion_dim,
            "predictor_hidden": self.predictor_hidden, "input_scale": self.input_scale,
            "audio_backbone": self.audio_backbone, "audio_pooling": self.audio_pooling,
            "audio_base_channels": self.audio_base_channels, "audio_subspectral_groups": self.audio_subspectral_groups,
            "audio_l2": self.audio_l2, "predictor_hidden_sizes": self.predictor_hidden_sizes,
        }
