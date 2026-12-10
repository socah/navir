import os

import cnn2snn
import einops
import hydra
import numpy as np
import tensorflow as tf
import tf_keras
from utils.ctc_training import CTCFeasibilityTrainingMixin
from cnn2snn.quantization_layers import QuantizedConv2D as CNN2SNN_QuantizedConv2D
from cnn2snn.quantization_layers import QuantizedDense as CNN2SNN_QuantizedDense
from cnn2snn.quantization_layers import QuantizedDepthwiseConv2D as CNN2SNN_QuantizedDepthwiseConv2D
from cnn2snn.quantization_layers import QuantizedReLU as CNN2SNN_QuantizedReLU
from cnn2snn.quantization_layers import QuantizedSeparableConv2D as CNN2SNN_QuantizedSeparableConv2D
from omegaconf import OmegaConf
from quantizeml.layers import QuantizedConv2D, QuantizedDense, QuantizedDepthwiseConv2D, QuantizedSeparableConv2D
from quantizeml.models import QuantizationParams, quantize


default_model_params = {
    "image_enc": {
        "_target_": "akida_models.akidanet_imagenet",
        "input_shape": [112, 112, 1],
        "classes": 64,
        "input_scaling": (256, 0),
        "alpha": 1,
    },
    "spec_enc": {
        "_target_": "akida_models.akidanet_imagenet",
        "input_shape": [112, 112, 1],
        "classes": 64,
        "input_scaling": (256, 0),
        "alpha": 1,
    },
    "video_enc": {"type": "flatten", "cnn": None},
    "predictor_head": {"hidden_sizes": [256], "activation_max_value": 6.0},
}


class VideoEncoder(tf_keras.layers.Layer):
    """Aggregate per-frame image embeddings into one clip embedding."""

    def __init__(self, mode="flatten", encoder=None, **kwargs):
        super().__init__(**kwargs)
        if mode not in ("flatten", "cnn"):
            raise ValueError(f"Unsupported VideoEncoder mode: {mode}")
        if mode == "cnn" and encoder is None:
            raise ValueError('VideoEncoder mode="cnn" requires an encoder model.')
        self.mode = mode
        self.encoder = encoder
        self.encoder_q = None
        self.encoder_snn = None

    @property
    def is_cnn(self):
        return self.mode == "cnn"

    def get_output_size(self, feature_size, n_frames):
        return self.encoder.output_shape[-1] if self.is_cnn else feature_size * n_frames

    def call(self, features, run_mode="normal", training=False):
        if not self.is_cnn:
            return einops.rearrange(features, "b n f -> b (n f)")
        inputs = einops.rearrange(features, "b n f -> b n 1 f")
        if run_mode == "snn":
            shape = getattr(self.encoder_snn, 'source_input_shape', None)
            if isinstance(shape, tuple) and shape[1] == 1:
                inputs = tf.transpose(inputs, (0, 2, 1, 3))
            return self.encoder_snn.predict(np.asarray(inputs))
        if run_mode == "quantized":
            return self.encoder_q(inputs)
        if run_mode == "normal":
            return self.encoder(inputs, training=training)
        raise ValueError(f"Unsupported VideoEncoder run_mode: {run_mode}")


@tf_keras.saving.register_keras_serializable(package="navir")
class ModularModel(CTCFeasibilityTrainingMixin, tf_keras.Model):
    """Paper model composed from image, spectrogram, clip-video, and predictor modules."""

    def __init__(
        self,
        vocab_size,
        n_frames=16,
        save_path=None,
        module_params=default_model_params,
        fusion_mode="concat",
        fusion_dim=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.window_size = n_frames
        self.vocab_size = vocab_size
        if fusion_mode not in ("concat", "sum", "gated"):
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
        if fusion_dim is not None and (
            isinstance(fusion_dim, bool)
            or not isinstance(fusion_dim, int)
            or fusion_dim <= 0
        ):
            raise ValueError("fusion_dim must be a positive integer.")
        if fusion_mode != "concat" and fusion_dim is None:
            raise ValueError(f'fusion_dim is required for fusion_mode="{fusion_mode}".')
        self.fusion_mode = fusion_mode
        self.fusion_dim = fusion_dim
        self.mode = "normal"
        self._has_quantized_models = False
        self.epoch = None
        self.save_path = save_path
        self.module_params = (
            OmegaConf.to_container(module_params, resolve=True)
            if type(module_params) is not dict
            else dict(module_params)
        )
        if self.module_params.get("landmark_enc") is not None:
            raise ValueError("Landmark encoders are not supported.")
        self.module_params.setdefault("video_enc", {"type": "flatten", "cnn": None})
        self.module_params.setdefault(
            "predictor_head", {"hidden_sizes": [256], "activation_max_value": 6.0}
        )

        self.has_image_enc = self.module_params.get("image_enc") is not None
        self.has_spec_enc = self.module_params.get("spec_enc") is not None
        if not (self.has_image_enc or self.has_spec_enc):
            raise ValueError("At least one image or spectrogram encoder must be configured.")
        if self.fusion_mode != "concat" and not (self.has_image_enc and self.has_spec_enc):
            raise ValueError(f'fusion_mode="{self.fusion_mode}" requires both encoders.')

        self.image_encoder = None
        if self.has_image_enc:
            image_cfg = self.module_params["image_enc"]
            output_size = 64 if image_cfg["_target_"].startswith("akida_models.") else None
            output_size = self.module_params.get("bw_compat_override", output_size)
            print(f"Image encoder bw_compat_out_shape: {output_size}")
            self.image_encoder = self.get_cnn_model(image_cfg, bw_compat_out_shape=output_size)

        self.spec_encoder = None
        if self.has_spec_enc:
            spec_cfg = self.module_params["spec_enc"]
            output_size = 512 if spec_cfg["_target_"].startswith("akida_models.") else None
            self.spec_encoder = self.get_cnn_model(spec_cfg, bw_compat_out_shape=output_size)

        self.video_encoder = None
        self.video_enc_type = self.module_params["video_enc"].get("type", "flatten")
        if self.has_image_enc:
            if self.video_enc_type == "flatten":
                self.video_encoder = VideoEncoder(mode="flatten")
            elif self.video_enc_type == "cnn":
                video_cfg = self.module_params["video_enc"].get("cnn")
                if video_cfg is None:
                    raise ValueError('video_enc.type="cnn" requires video_enc.cnn config.')
                video_cfg = (
                    dict(video_cfg)
                    if isinstance(video_cfg, dict)
                    else OmegaConf.to_container(video_cfg, resolve=True)
                )
                video_cfg["input_shape"] = [
                    self.window_size,
                    1,
                    self.image_encoder.output_shape[-1],
                ]
                print(f'Inferred video encoder input shape: {video_cfg["input_shape"]}')
                self.video_encoder = VideoEncoder(
                    mode="cnn", encoder=self.get_cnn_model(video_cfg)
                )
            else:
                raise ValueError(f"Unsupported video_enc.type: {self.video_enc_type}")

        self.has_video_enc_cnn = self.video_encoder is not None and self.video_encoder.is_cnn
        visual_size = (
            self.video_encoder.get_output_size(
                self.image_encoder.output_shape[-1], self.window_size
            )
            if self.video_encoder is not None
            else 0
        )
        spec_size = self.spec_encoder.output_shape[-1] if self.has_spec_enc else 0
        print(f"Visual encoder output size: {visual_size}")
        print(f"Spec encoder output size: {spec_size}")
        self.predictor = self.get_predictor_head(
            visual_size,
            spec_size,
            vocab_size=vocab_size,
            fusion_mode=self.fusion_mode,
            fusion_dim=self.fusion_dim,
            **self.module_params["predictor_head"],
        )

        self.enc_qparams = QuantizationParams(
            input_weight_bits=8,
            weight_bits=4,
            activation_bits=4,
            output_bits=4,
            per_tensor_activations=True,
            input_dtype="uint8",
        )
        self.image_encoder_q = None
        self.spec_encoder_q = None
        self.video_encoder_q = None
        self.predictor_q = None
        self.image_encoder_snn = None
        self.spec_encoder_snn = None
        self.video_encoder_snn = None
        self.predictor_snn = None

    @staticmethod
    def _unpack_inputs(inputs):
        if not isinstance(inputs, (tuple, list)) or len(inputs) != 2:
            raise ValueError("ModularModel expects (frames, spectrogram) inputs.")
        return inputs

    def _encode_image_features(self, frames, training=False, run_mode=None, module_inputs=None):
        if not self.has_image_enc:
            return None
        run_mode = self.mode if run_mode is None else run_mode
        flattened = einops.rearrange(frames, "b wn h w n -> (b wn n) h w 1")
        if module_inputs is not None:
            module_inputs["image_encoder"] = flattened
        if run_mode == "snn":
            return self.image_encoder_snn.predict(np.asarray(flattened))
        if run_mode == "quantized":
            return self.image_encoder_q(flattened)
        return self.image_encoder(flattened, training=training)

    def _encode_spec_features(self, spec, training=False, run_mode=None, module_inputs=None):
        if not self.has_spec_enc:
            return None
        run_mode = self.mode if run_mode is None else run_mode
        flattened = einops.rearrange(spec, "b wn h w 1 -> (b wn) h w 1")
        if module_inputs is not None:
            module_inputs["spec_encoder"] = flattened
        if run_mode == "snn":
            return self.spec_encoder_snn.predict(np.asarray(flattened))
        if run_mode == "quantized":
            return self.spec_encoder_q(flattened)
        return self.spec_encoder(flattened, training=training)

    def _build_video_inputs(self, frames, training=False, run_mode=None, module_inputs=None):
        features = self._encode_image_features(
            frames, training=training, run_mode=run_mode, module_inputs=module_inputs
        )
        if features is None:
            return None
        return tf.reshape(features, (-1, self.window_size, tf.shape(features)[-1]))

    def _encode_video_features(self, frames, training=False, run_mode=None, module_inputs=None):
        if not self.has_image_enc:
            return None
        run_mode = self.mode if run_mode is None else run_mode
        video_inputs = self._build_video_inputs(
            frames, training=training, run_mode=run_mode, module_inputs=module_inputs
        )
        if module_inputs is not None and self.has_video_enc_cnn:
            module_inputs["video_encoder"] = tf.expand_dims(video_inputs, axis=2)
        return self.video_encoder(video_inputs, run_mode=run_mode, training=training)

    def _prepare_video_encoder_samples(self, inputs):
        frames, _ = self._unpack_inputs(inputs)
        return tf.expand_dims(
            self._build_video_inputs(frames, training=False, run_mode="normal"), axis=2
        )

    def call(self, inputs, training=False, return_module_inputs=False):
        frames, spec = self._unpack_inputs(inputs)
        module_inputs = {} if return_module_inputs else None
        video_features = self._encode_video_features(
            frames, training=training, module_inputs=module_inputs
        )
        spec_features = self._encode_spec_features(
            spec, training=training, module_inputs=module_inputs
        )
        predictor_inputs = self._prepare_predictor_inputs(video_features, spec_features)
        if predictor_inputs is None:
            raise ValueError("At least one encoder branch must be defined.")
        if module_inputs is not None:
            module_inputs["predictor"] = predictor_inputs

        if self.mode == "snn":
            if isinstance(self.predictor_snn, tf_keras.Model):
                predictions = self.predictor_snn(predictor_inputs, training=False)
            else:
                predictions = self.predictor_snn.predict(np.asarray(predictor_inputs))
        elif self.mode == "quantized":
            predictions = self.predictor_q(predictor_inputs)
        elif self.mode == "normal":
            predictions = self.predictor(predictor_inputs, training=training)
        else:
            raise ValueError(f"Invalid mode: {self.mode}")
        return (predictions, module_inputs) if return_module_inputs else predictions

    def _prepare_predictor_inputs(self, video_features, spec_features):
        if self.fusion_mode != "concat":
            return [video_features, spec_features]
        if video_features is not None and spec_features is not None:
            return tf_keras.layers.concatenate([video_features, spec_features], axis=-1)
        return video_features if video_features is not None else spec_features

    def predict(self, inputs, verbose=False):
        outputs = self.call(inputs, training=False)
        return outputs if isinstance(outputs, np.ndarray) else outputs.numpy()

    def set_mode(self, mode):
        if mode not in ("normal", "quantized", "snn"):
            raise ValueError(f"Invalid mode: {mode}")
        if mode == "quantized":
            required = [self.predictor_q]
            if self.has_image_enc:
                required.append(self.image_encoder_q)
            if self.has_spec_enc:
                required.append(self.spec_encoder_q)
            if self.has_video_enc_cnn:
                required.append(self.video_encoder_q)
            if any(model is None for model in required):
                raise ValueError("Model not quantized yet. Call quantize() first.")
        if mode == "snn":
            required = [self.predictor_snn]
            if self.has_image_enc:
                required.append(self.image_encoder_snn)
            if self.has_spec_enc:
                required.append(self.spec_encoder_snn)
            if self.has_video_enc_cnn:
                required.append(self.video_encoder_snn)
            if any(model is None for model in required):
                raise ValueError("SNN models not found. Call convert2snn() first.")
        self.mode = mode

        normal_models = [self.image_encoder, self.spec_encoder, self.predictor]
        if self.has_video_enc_cnn:
            normal_models.append(self.video_encoder.encoder)
        quantized_models = [
            self.image_encoder_q,
            self.spec_encoder_q,
            self.video_encoder_q,
            self.predictor_q,
        ]
        for model in normal_models:
            if model is not None:
                model.trainable = mode == "normal"
        for model in quantized_models:
            if model is not None:
                model.trainable = mode == "quantized"

    def get_config(self):
        config = super().get_config().copy()
        required = [self.predictor_q]
        if self.has_image_enc:
            required.append(self.image_encoder_q)
        if self.has_spec_enc:
            required.append(self.spec_encoder_q)
        if self.has_video_enc_cnn:
            required.append(self.video_encoder_q)
        config.update(
            {
                "vocab_size": self.vocab_size,
                "n_frames": self.window_size,
                "fusion_mode": self.fusion_mode,
                "fusion_dim": self.fusion_dim,
                "mode": self.mode,
                "module_params": self.module_params,
                "has_quantized_models": all(model is not None for model in required),
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config.pop("mode", None)
        has_quantized_models = config.pop("has_quantized_models", False)
        model = cls(**config)
        model._has_quantized_models = has_quantized_models
        return model

    @staticmethod
    @cnn2snn.set_akida_version(cnn2snn.AkidaVersion.v1)
    def get_cnn_model(model_config, bw_compat_out_shape=None):
        model = hydra.utils.call(model_config)
        if not model_config["_target_"].startswith("akida_models."):
            return tf_keras.Model(inputs=model.input, outputs=model.output)
        x = model.input
        for index in range(len(model.layers)):
            x = model.layers[index + 1](x)
            if index + 1 == len(model.layers) - 3:
                break
        x = tf_keras.layers.Dense(bw_compat_out_shape)(x)
        x = tf_keras.layers.ReLU(max_value=6.0)(x)
        return tf_keras.Model(inputs=model.input, outputs=x)

    @cnn2snn.set_akida_version(cnn2snn.AkidaVersion.v1)
    def get_predictor_head(
        self,
        visual_enc_output_size,
        spec_enc_output_size,
        vocab_size,
        hidden_sizes=(256,),
        activation_max_value=6.0,
        fusion_mode="concat",
        fusion_dim=None,
    ):
        if fusion_mode == "concat":
            inputs = tf_keras.Input(shape=(visual_enc_output_size + spec_enc_output_size,))
            x = inputs
        else:
            video_inputs = tf_keras.Input(shape=(visual_enc_output_size,), name="video_features")
            audio_inputs = tf_keras.Input(shape=(spec_enc_output_size,), name="audio_features")
            video_projection = tf_keras.layers.Dense(fusion_dim, name="video_projection")(
                video_inputs
            )
            audio_projection = tf_keras.layers.Dense(fusion_dim, name="audio_projection")(
                audio_inputs
            )
            if fusion_mode == "sum":
                x = tf_keras.layers.Add(name="fusion")([video_projection, audio_projection])
            else:
                gate_inputs = tf_keras.layers.Concatenate(name="gate_inputs")(
                    [video_projection, audio_projection]
                )
                gate = tf_keras.layers.Dense(
                    fusion_dim, activation="sigmoid", name="fusion_gate"
                )(gate_inputs)
                inverse_gate = tf_keras.layers.Rescaling(
                    scale=-1.0, offset=1.0, name="inverse_fusion_gate"
                )(gate)
                video_gated = tf_keras.layers.Multiply(name="gated_video")(
                    [gate, video_projection]
                )
                audio_gated = tf_keras.layers.Multiply(name="gated_audio")(
                    [inverse_gate, audio_projection]
                )
                x = tf_keras.layers.Add(name="fusion")([video_gated, audio_gated])
            inputs = [video_inputs, audio_inputs]
        if isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]
        for units in hidden_sizes or []:
            x = tf_keras.layers.Dense(int(units))(x)
            x = tf_keras.layers.ReLU(max_value=activation_max_value)(x)
        return tf_keras.Model(inputs=inputs, outputs=tf_keras.layers.Dense(vocab_size)(x))

    @staticmethod
    def _shape_product(dimensions):
        value = 1
        for dimension in dimensions:
            if dimension is None:
                raise ValueError("Cannot compute MACs/FLOPs with dynamic layer shapes.")
            value *= int(dimension)
        return value

    @staticmethod
    def _output_elements(layer):
        shape = layer.output_shape[0] if isinstance(layer.output_shape, list) else layer.output_shape
        dimensions = tf.TensorShape(shape).as_list()[1:]
        return ModularModel._shape_product(dimensions) if dimensions else 1

    @staticmethod
    def _estimate_layer_complexity(layer, include_bias=True):
        if isinstance(layer, tf_keras.layers.InputLayer):
            return 0, 0
        if isinstance(layer, tf_keras.Model):
            return ModularModel._estimate_model_complexity(layer, include_bias)
        if isinstance(layer, tf_keras.layers.SeparableConv2D):
            output_shape = tf.TensorShape(layer.output_shape).as_list()[1:]
            output_h, output_w, output_c = output_shape
            depth_h, depth_w, in_channels, multiplier = tf.TensorShape(layer.depthwise_kernel.shape).as_list()
            pointwise_in = tf.TensorShape(layer.pointwise_kernel.shape).as_list()[2]
            spatial = int(output_h) * int(output_w)
            macs = spatial * (
                in_channels * multiplier * depth_h * depth_w + output_c * pointwise_in
            )
            flops = 2 * macs + (spatial * output_c if include_bias and layer.use_bias else 0)
            return int(macs), int(flops)
        if isinstance(layer, tf_keras.layers.DepthwiseConv2D):
            kernel = tf.TensorShape(layer.depthwise_kernel.shape).as_list()
            macs = ModularModel._output_elements(layer) * ModularModel._shape_product(kernel[:-2])
            flops = 2 * macs + (ModularModel._output_elements(layer) if include_bias and layer.use_bias else 0)
            return int(macs), int(flops)
        if isinstance(layer, (tf_keras.layers.Conv1D, tf_keras.layers.Conv2D, tf_keras.layers.Conv3D)):
            kernel = tf.TensorShape(layer.kernel.shape).as_list()
            macs = ModularModel._output_elements(layer) * ModularModel._shape_product(kernel[:-1])
            flops = 2 * macs + (ModularModel._output_elements(layer) if include_bias and layer.use_bias else 0)
            return int(macs), int(flops)
        if isinstance(layer, tf_keras.layers.Dense):
            macs = ModularModel._output_elements(layer) * int(layer.kernel.shape[0])
            flops = 2 * macs + (ModularModel._output_elements(layer) if include_bias and layer.use_bias else 0)
            return int(macs), int(flops)
        return 0, 0

    @staticmethod
    def _estimate_model_complexity(model, include_bias=True):
        macs = flops = 0
        for layer in model.layers:
            layer_macs, layer_flops = ModularModel._estimate_layer_complexity(layer, include_bias)
            macs += layer_macs
            flops += layer_flops
        return int(macs), int(flops)

    def _module_map(self, mode):
        if mode == "normal":
            return {
                "image_encoder": self.image_encoder,
                "spec_encoder": self.spec_encoder,
                "video_encoder": self.video_encoder.encoder if self.has_video_enc_cnn else None,
                "predictor": self.predictor,
            }
        if mode == "quantized":
            return {
                "image_encoder": self.image_encoder_q,
                "spec_encoder": self.spec_encoder_q,
                "video_encoder": self.video_encoder_q,
                "predictor": self.predictor_q,
            }
        return {
            "image_encoder": self.image_encoder_snn,
            "spec_encoder": self.spec_encoder_snn,
            "video_encoder": self.video_encoder_snn,
            "predictor": self.predictor_snn,
        }

    def compute_macs_flops(self, mode="normal", include_bias=True, print_summary=True):
        if mode not in ("normal", "quantized"):
            raise ValueError(f"Unsupported mode for complexity calculation: {mode}")
        modules = self._module_map(mode)
        required = {
            "image_encoder": self.has_image_enc,
            "spec_encoder": self.has_spec_enc,
            "video_encoder": self.has_video_enc_cnn,
            "predictor": True,
        }
        breakdown = {}
        total_macs = total_flops = 0
        for name, model in modules.items():
            if not required[name]:
                breakdown[name] = {"enabled": False, "macs": 0, "flops": 0}
                continue
            if model is None:
                raise ValueError(f"{mode.title()} {name} not found.")
            macs, flops = self._estimate_model_complexity(model, include_bias)
            breakdown[name] = {"enabled": True, "macs": macs, "flops": flops}
            total_macs += macs
            total_flops += flops
        results = {
            "mode": mode,
            "include_bias": include_bias,
            "components": breakdown,
            "total": {"macs": total_macs, "flops": total_flops},
        }
        if print_summary:
            print(f"Complexity Summary ({mode}):")
            for name, values in breakdown.items():
                if values["enabled"]:
                    print(f'  {name}: MACs={values["macs"]:,}, FLOPs={values["flops"]:,}')
                else:
                    print(f"  {name}: disabled")
            print(f"  total: MACs={total_macs:,}, FLOPs={total_flops:,}")
        return results

    @staticmethod
    def _count_activity_values(outputs):
        if isinstance(outputs, (list, tuple)):
            counts = [ModularModel._count_activity_values(output) for output in outputs]
            return sum(item[0] for item in counts), sum(item[1] for item in counts)
        if isinstance(outputs, dict):
            return ModularModel._count_activity_values(list(outputs.values()))
        array = np.asarray(outputs)
        return int(np.count_nonzero(array)), int(array.size)

    @staticmethod
    def _safe_rate(non_zero, total):
        return float(non_zero) / float(total) if total else 0.0

    @staticmethod
    def _create_firing_probe(module):
        if not isinstance(module, tf_keras.Model):
            return ["output"], module
        layers = [layer for layer in module.layers if not isinstance(layer, tf_keras.layers.InputLayer)]
        if not layers:
            return [], None
        return [layer.name for layer in layers], tf_keras.Model(module.input, [layer.output for layer in layers])

    def _collect_module_inputs(self, model_inputs, mode):
        frames, spec = self._unpack_inputs(model_inputs)
        collected = {}
        video_features = self._encode_video_features(
            frames, training=False, run_mode=mode, module_inputs=collected
        )
        spec_features = self._encode_spec_features(
            spec, training=False, run_mode=mode, module_inputs=collected
        )
        collected["predictor"] = self._prepare_predictor_inputs(video_features, spec_features)
        if self.video_encoder is not None and not self.has_video_enc_cnn:
            collected["video_encoder_output"] = video_features
        return collected

    def compute_average_firing_rates(
        self,
        dataset,
        mode="quantized",
        max_batches=None,
        include_modules=None,
        generate_visualizations=False,
        visualization_dir=None,
        visualization_prefix="firing_rates",
        print_summary=True,
    ):
        if mode not in ("quantized", "snn"):
            raise ValueError('Use mode="quantized" or mode="snn" for firing rates.')
        modules = self._module_map(mode)
        enabled = {
            "image_encoder": self.has_image_enc,
            "spec_encoder": self.has_spec_enc,
            "video_encoder": self.video_encoder is not None,
            "predictor": True,
        }
        requested = set(include_modules or modules)
        unknown = requested.difference(modules)
        if unknown:
            raise ValueError(f"Unknown module names in include_modules: {sorted(unknown)}")

        probes = {}
        for name in requested:
            if not enabled[name]:
                continue
            module = modules[name]
            if name == "video_encoder" and not self.has_video_enc_cnn:
                probes[name] = (["flatten_output"], None)
            elif module is None:
                raise ValueError(f"Module {name} is not initialized for mode {mode}.")
            else:
                probes[name] = self._create_firing_probe(module)

        layer_counts = {name: {} for name in probes}
        batches_processed = 0
        for batch in dataset:
            model_inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
            module_inputs = self._collect_module_inputs(model_inputs, mode)
            for name, (layer_names, probe) in probes.items():
                if name == "video_encoder" and probe is None:
                    outputs = [module_inputs.get("video_encoder_output")]
                else:
                    inputs = module_inputs.get(name)
                    if inputs is None:
                        continue
                    outputs = probe(inputs, training=False) if isinstance(probe, tf_keras.Model) else probe.predict(np.asarray(inputs))
                    outputs = list(outputs) if isinstance(outputs, (tuple, list)) else [outputs]
                for layer_name, output in zip(layer_names, outputs):
                    non_zero, total = self._count_activity_values(output)
                    counts = layer_counts[name].setdefault(layer_name, [0, 0])
                    counts[0] += non_zero
                    counts[1] += total
            batches_processed += 1
            if max_batches is not None and batches_processed >= max_batches:
                break

        results = {
            "mode": mode,
            "batches_processed": batches_processed,
            "layer": {},
            "module": {},
            "model": {"non_zero": 0, "total": 0, "firing_rate": 0.0},
            "visualizations": [],
        }
        for name in modules:
            layers = layer_counts.get(name, {})
            results["layer"][name] = {
                layer_name: {
                    "non_zero": counts[0],
                    "total": counts[1],
                    "firing_rate": self._safe_rate(*counts),
                }
                for layer_name, counts in layers.items()
            }
            non_zero = sum(counts[0] for counts in layers.values())
            total = sum(counts[1] for counts in layers.values())
            results["module"][name] = {
                "enabled": name in probes,
                "non_zero": non_zero,
                "total": total,
                "firing_rate": self._safe_rate(non_zero, total),
            }
            results["model"]["non_zero"] += non_zero
            results["model"]["total"] += total
        results["model"]["firing_rate"] = self._safe_rate(
            results["model"]["non_zero"], results["model"]["total"]
        )

        if generate_visualizations:
            results["visualizations"] = self._generate_firing_rate_visualizations(
                results,
                visualization_dir or os.path.join(self.save_path or ".", "firing_rate_visualizations"),
                visualization_prefix,
            )
        if print_summary:
            print(f"Average Firing Rate Summary ({mode}) - batches: {batches_processed}")
            for name, values in results["module"].items():
                status = f'rate={values["firing_rate"]:.6f}' if values["enabled"] else "disabled"
                print(f"  {name}: {status}")
            print(f'  complete_model: rate={results["model"]["firing_rate"]:.6f}')
        return results

    @staticmethod
    def _generate_firing_rate_visualizations(results, output_dir, prefix):
        import matplotlib.pyplot as plt

        os.makedirs(output_dir, exist_ok=True)
        paths = []
        names = [name for name, values in results["module"].items() if values["enabled"]]
        if names:
            figure = plt.figure(figsize=(10, 5))
            plt.bar(names, [results["module"][name]["firing_rate"] for name in names])
            plt.ylim(0.0, 1.0)
            plt.ylabel("Average firing rate")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            path = os.path.join(output_dir, f"{prefix}_modules.png")
            figure.savefig(path, dpi=150)
            plt.close(figure)
            paths.append(path)
        return paths

    def summary(self):
        print("Model Summary:")
        components = (
            ("Image Encoder", self.image_encoder),
            ("Spec Encoder", self.spec_encoder),
            ("Video Encoder", self.video_encoder.encoder if self.has_video_enc_cnn else None),
            ("Predictor", self.predictor),
        )
        total_params = 0
        for name, model in components:
            print(f"{name}:")
            if model is None:
                print("disabled" if name != "Video Encoder" else "Flatten or disabled")
            else:
                model.summary()
                total_params += model.count_params()
        print(f"Total: {total_params / 1000:.2f}K")
        super().summary()

    @cnn2snn.set_akida_version(cnn2snn.AkidaVersion.v1)
    def quantize(self, samples=None):
        def relu_config(model):
            return {
                model.layers[-1].name: {
                    "output_quantizer": {
                        "bitwidth": 4,
                        "signed": False,
                        "axis": "per-tensor",
                        "buffer_bitwidth": 32,
                    }
                }
            }

        frame_dataset = spec_dataset = video_dataset = None
        if samples is not None:
            if self.has_image_enc:
                frame_dataset = samples.map(
                    lambda x, y: einops.rearrange(x[0], "b wn h w n -> (b wn n) h w 1")
                )
            if self.has_spec_enc:
                spec_dataset = samples.map(
                    lambda x, y: einops.rearrange(x[1], "b wn h w 1 -> (b wn) h w 1")
                )
            if self.has_video_enc_cnn:
                video_dataset = samples.map(lambda x, y: self._prepare_video_encoder_samples(x))

        if self.has_image_enc:
            self.image_encoder_q = quantize(
                self.image_encoder,
                qparams=self.enc_qparams,
                samples=frame_dataset,
                q_config=relu_config(self.image_encoder),
            )
        if self.has_spec_enc:
            self.spec_encoder_q = quantize(
                self.spec_encoder,
                qparams=self.enc_qparams,
                samples=spec_dataset,
                q_config=relu_config(self.spec_encoder),
            )
        if self.has_video_enc_cnn:
            if samples is None:
                self.video_encoder_q = cnn2snn.quantize(
                    self.video_encoder.encoder,
                    weight_quantization=4,
                    activ_quantization=4,
                    input_weight_quantization=4,
                )
            else:
                self.video_encoder_q = quantize(
                    self.video_encoder.encoder,
                    qparams=self.enc_qparams,
                    samples=video_dataset,
                    q_config=relu_config(self.video_encoder.encoder),
                )
            self.video_encoder.encoder_q = self.video_encoder_q
        self.predictor_q = cnn2snn.quantize(
            self.predictor,
            weight_quantization=4,
            activ_quantization=4,
            input_weight_quantization=4,
        )
        self._has_quantized_models = True
        for name in ("image_encoder", "spec_encoder", "video_encoder", "predictor"):
            model = getattr(self, f"{name}_q")
            if model is not None:
                model._name = f"{name}_q"

    @cnn2snn.set_akida_version(cnn2snn.AkidaVersion.v1)
    def load_quantized_model(self, checkpoint_folder):
        quantizeml_objects = {
            "QuantizedDense": QuantizedDense,
            "QuantizedConv2D": QuantizedConv2D,
            "QuantizedDepthwiseConv2D": QuantizedDepthwiseConv2D,
            "QuantizedSeparableConv2D": QuantizedSeparableConv2D,
        }
        cnn2snn_objects = {
            "QuantizedDense": CNN2SNN_QuantizedDense,
            "QuantizedConv2D": CNN2SNN_QuantizedConv2D,
            "QuantizedDepthwiseConv2D": CNN2SNN_QuantizedDepthwiseConv2D,
            "QuantizedSeparableConv2D": CNN2SNN_QuantizedSeparableConv2D,
            "QuantizedReLU": CNN2SNN_QuantizedReLU,
        }
        if self.has_image_enc:
            self.image_encoder_q = tf_keras.saving.load_model(
                os.path.join(checkpoint_folder, "image_encoder_q.keras"),
                custom_objects=quantizeml_objects,
            )
        if self.has_spec_enc:
            self.spec_encoder_q = tf_keras.saving.load_model(
                os.path.join(checkpoint_folder, "spec_encoder_q.keras"),
                custom_objects=quantizeml_objects,
            )
        if self.has_video_enc_cnn:
            self.video_encoder_q = tf_keras.saving.load_model(
                os.path.join(checkpoint_folder, "video_encoder_q.keras"),
                custom_objects=cnn2snn_objects,
            )
            self.video_encoder.encoder_q = self.video_encoder_q
        self.predictor_q = tf_keras.saving.load_model(
            os.path.join(checkpoint_folder, "predictor_q.keras"),
            custom_objects=cnn2snn_objects,
        )
        self._has_quantized_models = True
        self.set_mode("quantized")

    @cnn2snn.set_akida_version(cnn2snn.AkidaVersion.v1)
    def convert2snn(self):
        from utils.akida_component_units import convert_component_set
        if self.fusion_mode != 'concat':
            raise ValueError('Scale-correct SNN conversion supports concat fusion only; retain Keras for this fusion mode')
        components, self.snn_component_contract = convert_component_set({
            'image_encoder_q': self.image_encoder_q if self.has_image_enc else None,
            'spec_encoder_q': self.spec_encoder_q if self.has_spec_enc else None,
            'video_encoder_q': self.video_encoder_q if self.has_video_enc_cnn else None,
            'predictor_q': self.predictor_q})
        self.image_encoder_snn = components.get('image_encoder_q')
        self.spec_encoder_snn = components.get('spec_encoder_q')
        self.video_encoder_snn = components.get('video_encoder_q')
        if self.has_video_enc_cnn:
            self.video_encoder.encoder_snn = self.video_encoder_snn
        self.predictor_snn = components['predictor_q']
