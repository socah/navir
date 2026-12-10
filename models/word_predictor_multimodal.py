import os

import akida
import einops
import numpy as np
import tensorflow as tf
import tf_keras
from cnn2snn import AkidaVersion, set_akida_version
from utils.akida_component_units import RealUnitSNN, convert_component_set


def _custom_objects(kind):
    """Import serialization-only layer classes only when loading Keras artifacts."""
    if kind == "quantizeml":
        from quantizeml.layers import (
            QuantizedConv2D,
            QuantizedDense,
            QuantizedDepthwiseConv2D,
            QuantizedSeparableConv2D,
        )

        return {
            "QuantizedDense": QuantizedDense,
            "QuantizedConv2D": QuantizedConv2D,
            "QuantizedDepthwiseConv2D": QuantizedDepthwiseConv2D,
            "QuantizedSeparableConv2D": QuantizedSeparableConv2D,
        }

    from cnn2snn.quantization_layers import (
        QuantizedConv2D,
        QuantizedDense,
        QuantizedDepthwiseConv2D,
        QuantizedReLU,
        QuantizedSeparableConv2D,
    )

    return {
        "QuantizedDense": QuantizedDense,
        "QuantizedConv2D": QuantizedConv2D,
        "QuantizedDepthwiseConv2D": QuantizedDepthwiseConv2D,
        "QuantizedSeparableConv2D": QuantizedSeparableConv2D,
        "QuantizedReLU": QuantizedReLU,
    }


class WordPredictorMMModel:
    """Deployed NAVIR pipeline: frames -> image -> video encoder, spectrogram -> spec encoder, then head.

    `execution_mode='akida'` maps each component to the AKD1000 and `'cpu'` with the legacy backend
    runs the same converted components in the Akida software runtime. Each component is a separate
    Akida model, and features pass between them through the host in real units
    (see utils/akida_component_units.py). AV predictors remain Keras QAT models on the CPU.
    """
    @set_akida_version(AkidaVersion.v1)
    def __init__(
        self,
        model_path,
        image_enc_dev,
        spec_enc_dev,
        predictor_dev,
        video_enc_dev=None,
        execution_mode="akida",
        tf_device=None,
        cpu_backend="legacy",
    ):
        if execution_mode not in {"akida", "cpu", "gpu"}:
            raise ValueError(
                f"Unsupported execution_mode={execution_mode}. Expected one of: akida, cpu, gpu"
            )
        if cpu_backend not in {"legacy", "keras"}:
            raise ValueError(
                f"Unsupported cpu_backend={cpu_backend}. Expected one of: legacy, keras"
            )

        self.execution_mode = execution_mode
        self.cpu_backend = cpu_backend
        if tf_device is not None:
            self.tf_device = tf_device
        else:
            self.tf_device = "/GPU:0" if execution_mode == "gpu" else "/CPU:0"
        self._prefer_snn_cpu_backend = (
            execution_mode == "cpu" and cpu_backend == "legacy"
        )

        if execution_mode == "gpu":
            if not tf.config.list_physical_devices("GPU"):
                raise RuntimeError(
                    "GPU mode requested but no TensorFlow GPU device was detected."
                )
            print(f"Using TensorFlow device for inference: {self.tf_device}")

        self.predictor = self._load_component(
            model_path, "predictor", "predictor_q", "cnn2snn", required=True
        )
        self.image_encoder = self._load_component(
            model_path, "image encoder", "image_encoder_q", "quantizeml"
        )
        self.video_encoder = self._load_component(
            model_path, "video encoder", "video_encoder_q", "cnn2snn"
        )
        self.spec_encoder = self._load_component(
            model_path, "spec encoder", "spec_encoder_q", "quantizeml"
        )

        self.component_contract = {'abi': 'real_features_scaled_logits_v1', 'head_runtime': 'keras_qat'}
        if self.execution_mode == 'akida' or self._prefer_snn_cpu_backend:
            components, self.component_contract = convert_component_set({
                'image_encoder_q': self.image_encoder, 'spec_encoder_q': self.spec_encoder,
                'video_encoder_q': self.video_encoder, 'predictor_q': self.predictor})
            self.image_encoder = components.get('image_encoder_q')
            self.spec_encoder = components.get('spec_encoder_q')
            self.video_encoder = components.get('video_encoder_q')
            self.predictor = components['predictor_q']

        total_number_of_sequences = 0
        total_number_of_sequences += self._map_component(
            self.predictor, predictor_dev, "predictor"
        )
        total_number_of_sequences += self._map_component(
            self.image_encoder, image_enc_dev, "image encoder"
        )
        total_number_of_sequences += self._map_component(
            self.video_encoder, video_enc_dev, "video encoder"
        )
        total_number_of_sequences += self._map_component(
            self.spec_encoder, spec_enc_dev, "spec encoder"
        )

        if self.image_encoder is None and self.spec_encoder is None:
            raise FileNotFoundError(
                "Neither image nor spec encoder was found. At least one encoder is required."
            )

        print(
            "Total number of sequences across all loaded models: "
            f"{total_number_of_sequences}"
        )

    def _load_component(
        self,
        model_path,
        label,
        artifact_name,
        custom_object_kind,
        required=False,
    ):
        snn_path = os.path.join(model_path, f"{artifact_name}.snn")
        keras_path = os.path.join(model_path, f"{artifact_name}.keras")
        if os.path.exists(keras_path):
            print(f"Loading {artifact_name}...")
            model = tf_keras.models.load_model(
                keras_path, custom_objects=_custom_objects(custom_object_kind), compile=False
            )
            return model

        if os.path.exists(snn_path):
            raise ValueError(f'{artifact_name}.snn has no established component-unit contract. '
                             'Supply its matching quantized .keras source, or use an explicit '
                             'validated mapping_repair.json bundle with RepairedAkidaRuntime. '
                             'Refusing an ambiguous raw-code fallback.')

        if required:
            raise FileNotFoundError(
                f"{artifact_name}.keras or {artifact_name}.snn was not found."
            )

        if artifact_name == "video_encoder_q":
            print("Video encoder not found, using flatten mode for temporal features.")
        elif artifact_name == "image_encoder_q":
            print("Image encoder not found, image modality will be disabled.")
        else:
            print("Spec encoder not found, spectrogram modality will be disabled.")
        return None

    def _map_component(self, model, device, label):
        if model is None or self.execution_mode != "akida":
            return 0
        if isinstance(model, tf_keras.Model):
            print(f'{label} remains Keras in real units (hybrid execution); no device mapping.')
            return 0
        if device is None:
            print(f"No device specified for {label}, skipping mapping.")
            return 0

        print(f"Mapping {label} to device")
        model.map(device)
        print("Mapping done.")
        print(f"{label.upper()} SUMMARY:")
        model.summary()
        sequence_count = len(model.sequences)
        print(f"{label.upper()} SEQUENCES:", sequence_count)
        return sequence_count

    def predict(self, spectrogram, video_frames):
        video = None
        if self.image_encoder is not None:
            if video_frames is None:
                raise ValueError(
                    "video_frames is required when image encoder is available."
                )
            video = tf.convert_to_tensor(video_frames)
            video = tf.image.rgb_to_grayscale(video)
            video = tf.squeeze(video, axis=-1)
            video = tf.cast(video, tf.float32)
            video = einops.rearrange(video, "n h w -> h w n")

        spectrogram_prepared = None
        if self.spec_encoder is not None:
            if spectrogram is None:
                raise ValueError("spectrogram is required when spec encoder is available.")
            spec_time_len = tf.shape(spectrogram)[0]
            start = (spec_time_len - 64) // 2
            spectrogram_prepared = spectrogram[start : start + 64]
            spectrogram_prepared = (spectrogram_prepared + 80.0) * (255 / 80.0)
            spectrogram_prepared = tf.clip_by_value(spectrogram_prepared, 0.0, 255.0)

            pad_top = (112 - tf.shape(spectrogram_prepared)[0]) // 2
            pad_bottom = 112 - tf.shape(spectrogram_prepared)[0] - pad_top
            spectrogram_prepared = tf.pad(
                spectrogram_prepared, [[pad_top, pad_bottom], [0, 0]], mode="CONSTANT"
            )
            spectrogram_prepared = tf.cast(spectrogram_prepared, tf.float32)
            spectrogram_prepared = tf.expand_dims(spectrogram_prepared, axis=-1)

        return self.predict_preprocessed(video, spectrogram_prepared)

    def _run_model(self, model, model_input):
        if isinstance(model, tf_keras.Model):
            with tf.device(self.tf_device):
                return model(model_input, training=False)
        if isinstance(model, RealUnitSNN):
            return model.predict(model_input)
        raise TypeError('Uncontracted component: cannot infer feature units or predictor output scaling')

    @staticmethod
    def _flatten_features(features):
        return np.asarray(features).reshape(-1)

    def predict_preprocessed(self, frames, spec):
        feature_list = []

        if self.image_encoder is not None:
            if frames is None:
                raise ValueError("frames must be provided when image encoder is available.")
            frames_in = np.asarray(
                einops.rearrange(frames, "h w n -> n h w 1"), dtype=np.float32
            )
            image_feats = self._run_model(self.image_encoder, frames_in)

            if self.video_encoder is not None:
                image_array = np.asarray(image_feats)
                video_in = image_array.reshape(
                    1, image_array.shape[0], 1, -1
                )
                source_shape = (self.video_encoder.source_input_shape if isinstance(self.video_encoder, RealUnitSNN)
                                else self.video_encoder.input_shape)
                spatial = tuple(source_shape[1:3])
                if spatial[0] == 1 and spatial[1] in (None, image_array.shape[0]):
                    video_in = video_in.swapaxes(1, 2).copy()
                elif spatial[0] not in (None, image_array.shape[0]) or spatial[1] != 1:
                    raise ValueError('Video frame count/layout differs from the temporal component input contract')
                video_feats = self._run_model(self.video_encoder, video_in)
                feature_list.append(self._flatten_features(video_feats))
            else:
                feature_list.append(self._flatten_features(image_feats))

        if self.spec_encoder is not None:
            if spec is None:
                raise ValueError("spec must be provided when spec encoder is available.")
            spec_in = np.asarray(
                einops.rearrange(spec, "h w 1 -> 1 h w 1"), dtype=np.float32
            )
            spec_feats = self._run_model(self.spec_encoder, spec_in)
            feature_list.append(self._flatten_features(spec_feats))

        if not feature_list:
            raise ValueError(
                "No modality features were produced. Ensure at least one encoder and its input are provided."
            )

        concat_feats = (
            feature_list[0]
            if len(feature_list) == 1
            else np.concatenate(feature_list, axis=-1)
        )
        return self._run_model(self.predictor, np.expand_dims(concat_feats, axis=0))

    def predict_preprocessed_batch(self, frames, spec):
        """Run all of a sentence's windows through each component in one call per component.

        frames is (windows, h, w, n) and spec is (windows, h, w, 1). Each window gets the same
        computation as predict_preprocessed, but a component that needs its program loaded on
        the chip loads it once per sentence rather than once per window.
        """
        feature_list = []
        windows = None
        if self.image_encoder is not None:
            if frames is None:
                raise ValueError("frames must be provided when image encoder is available.")
            frames = np.asarray(frames, dtype=np.float32)
            windows, height, width, count = frames.shape
            frames_in = np.moveaxis(frames, -1, 1).reshape(windows * count, height, width, 1)
            image_array = np.asarray(self._run_model(self.image_encoder, frames_in)).reshape(windows, count, -1)
            if self.video_encoder is not None:
                video_in = image_array.reshape(windows, count, 1, -1)
                source_shape = (self.video_encoder.source_input_shape if isinstance(self.video_encoder, RealUnitSNN)
                                else self.video_encoder.input_shape)
                spatial = tuple(source_shape[1:3])
                if spatial[0] == 1 and spatial[1] in (None, count):
                    video_in = video_in.swapaxes(1, 2).copy()
                elif spatial[0] not in (None, count) or spatial[1] != 1:
                    raise ValueError('Video frame count/layout differs from the temporal component input contract')
                feature_list.append(np.asarray(self._run_model(self.video_encoder, video_in)).reshape(windows, -1))
            else:
                feature_list.append(image_array.reshape(windows, -1))
        if self.spec_encoder is not None:
            if spec is None:
                raise ValueError("spec must be provided when spec encoder is available.")
            spec_in = np.asarray(spec, dtype=np.float32)
            windows = spec_in.shape[0]
            feature_list.append(np.asarray(self._run_model(self.spec_encoder, spec_in)).reshape(windows, -1))
        if not feature_list:
            raise ValueError(
                "No modality features were produced. Ensure at least one encoder and its input are provided."
            )
        return self._run_model(self.predictor, np.concatenate(feature_list, axis=-1))
