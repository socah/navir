"""Experimental, parity-gated Akida host simulation for cached dataset windows.

This deliberately does not load existing .snn files: they may be stale relative
to the selected quantized Keras checkpoint. No checkpoint files are modified.
"""
import os
import time

import numpy as np
from utils.akida_component_units import encode_features, output_unit


class HostSNNRunner:
    backend = "akida_host_snn"
    parameter_count = None

    def __init__(self, checkpoint, recipe):
        import cnn2snn
        import tf_keras
        from models.word_predictor_multimodal import _custom_objects

        config = recipe.get("model", {})
        data = recipe.get("data_params", {})
        modules = config.get("module_params", {})
        if config.get("_target_", "").rsplit(".", 1)[-1] != "ModularModel":
            raise ValueError("Host-SNN evaluation requires a ModularModel recipe")
        if config.get("fusion_mode", "concat") != "concat" or data.get("concat_modalities", False):
            raise ValueError("Host-SNN evaluation supports separate inputs and concat fusion only")
        self.video = modules.get("image_enc") is not None
        self.audio = modules.get("spec_enc") is not None
        if (not (self.video or self.audio)
                or bool(data.get("use_video", self.video)) != self.video
                or bool(data.get("use_audio", self.audio)) != self.audio):
            raise ValueError("Recipe modality flags must match its quantized components")
        self.frames = int(data["video_window_size"])
        self.temporal = modules.get("video_enc", {}).get("type", "flatten") if self.video else "flatten"
        if self.temporal not in ("cnn", "flatten"):
            raise ValueError("Unsupported temporal encoder for host-SNN evaluation")
        names = (["image_encoder_q"] if self.video else []) + (["spec_encoder_q"] if self.audio else [])
        if self.video and self.temporal == "cnn":
            names += ["video_encoder_q"]
        names += ["predictor_q"]
        self.components = {}
        self.output_units = {}
        self.input_scales = {}
        self.model_size_bytes = 0
        # Always convert the exact saved components in memory, under AKD1000/v1.
        @cnn2snn.set_akida_version(cnn2snn.AkidaVersion.v1)
        def convert_components():
            loaded = {}
            for name in names:
                path = os.path.join(checkpoint, name + ".keras")
                kind = "quantizeml" if name in ("image_encoder_q", "spec_encoder_q") else "cnn2snn"
                loaded[name] = tf_keras.models.load_model(path, custom_objects=_custom_objects(kind), compile=False)
                self.model_size_bytes += os.path.getsize(path)
                if name != "predictor_q":
                    self.output_units[name] = self._output_units(loaded[name])
            if self.video and self.temporal == "cnn":
                self.input_scales["video_encoder_q"] = 1 / self.output_units["image_encoder_q"][0]
            sources = (["video_encoder_q" if self.temporal == "cnn" else "image_encoder_q"] if self.video else [])
            if self.audio:
                sources += ["spec_encoder_q"]
            steps = [self.output_units[name][0] for name in sources]
            if not all(np.isclose(step, steps[0], rtol=1e-6, atol=0) for step in steps):
                raise ValueError("Mixed encoder output scales cannot share one exact predictor spike scale; retain Keras")
            self.input_scales["predictor_q"] = 1 / steps[0]
            for name in names:
                scaling = self.input_scales.get(name)
                model = loaded[name]
                rescalings = [layer for layer in model.layers if isinstance(layer, tf_keras.layers.Rescaling)]
                if scaling and rescalings:
                    if len(rescalings) != 1 or model.layers.index(rescalings[0]) > 1:
                        raise ValueError("Unsupported internal rescaling in quantized component")
                    # z = scaling*x; fold y=a*x+b into y=(a/scaling)*z+b.
                    # cnn2snn derives its input scale from this first layer.
                    def clone(layer):
                        config = layer.get_config()
                        if isinstance(layer, tf_keras.layers.Rescaling):
                            config["scale"] = np.asarray(config["scale"]).item() / scaling
                        return type(layer).from_config(config)
                    converted_source = tf_keras.models.clone_model(model, clone_function=clone)
                    converted_source.set_weights(model.get_weights())
                    self.components[name] = cnn2snn.convert(converted_source)
                else:
                    self.components[name] = cnn2snn.convert(model, input_scaling=(scaling, 0) if scaling else None)
        convert_components()

    @staticmethod
    def _output_units(model):
        """Restore Keras activation units rather than chaining raw spike counts."""
        layers = [layer for layer in model.layers if type(layer).__name__ != "Dequantizer"]
        last = layers[-1]
        maximum = getattr(last, "max_value", getattr(last, "max_value_", None))
        return output_unit(model), float(maximum) if maximum is not None else None

    def _features(self, name, inputs):
        scale = self.input_scales.get(name)
        values = encode_features(inputs, 1 / scale) if scale else inputs
        raw = np.asarray(self.components[name].forward(self._uint8(values)))
        step, maximum = self.output_units[name]
        values = raw.astype(np.float32) * step
        return np.minimum(values, maximum) if maximum is not None else values

    @staticmethod
    def _uint8(value):
        value = np.asarray(value)
        if not np.all(np.isfinite(value)) or np.any(value < 0) or np.any(value > 255):
            raise ValueError("Host-SNN component input is outside finite uint8 range")
        # Matches the deployed component path; parity gate detects any loss from
        # fractional values or incompatible inter-component scaling.
        return value.astype(np.uint8)

    def predict(self, inputs):
        if not isinstance(inputs, (tuple, list)) or len(inputs) != 2:
            raise ValueError("Host-SNN requires separate (video, audio) inputs")
        video, audio = map(np.asarray, inputs)
        active = [value for value, enabled in ((video, self.video), (audio, self.audio)) if enabled]
        if any(value.ndim != 5 for value in active):
            raise ValueError("Expected [batch, windows, height, width, channels] inputs")
        batch, windows = active[0].shape[:2]
        if not batch or not windows or any(value.shape[:2] != (batch, windows) for value in active):
            raise ValueError("Active modalities must have matching nonempty batch/window axes")
        features = []
        if self.video:
            if video.shape[-1] != self.frames:
                raise ValueError("Video frame count differs from the recipe")
            # Preserve ModularModel's (batch, window, frame) flattening order.
            frames = video.transpose(0, 1, 4, 2, 3).reshape(-1, *video.shape[2:4], 1)
            encoded = self._features("image_encoder_q", frames)
            encoded = encoded.reshape(batch * windows, self.frames, -1)
            if self.temporal == "cnn":
                encoded = self._features("video_encoder_q", encoded[:, :, None, :])
            features.append(np.asarray(encoded).reshape(batch * windows, -1))
        if self.audio:
            if audio.shape[-1] != 1:
                raise ValueError("Audio input must have one channel")
            spec = audio.reshape(-1, *audio.shape[2:])
            encoded = self._features("spec_encoder_q", spec)
            features.append(np.asarray(encoded).reshape(batch * windows, -1))
        fused = np.concatenate(features, axis=-1) if len(features) > 1 else features[0]
        # forward() returns integer potentials, NOT Keras-equivalent CTC logits.
        # predict() restores the converter's output scale/shift for the linear head.
        spikes = encode_features(fused, 1 / self.input_scales["predictor_q"])
        logits = self.components["predictor_q"].predict(self._uint8(spikes))
        return np.asarray(logits).reshape(batch, windows, -1)


class GuardedQuantizedRunner:
    """Compare identical inputs before using host simulation; never assume parity."""
    def __init__(self, reference, host_factory, policy="auto", samples=8, rtol=1e-3, atol=1e-3):
        if policy not in ("auto", "host-snn") or samples < 1:
            raise ValueError("Choose auto/host-snn and a positive backend-check sample count")
        self.reference = reference
        self.policy, self.samples, self.rtol, self.atol = policy, samples, rtol, atol
        self.backend = reference.backend
        self.model_size_bytes = reference.model_size_bytes
        self.decoder_check = None
        self.host = None
        self.checked = 0
        self.compared = 0
        self.matched_tokens = self.total_tokens = 0
        self.decoded_agreement = None
        self.failed = None
        self.selected = None
        self.reference_seconds = self.host_seconds = 0.0
        self.max_absolute_error = None
        started = time.perf_counter()
        try:
            self.host = host_factory()
        except Exception as error:
            self._fail(f"Host conversion failed: {type(error).__name__}: {error}")
        self.conversion_seconds = time.perf_counter() - started

    def _fail(self, reason):
        self.failed = reason
        self.selected = self.reference
        if self.policy == "host-snn":
            raise ValueError(reason)
        print(f"Host-SNN not selected; using quantized Keras: {reason}")

    def predict(self, inputs):
        if self.selected is not None:
            return self.selected.predict(inputs)
        # Warm up on the same first input. Repeating the host call also checks
        # that one sample has not accumulated hidden recurrent state.
        try:
            if self.checked == 0:
                self.reference.predict(inputs)
                warmup = np.asarray(self.host.predict(inputs)).copy()
            started = time.perf_counter()
            expected = np.asarray(self.reference.predict(inputs))
            self.reference_seconds += time.perf_counter() - started
            started = time.perf_counter()
            actual = np.asarray(self.host.predict(inputs))
            self.host_seconds += time.perf_counter() - started
            if actual.ndim == 3 and expected.ndim == 2:
                expected = expected.reshape(actual.shape)
            if actual.shape == expected.shape and np.all(np.isfinite(actual)):
                self.compared += 1
                self.max_absolute_error = max(self.max_absolute_error or 0, float(np.max(np.abs(expected - actual))))
                self.matched_tokens += int(np.count_nonzero(actual.argmax(-1) == expected.argmax(-1)))
                self.total_tokens += expected.argmax(-1).size
                if self.decoder_check is not None:
                    agree = self.decoder_check(expected, actual)
                    self.decoded_agreement = agree if self.decoded_agreement is None else self.decoded_agreement and agree
            if (actual.shape != expected.shape or not np.all(np.isfinite(actual))
                    or not np.allclose(actual, expected, rtol=self.rtol, atol=self.atol)):
                self._fail("Logit shape/numerical parity failed on the check subset")
            elif self.checked == 0 and not np.array_equal(warmup, actual):
                self._fail("Repeated host inference is not deterministic/stateless")
            elif not np.array_equal(actual.argmax(-1), expected.argmax(-1)):
                self._fail("Token argmax parity failed")
            elif self.decoded_agreement is False:
                self._fail("Decoded prediction parity failed")
            else:
                self.checked += 1
        except Exception as error:
            if self.policy == "host-snn":
                raise
            self._fail(f"Host check failed: {type(error).__name__}: {error}")
            return self.reference.predict(inputs)
        if self.failed:
            return expected
        if self.checked >= self.samples:
            faster = self.host_seconds < self.reference_seconds
            self.selected = self.host if self.policy == "host-snn" or faster else self.reference
            self.backend = self.selected.backend
            print(f"Quantized backend selected: {self.backend}; subset parity passed, forward speedup={self.reference_seconds / max(self.host_seconds, 1e-12):.3f}x")
        # Prefix checks use the reference outputs. This is numerically matched,
        # but provenance explicitly distinguishes a validated auto policy.
        return expected

    @property
    def parameter_count(self):
        return self.reference.parameter_count

    @property
    def validation_report(self):
        return {"policy": self.policy, "selected_backend": self.backend,
                "scope": "deterministic evaluation prefix; not full-dataset parity or hardware timing",
                "prefix_outputs": "quantized Keras during checks; selected backend for later samples",
                "conversion_source": "fresh conversion from selected *_q.keras components; existing .snn files ignored",
                "required_samples": self.samples, "checked_samples": self.checked,
                "compared_samples": self.compared,
                "parity_passed": self.failed is None and self.checked >= self.samples,
                "failure": self.failed, "rtol": self.rtol, "atol": self.atol,
                "max_absolute_logit_error": self.max_absolute_error,
                "token_argmax_agreement": self.matched_tokens / self.total_tokens if self.total_tokens else None,
                "decoded_prediction_agreement": self.decoded_agreement,
                "reference_forward_seconds": self.reference_seconds, "host_forward_seconds": self.host_seconds,
                "forward_speedup": self.reference_seconds / self.host_seconds if self.host_seconds else None,
                "conversion_seconds": self.conversion_seconds,
                "timing_note": "Subset forward-only comparison after warmup; full evaluation wall time includes checks/conversion separately"}
