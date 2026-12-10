"""Keras, ModularModel, TFLite and parity-gated Akida host inference adapters."""

import os
import threading
import warnings

import numpy as np
import tensorflow as tf
import tf_keras

import models.efficient_avsr  # noqa: F401 - registers serializable model classes
import models.modular_model  # noqa: F401 - registers ModularModel


_GRAPH_OPTIMIZER_LOCK = threading.RLock()


class QuantizedGraphForward:
    """Parity-gated graph execution; never leave optimizer options changed.

    TensorFlow optimizer options are process-global, so serialize our scoped
    changes. Evaluation runners must not be used concurrently with training.
    """

    def __init__(self, model, check_samples=8):
        self.model = model
        self.check_samples = check_samples
        self.function = None
        self.checked = 0
        self.failure = None

    @property
    def report(self):
        return {"mode": "eager_fallback" if self.failure else
                "graph_no_meta_optimizer" if self.checked >= self.check_samples else "parity_check",
                "checked_batches": self.checked, "required_batches": self.check_samples,
                "exact_logit_parity": self.checked >= self.check_samples and self.failure is None,
                "fallback_reason": self.failure}

    @staticmethod
    def _signature(value):
        shape = value.shape.as_list()
        # Modular input axes: batch, windows, then fixed feature dimensions.
        if shape:
            shape[0] = None
        if len(shape) > 2:
            shape[1] = None
        return tf.TensorSpec(shape, value.dtype)

    def __call__(self, inputs):
        if self.failure:
            return self.model(inputs, training=False)
        values = tf.nest.map_structure(tf.convert_to_tensor, inputs)
        reference = None
        if self.checked < self.check_samples:
            reference = self.model(inputs, training=False)
        try:
            with _GRAPH_OPTIMIZER_LOCK:
                options = tf.config.optimizer.get_experimental_options()
                try:
                    tf.config.optimizer.set_experimental_options({**options, "disable_meta_optimizer": True})
                    if self.function is None:
                        self.function = tf.function(
                            lambda x: self.model(x, training=False),
                            input_signature=[tf.nest.map_structure(self._signature, values)],
                            jit_compile=False,
                        )
                    output = self.function(values)
                finally:
                    tf.config.optimizer.set_experimental_options(options)
            if reference is not None:
                if not np.array_equal(np.asarray(reference), np.asarray(output)):
                    raise ValueError("Graph/eager logits are not exactly equal")
                self.checked += 1
                return reference
            return output
        except Exception as exc:
            self.failure = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"Quantized graph inference disabled; using eager: {self.failure}", RuntimeWarning)
            return reference if reference is not None else self.model(inputs, training=False)


def checkpoint_model_path(path):
    path = os.path.join(path, "model.keras") if os.path.isdir(path) else path
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


class KerasRunner:
    backend = "keras_fp32"
    precision = "fp32"

    def __init__(self, checkpoint, model=None, backend=None, model_paths=None, quantized_graph=False):
        self.model_path = checkpoint_model_path(checkpoint)
        self.model = (
            model if model is not None
            else tf_keras.saving.load_model(self.model_path, compile=False)
        )
        self.backend = backend or self.backend
        self._model_paths = model_paths or [self.model_path]
        self._graph_forward = QuantizedGraphForward(self.model) if quantized_graph else None

    @property
    def execution_report(self):
        return self._graph_forward.report if self._graph_forward else {"mode": "eager"}

    def predict(self, inputs):
        output = (self._graph_forward(inputs) if self._graph_forward else
                  self.model(inputs, training=False))
        return output.numpy() if hasattr(output, "numpy") else np.asarray(output)

    @property
    def model_size_bytes(self):
        return sum(os.path.getsize(path) for path in self._model_paths)

    @property
    def parameter_count(self):
        return self.model.count_params()


def audit_tflite_precision(interpreter, io_precision):
    """Inspect native graph tensors, rather than inferring precision from I/O."""
    details = {tensor["index"]: tensor for tensor in interpreter.get_tensor_details()}
    floating = []
    for op in interpreter._get_ops_details():
        indices = [int(index) for index in (*op["inputs"], *op["outputs"])
                   if int(index) in details and details[int(index)]["dtype"] == np.float32]
        if indices and op["op_name"] != "DELEGATE":
            floating.append({"operator": op["op_name"], "float_tensor_indices": indices})
    return {"io_precision": io_precision,
            "internal_precision": "mixed_float_integer" if io_precision == "int8" and floating else io_precision,
            "floating_point_operators": floating}


class TFLiteRunner:
    def __init__(self, model_path, num_threads=1):
        self.model_path = model_path
        self.interpreter = tf.lite.Interpreter(model_path=model_path, num_threads=num_threads)
        self.interpreter.allocate_tensors()
        all_details = self.interpreter.get_input_details() + self.interpreter.get_output_details()
        dtypes = {detail["dtype"] for detail in all_details}
        self.precision = "int8" if dtypes.issubset({np.int8, np.uint8}) else "fp32" if dtypes == {np.float32} else "mixed"
        self.backend = f"tflite_{self.precision}"

    @property
    def precision_audit(self):
        """INT8 I/O does not establish integer-only internal execution."""
        return audit_tflite_precision(self.interpreter, self.precision)

    @staticmethod
    def _numpy(value):
        return value.numpy() if hasattr(value, "numpy") else np.asarray(value)

    @staticmethod
    def _quantize(value, detail):
        value = np.asarray(value)
        if detail["dtype"] in (np.int8, np.uint8):
            scale, zero_point = detail["quantization"]
            if scale == 0:
                raise ValueError(f"Invalid quantization scale for {detail['name']}")
            bounds = np.iinfo(detail["dtype"])
            value = np.clip(np.round(value / scale + zero_point), bounds.min, bounds.max)
        return value.astype(detail["dtype"], copy=False)

    @staticmethod
    def _dequantize(value, detail):
        if detail["dtype"] in (np.int8, np.uint8):
            scale, zero_point = detail["quantization"]
            return (value.astype(np.float32) - zero_point) * scale
        return value

    def _ordered_inputs(self, inputs, details):
        values = {"video": self._numpy(inputs[0]), "audio": self._numpy(inputs[1])}
        ordered = []
        for detail in details:
            matches = [key for key in values if key in detail["name"].lower()]
            if len(matches) != 1:
                raise ValueError(
                    f"Cannot map TFLite input {detail['name']!r}; re-export with scripts/deployment/export_tflite.py"
                )
            ordered.append((detail, values[matches[0]]))
        return ordered

    def predict(self, inputs):
        details = self.interpreter.get_input_details()
        ordered = self._ordered_inputs(inputs, details)
        resized = False
        for detail, value in ordered:
            if tuple(detail["shape"]) != tuple(value.shape):
                self.interpreter.resize_tensor_input(detail["index"], value.shape, strict=False)
                resized = True
        if resized:
            self.interpreter.allocate_tensors()
            details = self.interpreter.get_input_details()
            ordered = self._ordered_inputs(inputs, details)
        for detail, value in ordered:
            self.interpreter.set_tensor(detail["index"], self._quantize(value, detail))
        self.interpreter.invoke()
        detail = self.interpreter.get_output_details()[0]
        return self._dequantize(self.interpreter.get_tensor(detail["index"]), detail)

    @property
    def model_size_bytes(self):
        return os.path.getsize(self.model_path)

    @property
    def parameter_count(self):
        return None


def is_modular_recipe(recipe):
    target = recipe.get("model", {}).get("_target_", "") if recipe else ""
    return target.rsplit(".", 1)[-1] == "ModularModel"


def _reconstruct_modular_runner(checkpoint, recipe, vocab_size, use_quantized_model, quantized_graph=False):
    import hydra

    if vocab_size is None:
        raise ValueError("vocab_size is required to reconstruct a ModularModel")
    if use_quantized_model:
        if not os.path.isdir(checkpoint):
            raise ValueError("--use-quantized-model requires a checkpoint directory")
        model = hydra.utils.instantiate(
            recipe["model"],
            vocab_size=vocab_size,
            n_frames=recipe["data_params"]["video_window_size"],
            _recursive_=False,
        )
        model_paths = [
            os.path.join(checkpoint, filename)
            for filename in os.listdir(checkpoint)
            if filename.endswith("_q.keras")
        ]
        if not model_paths:
            raise FileNotFoundError(f"No *_q.keras artifacts found in {checkpoint}")
        model.load_quantized_model(checkpoint)
        return KerasRunner(
            checkpoint, model=model, backend="keras_modular_qat", model_paths=model_paths,
            quantized_graph=quantized_graph,
        )

    model_path = checkpoint_model_path(checkpoint)
    model = tf_keras.saving.load_model(model_path, compile=False)
    return KerasRunner(
        checkpoint, model=model, backend="keras_modular_fp32", model_paths=[model_path]
    )


def create_runner(
    checkpoint=None,
    tflite_model=None,
    num_threads=1,
    recipe=None,
    vocab_size=None,
    use_quantized_model=False,
    quantized_backend="keras",
    backend_check_samples=8,
    quantized_graph=True,
):
    if quantized_backend not in ("keras", "auto", "host-snn"):
        raise ValueError("Unsupported quantized backend")
    if quantized_backend != "keras" and not use_quantized_model:
        raise ValueError("Host-SNN backend selection requires --use-quantized-model")
    if bool(checkpoint) == bool(tflite_model):
        raise ValueError("Specify exactly one of checkpoint or tflite_model")
    if tflite_model:
        if use_quantized_model:
            raise ValueError("--use-quantized-model applies only to ModularModel checkpoints")
        return TFLiteRunner(tflite_model, num_threads)
    if use_quantized_model and not is_modular_recipe(recipe):
        raise ValueError("--use-quantized-model requires a ModularModel recipe")
    if is_modular_recipe(recipe) and vocab_size is not None:
        reference = _reconstruct_modular_runner(
            checkpoint, recipe, vocab_size, use_quantized_model,
            quantized_graph=use_quantized_model and quantized_backend == "keras" and quantized_graph,
        )
        if quantized_backend != "keras":
            from utils.akida_evaluation import HostSNNRunner, GuardedQuantizedRunner
            return GuardedQuantizedRunner(reference, lambda: HostSNNRunner(checkpoint, recipe),
                                          quantized_backend, backend_check_samples)
        return reference
    return KerasRunner(checkpoint)


def configure_runtime_threads(num_threads):
    if num_threads <= 0:
        raise ValueError("num_threads must be positive")
    # Call before creating tensors/models in a fresh benchmark process.
    tf.config.threading.set_intra_op_parallelism_threads(num_threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    return {"intra_op": tf.config.threading.get_intra_op_parallelism_threads(),
            "inter_op": tf.config.threading.get_inter_op_parallelism_threads()}


class ComponentRunner:
    """The same modular one-window forward path as the deployed live demo."""
    parameter_count = None

    def __init__(self, checkpoint, mode="cpu", cpu_backend="legacy", device_index=0):
        import akida
        from models.word_predictor_multimodal import WordPredictorMMModel
        device = None
        if mode == "akida":
            devices = akida.devices()
            if not 0 <= device_index < len(devices):
                raise ValueError("Requested Akida device is unavailable")
            device = devices[device_index]
        self.model = WordPredictorMMModel(
            checkpoint, image_enc_dev=device, spec_enc_dev=device,
            video_enc_dev=device, predictor_dev=device,
            execution_mode=mode, cpu_backend=cpu_backend,
        )
        self.backend = f"component_{mode}_{cpu_backend}" if mode == "cpu" else f"component_{mode}"
        self.component_contract = self.model.component_contract
        if self.component_contract['head_runtime'] == 'keras_qat' and (mode == 'akida' or (mode == 'cpu' and cpu_backend == 'legacy')):
            self.backend += '_hybrid_keras_head'
        self.backend += '_real_units_v1'
        self.precision_audit = {'component_unit_contract': self.component_contract,
                                'note': 'Scale-correct ABI does not assert Keras/SNN logit equivalence or hardware reliability.'}
        self.model_size_bytes = sum(os.path.getsize(os.path.join(checkpoint, name)) for name in os.listdir(checkpoint)
                                    if name.endswith(("_q.keras", ".snn")))

    def predict(self, inputs):
        if not isinstance(inputs, (tuple, list)):
            raise ValueError("Component runner requires non-concatenated dataset inputs")
        video, audio = [np.asarray(value) for value in inputs]
        if (video.ndim > 2 and video.shape[1] != 1) or (audio.ndim > 2 and audio.shape[1] != 1):
            raise ValueError("Component runner accepts exactly one window; use --measurement-scope window")
        frames = video[0, 0] if video.ndim > 2 else None
        spec = audio[0, 0] if audio.ndim > 2 else None
        return np.asarray(self.model.predict_preprocessed(frames, spec))

    COMPONENTS = {'image': 'image_encoder', 'video': 'video_encoder', 'spec': 'spec_encoder', 'head': 'predictor'}

    def component(self, name):
        component = getattr(self.model, self.COMPONENTS[name])
        if component is None:
            raise ValueError(f"This model has no {name} component")
        return component

    def component_inputs(self, name, window_inputs):
        """The exact input each window passes to one component in the deployed per-window forward."""
        component = self.component(name)
        captured, original = [], component.predict

        def capture(values):
            captured.append(np.array(values))
            return original(values)
        component.predict = capture
        try:
            for inputs in window_inputs:
                self.predict(inputs)
        finally:
            component.predict = original
        if len(captured) != len(window_inputs):
            raise ValueError(f"Expected one {name} call per window")
        return captured

    def predict_sentence(self, inputs):
        """All windows of one sentence, one call per component. Logits are (windows, classes)."""
        if not isinstance(inputs, (tuple, list)):
            raise ValueError("Component runner requires non-concatenated dataset inputs")
        video, audio = [np.asarray(value) for value in inputs]
        frames = video[0] if video.ndim > 2 else None
        spec = audio[0] if audio.ndim > 2 else None
        return np.asarray(self.model.predict_preprocessed_batch(frames, spec))
