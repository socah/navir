"""Export float EfficientAVSR/ModularModel inference to FP32 or INT8-I/O TFLite."""

import argparse
import json
import os
import shutil
import sys

import numpy as np
import tensorflow as tf
import tf_keras

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT)

from dataset.dataset_sentence import SentenceDataset
from utils import general_utils
from utils.inference_backends import checkpoint_model_path, audit_tflite_precision


def resolve_recipe(checkpoint, recipe=None):
    if recipe:
        return os.path.abspath(recipe)
    metadata_path = checkpoint + ".json"
    if os.path.isfile(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
            metadata_recipe = json.load(metadata_file).get("recipe")
        if metadata_recipe:
            if not os.path.isabs(metadata_recipe):
                metadata_recipe = os.path.join(os.path.dirname(metadata_path), metadata_recipe)
            if os.path.isfile(metadata_recipe):
                return os.path.abspath(metadata_recipe)
    base = checkpoint if os.path.isdir(checkpoint) else os.path.dirname(checkpoint)
    candidate = os.path.abspath(os.path.join(base, "..", "..", "recipe.yaml"))
    if not os.path.isfile(candidate):
        raise ValueError("Recipe could not be inferred; pass --recipe")
    return candidate


def tensor_spec(tensor, name):
    shape = tensor.shape.as_list()
    shape[0] = None
    if len(shape) > 1:
        shape[1] = None
    return tf.TensorSpec(shape, tensor.dtype, name=name)


def convert_model(model, sample_inputs, use_video, use_audio, precision="fp32",
                  representative_inputs=None, representative_batches=100):
    """Trace only the float forward path; calibration inputs must be training data."""
    if not isinstance(sample_inputs, (tuple, list)) or len(sample_inputs) != 2:
        raise ValueError("TFLite export requires separate (video, audio) inputs")
    if not (use_video or use_audio):
        raise ValueError("TFLite export requires at least one modality")
    if precision not in ("fp32", "int8"):
        raise ValueError("Precision must be fp32 or int8")
    if getattr(model, "mode", "normal") != "normal":
        raise ValueError("Export the float model, not Akida QAT/SNN components")
    model(sample_inputs, training=False)
    video_spec, audio_spec = tensor_spec(sample_inputs[0], "video"), tensor_spec(sample_inputs[1], "audio")

    if use_video and use_audio:
        @tf.function(input_signature=[video_spec, audio_spec])
        def serving(video, audio):
            return {"logits": model((video, audio), training=False)}
    elif use_audio:
        @tf.function(input_signature=[audio_spec])
        def serving(audio):
            return {"logits": model((tf.zeros((tf.shape(audio)[0], 0)), audio), training=False)}
    else:
        @tf.function(input_signature=[video_spec])
        def serving(video):
            return {"logits": model((video, tf.zeros((tf.shape(video)[0], 0))), training=False)}

    converter = tf.lite.TFLiteConverter.from_concrete_functions([serving.get_concrete_function()], model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    if precision == "int8":
        if representative_inputs is None or representative_batches <= 0:
            raise ValueError("INT8 export requires training calibration inputs and a positive batch count")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        def representative_dataset():
            for index, inputs in enumerate(representative_inputs):
                if index >= representative_batches:
                    break
                yield [np.asarray(value, np.float32) for value, enabled in zip(inputs, (use_video, use_audio)) if enabled]

        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    converted = converter.convert()
    specs = {name: spec.shape.as_list() for name, spec, enabled in
             (("video", video_spec, use_video), ("audio", audio_spec, use_audio)) if enabled}
    return converted, specs


def main(args):
    recipe_path = resolve_recipe(args.checkpoint, args.recipe)
    recipe = general_utils.yaml_to_dict(recipe_path)
    params = dict(recipe["data_params"])
    if params.get("concat_modalities", False):
        raise ValueError("TFLite export requires separate (video, audio) inputs")
    params.update(batch_size=1, num_parallel_calls=1, noise_aug_ratio=0,
                  horizontal_flip_prob=0, temporal_jitter_prob=0)
    # Calibration reads a small prefix; do not warm entire training/noise caches.
    for key in list(params):
        if "memory_cache" in key:
            params[key] = 0
    dataset = SentenceDataset(file_index="read", split="train", shuffle=False, **params).create_tf_dataset()
    sample_inputs, _ = next(iter(dataset))
    model = tf_keras.saving.load_model(checkpoint_model_path(args.checkpoint), compile=False)
    converted, specs = convert_model(
        model, sample_inputs, params.get("use_video", True), params.get("use_audio", True),
        args.precision, (inputs for inputs, _ in dataset), args.representative_batches)
    interpreter = tf.lite.Interpreter(model_content=converted)
    interpreter.allocate_tensors()
    audit = audit_tflite_precision(interpreter, args.precision)

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "wb") as output_file:
        output_file.write(converted)
    portable_recipe = output + ".recipe.yaml"
    shutil.copyfile(recipe_path, portable_recipe)
    metadata = {
        "checkpoint": os.path.abspath(args.checkpoint), "recipe": os.path.basename(portable_recipe),
        "precision": args.precision, "model_size_bytes": len(converted),
        "representative_batches": args.representative_batches if args.precision == "int8" else 0,
        "input_specs": specs, "model_target": recipe.get("model", {}).get("_target_"),
        "execution_precision_audit": audit,
        "calibration_split": "train" if args.precision == "int8" else None,
        "accuracy_note": "INT8 is independently calibrated from the float model, not Akida QAT. Validate full task accuracy separately.",
    }
    with open(output + ".json", "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "-c", required=True)
    parser.add_argument("--recipe", "-r")
    parser.add_argument("--output", "-o", required=True)
    parser.add_argument("--precision", choices=("fp32", "int8"), default="int8")
    parser.add_argument("--representative-batches", type=int, default=100)
    main(parser.parse_args())
