"""Report parameters, artifact bytes and graph FLOPs/MACs."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import tensorflow as tf
import tf_keras
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT)

from utils.inference_backends import checkpoint_model_path


def synaptic_operations(graph):
    """Count convolution/dense MACs from the statically shaped inference graph.

    Keep profiler FLOPs (which also include pooling, bias and normalization)
    separate: dividing those by two does not give a synaptic MAC count.
    """
    rows = []
    for op in graph.get_operations():
        if op.type not in {"Conv2D", "Conv3D", "DepthwiseConv2dNative", "MatMul"}:
            continue
        output = op.outputs[0].shape.as_list()
        kernel = op.inputs[1].shape.as_list()
        if any(value is None for value in output + kernel):
            raise ValueError(f"Cannot count dynamic operation: {op.name}")
        if op.type == "MatMul":
            reduction = op.inputs[0].shape[-2 if op.get_attr("transpose_a") else -1]
        elif op.type == "DepthwiseConv2dNative":
            reduction = math.prod(kernel[:2])
        else:
            reduction = math.prod(kernel[:-1])
        macs = math.prod(output) * int(reduction)
        rows.append({"name": op.name, "type": op.type, "macs": macs})
    if not rows:
        raise ValueError("No convolution/dense operations found")
    return rows


def main(args):
    model_path = checkpoint_model_path(args.checkpoint)
    model = tf_keras.saving.load_model(model_path, compile=False)
    frames = int(getattr(model, "n_frames", args.frames))
    video_shape = [1, args.windows, args.video_height, args.video_width, frames] if model.use_video else [1, 0]
    audio_shape = [1, args.windows, 112, 112, 1] if model.use_audio else [1, 0]

    @tf.function(input_signature=[
        tf.TensorSpec(video_shape, tf.float32, name="video"),
        tf.TensorSpec(audio_shape, tf.float32, name="audio"),
    ])
    def forward(video, audio):
        return model((video, audio), training=False)

    graph = convert_variables_to_constants_v2(forward.get_concrete_function()).graph
    options = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
    options["output"] = "none"
    profile = tf.compat.v1.profiler.profile(graph=graph, options=options)
    profiler_flops = int(profile.total_float_ops if profile else 0)
    operations = synaptic_operations(graph)
    macs = sum(row["macs"] for row in operations)
    flops = 2 * macs
    report = {
        "checkpoint": os.path.abspath(args.checkpoint), "input_windows": args.windows,
        "video_shape": video_shape, "audio_shape": audio_shape,
        "parameters": int(model.count_params()), "model_size_bytes": os.path.getsize(model_path),
        "checkpoint_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
        "model_config": model.get_config(), "tensorflow_version": tf.__version__,
        "flops_per_sentence": flops, "macs_per_sentence": macs,
        "tf_profiler_float_ops_per_sentence": profiler_flops,
        "flops_per_window": flops / args.windows,
        "macs_per_window": macs / args.windows,
        "ann_energy_per_sentence_mj": macs * 3.7e-9,
        "energy_per_mac_pj": 3.7,
        "operations": operations,
        "convention": "FLOPs = 2 x convolution/dense MACs; batch 1; all overlapping windows recomputed",
        "energy_scope": "Theoretical arithmetic only at 3.7 pJ/MAC; excludes memory, host, decoder and hardware overheads",
    }
    if args.output:
        output = os.path.abspath(args.output)
        os.makedirs(os.path.dirname(output), exist_ok=True)
        with open(output, "w", encoding="utf-8") as output_file:
            json.dump(report, output_file, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "-c", required=True)
    parser.add_argument("--output", "-o")
    parser.add_argument("--windows", type=int, default=13)
    parser.add_argument("--frames", type=int, default=15)
    parser.add_argument("--video-height", type=int, default=32)
    parser.add_argument("--video-width", type=int, default=64)
    main(parser.parse_args())
