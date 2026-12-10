"""Non-interactive sentence- or window-level Keras/TFLite runtime benchmark."""

import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import zarr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

# Some model/quantization imports create tensors. Set threading before those
# imports initialize TensorFlow, rather than merely recording a requested value.
if __name__ == "__main__":
    early_parser = argparse.ArgumentParser(add_help=False)
    early_parser.add_argument("--num-threads", type=int, default=1)
    early_args, _ = early_parser.parse_known_args()
    if early_args.num_threads <= 0:
        early_parser.error("--num-threads must be positive")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(early_args.num_threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)

from dataset.dataset_sentence import SentenceDataset
from scripts.deployment.export_tflite import resolve_recipe
from utils import general_utils
from utils.ctc_data import extract_logit_length
from utils.inference_backends import create_runner, configure_runtime_threads, ComponentRunner
from utils.runtime_measurements import select_runtime_subset, measure_forward_calls, ManualMeterControl
from utils.experiment_provenance import provenance_record, file_record, sha256_file
from utils.recipe_overrides import apply_recipe_overrides


def make_window_inputs(inputs, valid_windows, concat_modalities=False):
    """Return calls whose time dimension contains exactly one valid window."""
    axis = 0 if concat_modalities else 1

    def slice_at(value, index):
        slices = [slice(None)] * len(value.shape)
        slices[axis] = slice(index, index + 1)
        return value[tuple(slices)]

    return [
        tuple(slice_at(value, index) for value in inputs)
        if isinstance(inputs, (tuple, list)) else slice_at(inputs, index)
        for index in range(valid_windows)
    ]


def main(args):
    thread_settings = configure_runtime_threads(args.num_threads)
    recipe_path = (
        os.path.abspath(args.recipe) if args.recipe else
        resolve_recipe(args.tflite_model) if args.tflite_model else
        resolve_recipe(args.checkpoint)
    )
    recipe = general_utils.yaml_to_dict(recipe_path)
    apply_recipe_overrides(recipe, getattr(args, "override", []))
    general_utils.set_random_seed(getattr(args, "seed", 42))
    params = dict(recipe["data_params"])
    params.update(batch_size=1, noise_aug_ratio=0.0, num_parallel_calls=1)
    if getattr(args, "snr_db", None) is not None:
        params.update(noise_aug_ratio=1.0, audio_snr_db=args.snr_db, noise_seed=getattr(args, "seed", 42))
        if params.get("urbansound_test_fold") is None:
            params["urbansound_test_fold"] = 1
    dataset_class = None
    if getattr(args, "workload", None):
        with open(args.workload + ".json", encoding="utf-8") as source:
            workload = json.load(source)
        if sha256_file(args.workload) != workload["cache"]["sha256"]:
            raise ValueError("Portable workload hash differs from its manifest")
        if bool(params.get("tail_pad_video", False)) != bool(workload["data_params"].get("tail_pad_video", False)):
            raise ValueError("Portable workload tail-padding policy mismatch; prepare a new pack")
        if os.path.basename(params["zarr_data_path"]) != os.path.basename(workload["data_params"]["zarr_data_path"]):
            raise ValueError("Portable workload dataset differs from the declared model dataset")
        for key in ("use_video", "use_audio"):
            if params.get(key) and not workload["data_params"].get(key):
                raise ValueError(f"Portable workload lacks required modality: {key}")
        for key in ("video_window_size", "video_frame_overlap", "audio_window_size", "audio_window_reference_size", "logmel_params", "concat_modalities"):
            if params.get(key) != workload["data_params"].get(key):
                raise ValueError(f"Portable workload preprocessing mismatch: {key}")
        if getattr(args, "snr_db", None) is not None and args.snr_db != workload["snr_db"]:
            raise ValueError("Prepare a separate portable workload for the requested SNR")
        subset, vocabulary = dict(workload["subset"]), workload["vocabulary"]
        subset["samples"] = subset["samples"][:min(args.samples, workload["samples"])]
        data = np.load(args.workload, allow_pickle=False)
        source_samples = []
        for number in range(min(args.samples, workload["samples"])):
            suffix = f"{number:06d}"
            inputs = data[f"inputs_{suffix}"] if params.get("concat_modalities") else (data[f"video_{suffix}"], data[f"audio_{suffix}"])
            source_samples.append((inputs, data[f"labels_{suffix}"]))
        data.close()
    else:
        dataset_class = SentenceDataset(file_index="read", split="test", shuffle=False, **params)
        subset = select_runtime_subset(dataset_class, args.samples, getattr(args, "seed", 42), getattr(args, "sample_manifest", None))
        source_samples = dataset_class.create_tf_dataset()
        vocabulary = list(zarr.open(params["zarr_data_path"], mode="r").attrs["vocabulary"])
    cached = []
    cached_window_count = 0
    for inputs, labels in source_samples:
        labels = np.asarray(labels)
        if params.get("concat_modalities", False):
            available_windows = inputs.shape[0]
        else:
            available_windows = max(
                value.shape[1] for value in inputs
                if len(value.shape) > 1
            )
        valid_windows = extract_logit_length(labels[0], available_windows)
        cached.append((inputs, labels, valid_windows))
        cached_window_count += valid_windows
        if len(cached) >= args.samples:
            break
    if not cached:
        raise ValueError("Benchmark dataset produced no samples")
    if getattr(args, "component_mode", None):
        if not args.checkpoint or recipe.get("model", {}).get("fusion_mode", "concat") != "concat":
            raise ValueError("Component timing requires a concat checkpoint")
        runner = ComponentRunner(args.checkpoint, args.component_mode, args.cpu_backend, args.device_index)
    else:
        runner = create_runner(args.checkpoint, args.tflite_model, args.num_threads,
                           recipe=recipe, vocab_size=len(vocabulary),
                           use_quantized_model=getattr(args, "use_quantized_model", False),
                           quantized_graph=getattr(args, "quantized_execution", "graph") == "graph")
    if args.measurement_scope == "window":
        benchmark_inputs = [
            window
            for inputs, _, valid_windows in cached
            for window in make_window_inputs(
                inputs, valid_windows, params.get("concat_modalities", False)
            )
        ]
        if not benchmark_inputs:
            raise ValueError("Benchmark dataset produced no valid windows")
    else:
        benchmark_inputs = [inputs for inputs, _, _ in cached]
    from utils.runtime_measurements import prepare_benchmark_execution
    execution_preflight = prepare_benchmark_execution(
        runner, benchmark_inputs, getattr(args, "require_quantized_graph", False))
    # In sentence scope a component runner processes all of a sentence's windows at once.
    forward = (runner.predict_sentence if getattr(args, "component_mode", None) and args.measurement_scope == "sentence"
               else runner.predict)
    component_only = getattr(args, "component_only", None)
    if component_only:
        # One component's forward call, repeated on the inputs the deployed pipeline gives it. Nothing
        # else runs on the chip, so it is never reprogrammed between calls.
        if not getattr(args, "component_mode", None) or args.measurement_scope != "window":
            raise ValueError("--component-only needs --component-mode and window scope")
        benchmark_inputs = runner.component_inputs(component_only, benchmark_inputs)
        forward = runner.component(component_only).predict
    target_rate = getattr(args, "target_windows_per_second", None)
    if target_rate is not None and target_rate <= 0:
        raise ValueError("--target-windows-per-second must be positive")
    periods = None
    if target_rate is not None:
        # A sentence's windows arrive over windows/rate seconds, so its results fall due together.
        periods = ([1 / target_rate] * len(benchmark_inputs) if args.measurement_scope == "window" else
                   [valid_windows / target_rate for _, _, valid_windows in cached])
    measurement_events = []
    process_cpu = {}
    def measurement_event(event):
        if event["event"] in ("measurement_start", "measurement_end"):
            # CPU time of this process (all its threads) over the measured interval.
            process_cpu[event["event"]] = time.process_time()
        measurement_events.append(event)
        print(json.dumps(event), flush=True)
    latencies_ms, wall_duration = measure_forward_calls(
        forward, benchmark_inputs, args.iterations, args.warmup,
        getattr(args, "duration_seconds", None), measurement_event,
        ManualMeterControl(sys.stdin) if getattr(args, "manual_meter", False) else None, periods)
    measured_iterations = len(latencies_ms)
    measured_windows = measured_iterations if args.measurement_scope == "window" else sum(
        cached[index % len(cached)][2] for index in range(measured_iterations))
    inference_duration = sum(latencies_ms) / 1000.0
    mean_latency_ms = statistics.fmean(latencies_ms)
    power_delta = energy_sentence = energy_window = None
    if args.active_power_watts is not None and args.idle_power_watts is not None:
        power_delta = args.active_power_watts - args.idle_power_watts
        if args.measurement_scope == "sentence":
            energy_sentence = power_delta * wall_duration / measured_iterations
            energy_window = power_delta * wall_duration / measured_windows
        else:
            energy_window = power_delta * wall_duration / measured_windows
    report = {
        "backend": runner.backend, "checkpoint": args.checkpoint, "tflite_model": args.tflite_model,
        "execution_precision_audit": getattr(runner, "precision_audit", None),
        "execution_report": getattr(runner, "execution_report", {"mode": "not_reported"}),
        "execution_preflight": execution_preflight,
        "recipe": recipe_path, "platform": platform.platform(), "python": platform.python_version(),
        "num_threads": args.num_threads, "warmup_iterations": args.warmup,
        "tensorflow_thread_settings": thread_settings,
        "measured_iterations": measured_iterations, "measured_windows": measured_windows, "cached_sentences": len(cached),
        "target_windows_per_second": target_rate,
        "component_only": component_only,
        "process_cpu_seconds": (process_cpu["measurement_end"] - process_cpu["measurement_start"]
                                if len(process_cpu) == 2 else None),
        "missed_deadlines": next((event["missed_deadlines"] for event in measurement_events if "missed_deadlines" in event), None),
        "cached_valid_windows": cached_window_count,
        "measurement_scope": args.measurement_scope,
        "measurement_mode": "operator_controlled" if getattr(args, "manual_meter", False) else "automatic",
        "latency_metric_scope": f"per_{args.measurement_scope}_invocation",
        "model_size_bytes": runner.model_size_bytes,
        "model_artifact": ("component_artifact_directory" if getattr(args, "component_mode", None) else
                           "tflite_flatbuffer" if args.tflite_model else
                           "modular_qat_submodels" if getattr(args, "use_quantized_model", False) else "keras_checkpoint"),
        "parameters": runner.parameter_count, "latency_ms_mean": mean_latency_ms,
        "latency_ms_samples": latencies_ms,
        "latency_ms_median": float(np.median(latencies_ms)),
        "latency_ms_p90": float(np.percentile(latencies_ms, 90)),
        "latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "latency_ms_p99": float(np.percentile(latencies_ms, 99)),
        "throughput_invocations_per_second": measured_iterations / inference_duration,
        "workload_invocations_per_second": measured_iterations / wall_duration,
        "throughput_sentences_per_second": (
            measured_iterations / inference_duration if args.measurement_scope == "sentence" else None
        ),
        "throughput_windows_per_second": measured_windows / inference_duration,
        "window_throughput_scope": (
            "direct_window_invocations"
            if args.measurement_scope == "window"
            else "derived_from_sentence_invocations"
        ),
        "derived_windows_per_second": (
            measured_windows / inference_duration if args.measurement_scope == "sentence" else None
        ),
        "measurement_wall_seconds": wall_duration,
        "measurement_events": measurement_events,
        "windows_per_sentence_mean": cached_window_count / len(cached),
        "idle_power_watts": args.idle_power_watts, "active_power_watts": args.active_power_watts,
        "idle_subtracted_power_watts": power_delta,
        "idle_subtracted_energy_per_sentence_j": energy_sentence,
        "idle_subtracted_energy_per_window_j": energy_window,
        "total_energy_per_invocation_j": args.active_power_watts * wall_duration / measured_iterations if args.active_power_watts is not None else None,
        "energy_source": "estimated_from_supplied_mean_power_over_same_wall_loop; not a meter trace",
        "sample_subset": subset,
        "portable_workload": file_record(args.workload) if getattr(args, "workload", None) else None,
        "portable_workload_metadata": file_record(args.workload + ".json") if getattr(args, "workload", None) else None,
        "input_condition": workload["condition"] if getattr(args, "workload", None) else "snr" if getattr(args, "snr_db", None) is not None else "clean",
        "input_snr_db": workload["snr_db"] if getattr(args, "workload", None) else getattr(args, "snr_db", None),
        "provenance": provenance_record(recipe, recipe_path, ROOT, datasets=(dataset_class,) if dataset_class else (),
                                        artifact=args.checkpoint or args.tflite_model,
                                        settings={"arguments": vars(args), "effective_data_params": params}),
    }
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as output_file:
        json.dump(report, output_file, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--checkpoint", "-c")
    backend.add_argument("--tflite-model")
    parser.add_argument("--recipe", "-r")
    parser.add_argument("--output", "-o", required=True)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--measurement-scope", choices=("sentence", "window"), default="sentence",
        help="Time one full sentence or exactly one valid input window per invocation",
    )
    parser.add_argument("--idle-power-watts", type=float)
    parser.add_argument("--active-power-watts", type=float)
    parser.add_argument("--use-quantized-model", action="store_true")
    parser.add_argument("--quantized-execution", choices=("graph", "eager"), default="graph")
    parser.add_argument("--require-quantized-graph", action="store_true",
                        help="Fail before measurement if exact eager/graph parity does not pass")
    parser.add_argument("--sample-manifest", help="Reuse or create a small matched recording subset")
    parser.add_argument("--duration-seconds", type=float, help="Measure a fixed-duration loop instead of a fixed call count")
    parser.add_argument("--manual-meter", action="store_true", help="Use stdin run/start/stop commands; exclude loaded-idle and settling periods")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snr-db", type=float)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--component-mode", choices=("cpu", "akida", "gpu"))
    parser.add_argument("--cpu-backend", choices=("legacy", "keras"), default="legacy")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--component-only", choices=("image", "video", "spec", "head"),
                        help="Repeat only this component's per-window forward call (component modes, window scope)")
    parser.add_argument("--target-windows-per-second", type=float,
                        help="Sleep between calls to hold this average window rate, instead of running back to back")
    parser.add_argument("--workload", help="Portable neural_inputs.npz pack; no source dataset is needed on the Pi")
    main(parser.parse_args())
