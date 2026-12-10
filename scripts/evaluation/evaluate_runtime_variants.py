"""Evaluate Keras/TFLite models with matched CTC decoders and SNR settings."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
import zarr
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT)

from dataset.dataset_sentence import SentenceDataset
from utils import general_utils
from utils.command_inference import infer_triplet
from utils.ctc_decoders import CTCPrefixBeamDecoder, greedy_ctc_decode, load_grammar
from scripts.deployment.export_tflite import resolve_recipe as resolve_artifact_recipe
from utils.inference_backends import create_runner
from utils.wer_metrics import word_error_statistics
from utils.ctc_data import extract_logit_length, extract_reference_tokens
from utils.recipe_overrides import apply_recipe_overrides
from utils.experiment_provenance import provenance_record, write_json, decoder_evaluation_key


def resolve_recipe(args):
    if args.recipe:
        return os.path.abspath(args.recipe)
    if args.tflite_model and os.path.isfile(args.tflite_model + ".json"):
        return resolve_artifact_recipe(args.tflite_model)
    source = args.checkpoint or args.tflite_model
    base = source if os.path.isdir(source) else os.path.dirname(source)
    candidate = os.path.abspath(os.path.join(base, "..", "..", "recipe.yaml"))
    if not os.path.isfile(candidate):
        raise ValueError("Recipe could not be inferred; pass --recipe")
    return candidate


def condition_params(recipe, args):
    params = dict(recipe["data_params"])
    params["batch_size"] = args.batch_size
    if args.max_samples is not None:
        for key in list(params):
            if "memory_cache" in key:
                params[key] = 0  # A short probe must not prewarm the full test corpus.
    if args.condition == "clean":
        params["noise_aug_ratio"] = 0.0
    elif args.condition == "snr":
        params["noise_aug_ratio"], params["audio_snr_db"] = 1.0, args.snr_db
        if params.get("urbansound_test_fold") is None:
            params["urbansound_test_fold"] = 1
        params["noise_seed"] = args.seed
        # Noise selection uses Python RNG inside tf.py_function. Serial mapping
        # keeps sample/noise assignment repeatable across compared models.
        params["num_parallel_calls"] = 1
    return params


def write_csv(path, report):
    common = {key: report[key] for key in (
        "backend", "condition", "snr_db", "samples", "parameters", "model_size_bytes",
        "inference_latency_ms_per_sentence",
    )}
    rows = [{**common, "decoder": decoder, **metrics} for decoder, metrics in report["decoders"].items()]
    with open(path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    total_started = time.perf_counter()
    backend_policy = getattr(args, "quantized_backend", "keras")
    if backend_policy != "keras" and (not args.use_quantized_model or args.batch_size != 1):
        raise ValueError("Host-SNN checks require --use-quantized-model and --batch-size 1")
    if getattr(args, "backend_check_samples", 8) < 1:
        raise ValueError("--backend-check-samples must be positive")
    if args.max_samples and args.batch_size != 1:
        raise ValueError("--max-samples requires --batch-size 1 for exact timing and sample counts")
    recipe_path = resolve_recipe(args)
    recipe = general_utils.yaml_to_dict(recipe_path)
    apply_recipe_overrides(recipe, getattr(args, "override", []))
    general_utils.set_random_seed(args.seed)
    params = condition_params(recipe, args)
    dataset_class = SentenceDataset(file_index="read", split="test", shuffle=False, **params)
    dataset = dataset_class.create_tf_dataset()
    vocabulary = list(zarr.open(params["zarr_data_path"], mode="r").attrs["vocabulary"])
    word_to_index = {word: index for index, word in enumerate(vocabulary)}
    blank_index = word_to_index["sil"]
    runner = create_runner(
        args.checkpoint,
        args.tflite_model,
        args.num_threads,
        recipe=recipe,
        vocab_size=len(vocabulary),
        use_quantized_model=args.use_quantized_model,
        quantized_backend=backend_policy,
        backend_check_samples=getattr(args, "backend_check_samples", 8),
        quantized_graph=getattr(args, "quantized_execution", "graph") == "graph",
    )
    decoder_names = ["greedy", "beam", "grammar"] if "all" in args.decoders else args.decoders
    if "grammar" in decoder_names and not args.grammar:
        raise ValueError("--grammar is required for grammar decoding")
    grammar = load_grammar(args.grammar, word_to_index) if "grammar" in decoder_names else None
    beam = CTCPrefixBeamDecoder(blank_index, args.beam_width, args.token_beam_size)
    grammar_beam = CTCPrefixBeamDecoder(
        blank_index, args.beam_width, args.token_beam_size, grammar
    ) if grammar else None
    if backend_policy != "keras":
        def decoded_equal(expected, actual):
            decoders = {"greedy": lambda logits: greedy_ctc_decode(logits, blank_index),
                        "beam": beam.decode}
            if grammar_beam is not None:
                decoders["grammar"] = grammar_beam.decode
            return all(decode(a).tokens == decode(b).tokens
                       for a, b in zip(expected, actual) for decode in decoders.values())
        runner.decoder_check = decoded_equal

    references, predictions = [], {name: [] for name in decoder_names}
    decode_times = {name: [] for name in decoder_names}
    fallbacks = {name: 0 for name in decoder_names}
    inference_seconds = 0.0
    logit_archive, input_hashes, logit_hashes = {}, [], []
    evaluation_started = time.perf_counter()
    for inputs, labels in tqdm(dataset, desc=f"Evaluating {runner.backend}"):
        started = time.perf_counter()
        logits = runner.predict(inputs)
        inference_seconds += time.perf_counter() - started
        labels = labels.numpy() if hasattr(labels, "numpy") else np.asarray(labels)
        batch_size = labels.shape[0]
        if logits.ndim == 2:
            logits = logits.reshape(batch_size, logits.shape[0] // batch_size, logits.shape[-1])
        for index in range(batch_size):
            reference_tokens = [int(token) for token in extract_reference_tokens(labels[index])]
            references.append(" ".join(vocabulary[token] for token in reference_tokens))
            valid_time = extract_logit_length(labels[index], logits.shape[1])
            sample_logits = logits[index, :valid_time]
            sample_logits.setflags(write=False)
            key = f"sample_{len(references) - 1:06d}"
            if getattr(args, "save_logits", False):
                logit_archive[key] = sample_logits.copy()
            logit_hashes.append(hashlib.sha256(sample_logits.tobytes()).hexdigest())
            digest = hashlib.sha256()
            for value in inputs if isinstance(inputs, (list, tuple)) else [inputs]:
                value = np.asarray(value)
                # Concatenated inputs use a flattened time axis; labels still
                # identify samples, but a batch digest is appropriate there.
                value = value if params.get("concat_modalities") else value[index]
                digest.update(str((value.shape, str(value.dtype))).encode())
                digest.update(value.tobytes())
            input_hashes.append(digest.hexdigest())
            for name in decoder_names:
                result = (
                    greedy_ctc_decode(sample_logits, blank_index) if name == "greedy" else
                    beam.decode(sample_logits) if name == "beam" else grammar_beam.decode(sample_logits)
                )
                predictions[name].append(" ".join(vocabulary[token] for token in result.tokens))
                decode_times[name].append(result.latency_ms)
                fallbacks[name] += int(result.fallback)
        if args.max_samples and len(references) >= args.max_samples:
            break
    if not references:
        raise ValueError("Evaluation dataset produced no samples")
    evaluation_wall_seconds = time.perf_counter() - evaluation_started
    total_wall_seconds = time.perf_counter() - total_started
    validation = runner.validation_report if backend_policy != "keras" else None
    if backend_policy == "host-snn" and not validation["parity_passed"]:
        raise ValueError("Not enough evaluation samples to complete the required host-SNN parity check")

    is_navir = "NAVIR_data.zarr" in params["zarr_data_path"]
    decoder_metrics = {}
    for name in decoder_names:
        stats = word_error_statistics(references, predictions[name])
        metrics = {
            "wer": stats["corpus_wer"],
            "mean_utterance_wer": stats["mean_utterance_wer"],
            "sentence_accuracy": float(np.mean([a == b for a, b in zip(references, predictions[name])])),
            "decode_latency_ms_mean": float(np.mean(decode_times[name])),
            "decode_latency_ms_p95": float(np.percentile(decode_times[name], 95)),
            "fallback_rate": fallbacks[name] / len(references),
            "beam_width": args.beam_width if name != "greedy" else None,
            "token_beam_size": args.token_beam_size if name != "greedy" else None,
            "implementation": "greedy_ctc" if name == "greedy" else "ctc_prefix_beam",
        }
        if is_navir:
            metrics["command_accuracy"] = float(np.mean([
                infer_triplet(a) == infer_triplet(b) for a, b in zip(references, predictions[name])
            ]))
        decoder_metrics[name] = metrics
    report = {
        "backend": runner.backend, "checkpoint": args.checkpoint, "tflite_model": args.tflite_model,
        "recipe": recipe_path, "condition": args.condition,
        "snr_db": args.snr_db if args.condition == "snr" else None,
        "samples": len(references), "parameters": runner.parameter_count,
        "evaluation_scope": "full_test_split" if args.max_samples is None else "test_subset",
        "execution_precision_audit": getattr(runner, "precision_audit", None),
        "inference_execution": getattr(runner, "execution_report", None),
        "model_size_bytes": runner.model_size_bytes,
        "model_artifact": (
            "tflite_flatbuffer" if args.tflite_model else
            "modular_qat_submodels" if args.use_quantized_model else "keras_checkpoint"
        ),
        "num_threads": args.num_threads,
        "quantized_backend_policy": backend_policy,
        "backend_validation": validation,
        "evaluation_wall_seconds": evaluation_wall_seconds,
        "total_wall_seconds_including_setup": total_wall_seconds,
        "timing_scope": "evaluation wall time includes dataset iteration, parity checks and decoding; total wall time also includes dataset/model setup and conversion",
        "evaluation_throughput_sentences_per_second": len(references) / evaluation_wall_seconds,
        "inference_latency_ms_per_sentence": inference_seconds * 1000.0 / len(references),
        "throughput_sentences_per_second": len(references) / inference_seconds,
        "decoders": decoder_metrics,
        "shared_logits": True, "input_sha256": input_hashes, "logit_sha256": logit_hashes,
        "evaluation_key": decoder_evaluation_key(
            args.checkpoint or args.tflite_model, recipe_path, args.grammar,
            args.beam_width, args.token_beam_size, args.seed, getattr(args, "override", []),
        ) if args.grammar else None,
        "provenance": provenance_record(
            recipe, recipe_path, ROOT, datasets=(dataset_class,),
            artifact=args.checkpoint or args.tflite_model,
            settings={"effective_data_params": params, "arguments": vars(args)},
        ),
    }
    output = os.path.abspath(args.output or "artifacts/evaluation/runtime_results.json")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as output_file:
        json.dump(report, output_file, indent=2)
    write_csv(os.path.splitext(output)[0] + ".csv", report)
    if args.save_predictions:
        with open(os.path.splitext(output)[0] + "_predictions.json", "w", encoding="utf-8") as output_file:
            json.dump({"references": references, "predictions": predictions}, output_file, indent=2)
    if getattr(args, "save_logits", False):
        np.savez_compressed(os.path.splitext(output)[0] + "_logits.npz", **logit_archive)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--checkpoint", "-c")
    backend.add_argument("--tflite-model")
    parser.add_argument(
        "--use-quantized-model", action="store_true",
        help="Reconstruct a ModularModel from its recipe and load *_q.keras artifacts",
    )
    parser.add_argument("--recipe", "-r")
    parser.add_argument("--quantized-backend", choices=("keras", "auto", "host-snn"), default="keras",
                        help="auto uses host-SNN only after subset logit/decoder parity and a forward-speed advantage; host-snn requires parity")
    parser.add_argument("--backend-check-samples", type=int, default=8,
                        help="Number of full utterances in the deterministic parity/speed prefix (batch size 1)")
    parser.add_argument("--quantized-execution", choices=("graph", "eager"), default="graph",
                        help="Keras quantized inference: parity-gated graph without Grappler meta-optimization, or eager")
    parser.add_argument("--output", "-o")
    parser.add_argument("--condition", choices=("recipe", "clean", "snr"), default="recipe")
    parser.add_argument("--snr-db", type=float)
    parser.add_argument("--decoders", nargs="+", choices=("all", "greedy", "beam", "grammar"), default=["all"])
    parser.add_argument("--grammar")
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--token-beam-size", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--save-logits", action="store_true", help="Archive identical per-recording logits for decoder replay")
    parser.add_argument("--override", action="append", default=[], metavar="KEY::PATH=VALUE")
    parsed = parser.parse_args()
    if parsed.condition == "snr" and parsed.snr_db is None:
        parser.error("--snr-db is required with --condition snr")
    main(parsed)
