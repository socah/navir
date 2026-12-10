import argparse
import cv2
import time
import sys
import os
import re
import difflib
import threading
from collections import deque
import queue
import termios
import tty
import select
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import librosa
import subprocess
import shutil
import tempfile
import akida
import tensorflow as tf
import einops
from pathlib import Path
import yaml
import json
from concurrent.futures import ThreadPoolExecutor

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"
DEFAULT_GRAMMAR_PATH = ROOT_DIR / "NAVIR_dataset" / "parsed_command_words_NAVIR.txt"
DEFAULT_LIP_MODEL_FOLDER = ROOT_DIR / "tmp"

sys.path.append(str(ROOT_DIR))

from models.lip_detector import LipDetectionModelInterface
from models.word_predictor_multimodal import WordPredictorMMModel
from utils.audio_augmentation import (
    DEFAULT_URBANSOUND_MECHANICAL_LABELS,
    mix_audio_with_urbansound,
    select_urbansound_ids,
)
from utils.data_processing import audio_to_logmel
from utils.temporal_windowing import frame_video
from utils.ctc_decoders import CTCPrefixBeamDecoder, load_grammar
from utils.command_inference import infer_triplet, format_triplet
from utils.runtime_measurements import StopToCommandMeasurements, select_runtime_subset
from utils.experiment_provenance import artifact_records, file_record, code_record, environment_record
from utils.experiment_provenance import sha256_file


# ──────────────────────────────────────────────────────────
# Inference helpers
# ──────────────────────────────────────────────────────────

def _extract_logmel_params_from_config(cfg):
    """Collect optional log-mel kwargs from a runtime config."""
    params = {}
    if not isinstance(cfg, dict):
        return params

    # Preferred format: nested dictionary in config.yaml
    nested = cfg.get("logmel_params")
    if isinstance(nested, dict):
        params.update(nested)

    # Backward-compatible format: top-level keys in config.yaml
    for key in ("n_fft", "hop_length", "n_mels", "fmin", "fmax"):
        if key in cfg and cfg[key] is not None:
            params[key] = cfg[key]

    return params


def _load_runtime_config(config_path):
    if config_path is None:
        return {}
    config_path = Path(config_path)
    if not config_path.is_file():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return config if isinstance(config, dict) else {}


def _resolve_setting(cli_value, config, config_key, default=None):
    if cli_value is not None:
        return cli_value
    config_value = config.get(config_key)
    return default if config_value is None else config_value


class TFLiteWordPredictor:
    """Self-contained FP32/INT8 TFLite predictor matching TFLiteRunner's I/O contract."""

    def __init__(self, model_path, num_threads=4):
        self.model_path = str(model_path)
        self.interpreter = tf.lite.Interpreter(
            model_path=self.model_path,
            num_threads=int(num_threads),
        )
        self.interpreter.allocate_tensors()
        all_details = self.interpreter.get_input_details() + self.interpreter.get_output_details()
        dtypes = {detail["dtype"] for detail in all_details}
        self.precision = (
            "int8" if dtypes.issubset({np.int8, np.uint8})
            else "fp32" if dtypes == {np.float32}
            else "mixed"
        )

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

    @staticmethod
    def _ordered_inputs(video_batch, audio_batch, details):
        values = {"video": video_batch, "audio": audio_batch}
        ordered = []
        for detail in details:
            matches = [key for key in values if key in detail["name"].lower()]
            if len(matches) != 1:
                raise ValueError(
                    f"Cannot map TFLite input {detail['name']!r}; expected video/audio input names"
                )
            ordered.append((detail, values[matches[0]]))
        return ordered

    def predict_preprocessed_batch(self, frames, spec):
        video_batch = np.expand_dims(np.asarray(frames, dtype=np.float32), axis=0)
        audio_batch = np.expand_dims(np.asarray(spec, dtype=np.float32), axis=0)
        details = self.interpreter.get_input_details()
        ordered = self._ordered_inputs(video_batch, audio_batch, details)
        resized = False
        for detail, value in ordered:
            if tuple(detail["shape"]) != tuple(value.shape):
                self.interpreter.resize_tensor_input(detail["index"], value.shape, strict=False)
                resized = True
        if resized:
            self.interpreter.allocate_tensors()
            details = self.interpreter.get_input_details()
            ordered = self._ordered_inputs(video_batch, audio_batch, details)
        for detail, value in ordered:
            self.interpreter.set_tensor(detail["index"], self._quantize(value, detail))
        self.interpreter.invoke()
        out_detail = self.interpreter.get_output_details()[0]
        logits = np.asarray(self._dequantize(self.interpreter.get_tensor(out_detail["index"]), out_detail))
        if logits.ndim == 3 and logits.shape[0] == 1:
            return logits[0]
        return logits

    def predict_preprocessed(self, frames, spec):
        return self.predict_preprocessed_batch(
            np.expand_dims(np.asarray(frames, dtype=np.float32), axis=0),
            np.expand_dims(np.asarray(spec, dtype=np.float32), axis=0),
        )[0]


def _resolve_tflite_model_path(model_path, precision="int8"):
    model_path = Path(model_path)
    if model_path.is_file():
        if model_path.suffix != ".tflite":
            raise ValueError(f"TFLite mode expects a .tflite file or bundle directory, got: {model_path}")
        return model_path
    if model_path.is_dir():
        preferred = model_path / f"model_{precision}.tflite"
        if preferred.is_file():
            return preferred
        candidates = sorted(model_path.glob("*.tflite"))
        if len(candidates) == 1:
            return candidates[0]
        raise FileNotFoundError(
            f"No {preferred.name} found in {model_path} "
            f"(available: {[p.name for p in candidates]})"
        )
    raise FileNotFoundError(f"TFLite model path not found: {model_path}")


def build_word_predictor(
    model_path,
    mode,
    device_index=0,
    gpu_index=0,
    cpu_backend="legacy",
    tflite_threads=4,
):
    if mode == "tflite":
        print(f"Using TFLite runtime ({model_path}, threads={tflite_threads})")
        predictor = TFLiteWordPredictor(model_path, num_threads=tflite_threads)
        print(f"Loaded TFLite model (precision={predictor.precision})")
        return predictor

    devices = akida.devices() if mode == "akida" else []
    if mode == "akida":
        if not devices:
            raise RuntimeError("Akida mode requested, but no Akida device was detected")
        if not 0 <= device_index < len(devices):
            raise ValueError(f"Invalid --device-index={device_index}; found {len(devices)} devices")
        device = devices[device_index]
        print(f"Using Akida device #{device_index}: {device}")
        return WordPredictorMMModel(
            model_path,
            image_enc_dev=device,
            spec_enc_dev=device,
            predictor_dev=device,
            video_enc_dev=device,
            execution_mode="akida",
        )

    if mode == "gpu":
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            raise RuntimeError("GPU mode requested, but no TensorFlow GPU was detected")
        if not 0 <= gpu_index < len(gpus):
            raise ValueError(f"Invalid --gpu-index={gpu_index}; found {len(gpus)} GPU devices")
        print(f"Using TensorFlow GPU #{gpu_index}: {gpus[gpu_index].name}")
        return WordPredictorMMModel(
            model_path,
            image_enc_dev=None,
            spec_enc_dev=None,
            predictor_dev=None,
            video_enc_dev=None,
            execution_mode="gpu",
            tf_device=f"/GPU:{gpu_index}",
        )

    print(f"Using CPU mode with {cpu_backend} backend")
    return WordPredictorMMModel(
        model_path,
        image_enc_dev=None,
        spec_enc_dev=None,
        predictor_dev=None,
        video_enc_dev=None,
        execution_mode="cpu",
        tf_device="/CPU:0",
        cpu_backend=cpu_backend,
    )

def predict_word_probs(
    frames,
    audio,
    word_predictor,
    video_window_size,
    video_frame_overlap,
    audio_window_size,
    audio_sample_rate=50000,
    logmel_params=None,
    tail_pad_video=False,
):
    effective_logmel_params = dict(logmel_params or {})
    effective_logmel_params.setdefault("sr", audio_sample_rate)
    mel_spec = audio_to_logmel(audio, **effective_logmel_params).T

    all_frames = np.stack(frames)
    video = tf.convert_to_tensor(all_frames)
    video = tf.image.rgb_to_grayscale(video)
    video = tf.squeeze(video, axis=-1)
    all_frames = tf.cast(video, tf.float32)

    mel_spec = np.clip((mel_spec + 80.0) * (255 / 80.0), 0, 255)

    frame_step = video_window_size - video_frame_overlap
    video_windows_tf = frame_video(all_frames, video_window_size, frame_step, tail_pad_video)
    num_windows = tf.shape(video_windows_tf)[0]
    tf.debugging.assert_positive(num_windows, message="Recording has no complete video windows")
    video_windows_tf = einops.rearrange(video_windows_tf, 't n h w -> t h w n')

    missing = max(0, audio_window_size - mel_spec.shape[0])
    mel_spec = np.pad(mel_spec, ((missing // 2, missing - missing // 2), (0, 0)))
    audio_len = tf.shape(mel_spec)[0]
    num_windows = tf.shape(video_windows_tf)[0]
    start = tf.cast(audio_window_size // 2, tf.float32)
    stop = tf.cast(audio_len, tf.float32) - tf.cast(audio_window_size // 2, tf.float32)
    centers = tf.cast(tf.linspace(start, stop, num_windows), tf.int32)
    starts = centers - audio_window_size // 2
    starts = tf.clip_by_value(starts, 0, audio_len - audio_window_size)
    idx = tf.expand_dims(starts, 1) + tf.range(audio_window_size)[tf.newaxis, :]
    idx2 = np.arange(audio_window_size)[None, :] + starts[:, None]
    tf.debugging.assert_equal(idx, idx2, message="Index mismatch between TF and NumPy")
    spectrogram = tf.gather(mel_spec, idx)

    pad_top = (112 - tf.shape(spectrogram)[1]) // 2
    pad_bottom = 112 - tf.shape(spectrogram)[1] - pad_top
    spectrogram = tf.pad(spectrogram, [[0, 0], [pad_top, pad_bottom], [0, 0]], mode='CONSTANT')
    spectrogram = tf.expand_dims(spectrogram, axis=-1)

    if callable(getattr(word_predictor, "predict_preprocessed_batch", None)):
        t0 = time.perf_counter()
        raw_batch = word_predictor.predict_preprocessed_batch(video_windows_tf, spectrogram)
        total_s = time.perf_counter() - t0
        arr = np.asarray(raw_batch)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim == 1:
            arr = arr[np.newaxis, :]
        word_probs = list(arr)
        n_windows = len(word_probs)
        avg_s = total_s / n_windows if n_windows else 0.0
        print(f"Avg inference time per window: {avg_s:.4f}s over {n_windows} windows (total {total_s:.2f}s, batched)")
        return word_probs

    durations = []
    word_probs = []
    for f, spec in zip(video_windows_tf, spectrogram):
        t0 = time.time()
        preds = word_predictor.predict_preprocessed(f, spec)
        word_probs.append(preds)
        durations.append(time.time() - t0)
    print(f"Avg inference time per window: {np.mean(durations):.4f}s over {len(durations)} windows (total {np.sum(durations):.2f}s)")
    return word_probs


def as_probability_matrix(raw_preds):
    rows = []
    for pred in raw_preds:
        arr = np.asarray(pred)
        if arr.size == 0:
            continue
        if arr.ndim == 1:
            row = arr
        else:
            row = arr.reshape(-1, arr.shape[-1])[0]
        row = np.asarray(row, dtype=np.float64)
        if np.any(~np.isfinite(row)):
            row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
        rows.append(row)

    if not rows:
        return np.zeros((0, 0), dtype=np.float64)

    mat = np.stack(rows, axis=0)
    looks_like_probs = np.all(mat >= 0.0) and np.all(mat <= 1.0) and np.allclose(
        mat.sum(axis=1), 1.0, atol=1e-2
    )
    if not looks_like_probs:
        shifted = mat - np.max(mat, axis=1, keepdims=True)
        exp = np.exp(shifted)
        mat = exp / np.clip(np.sum(exp, axis=1, keepdims=True), 1e-12, None)
    return mat


class GrammarDecoder:
    """The paper's grammar-constrained CTC prefix beam search, on probabilities and words."""

    def __init__(self, vocabulary, grammar_path, beam_width, token_beam_size):
        self.vocabulary = vocabulary
        indices = {word: index for index, word in enumerate(vocabulary)}
        self.decoder = CTCPrefixBeamDecoder(indices['sil'], beam_width, token_beam_size,
                                            load_grammar(str(grammar_path), indices))

    def decode(self, probabilities):
        # Log-probabilities pass unchanged through the decoder's log-softmax.
        scores = np.log(np.clip(probabilities, 1e-30, None))
        return [self.vocabulary[token] for token in self.decoder.decode(scores).tokens]


def build_beam_search_decoder(command_set_file=None, beam_width=16, max_candidates_per_step=12):
    with open(command_set_file, 'r', encoding='utf-8') as f:
        all_words = set()
        for line in f:
            all_words.update(line.strip().split())
    return GrammarDecoder(sorted(all_words | {'sil'}), command_set_file, beam_width, max_candidates_per_step)


def infer_most_probable_sentence(word_probabilities, decoder):
    prob_matrix = as_probability_matrix(word_probabilities)
    if prob_matrix.size == 0:
        print("Warning: Empty probability matrix")
        return ""
    try:
        predicted_words = decoder.decode(prob_matrix)
        return " ".join(predicted_words)
    except Exception as e:
        print(f"Error during beam search decoding: {e}")
        return ""


def infer_captured_command(frames, audio, model, decoder, **settings):
    """Shared live/replay post-recording pipeline, ending before UI/robot action."""
    started = time.perf_counter()
    probabilities = predict_word_probs(frames, audio, model, **settings)
    neural_ready = time.perf_counter()
    sentence = infer_most_probable_sentence(probabilities, decoder)
    if not sentence:
        raise ValueError("Decoder returned no inferred sentence")
    triplet = infer_triplet(sentence)
    ready_at = time.perf_counter()
    return {"sentence": sentence, "triplet": triplet, "ready_at": ready_at,
            "windows": len(probabilities),
            "preprocessing_and_neural_ms": (neural_ready - started) * 1000,
            "decoder_and_parser_ms": (ready_at - neural_ready) * 1000}


def demo_measurements(model_path, grammar_path, output=None, **metadata):
    return StopToCommandMeasurements(output, {
        "model_artifacts": artifact_records(model_path), "grammar": file_record(grammar_path),
        "decoder": "ctc_prefix_beam", "beam_width": 16, "token_candidates": 12,
        "code": code_record(ROOT_DIR), "environment": environment_record(), **metadata,
    })


def replay_navir(args, detector, model_path, grammar_path, mode, cpu_backend, settings):
    """Replay raw NAVIR camera frames at their frame rate, without camera/mic/UI."""
    import soundfile as sf
    from dataset.dataset_sentence import SentenceDataset
    from utils.general_utils import yaml_to_dict
    dataset = None
    replay_manifest = getattr(args, "replay_manifest", None)
    if replay_manifest:
        packed = json.loads(Path(replay_manifest).read_text())
        samples = packed["recordings"][:args.replay_samples]
        subset = dict(packed["subset"])
        subset["samples"] = subset["samples"][:len(samples)]
        vocabulary = packed["vocabulary"]
    else:
        recipe = yaml_to_dict(str(args.replay_recipe))
        params = dict(recipe["data_params"])
        params.update(use_audio=False, use_video=True, urbansound_test_fold=None)
        for key in list(params):
            if "memory_cache" in key:
                params[key] = 0
        dataset = SentenceDataset(file_index="read", split="test", shuffle=False, **params)
        subset = select_runtime_subset(dataset, args.replay_samples, args.replay_seed, args.sample_manifest)
        samples = dataset.sample_idxs
        vocabulary = list(dataset.dataset_zarr.attrs["vocabulary"])
    model = build_word_predictor(
        str(model_path),
        mode,
        args.device_index,
        args.gpu_index,
        cpu_backend,
        tflite_threads=getattr(args, "tflite_threads", 4),
    )
    decoder = build_beam_search_decoder(str(grammar_path))
    if replay_manifest and decoder.vocabulary != vocabulary:
        raise ValueError("Replay/model grammar vocabulary order differs from the prepared workload")
    measurements = demo_measurements(model_path, grammar_path, args.latency_output,
                                     feed="raw_NAVIR_replay", replay_speed=args.replay_speed,
                                     subset=subset, settings=settings, mode=mode, cpu_backend=cpu_backend)
    for repeat in range(args.replay_repeats):
        for sample_number, sample in enumerate(samples):
            group = dataset._resolve_sample_group(sample["speaker"], sample.get("sample_group", ""), sample["sample"]) if dataset else None
            def source_path(key):
                if replay_manifest:
                    name = "video" if key == "source.avi" else "audio"
                    path = Path(replay_manifest).parent / sample[name]
                    if sha256_file(path) != sample[name + "_sha256"]:
                        raise ValueError("Packed raw replay source differs from its frozen manifest")
                    return path
                path = Path(group.attrs[key])
                return path if path.is_absolute() else Path(dataset.data_root_path) / path
            # Source I/O and model loading are outside the response interval.
            audio, sr = sf.read(source_path("source.wav"), dtype="float32", always_2d=True)
            capture = cv2.VideoCapture(str(source_path("source.avi")))
            if not capture.isOpened():
                raise ValueError("Could not open NAVIR replay video")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                raise ValueError("Replay video has no valid frame rate")
            futures, frame_count = [], 0
            stop_at = None
            try:
                detector.reset_tracking()
                with ThreadPoolExecutor(max_workers=1) as worker:
                    capture_started = time.perf_counter()
                    while True:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        if args.replay_mirror:
                            frame = cv2.flip(frame, 1)
                        futures.append(worker.submit(detector.image_to_lips, frame, bgr_to_rgb=True))
                        frame_count += 1
                        if args.replay_speed > 0:
                            delay = capture_started + frame_count / fps / args.replay_speed - time.perf_counter()
                            if delay > 0:
                                time.sleep(delay)
                    # End-of-recording simulates the second button event.
                    stop_at = time.perf_counter()
                    crops = [future.result() for future in futures]
                    if any(crop is None for crop in crops):
                        raise ValueError("Replay lip detection failed; cannot silently drop frames")
                audio_mono = audio.mean(axis=1)
                if sr != settings["audio_sample_rate"]:
                    audio_mono = librosa.resample(audio_mono, orig_sr=sr, target_sr=settings["audio_sample_rate"])
                result = infer_captured_command(crops, audio_mono, model, decoder, **settings)
                reference = sample["reference"] if replay_manifest else " ".join(vocabulary[int(token)]
                                     for token in sample["words"][:int(sample["word_seq_len"])])
                report = measurements.add(stop_at, result.pop("ready_at"), repeat=repeat,
                                          sample_number=sample_number, source_fps=fps,
                                          recorded_duration_seconds=frame_count / fps,
                                          reference=reference, command_correct=result["triplet"] == infer_triplet(reference), **result)
                print(f"Replay stop-to-command: {report['trials'][-1]['stop_to_command_ms']:.1f} ms; mean {report['mean_ms']:.1f} ms")
            except Exception as error:
                if stop_at is None:
                    raise
                measurements.add(stop_at, error=error, repeat=repeat, sample_number=sample_number)
                print(f"Replay trial failed: {error}")
            finally:
                capture.release()
    print(json.dumps(measurements.report(), indent=2))
    return measurements.report()


# ──────────────────────────────────────────────────────────
# Display helpers
# ──────────────────────────────────────────────────────────

# Button geometry constants (w, h)
_BTN_RECORD_SIZE = (220, 56)
_BTN_QUIT_SIZE = (140, 56)
_BTN_TOP = 14
_BTN_GAP = 16


def _compute_button_layout(frame_width):
    rw, rh = _BTN_RECORD_SIZE
    qw, qh = _BTN_QUIT_SIZE
    total_w = rw + _BTN_GAP + qw
    rx = max(0, (frame_width - total_w) // 2)
    qx = rx + rw + _BTN_GAP
    return (rx, _BTN_TOP, rw, rh), (qx, _BTN_TOP, qw, qh)


def _fit_text_to_pixel_width(text, max_width_px, font, font_scale, thickness):
    """Trim text with ellipsis so it fits a target pixel width for cv2.putText."""
    text = str(text)
    if not text:
        return ""

    (w, _), _ = cv2.getTextSize(text, font, font_scale, thickness)
    if w <= max_width_px:
        return text

    ellipsis = "..."
    lo, hi = 0, len(text)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + ellipsis
        (cw, _), _ = cv2.getTextSize(candidate, font, font_scale, thickness)
        if cw <= max_width_px:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _draw_display_frame(
    full_frame,
    lip_crop,
    lip_bbox,
    is_recording,
    overlay_text=None,
    predicted_sentence=None,
    predicted_command_summary=None,
    display_size=None,
):
    """Return a BGR display frame with bbox, lip-crop overlay, buttons, and status text."""
    orig_h, orig_w = full_frame.shape[:2]
    if display_size is not None and (orig_w, orig_h) != (int(display_size[0]), int(display_size[1])):
        target_w, target_h = int(display_size[0]), int(display_size[1])
        display = cv2.resize(full_frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        scale_x = target_w / float(orig_w)
        scale_y = target_h / float(orig_h)
    else:
        display = full_frame.copy()
        scale_x = 1.0
        scale_y = 1.0
    fh, fw = display.shape[:2]

    # Lip bounding box on the full frame
    if lip_bbox is not None:
        x1, y1, x2, y2 = lip_bbox
        x1, x2 = int(round(x1 * scale_x)), int(round(x2 * scale_x))
        y1, y2 = int(round(y1 * scale_y)), int(round(y2 * scale_y))
        box_color = (0, 0, 220) if is_recording else (0, 220, 0)
        cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)

    # Lip crop in bottom-right corner (lip_crop is RGB; display is BGR)
    if lip_crop is not None:
        ch, cw = lip_crop.shape[:2]
        margin = 8
        y_off = fh - ch - margin
        x_off = fw - cw - margin
        if y_off >= 0 and x_off >= 0:
            lip_crop_bgr = (
                cv2.cvtColor(lip_crop, cv2.COLOR_RGB2BGR)
                if lip_crop.ndim == 3 and lip_crop.shape[2] == 3
                else lip_crop
            )
            display[y_off:y_off + ch, x_off:x_off + cw] = lip_crop_bgr
            cv2.rectangle(display,
                          (x_off - 1, y_off - 1),
                          (x_off + cw + 1, y_off + ch + 1),
                          (200, 200, 200), 1)
            cv2.putText(display, "lip", (x_off + 2, y_off - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # Record / Stop and Quit buttons (centered group)
    (bx, by, bw, bh), (qx, qy, qw, qh) = _compute_button_layout(fw)
    btn_col = (0, 0, 180) if is_recording else (0, 150, 0)
    cv2.rectangle(display, (bx, by), (bx + bw, by + bh), btn_col, -1)
    cv2.rectangle(display, (bx, by), (bx + bw, by + bh), (220, 220, 220), 1)
    btn_label = "STOP  [r]" if is_recording else "RECORD [r]"
    btn_font = cv2.FONT_HERSHEY_SIMPLEX
    btn_scale = 0.9
    btn_thickness = 2
    btn_text = _fit_text_to_pixel_width(btn_label, bw - 12, btn_font, btn_scale, btn_thickness)
    (btn_tw, btn_th), btn_base = cv2.getTextSize(btn_text, btn_font, btn_scale, btn_thickness)
    btn_tx = bx + max(6, (bw - btn_tw) // 2)
    btn_ty = by + max(btn_th + 4, (bh + btn_th) // 2 - btn_base // 2)
    cv2.putText(display, btn_text, (btn_tx, btn_ty),
                btn_font, btn_scale, (255, 255, 255), btn_thickness)

    # Quit button
    cv2.rectangle(display, (qx, qy), (qx + qw, qy + qh), (40, 40, 160), -1)
    cv2.rectangle(display, (qx, qy), (qx + qw, qy + qh), (220, 220, 220), 1)
    quit_label = "QUIT [q]"
    quit_text = _fit_text_to_pixel_width(quit_label, qw - 12, btn_font, btn_scale, btn_thickness)
    (quit_tw, quit_th), quit_base = cv2.getTextSize(quit_text, btn_font, btn_scale, btn_thickness)
    quit_tx = qx + max(6, (qw - quit_tw) // 2)
    quit_ty = qy + max(quit_th + 4, (qh + quit_th) // 2 - quit_base // 2)
    cv2.putText(display, quit_text, (quit_tx, quit_ty),
                btn_font, btn_scale, (255, 255, 255), btn_thickness)

    # Recording indicator (red dot, top-right)
    if is_recording:
        cv2.circle(display, (fw - 18, 18), 9, (0, 0, 255), -1)

    # Prediction text lines (above status text)
    prediction_lines = []
    if predicted_sentence:
        prediction_lines.append(f"Result: {predicted_sentence}")
    if predicted_command_summary:
        prediction_lines.append(f"Inference: {predicted_command_summary}")

    if prediction_lines:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.75
        thickness = 2
        max_line_width = max(120, fw - 24)
        fitted_lines = [
            _fit_text_to_pixel_width(line, max_line_width, font, font_scale, thickness)
            for line in prediction_lines
        ]
        sizes = [cv2.getTextSize(line, font, font_scale, thickness) for line in fitted_lines]
        max_w = max(s[0][0] for s in sizes)
        total_h = sum(s[0][1] + s[1] for s in sizes) + (len(sizes) - 1) * 8
        y_cursor = fh - 40 - total_h
        box_left = max(6, (fw - max_w) // 2) - 4
        box_right = box_left + max_w + 8
        box_top = y_cursor - 8
        box_bottom = fh - 34
        cv2.rectangle(display, (box_left, box_top), (box_right, box_bottom), (0, 0, 0), -1)

        for line, (size, baseline) in zip(fitted_lines, sizes):
            tw, th = size
            tx = max(6, (fw - tw) // 2)
            ty = y_cursor + th
            cv2.putText(display, line, (tx, ty), font, font_scale, (50, 255, 50), thickness)
            y_cursor = ty + baseline + 8

    # Overlay / status text (bottom of frame)
    if overlay_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.75
        thickness = 2
        overlay_text = _fit_text_to_pixel_width(overlay_text, max(120, fw - 24), font, font_scale, thickness)
        (tw, _), _ = cv2.getTextSize(overlay_text, font, font_scale, thickness)
        tx = max(10, (fw - tw) // 2)
        cv2.putText(display, overlay_text, (tx, fh - 10), font, font_scale, (0, 230, 230), thickness)

    return display


def _concatenate_session_videos(video_paths, output_path):
    """Concatenate per-sentence MP4s into a single session video using ffmpeg's concat demuxer."""
    video_paths = [Path(p) for p in video_paths if Path(p).exists()]
    if not video_paths:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    list_path = output_path.with_name(f".{output_path.stem}_concat_list.txt")
    try:
        with open(list_path, "w", encoding="utf-8") as f:
            for p in video_paths:
                escaped = str(p.resolve()).replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        copy_cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(list_path),
            "-c", "copy",
            str(output_path),
        ]
        try:
            subprocess.run(copy_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            return output_path
        except subprocess.CalledProcessError as e:
            stderr_tail = e.stderr.decode(errors="ignore")[-300:] if e.stderr else ""
            print(f"Concat with stream copy failed, re-encoding instead: {stderr_tail}")
            reencode_cmd = [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", str(list_path),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
                str(output_path),
            ]
            subprocess.run(reencode_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            return output_path
    finally:
        if list_path.exists():
            try:
                list_path.unlink()
            except Exception:
                pass


def _mux_video_with_audio(video_path, audio_path, output_path):
    video_path = Path(video_path)
    output_path = Path(output_path)
    if audio_path is None:
        shutil.copy2(video_path, output_path)
        return output_path

    audio_path = Path(audio_path)
    if not audio_path.exists():
        shutil.copy2(video_path, output_path)
        return output_path

    # Pad audio with silence so the mux runs for the full video duration
    # (the audio stream only covers the recording phase, but the video also
    # contains drain / inference / wait-phase frames).
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-filter_complex",
        "[1:a]apad[a]",
        "-map",
        "0:v",
        "-map",
        "[a]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(output_path),
    ]
    try:
        subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception as e:
        print(f"Failed to mux audio into video: {e}")
        shutil.copy2(video_path, output_path)
    return output_path


def _write_saved_recording_video(display_frames, video_path, audio_path=None, fps=30.0):
    if not display_frames:
        raise ValueError("No display frames were captured for saving.")

    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    temp_video_path = video_path.with_name(f"{video_path.stem}_video_only{video_path.suffix}")

    height, width = display_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(temp_video_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {temp_video_path}")

    try:
        for frame in display_frames:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
    finally:
        writer.release()

    final_path = _mux_video_with_audio(temp_video_path, audio_path, video_path)
    if temp_video_path.exists() and temp_video_path != final_path:
        try:
            temp_video_path.unlink()
        except Exception:
            pass
    return final_path


def _parse_window_size(value):
    if value is None:
        return None
    if isinstance(value, tuple):
        if len(value) != 2:
            raise argparse.ArgumentTypeError("Window size must contain exactly two values.")
        return int(value[0]), int(value[1])
    if isinstance(value, str):
        match = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$", value)
        if not match:
            raise argparse.ArgumentTypeError("Window size must be formatted as WIDTHxHEIGHT.")
        return int(match.group(1)), int(match.group(2))
    raise argparse.ArgumentTypeError("Unsupported window size value.")

# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def main(
    mediapipe_model,
    model_path,
    grammar_path=DEFAULT_GRAMMAR_PATH,
    camera_id=0,
    mic_id=0,
    video_window_size=18,
    video_frame_overlap=12,
    audio_window_size=60,
    audio_sample_rate=32000,
    logmel_params=None,
    mode="cpu",
    device_index=0,
    gpu_index=0,
    cpu_backend="legacy",
    tflite_threads=4,
    xarm_controller=None,
    noise_snr_db=None,
    urbansound_test_fold=10,
    save_video=False,
    save_video_dir=None,
    display_mode='sentence',
    window_size=(1280, 720),
    latency_output=None,
    tail_pad_video=True,
):
    model = build_word_predictor(
        model_path,
        mode=mode,
        device_index=device_index,
        gpu_index=gpu_index,
        cpu_backend=cpu_backend,
        tflite_threads=tflite_threads,
    )
    measurements = demo_measurements(model_path, grammar_path, latency_output,
                                     feed="live_camera_microphone", mode=mode, cpu_backend=cpu_backend,
                                     video_window_size=video_window_size, video_frame_overlap=video_frame_overlap,
                                     audio_window_size=audio_window_size, logmel_params=logmel_params)
    measurements.metadata["tail_pad_video"] = tail_pad_video

    command_path = Path(grammar_path)
    if not command_path.exists():
        raise FileNotFoundError(f"Grammar file not found: {command_path}")
    try:
        decoder = build_beam_search_decoder(command_set_file=str(command_path))
    except Exception as e:
        print(f"Failed to initialize beam search decoder: {e}")
        return

    # Open OBSBOT camera
    cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("Failed to open camera.")
        return

    # ── shared state ────────────────────────────────────────
    # Recording frames are queued in order (never dropped); preview frames use a
    # single-slot buffer so detection never builds a laggy backlog during warmup.
    work_cond = threading.Condition()
    recording_queue = deque()
    pending_preview = [None]
    inflight_recording = [0]
    result_lock = threading.Lock()
    result = {"crop": None, "bbox": None}
    stop_event = threading.Event()
    start_event = threading.Event()
    recording_state = {"active": False, "dir": None, "count": 0, "stop_requested_at": None,
                       "failed_recording_crops": 0}
    control_queue = queue.Queue()
    overlay = {"text": None, "until": 0.0}
    last_sentence = {"text": ""}
    last_command_summary = {"text": ""}

    # Audio settings
    SAMPLE_RATE = audio_sample_rate
    CHANNELS = 2
    audio_frames = []
    recording_audio = False
    recording_frames = []
    recording_lock = threading.Lock()
    last_saved_time = 0.0

    noise_dataset = None
    noise_id_pairs = None
    if noise_snr_db is not None:
        try:
            import soundata

            noise_dataset = soundata.initialize('urbansound8k')
            noise_id_pairs = select_urbansound_ids(
                noise_dataset,
                test_fold=urbansound_test_fold,
                split='train',
                seed=42,
                class_labels=DEFAULT_URBANSOUND_MECHANICAL_LABELS,
            )
            print(
                f"Enabled UrbanSound augmentation at {noise_snr_db} dB using fold {urbansound_test_fold} "
                f"({len(noise_id_pairs)} mechanical clip pairs)"
            )
        except Exception as e:
            print(f"Failed to initialize UrbanSound augmentation: {e}")
            noise_dataset = None
            noise_id_pairs = None

    save_video = bool(save_video)
    save_video_dir = Path(save_video_dir) if save_video_dir is not None else Path(os.getcwd())
    session_timestamp = time.strftime("%Y%m%d_%H%M%S")
    session_dir = save_video_dir / f"session_{session_timestamp}"
    session_videos = []
    if save_video:
        session_dir.mkdir(parents=True, exist_ok=True)
        print(f"Session directory: {session_dir}")

    # ── detection worker ────────────────────────────────────
    def submit_preview(frame):
        with work_cond:
            if not recording_queue:
                pending_preview[0] = frame
                work_cond.notify()

    def submit_recording(frame):
        with work_cond:
            pending_preview[0] = None
            recording_queue.append(frame)
            inflight_recording[0] += 1
            work_cond.notify()

    def has_pending_recording_work():
        with work_cond:
            return inflight_recording[0] > 0

    def detection_worker():
        nonlocal last_saved_time
        while True:
            with work_cond:
                while not recording_queue and pending_preview[0] is None and not stop_event.is_set():
                    work_cond.wait(timeout=0.1)
                if stop_event.is_set():
                    break
                if recording_queue:
                    frame = recording_queue.popleft()
                    is_recording_frame = True
                elif pending_preview[0] is not None:
                    frame = pending_preview[0]
                    pending_preview[0] = None
                    is_recording_frame = False
                else:
                    continue

            try:
                lip_crop, lip_bbox = mediapipe_model.image_to_lips(
                    frame, bgr_to_rgb=True, return_bbox=True
                )
            except Exception:
                lip_crop, lip_bbox = None, None

            with result_lock:
                result["crop"] = lip_crop
                result["bbox"] = lip_bbox

            if is_recording_frame:
                if lip_crop is not None:
                    try:
                        with recording_lock:
                            recording_frames.append(lip_crop.copy())
                            recording_state["count"] = recording_state.get("count", 0) + 1
                            last_saved_time = time.time()
                    except Exception:
                        pass
                else:
                    recording_state["failed_recording_crops"] += 1
                with work_cond:
                    inflight_recording[0] -= 1

    worker = threading.Thread(target=detection_worker, daemon=True)
    worker.start()

    def display_message(msg, duration=3.0):
        print(msg)
        overlay["text"] = msg
        overlay["until"] = time.time() + duration

    # ── audio recording thread ──────────────────────────────
    def record_audio_thread(out_list, device=None):
        nonlocal recording_audio
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE, channels=CHANNELS, dtype='int16', device=device
            ) as stream:
                while recording_audio:
                    data, _ = stream.read(1024)
                    out_list.append(data.copy())
        except Exception as e:
            print(f"Audio record error: {e}")

    # ── keyboard input thread ───────────────────────────────
    def toggle_recording():
        if start_event.is_set():
            recording_state["stop_requested_at"] = time.perf_counter()
            start_event.clear()
        else:
            start_event.set()

    def terminal_input_worker():
        fd = sys.stdin.fileno()
        if not os.isatty(fd):
            return
        old_settings = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        try:
            while not stop_event.is_set():
                rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
                if rlist:
                    ch = sys.stdin.read(1)
                    if ch in ('r', 'R'):
                        toggle_recording()
                    if ch in ('q', '\x1b'):
                        control_queue.put('q')
                        stop_event.set()
                        break
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    input_thread = threading.Thread(target=terminal_input_worker, daemon=True)
    input_thread.start()

    # ── OpenCV window + mouse button callback ───────────────
    cv2.namedWindow("NAVIR Live Demo", cv2.WINDOW_NORMAL)
    if window_size is not None:
        cv2.resizeWindow("NAVIR Live Demo", int(window_size[0]), int(window_size[1]))

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        frame_width = (
            int(window_size[0])
            if window_size is not None
            else (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920)
        )
        (bx, by, bw, bh), (qx, qy, qw, qh) = _compute_button_layout(frame_width)
        if bx <= x <= bx + bw and by <= y <= by + bh:
            toggle_recording()
        if qx <= x <= qx + qw and qy <= y <= qy + qh:
            stop_event.set()
            control_queue.put('q')

    cv2.setMouseCallback("NAVIR Live Demo", on_mouse)

    frame_count = 0
    start_time_fps = time.time()
    last_frame_for_display = None
    pending_save = None

    try:
        while not stop_event.is_set():
            # ── warm-up ──────────────────────────────────────
            display_message("press 'r' to start recording, 'q' to quit", duration=5.0)
            while not start_event.is_set() and not stop_event.is_set():
                try:
                    ch = control_queue.get_nowait()
                except queue.Empty:
                    ch = None
                if ch in ('q', '\x1b'):
                    stop_event.set()
                    break

                ret, frame = cap.read()
                if not ret:
                    print("No frame received during warmup")
                    break

                frame = cv2.flip(frame, 1)
                last_frame_for_display = frame
                submit_preview(frame)

                with result_lock:
                    wu_crop = result.get("crop")
                    wu_bbox = result.get("bbox")
                overlay_text = None
                if overlay.get("text") and overlay.get("until", 0) > time.time():
                    overlay_text = overlay["text"]
                display_frame = _draw_display_frame(
                    frame, wu_crop, wu_bbox, is_recording=False,
                    overlay_text=overlay_text,
                    predicted_sentence=(last_sentence["text"] or None) if display_mode in ('sentence', 'both') else None,
                    predicted_command_summary=(last_command_summary["text"] or None) if display_mode in ('command', 'both') else None,
                    display_size=window_size,
                )
                if save_video and pending_save is not None:
                    pending_save["frames"].append(display_frame.copy())
                cv2.imshow("NAVIR Live Demo", display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    stop_event.set()
                    break
                if key == ord('r'):
                    start_event.set()

            if stop_event.is_set():
                print("Exiting before recording")
                break

            print("Starting recording... press 'r' again to stop")
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            rec_dir = os.path.join(os.getcwd(), f"record_{timestamp}")
            recording_output_dir = None
            saved_display_frames = []
            saved_audio_path = None
            saved_video_path = None
            audio_note = "clean audio"
            if save_video:
                recording_output_dir = session_dir / f"record_{timestamp}"
                recording_output_dir.mkdir(parents=True, exist_ok=True)
                saved_audio_path = recording_output_dir / "processed_audio.wav"
                saved_video_path = recording_output_dir / "annotated_recording.mp4"

            # os.makedirs(rec_dir, exist_ok=True)
            recording_state["dir"] = rec_dir
            recording_state["count"] = 0
            recording_state["active"] = True
            recording_state["stop_requested_at"] = None
            recording_state["failed_recording_crops"] = 0

            audio_frames.clear()
            recording_audio = True
            audio_thread = threading.Thread(
                target=record_audio_thread,
                args=(audio_frames, mic_id),
                daemon=True,
            )
            audio_thread.start()

            with recording_lock:
                recording_frames.clear()

            record_start = time.time()
            frame_count = 0
            start_time_fps = time.time()

            # ── recording loop ───────────────────────────────
            while start_event.is_set() and not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    print("No frame received during recording")
                    break

                frame = cv2.flip(frame, 1)
                last_frame_for_display = frame
                submit_recording(frame)

                with result_lock:
                    lip_crop = result.get("crop")
                    lip_bbox = result.get("bbox")

                display_frame = _draw_display_frame(
                    frame, lip_crop, lip_bbox, is_recording=True,
                    display_size=window_size,
                )
                if save_video:
                    saved_display_frames.append(display_frame.copy())
                cv2.imshow("NAVIR Live Demo", display_frame)

                frame_count += 1
                elapsed = time.time() - start_time_fps
                if elapsed >= 1.0:
                    print(f"FPS: {frame_count / elapsed:.2f}")
                    frame_count = 0
                    start_time_fps = time.time()

                key = cv2.waitKey(1) & 0xFF
                try:
                    ch = control_queue.get_nowait()
                except queue.Empty:
                    ch = None
                if key == 27 or key == ord('q') or ch in ('q', '\x1b'):
                    print("Recording cancelled by user")
                    stop_event.set()
                    break
                if key == ord('r'):
                    if start_event.is_set():
                        toggle_recording()

            record_end = time.time()
            recording_state["active"] = False
            recording_audio = False

            # ── drain worker queue ───────────────────────────
            drain_start = time.time()
            max_drain = 10.0
            while True:
                if stop_event.is_set():
                    break
                if not has_pending_recording_work():
                    break
                if time.time() - drain_start > max_drain:
                    print("Drain timeout reached")
                    break
                with result_lock:
                    lip_crop = result.get("crop")
                    lip_bbox = result.get("bbox")
                ret_drain, drain_frame = cap.read()
                if ret_drain:
                    drain_frame = cv2.flip(drain_frame, 1)
                    last_frame_for_display = drain_frame
                elif last_frame_for_display is not None:
                    drain_frame = last_frame_for_display.copy()
                else:
                    drain_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
                display_frame = _draw_display_frame(
                    drain_frame, lip_crop, lip_bbox, is_recording=False,
                    overlay_text="Processing...",
                    predicted_sentence=None,
                    display_size=window_size,
                )
                if save_video:
                    saved_display_frames.append(display_frame.copy())
                cv2.imshow("NAVIR Live Demo", display_frame)
                cv2.waitKey(10)

            if has_pending_recording_work():
                if recording_state["stop_requested_at"] is not None:
                    measurements.add(recording_state["stop_requested_at"], error="Detection drain timed out/cancelled")
                stop_event.set()
                break

            # ── finalize audio ───────────────────────────────
            audio_data_float = np.zeros((0,), dtype=np.float32)
            audio_sample_rate = SAMPLE_RATE
            try:
                audio_thread.join(timeout=5.0)
            except Exception:
                pass
            if audio_frames:
                try:
                    audio_data = np.concatenate(audio_frames, axis=0)
                    audio_data_float = audio_data.astype(np.float32).mean(axis=1) / 32768.0
                except Exception as e:
                    print(f"Failed to finalize audio: {e}")

            if audio_data_float.size == 0:
                print("No audio captured for this recording; skipping decode.")
                if recording_state["stop_requested_at"] is not None:
                    measurements.add(recording_state["stop_requested_at"], error="No audio captured")
                start_event.clear()
                continue

            if noise_snr_db is not None and noise_dataset is not None and noise_id_pairs:
                try:
                    audio_data_float, _, noise_id_pair = mix_audio_with_urbansound(
                        audio_data_float,
                        noise_dataset,
                        noise_id_pairs,
                        noise_snr_db,
                        audio_sample_rate,
                    )
                    audio_note = f"noise-augmented audio at {noise_snr_db:g} dB"
                    print(f"Applied UrbanSound noise pair {noise_id_pair} at {noise_snr_db} dB")
                except Exception as e:
                    print(f"Noise augmentation failed, continuing with clean audio: {e}")
                    audio_note = "clean audio (noise augmentation failed)"

            # ── inference (keep UI live during prediction) ──
            with recording_lock:
                captured_frames = list(recording_frames)

            inference_result = {"sentence": "", "error": None}
            inference_done = threading.Event()

            def run_inference():
                try:
                    inference_result.update(infer_captured_command(
                        captured_frames,
                        audio_data_float,
                        model,
                        decoder,
                        video_window_size=video_window_size,
                        video_frame_overlap=video_frame_overlap,
                        audio_window_size=audio_window_size,
                        audio_sample_rate=audio_sample_rate,
                        logmel_params=logmel_params,
                        tail_pad_video=tail_pad_video,
                    ))
                except Exception as e:
                    inference_result["error"] = e
                finally:
                    inference_done.set()

            inference_thread = threading.Thread(target=run_inference, daemon=True)
            inference_thread.start()

            while not inference_done.is_set() and not stop_event.is_set():
                ret_pred, pred_frame = cap.read()
                if ret_pred:
                    pred_frame = cv2.flip(pred_frame, 1)
                    last_frame_for_display = pred_frame
                    submit_preview(pred_frame)
                elif last_frame_for_display is not None:
                    pred_frame = last_frame_for_display.copy()
                else:
                    pred_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

                with result_lock:
                    pred_crop = result.get("crop")
                    pred_bbox = result.get("bbox")

                pred_display = _draw_display_frame(
                    pred_frame,
                    pred_crop,
                    pred_bbox,
                    is_recording=False,
                    overlay_text="Processing prediction...",
                    predicted_sentence=None,
                    display_size=window_size,
                )
                if save_video:
                    saved_display_frames.append(pred_display.copy())
                cv2.imshow("NAVIR Live Demo", pred_display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    stop_event.set()
                    break

            try:
                inference_thread.join(timeout=0.1)
            except Exception:
                pass

            if not inference_done.is_set():
                if recording_state["stop_requested_at"] is not None:
                    measurements.add(recording_state["stop_requested_at"], error="Prediction cancelled before command ready")
                break

            if inference_result["error"] is not None:
                print(f"Prediction error: {inference_result['error']}")
                predicted_sentence = ""
            else:
                predicted_sentence = inference_result["sentence"]

            print("=" * 50)
            print(f"Predicted sentence: {predicted_sentence}")
            pred_command, pred_obj, pred_loc = inference_result.get("triplet", infer_triplet(predicted_sentence))
            stop_at = recording_state.get("stop_requested_at")
            if stop_at is not None:
                details = {key: inference_result[key] for key in (
                    "windows", "preprocessing_and_neural_ms", "decoder_and_parser_ms") if key in inference_result}
                report = measurements.add(stop_at, inference_result.get("ready_at"),
                                          error=inference_result["error"], sentence=predicted_sentence,
                                          triplet=(pred_command, pred_obj, pred_loc),
                                          failed_recording_crops=recording_state["failed_recording_crops"], **details)
                if report["mean_ms"] is not None:
                    print(f"Stop-to-command: {report['trials'][-1]['stop_to_command_ms']:.1f} ms; session mean {report['mean_ms']:.1f} ms")
            command_summary = format_triplet(pred_command, pred_obj, pred_loc)
            print(f"Inferred triplet: {command_summary}")
            print("=" * 50)

            last_sentence["text"] = predicted_sentence
            last_command_summary["text"] = command_summary

            if xarm_controller is not None and predicted_sentence:
                try:
                    xarm_controller.safe_execute(predicted_sentence)
                except Exception as e:
                    display_message(f"xArm execution failed: {e}", duration=10.0)

            if save_video and saved_audio_path is not None and audio_data_float.size > 0:
                try:
                    wav.write(str(saved_audio_path), int(audio_sample_rate), np.asarray(audio_data_float, dtype=np.float32))
                    print(f"Saved processed audio to {saved_audio_path}")
                except Exception as e:
                    print(f"Failed to save processed audio: {e}")

            # Flush the previous sentence's video now that this sentence's prediction is shown,
            # so disk I/O doesn't compete with the recording/inference of the current sentence.
            if save_video and pending_save is not None:
                try:
                    muxed_path = _write_saved_recording_video(
                        pending_save["frames"],
                        pending_save["video_path"],
                        audio_path=pending_save["audio_path"],
                        fps=pending_save["fps"],
                    )
                    print(f"Saved annotated recording video to {muxed_path}")
                    session_videos.append(muxed_path)
                except Exception as e:
                    print(f"Failed to save annotated recording video: {e}")
                pending_save = None

            # Stash the current sentence's data; frames keep growing during the upcoming
            # warm-up (wait) phase, and the actual write happens after the next prediction.
            if save_video and saved_video_path is not None and saved_display_frames:
                pending_save = {
                    "frames": saved_display_frames,
                    "video_path": saved_video_path,
                    "audio_path": saved_audio_path,
                    "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
                }

            display_message("Done. Press 'r' to record again, or 'q' to quit.", duration=10.0)
            start_event.clear()

    finally:
        stop_event.set()
        with work_cond:
            work_cond.notify_all()
        try:
            worker.join(timeout=2.0)
        except Exception:
            pass
        if save_video and pending_save is not None:
            try:
                muxed_path = _write_saved_recording_video(
                    pending_save["frames"],
                    pending_save["video_path"],
                    audio_path=pending_save["audio_path"],
                    fps=pending_save["fps"],
                )
                print(f"Saved annotated recording video to {muxed_path}")
                session_videos.append(muxed_path)
            except Exception as e:
                print(f"Failed to save annotated recording video: {e}")
            pending_save = None

        if save_video and session_videos:
            combined_path = session_dir / f"session_{session_timestamp}_full.mp4"
            try:
                result_path = _concatenate_session_videos(session_videos, combined_path)
                if result_path is not None:
                    print(f"Saved combined session video to {result_path}")
            except Exception as e:
                print(f"Failed to concatenate session videos: {e}")

        cap.release()
        cv2.destroyAllWindows()


def build_arg_parser():
    parser = argparse.ArgumentParser(description="NAVIR live demo.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Optional runtime config fallback (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Model artifact directory (fallback: config test_model_path; required if absent).",
    )
    parser.add_argument(
        "--grammar-path",
        type=Path,
        default=None,
        help=f"Valid NAVIR sentences file (default: {DEFAULT_GRAMMAR_PATH}).",
    )
    parser.add_argument(
        "--lip-model-folder",
        type=Path,
        default=None,
        help=f"MediaPipe model cache directory (default: {DEFAULT_LIP_MODEL_FOLDER}).",
    )
    parser.add_argument("--camera-id", type=int, default=None, help="Camera device ID (default: 0).")
    parser.add_argument("--mic-id", type=int, default=None, help="Audio input device ID (default: 0).")
    parser.add_argument("--video-window-size", type=int, default=None, help="Video window length (default: 18).")
    parser.add_argument("--video-frame-overlap", type=int, default=None, help="Overlapping video frames (default: 12).")
    parser.add_argument("--audio-window-size", type=int, default=None, help="Log-mel window length (default: 60).")
    parser.add_argument("--audio-sample-rate", type=int, default=None, help="Recording/log-mel sample rate (default: 32000).")
    parser.add_argument("--n-fft", type=int, default=None, help="Log-mel FFT size (default: 1024).")
    parser.add_argument("--hop-length", type=int, default=None, help="Log-mel hop length (default: 320).")
    parser.add_argument("--n-mels", type=int, default=None, help="Number of mel bands (default: 112).")
    parser.add_argument("--fmin", type=float, default=None, help="Minimum mel frequency (default: 20).")
    parser.add_argument("--fmax", type=float, default=None, help="Maximum mel frequency (default: 16000).")
    parser.add_argument(
        "--mode",
        choices=["cpu", "akida", "gpu", "tflite"],
        default=None,
        help="Inference execution mode (default: cpu; auto-selects tflite for .tflite files).",
    )
    parser.add_argument("--device-index", type=int, default=0, help="Akida device index.")
    parser.add_argument("--gpu-index", type=int, default=0, help="TensorFlow GPU index.")
    parser.add_argument(
        "--cpu-backend",
        choices=["legacy", "keras"],
        default=None,
        help="CPU model backend (default: legacy).",
    )
    parser.add_argument(
        "--tflite-precision",
        choices=["int8", "fp32"],
        default="int8",
        help="Preferred precision when --mode tflite receives a bundle directory (default: int8).",
    )
    parser.add_argument(
        "--tflite-threads",
        type=int,
        default=4,
        help="Number of CPU threads for TFLite inference (default: 4).",
    )
    parser.add_argument(
        "--xarm-ip",
        default=None,
        help="Optional xArm IP address; xArm support is not imported when omitted.",
    )
    parser.add_argument("--noise-snr-db", type=float, default=None, help="Optional UrbanSound noise SNR in dB for recorded audio.")
    parser.add_argument("--urbansound-test-fold", type=int, default=1, help="UrbanSound fold to hold out when building the augmentation pool.")
    parser.add_argument("--save-video", action="store_true", help="Save the annotated OpenCV display and mux the processed audio into an MP4.")
    parser.add_argument("--save-video-dir", type=Path, default=None, help="Base directory for saved recordings when --save-video is enabled.")
    parser.add_argument(
        "--display-mode",
        type=str,
        default='sentence',
        choices=['sentence', 'command', 'both'],
        help="Overlay mode: show predicted sentence, inferred command triplet, or both.",
    )
    parser.add_argument(
        "--window-size",
        type=_parse_window_size,
        default=_parse_window_size("1280x720"),
        help="OpenCV window size as WIDTHxHEIGHT (default: 1280x720).",
    )
    parser.add_argument("--latency-output", type=Path, help="Write per-trial and mean stop-button-to-command latency JSON")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--replay-recipe", type=Path, help="Replay raw recorded NAVIR samples instead of opening camera/microphone")
    replay.add_argument("--replay-manifest", type=Path, help="Portable replay.json pack; the full NAVIR dataset/index is not required")
    parser.add_argument("--replay-samples", type=int, default=6)
    parser.add_argument("--replay-repeats", type=int, default=3)
    parser.add_argument("--replay-seed", type=int, default=42)
    parser.add_argument("--replay-speed", type=float, default=1.0, help="1 = realistic live pacing; 0 = unpaced stress replay")
    parser.add_argument("--replay-mirror", action="store_true", help="Mirror replay frames like the live display")
    parser.add_argument("--sample-manifest", type=Path, help="Reuse/create the same small private recording subset")
    parser.add_argument("--tail-pad-video", action=argparse.BooleanOptionalAction, default=None,
                        help="Repeat the final frame to complete one trailing window (live NAVIR default: enabled)")
    return parser


def cli(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = _load_runtime_config(args.config)
    if args.replay_recipe:
        from utils.general_utils import yaml_to_dict
        replay_recipe = yaml_to_dict(str(args.replay_recipe))
        config.update(replay_recipe["data_params"])
        config["tail_pad_video"] = replay_recipe["data_params"].get("tail_pad_video", False)
    elif args.replay_manifest:
        replay_params = json.loads(args.replay_manifest.read_text())["data_params"]
        config.update(replay_params)
        config["tail_pad_video"] = replay_params.get("tail_pad_video", False)
    config_logmel = _extract_logmel_params_from_config(config)

    model_path = _resolve_setting(args.model_path, config, "test_model_path")
    if model_path is None:
        parser.error("--model-path is required when config does not define test_model_path")
    model_path = Path(model_path)

    grammar_path = Path(_resolve_setting(
        args.grammar_path, config, "NAVIR_possible_sentences_file", DEFAULT_GRAMMAR_PATH
    ))
    lip_model_folder = Path(_resolve_setting(
        args.lip_model_folder, config, "lip_detector_folder", DEFAULT_LIP_MODEL_FOLDER
    ))
    camera_id = int(_resolve_setting(args.camera_id, config, "obsbot_camera_id", 0))
    mic_id = int(_resolve_setting(args.mic_id, config, "obsbot_mic_id", 0))
    video_window_size = int(_resolve_setting(args.video_window_size, config, "video_window_size", 18))
    video_frame_overlap = int(_resolve_setting(args.video_frame_overlap, config, "video_frame_overlap", 12))
    audio_window_size = int(_resolve_setting(args.audio_window_size, config, "audio_window_size", 60))
    audio_sample_rate = int(
        args.audio_sample_rate
        if args.audio_sample_rate is not None
        else config_logmel.get("sr", config.get("audio_sample_rate", 32000))
    )
    logmel_params = {
        "sr": audio_sample_rate,
        "n_fft": args.n_fft if args.n_fft is not None else config_logmel.get("n_fft", 1024),
        "hop_length": args.hop_length if args.hop_length is not None else config_logmel.get("hop_length", 320),
        "n_mels": args.n_mels if args.n_mels is not None else config_logmel.get("n_mels", 112),
        "fmin": args.fmin if args.fmin is not None else config_logmel.get("fmin", 20),
        "fmax": args.fmax if args.fmax is not None else config_logmel.get("fmax", 16000),
    }
    if args.mode is None and model_path.is_file() and model_path.suffix == ".tflite":
        mode = "tflite"
    else:
        mode = _resolve_setting(args.mode, config, "execution_mode", "cpu")
    cpu_backend = _resolve_setting(args.cpu_backend, config, "cpu_backend", "legacy")
    tail_pad_video = bool(_resolve_setting(args.tail_pad_video, config, "tail_pad_video", True))

    if mode not in {"cpu", "akida", "gpu", "tflite"}:
        parser.error("execution mode must be one of: cpu, akida, gpu, tflite")
    if mode == "tflite":
        try:
            model_path = _resolve_tflite_model_path(model_path, precision=args.tflite_precision)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
    elif not model_path.is_dir():
        parser.error(f"model artifact directory not found: {model_path}")
    if cpu_backend not in {"legacy", "keras"}:
        parser.error("CPU backend must be one of: legacy, keras")
    if args.tflite_threads <= 0:
        parser.error("--tflite-threads must be positive")
    if video_window_size <= 0:
        parser.error("--video-window-size must be positive")
    if not 0 <= video_frame_overlap < video_window_size:
        parser.error("--video-frame-overlap must be non-negative and smaller than --video-window-size")
    if audio_window_size <= 0 or audio_sample_rate <= 0:
        parser.error("--audio-window-size and --audio-sample-rate must be positive")
    if args.replay_samples <= 0 or args.replay_repeats <= 0 or args.replay_speed < 0:
        parser.error("Replay samples/repeats must be positive and speed non-negative")
    if (args.replay_recipe or args.replay_manifest) and (args.xarm_ip or args.noise_snr_db is not None):
        parser.error("Recorded replay does not dispatch robot actions or silently synthesize noise")

    lip_model_folder.mkdir(parents=True, exist_ok=True)
    is_replay = bool(args.replay_recipe or args.replay_manifest)
    lip_model = LipDetectionModelInterface(
        model_folder=str(lip_model_folder),
        resize_height=88,
        resize_width=176,
        video_mode=not is_replay,
    )

    if args.replay_recipe or args.replay_manifest:
        return replay_navir(args, lip_model, model_path, grammar_path, mode, cpu_backend, {
            "video_window_size": video_window_size, "video_frame_overlap": video_frame_overlap,
            "audio_window_size": audio_window_size, "audio_sample_rate": audio_sample_rate,
            "logmel_params": logmel_params,
            "tail_pad_video": tail_pad_video,
        })

    xarm_controller = None
    try:
        if args.xarm_ip:
            from utils.xarm_command_executor import XArmController

            xarm_controller = XArmController(args.xarm_ip)
            xarm_controller.initialize()

        main(
            lip_model,
            model_path=str(model_path),
            grammar_path=grammar_path,
            camera_id=camera_id,
            mic_id=mic_id,
            video_window_size=video_window_size,
            video_frame_overlap=video_frame_overlap,
            audio_window_size=audio_window_size,
            audio_sample_rate=audio_sample_rate,
            logmel_params=logmel_params,
            mode=mode,
            device_index=args.device_index,
            gpu_index=args.gpu_index,
            cpu_backend=cpu_backend,
            tflite_threads=args.tflite_threads,
            xarm_controller=xarm_controller,
            noise_snr_db=args.noise_snr_db,
            urbansound_test_fold=args.urbansound_test_fold,
            save_video=args.save_video,
            save_video_dir=args.save_video_dir,
            display_mode=args.display_mode,
            window_size=args.window_size,
            latency_output=args.latency_output,
            tail_pad_video=tail_pad_video,
        )
    finally:
        if xarm_controller is not None:
            try:
                xarm_controller.disconnect()
                print("xArm disconnected cleanly.")
            except Exception as e:
                print(f"Failed to disconnect xArm: {e}")


if __name__ == "__main__":
    cli()
