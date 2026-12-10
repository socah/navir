import argparse
import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from utils.runtime_measurements import StopToCommandMeasurements


class LiveResponseReplayTests(unittest.TestCase):
    def test_portable_replay_cli_needs_no_dataset_and_runs_post_stop_preprocessing(self):
        from scripts.demo import live_demo
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model").mkdir()
            (root / "grammar.txt").write_text("home\n")
            for name in ("clip.avi", "clip.wav"):
                (root / name).write_bytes(name.encode())
            params = {"video_window_size": 18, "video_frame_overlap": 12, "audio_window_size": 60,
                      "logmel_params": {"sr": 32000, "n_fft": 1024, "hop_length": 320, "n_mels": 112,
                                        "fmin": 20, "fmax": 16000}}
            record = {"video": "clip.avi", "audio": "clip.wav", "reference": "home"}
            for name in ("video", "audio"):
                record[name + "_sha256"] = hashlib.sha256((root / record[name]).read_bytes()).hexdigest()
            manifest = root / "replay.json"
            manifest.write_text(json.dumps({"data_params": params, "recordings": [record],
                                            "vocabulary": ["home", "sil"], "subset": {"samples": [{}]}}))
            capture = Mock()
            capture.isOpened.return_value = True
            capture.get.return_value = 30.0
            capture.read.side_effect = [(True, np.zeros((20, 20, 3), np.uint8))] * 18 + [(False, None)]
            detector = Mock()
            detector.image_to_lips.return_value = np.zeros((88, 176, 3), np.uint8)
            model = Mock()
            model.predict_preprocessed_batch.return_value = np.array([[5.0, 0.0]])
            with patch("dataset.dataset_sentence.SentenceDataset") as dataset, \
                 patch("soundfile.read", return_value=(np.zeros((10240, 2), np.float32), 32000)), \
                 patch.object(live_demo.cv2, "VideoCapture", return_value=capture), \
                 patch.object(live_demo, "LipDetectionModelInterface", return_value=detector), \
                 patch.object(live_demo, "build_word_predictor", return_value=model):
                report = live_demo.cli([
                    "--config", str(root / "absent.yaml"), "--model-path", str(root / "model"),
                    "--grammar-path", str(root / "grammar.txt"), "--lip-model-folder", str(root / "lip"),
                    "--replay-manifest", str(manifest), "--replay-repeats", "1", "--replay-speed", "0",
                    "--latency-output", str(root / "latency.json"),
                ])
            dataset.assert_not_called()
            model.predict_preprocessed_batch.assert_called_once()
            self.assertEqual(report["successful_trials"], 1)
            self.assertEqual(report["trials"][0]["sentence"], "home")
            self.assertTrue((root / "latency.json").is_file())

    def test_raw_replay_uses_crop_worker_and_shared_post_stop_pipeline(self):
        from scripts.demo import live_demo
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(replay_recipe=Path(directory) / "recipe.yaml", replay_samples=1,
                                      replay_seed=42, sample_manifest=None, device_index=0, gpu_index=0,
                                      latency_output=None, replay_speed=1.0, replay_repeats=1, replay_mirror=False)
            sample = {"speaker": "private", "sample": "clip", "words": [0], "word_seq_len": 1}
            dataset = Mock(sample_idxs=[sample], data_root_path=directory)
            dataset.dataset_zarr.attrs = {"vocabulary": ["home"]}
            dataset._resolve_sample_group.return_value = Mock(attrs={"source.wav": "audio.wav", "source.avi": "video.avi"})
            capture = Mock()
            capture.isOpened.return_value = True
            capture.get.return_value = 30.0
            frame = np.zeros((20, 20, 3), dtype=np.uint8)
            capture.read.side_effect = [(True, frame)] * 3 + [(False, None)]
            detector = Mock()
            detector.image_to_lips.return_value = np.zeros((88, 176, 3), dtype=np.uint8)
            measurements = StopToCommandMeasurements()
            settings = {"audio_sample_rate": 32000}
            def inferred(crops, audio, model, decoder, **kwargs):
                self.assertEqual(len(crops), 3)
                self.assertEqual(audio.ndim, 1)
                return {"ready_at": time.perf_counter(), "sentence": "home", "triplet": (None, None, None), "windows": 1}
            with patch("dataset.dataset_sentence.SentenceDataset", return_value=dataset), \
                 patch("utils.general_utils.yaml_to_dict", return_value={"data_params": {}}), \
                 patch("soundfile.read", return_value=(np.zeros((3200, 2), np.float32), 32000)), \
                 patch.object(live_demo.cv2, "VideoCapture", return_value=capture) as video_capture, \
                 patch.object(live_demo, "select_runtime_subset", return_value={}), \
                 patch.object(live_demo, "build_word_predictor", return_value=Mock()), \
                 patch.object(live_demo, "build_beam_search_decoder", return_value=Mock()), \
                 patch.object(live_demo, "demo_measurements", return_value=measurements), \
                 patch.object(live_demo, "infer_captured_command", side_effect=inferred) as inference, \
                 patch.object(live_demo.time, "sleep") as sleep:
                report = live_demo.replay_navir(args, detector, "model", "grammar", "cpu", "legacy", settings)
            video_capture.assert_called_once_with(str(Path(directory) / "video.avi"))
            self.assertEqual(detector.image_to_lips.call_count, 3)
            self.assertEqual(sleep.call_count, 3)
            inference.assert_called_once()
            self.assertEqual(report["successful_trials"], 1)
            self.assertGreaterEqual(report["mean_ms"], 0)
            capture.release.assert_called_once()

    def test_inferred_command_ready_time_includes_parser_but_not_display(self):
        from scripts.demo import live_demo
        decoder = Mock()
        decoder.decode.return_value = ["go", "home"]
        with patch.object(live_demo, "predict_word_probs", return_value=[np.array([1.0, 0.0])]), \
             patch.object(live_demo, "infer_triplet", return_value=("go", "home", None)) as parser:
            result = live_demo.infer_captured_command([], np.zeros(3), Mock(), decoder)
        parser.assert_called_once_with("go home")
        self.assertEqual(result["triplet"], ("go", "home", None))
        self.assertEqual(result["windows"], 1)
        self.assertLessEqual(result["ready_at"], time.perf_counter())

    def test_tflite_mode_resolves_bundle_and_batches_windows(self):
        from scripts.demo import live_demo
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            int8_path = root / "model_int8.tflite"
            fp32_path = root / "model_fp32.tflite"
            int8_path.write_bytes(b"int8")
            fp32_path.write_bytes(b"fp32")
            self.assertEqual(live_demo._resolve_tflite_model_path(root, "int8"), int8_path)
            self.assertEqual(live_demo._resolve_tflite_model_path(root, "fp32"), fp32_path)
            self.assertEqual(live_demo._resolve_tflite_model_path(fp32_path, "int8"), fp32_path)

            fake_interpreter = Mock()
            fake_interpreter.get_input_details.return_value = [
                {"index": 0, "name": "serving_default_video:0", "shape": np.array([1, 1, 88, 176, 18]), "dtype": np.int8, "quantization": (1.0, -128)},
                {"index": 1, "name": "serving_default_audio:0", "shape": np.array([1, 1, 112, 112, 1]), "dtype": np.int8, "quantization": (1.0, -128)},
            ]
            fake_interpreter.get_output_details.return_value = [
                {"index": 2, "name": "logits:0", "shape": np.array([1, 2, 2]), "dtype": np.int8, "quantization": (0.5, 0)},
            ]
            fake_interpreter.get_tensor.return_value = np.array([[[10, 0], [0, 10]]], dtype=np.int8)
            with patch.object(live_demo.tf.lite, "Interpreter", return_value=fake_interpreter) as interp_cls:
                predictor = live_demo.build_word_predictor(str(int8_path), mode="tflite", tflite_threads=2)
                frames = np.zeros((2, 88, 176, 18), dtype=np.float32)
                specs = np.zeros((2, 112, 112, 1), dtype=np.float32)
                out = predictor.predict_preprocessed_batch(frames, specs)
            interp_cls.assert_called_once_with(model_path=str(int8_path), num_threads=2)
            self.assertEqual(predictor.precision, "int8")
            self.assertEqual(out.shape, (2, 2))
            np.testing.assert_allclose(out, np.array([[5.0, 0.0], [0.0, 5.0]]))
            video_set = fake_interpreter.set_tensor.call_args_list[0][0][1]
            audio_set = fake_interpreter.set_tensor.call_args_list[1][0][1]
            self.assertEqual(video_set.shape, (1, 2, 88, 176, 18))
            self.assertEqual(audio_set.shape, (1, 2, 112, 112, 1))


if __name__ == "__main__":
    unittest.main()
