import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from utils.experiment_provenance import training_signature
from utils.runtime_measurements import StopToCommandMeasurements, select_runtime_subset, measure_forward_calls


class ProvenanceAndRuntimeProtocolTests(unittest.TestCase):
    def test_explicit_navir_fold_matches_numbered_fold_with_empty_zarr_group(self):
        import zarr
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "NAVIR_data.zarr"
            root = zarr.open_group(str(path), mode="w")
            for number in range(1, 7):
                root.create_group(f"s{number}/command")
            root.create_group("unused")
            explicit = {"data_params": {"zarr_data_path": str(path), "split_factor": "speaker",
                                        "val_speakers": ["s5"], "test_speakers": ["s5"], "use_video": True}}
            numbered = {"data_params": {"zarr_data_path": str(path), "split_factor": "speaker",
                                        "speaker_fold": 5, "use_video": True}}
            self.assertEqual(training_signature(explicit), training_signature(numbered))

    def test_training_signature_distinguishes_navir_sampling_but_preserves_grid(self):
        old = {"data_params": {"zarr_data_path": "/old/NAVIR_data.zarr", "use_audio": True, "use_video": False}}
        new = json.loads(json.dumps(old))
        new["data_params"]["audio_window_count_policy"] = "video_length"
        self.assertNotEqual(training_signature(old), training_signature(new))
        for value in (old, new):
            value["data_params"]["zarr_data_path"] = "/new/GRID_data.zarr"
        self.assertEqual(training_signature(old), training_signature(new))
        new["data_params"]["audio_window_reference_size"] = 72
        self.assertNotEqual(training_signature(old), training_signature(new))



    def test_stop_to_command_excludes_failed_trials_from_mean_but_reports_them(self):
        measurements = StopToCommandMeasurements()
        measurements.add(1.0, 1.1)
        measurements.add(2.0, 2.3)
        report = measurements.add(3.0, 4.0, error="failed")
        self.assertAlmostEqual(report["mean_ms"], 200)
        self.assertEqual(report["failed_trials"], 1)
        with self.assertRaises(ValueError):
            measurements.add(4.0, 3.0)

    def test_neural_loop_counts_only_measurement_not_warmup(self):
        calls = []
        latencies, wall = measure_forward_calls(calls.append, ["a", "b"], 5, 2)
        self.assertEqual(calls, ["a", "b", "a", "b", "a", "b", "a"])
        self.assertEqual(len(latencies), 5)
        self.assertGreater(wall, 0)

    def test_power_logger_markers_bracket_measured_calls_after_warmup(self):
        calls, events = [], []
        def event(value):
            events.append((value, len(calls)))
        measure_forward_calls(calls.append, ["input"], 3, warmup=2, on_measurement_event=event)
        self.assertEqual([entry[0]["event"] for entry in events], ["warmup_start", "warmup_complete", "measurement_start", "measurement_end"])
        self.assertEqual([entry[1] for entry in events], [0, 2, 2, 5])
        self.assertEqual(events[-1][0]["completed_invocations"], 3)

    def test_small_subset_round_robins_speakers_and_reuses_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root / "index.pkl"
            index.write_bytes(b"index")
            dataset = Mock()
            dataset.idxs_path = str(index)
            dataset.video_key = "lips"
            samples = [{"speaker": speaker, "sample": str(i), "words": [1], "word_seq_len": 1}
                       for speaker in ("a", "b") for i in range(4)]
            dataset.sample_idxs = samples
            dataset._resolve_sample_group.side_effect = lambda speaker, group, sample: {"lips": np.zeros((int(sample) + 20,))}
            manifest = root / "subset.json"
            first = select_runtime_subset(dataset, 4, manifest=manifest)
            self.assertEqual(len({sample["speaker"] for sample in first["samples"]}), 2)
            dataset.sample_idxs = list(reversed(samples))
            second = select_runtime_subset(dataset, 4, seed=100, manifest=manifest)
            self.assertEqual(first["samples"], second["samples"])
            index.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "index hash"):
                select_runtime_subset(dataset, 4, manifest=manifest)

    def test_three_decoders_receive_identical_read_only_logits(self):
        from scripts.evaluation import evaluate_runtime_variants as evaluator
        from utils.ctc_decoders import DecodeResult
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation.json"
            args = argparse.Namespace(max_samples=None, batch_size=1, recipe="recipe.yaml", seed=42,
                                      condition="clean", checkpoint="checkpoint", tflite_model=None,
                                      num_threads=1, use_quantized_model=False, decoders=["all"],
                                      grammar="grammar.txt", beam_width=16, token_beam_size=12,
                                      snr_db=None, output=str(output), save_predictions=True, save_logits=True, override=[])
            data = Mock()
            labels = np.array([[0, 1] + [0] * 8 + [2, 4]], dtype=np.int32)
            inputs = (np.zeros((1, 4, 1, 1, 1)), np.zeros((1, 4, 1, 1, 1)))
            data.create_tf_dataset.return_value = [(inputs, labels)]
            runner = Mock(backend="test", parameter_count=1, model_size_bytes=1)
            runner.precision_audit = None
            runner.execution_report = {"mode": "eager"}
            runner.predict.return_value = np.array([[4, 0, 0], [0, 0, 4], [0, 4, 0], [0, 0, 4]], np.float32)
            seen = []
            def decode(logits, *ignored):
                self.assertFalse(logits.flags.writeable)
                seen.append(logits)
                return DecodeResult((0, 1), 0, 0)
            decoder = Mock()
            decoder.decode.side_effect = decode
            with patch.object(evaluator, "resolve_recipe", return_value="recipe.yaml"), \
                 patch.object(evaluator.general_utils, "yaml_to_dict", return_value={"data_params": {"zarr_data_path": "GRID_data.zarr"}}), \
                 patch.object(evaluator, "SentenceDataset", return_value=data), \
                 patch.object(evaluator.zarr, "open", return_value=Mock(attrs={"vocabulary": ["a", "b", "sil"]})), \
                 patch.object(evaluator, "create_runner", return_value=runner), \
                 patch.object(evaluator, "load_grammar", return_value=[(0, 1)]), \
                 patch.object(evaluator, "greedy_ctc_decode", side_effect=decode), \
                 patch.object(evaluator, "CTCPrefixBeamDecoder", return_value=decoder), \
                 patch.object(evaluator, "decoder_evaluation_key", return_value="key"), \
                 patch.object(evaluator, "provenance_record", return_value={}):
                evaluator.main(args)
            runner.predict.assert_called_once()
            self.assertEqual(len(seen), 3)
            self.assertTrue(all(value is seen[0] for value in seen))
            report = json.loads(output.read_text())
            self.assertTrue(report["shared_logits"])
            self.assertTrue(output.with_name("evaluation_logits.npz").exists())


if __name__ == "__main__":
    unittest.main()
