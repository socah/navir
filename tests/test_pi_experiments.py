import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.pi.pi_experiments import (workspace, upload, configuration, bundle_identity, prepare, bundle_identities_match, completed_meter_record)
from utils.experiment_provenance import recipe_signature_without_caching


class PiExperimentTests(unittest.TestCase):
    def test_old_qat_meter_reports_cannot_satisfy_graph_remeasurement(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, _, path, session = self.meter_fixture(Path(directory))
            trial = session['metadata']['trial']
            benchmark = json.loads(path.with_name(trial + '.json').read_text())
            deployment = json.loads(path.with_name(trial + '.deployment.json').read_text())
            session['metadata']['backend'] = 'qat'
            benchmark['backend'] = 'keras_modular_qat'
            records = [(path, session, benchmark, deployment)]
            def match():
                return completed_meter_record(records, args, deployment['bundle'],
                                              session['metadata']['model'], 'qat', 'window', 1)
            self.assertIsNone(match())
            benchmark['execution_report'] = {'mode': 'graph_no_meta_optimizer', 'exact_logit_parity': True}
            self.assertEqual(match(), path)
            args.quantized_execution = 'eager'
            self.assertIsNone(match())
            benchmark.pop('execution_report')
            self.assertEqual(match(), path)





    def meter_fixture(self, root):
        recipes = root / "resolved-recipes"
        recipes.mkdir()
        name = "ann_competitor_grid_unseen_video"
        recipe = recipes / f"{name}.yaml"
        recipe.write_text("model:\n  _target_: models.efficient_avsr.EfficientAVSR\ndata_params:\n  use_audio: false\n")
        checkpoint = root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "model.keras").write_bytes(b"trained weights")
        args = argparse.Namespace(artifacts=str(root), seed=42, host="raspberry", directory="navir_pi_v2",
                                  threads="1 4", samples=12, warmup=50, iterations=1000, seconds=300,
                                  output=str(root / "pi-meter.sh"), meter_only_script=True,
                                  fnb58_meter=True, manual_meter=False, meter_seconds=300,
                                  meter_settling_seconds=30, meter_device=None, representative_batches=100)
        results = root / "benchmarks/pi"
        results.mkdir(parents=True)
        trial = f"{name}_s42_clean_neural__fp32__window__t1__r1__test"
        session = {"state": "completed", "acquisition": "fnb58_usb", "settling_seconds": 30,
                   "raw_trace": trial + ".meter.jsonl",
                   "metadata": {"model": name, "backend": "fp32", "scope": "window", "threads": 1,
                                "trial": trial, "benchmark_json": trial + ".json"},
                   "idle": {"duration_seconds": 300, "measured_mwh": 100},
                   "inference": {"duration_seconds": 300, "measured_mwh": 200, "completed_invocations": 100}}
        benchmark = {"backend": "tflite_fp32", "measurement_mode": "operator_controlled",
                     "measurement_scope": "window", "num_threads": 1, "warmup_iterations": 50,
                     "measured_iterations": 100, "input_snr_db": None, "input_condition": "clean"}
        deployment = {"bundle": bundle_identity(recipe, checkpoint, 12, 42, None, ["keras", "fp32", "int8"]),
                      "host": args.host, "directory": args.directory, "meter_report": trial + ".meter.json",
                      "representative_batches": 100}
        for suffix, value in ((".meter.json", session), (".json", benchmark),
                              (".deployment.json", deployment), (".json.hardware.json", {"exit_code": 0})):
            (results / (trial + suffix)).write_text(json.dumps(value))
        for suffix in (".log", ".json.telemetry.jsonl", ".meter.jsonl"):
            (results / (trial + suffix)).write_text("retained data\n")
        return args, recipe, checkpoint, results / (trial + ".meter.json"), session






    def test_single_backend_command_reuses_original_multi_backend_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args, recipe, checkpoint, _, _ = self.meter_fixture(root)
            args.backends, args.prepare_backends = "fp32", "keras fp32 int8"
            args.label, args.snr_db = "shared_bundle", None
            bundle = root / "pi/bundles/shared_bundle"
            bundle.mkdir(parents=True)
            identity = bundle_identity(recipe, checkpoint, args.samples, args.seed, None, args.prepare_backends.split())
            (bundle / "bundle.json").write_text(json.dumps(identity))
            config = {"model": {"_target_": "models.efficient_avsr.EfficientAVSR"}, "data_params": {}}
            with patch("scripts.pi.pi_experiments.configuration", return_value=(recipe, config, checkpoint)), \
                 patch("scripts.pi.pi_experiments.run") as run:
                self.assertEqual(prepare(args, recipe.stem), ("shared_bundle", bundle))
                run.assert_not_called()

    def test_recipe_matching_excludes_only_memory_cache_sizes_and_fractions(self):
        original = {"model": {"width": 4}, "data_params": {
            "audio_window_size": 60, "zarr_data_path": "/data/GRID.zarr", "num_parallel_calls": 8},
            "training_params": {"epochs": 30}}
        cached = json.loads(json.dumps(original))
        for modality in ("audio", "video", "noise"):
            cached["data_params"][modality + "_memory_cache_samples"] = 1000
            cached["data_params"][modality + "_memory_cache_fraction"] = 0.8
        signature = recipe_signature_without_caching(original)
        self.assertEqual(signature, recipe_signature_without_caching(cached))
        self.assertIn("audio_memory_cache_samples", cached["data_params"])  # Input not mutated.
        for section, key, value in (("model", "width", 8), ("data_params", "audio_window_size", 72),
                                    ("data_params", "zarr_data_path", "/different/data.zarr"),
                                    ("data_params", "num_parallel_calls", 1), ("training_params", "epochs", 60)):
            changed = json.loads(json.dumps(cached))
            changed[section][key] = value
            self.assertNotEqual(signature, recipe_signature_without_caching(changed))

    def test_prepare_reuses_legacy_bundle_with_cache_only_changes_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            args, recipe, checkpoint, _, _ = self.meter_fixture(Path(directory))
            args.backends, args.prepare_backends = "fp32", "keras fp32 int8"
            args.label, args.snr_db = "shared_bundle", None
            bundle = Path(directory) / "pi/bundles/shared_bundle"
            bundle.mkdir(parents=True)
            old_recipe = recipe.read_bytes()
            (bundle / "recipe.yaml").write_bytes(old_recipe)
            identity = bundle_identity(recipe, checkpoint, args.samples, args.seed, None, args.prepare_backends.split())
            identity.pop("recipe_match_sha256")  # Existing bundles predate semantic matching.
            old_json = json.dumps(identity)
            (bundle / "bundle.json").write_text(old_json)
            recipe.write_text(recipe.read_text() + "  video_memory_cache_fraction: 0.8\n")
            config = {"model": {"_target_": "models.efficient_avsr.EfficientAVSR"}, "data_params": {}}
            with patch("scripts.pi.pi_experiments.configuration", return_value=(recipe, config, checkpoint)), \
                 patch("scripts.pi.pi_experiments.run") as run:
                self.assertEqual(prepare(args, recipe.stem), ("shared_bundle", bundle))
                run.assert_not_called()
            self.assertEqual((bundle / "bundle.json").read_text(), old_json)
            self.assertEqual((bundle / "recipe.yaml").read_bytes(), old_recipe)


    def test_cache_matching_still_rejects_checkpoint_workload_and_backend_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            args, recipe, checkpoint, _, _ = self.meter_fixture(Path(directory))
            saved = bundle_identity(recipe, checkpoint, 12, 42, None, ["keras", "fp32", "int8"])
            recipe.write_text(recipe.read_text() + "  video_memory_cache_fraction: 0.8\n")
            requested = bundle_identity(recipe, checkpoint, 12, 42, None, ["keras", "fp32", "int8"])
            self.assertTrue(bundle_identities_match(saved, requested))
            for key, value in (("checkpoint", "/other/checkpoint"), ("checkpoint_hashes", {"model.keras": "different"}),
                               ("samples", 20), ("seed", 43), ("snr_db", -10), ("backends", ["fp32"])):
                self.assertFalse(bundle_identities_match(saved, dict(requested, **{key: value})))


    def test_video_only_exception_keeps_scientific_and_workload_changes_strict(self):
        with tempfile.TemporaryDirectory() as directory:
            args, recipe, checkpoint, _, _ = self.meter_fixture(Path(directory))
            original = {"model": {"_target_": "models.efficient_avsr.EfficientAVSR"},
                        "data_params": {"use_video": True, "use_audio": False, "video_window_size": 15,
                                        "video_frame_overlap": 10, "num_parallel_calls": 16}}
            recipe.write_text(json.dumps(original))
            saved = bundle_identity(recipe, checkpoint, 12, 42, None, ["keras", "fp32", "int8"])
            for key, value in (("use_audio", True), ("use_video", False), ("video_window_size", 18),
                               ("video_frame_overlap", 12), ("tail_pad_video", True),
                               ("audio_window_reference_size", 72),
                               ("audio_window_count_policy", "invalid"), ("zarr_data_path", "/other/data.zarr")):
                current = json.loads(json.dumps(original))
                current["data_params"].update(num_parallel_calls=8, audio_window_count_policy="video_length")
                current["data_params"][key] = value
                recipe.write_text(json.dumps(current))
                requested = bundle_identity(recipe, checkpoint, 12, 42, None, ["keras", "fp32", "int8"])
                self.assertFalse(bundle_identities_match(saved, requested), key)

    def test_av_cached_inputs_allow_loader_defaults_but_not_audio_preprocessing_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            args, recipe, checkpoint, _, _ = self.meter_fixture(Path(directory))
            original = {"model": {"_target_": "models.modular_model.ModularModel"},
                        "data_params": {"use_video": True, "use_audio": True,
                                        "video_window_size": 15, "audio_window_size": 60,
                                        "noise_aug_ratio": 0.8, "num_parallel_calls": 16,
                                        "prefetch_buffer_size": 16}}
            recipe.write_text(json.dumps(original))
            snapshot = Path(directory) / "archived.yaml"
            snapshot.write_bytes(recipe.read_bytes())
            saved = bundle_identity(recipe, checkpoint, 12, 42, -10, ["keras", "fp32", "int8"])
            saved.pop("recipe_match_sha256")
            saved.pop("recipe_visual_reuse_sha256")
            current = json.loads(json.dumps(original))
            current["data_params"].update(audio_window_count_policy="video_length", audio_window_reference_size=None,
                                          num_parallel_calls=8, prefetch_buffer_size=8, audio_memory_cache_fraction=1)
            recipe.write_text(json.dumps(current))
            requested = bundle_identity(recipe, checkpoint, 12, 42, -10, ["keras", "fp32", "int8"])
            self.assertTrue(bundle_identities_match(saved, requested, snapshot))
            self.assertFalse(bundle_identities_match(saved, requested))
            for key, value in (("audio_window_size", 72), ("noise_aug_ratio", 0),
                               ("video_window_size", 18), ("tail_pad_video", True), ("use_video", False)):
                changed = json.loads(json.dumps(current))
                changed["data_params"][key] = value
                recipe.write_text(json.dumps(changed))
                requested = bundle_identity(recipe, checkpoint, 12, 42, -10, ["keras", "fp32", "int8"])
                self.assertFalse(bundle_identities_match(saved, requested, snapshot), key)

    def test_audio_only_count_policy_remains_strict_and_old_video_signature_is_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            args, recipe, checkpoint, _, _ = self.meter_fixture(Path(directory))
            for use_video in (True, False):
                original = {"data_params": {"use_video": use_video, "use_audio": not use_video,
                                             "audio_window_count_policy": "legacy_fixed_75"}}
                recipe.write_text(json.dumps(original))
                saved = bundle_identity(recipe, checkpoint, 12, 42, None, ["keras"])
                saved["recipe_video_only_reuse_sha256"] = saved.pop("recipe_visual_reuse_sha256")
                original["data_params"]["audio_window_count_policy"] = "video_length"
                recipe.write_text(json.dumps(original))
                requested = bundle_identity(recipe, checkpoint, 12, 42, None, ["keras"])
                self.assertEqual(bundle_identities_match(saved, requested), use_video)


    def local_ssh(self, home):
        def execute(command, **kwargs):
            result = subprocess.run([sys.executable, *shlex.split(command[-1])[1:]],
                                    env=dict(os.environ, HOME=str(home)), text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if result.returncode:
                raise subprocess.CalledProcessError(result.returncode, command, result.stdout, result.stderr)
            return result.stdout
        return execute

    def test_workspace_refuses_existing_user_folder_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            original = home / "existing"
            original.mkdir()
            (original / "sentinel").write_text("keep")
            args = argparse.Namespace(host="raspberry", directory="existing")
            with patch("scripts.pi.pi_experiments.subprocess.check_output", self.local_ssh(home)):
                with self.assertRaises(subprocess.CalledProcessError):
                    workspace(args)
                self.assertEqual((original / "sentinel").read_text(), "keep")
                args.directory = "managed"
                root = workspace(args)
                self.assertEqual(Path(root), home / "managed")
                self.assertEqual(workspace(args), root)
                (home / "symlink").symlink_to(root)
                args.directory = "symlink"
                with self.assertRaises(subprocess.CalledProcessError):
                    workspace(args)
            args.directory = "../outside"
            with self.assertRaises(ValueError):
                workspace(args)

    def test_transfer_is_hash_checked_and_never_overwrites_existing_job(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            args = argparse.Namespace(host="raspberry", directory="managed")
            bundle = home / "local_bundle"
            bundle.mkdir()
            (bundle / "model.bin").write_bytes(b"first")
            def scp(command, **kwargs):
                shutil.copyfile(command[-2], command[-1].split(":", 1)[1])
            with patch("scripts.pi.pi_experiments.subprocess.check_output", self.local_ssh(home)), patch("scripts.pi.pi_experiments.run", scp):
                root = workspace(args)
                destination = Path(upload(args, root, bundle, "jobs", "test"))
                self.assertEqual((destination / "model.bin").read_bytes(), b"first")
                self.assertEqual(upload(args, root, bundle, "jobs", "test"), str(destination))
                (bundle / "model.bin").write_bytes(b"different")
                with self.assertRaises(subprocess.CalledProcessError):
                    upload(args, root, bundle, "jobs", "test")
                self.assertEqual((destination / "model.bin").read_bytes(), b"first")



if __name__ == "__main__":
    unittest.main()
