import json
import tempfile
import types
import unittest
from pathlib import Path

from tests.compat import REPRO_ROOT, load_functions_from_source
from utils.recipe_overrides import apply_recipe_overrides
from utils.wer_metrics import collapse_consecutive_duplicates, word_error_statistics


SCRIPT = REPRO_ROOT / "scripts" / "evaluation" / "test_sentence_pred.py"
TRAIN_SCRIPT = REPRO_ROOT / "scripts" / "training" / "train_sentence_pred.py"
HELPERS = load_functions_from_source(
    SCRIPT,
    [
        "_configure_execution_device",
        "_detect_dataset",
        "_apply_evaluation_overrides",
        "_requested_device_from_argv",
        "_results_filename_with_wer",
        "_resolve_grammar_path",
        "_run_word_level_test",
    ],
)
TRAIN_HELPERS = load_functions_from_source(TRAIN_SCRIPT, ["_write_run_metadata"])


class SentenceScriptHelperTests(unittest.TestCase):
    def test_training_run_metadata_records_seed_and_cli_arguments(self):
        args = types.SimpleNamespace(recipe="recipe.yaml", seed=44, quantize=True)
        argv = [
            "scripts/training/train_sentence_pred.py",
            "--recipe",
            "recipe.yaml",
            "--seed",
            "44",
            "--quantize",
        ]
        write_metadata = TRAIN_HELPERS["_write_run_metadata"]
        write_metadata.__globals__.update({
            "json": json,
            "os": __import__("os"),
            "shlex": __import__("shlex"),
            "sys": types.SimpleNamespace(executable="/usr/bin/python3"),
        })

        with tempfile.TemporaryDirectory() as directory:
            write_metadata(directory, args, seed=44, argv=argv)
            metadata = json.loads(
                (Path(directory) / "run_metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(metadata["seed"], 44)
        self.assertEqual(metadata["argv"], argv)
        self.assertEqual(metadata["arguments"], vars(args))
        self.assertEqual(
            metadata["command"],
            "/usr/bin/python3 scripts/training/train_sentence_pred.py --recipe recipe.yaml --seed 44 --quantize",
        )

    def test_recipe_overrides_update_and_create_nested_values(self):
        recipe = {"data_params": {"batch_size": 16}}
        apply_recipe_overrides(recipe, [
            "data_params::batch_size=32",
            "data_params::zarr_data_path=/data/GRID_data.zarr",
            "model::enabled=true",
            "model::layers=[64, 32]",
        ])
        self.assertEqual(recipe["data_params"]["batch_size"], 32)
        self.assertEqual(
            recipe["data_params"]["zarr_data_path"], "/data/GRID_data.zarr"
        )
        self.assertTrue(recipe["model"]["enabled"])
        self.assertEqual(recipe["model"]["layers"], [64, 32])

    def test_recipe_override_rejects_non_mapping_traversal(self):
        recipe = {"data_params": {"batch_size": 16}}
        with self.assertRaisesRegex(ValueError, "is not a mapping"):
            apply_recipe_overrides(
                recipe, ["data_params::batch_size::value=32"]
            )

    def test_recipe_override_rejects_malformed_expression(self):
        with self.assertRaisesRegex(ValueError, "expected"):
            apply_recipe_overrides({}, ["data_params::batch_size"])

    def test_evaluation_overrides_are_deterministic_and_serial(self):
        recipe = {"data_params": {
            "noise_seed": None,
            "num_parallel_calls": 4,
            "audio_memory_cache_samples": 100,
            "video_memory_cache_samples": 200,
            "noise_memory_cache_clips": 10,
            "audio_memory_cache_fraction": 0.5,
            "video_memory_cache_fraction": 0.5,
            "noise_memory_cache_fraction": 0.5,
        }}
        HELPERS["_apply_evaluation_overrides"](recipe)
        self.assertEqual(recipe["data_params"]["noise_seed"], 42)
        self.assertEqual(recipe["data_params"]["num_parallel_calls"], 1)
        self.assertEqual(recipe["data_params"]["audio_memory_cache_samples"], 0)
        self.assertEqual(recipe["data_params"]["video_memory_cache_samples"], 0)
        self.assertEqual(recipe["data_params"]["noise_memory_cache_clips"], 0)
        self.assertEqual(recipe["data_params"]["audio_memory_cache_fraction"], 0.0)
        self.assertEqual(recipe["data_params"]["video_memory_cache_fraction"], 0.0)
        self.assertEqual(recipe["data_params"]["noise_memory_cache_fraction"], 0.0)

    def test_device_argument_is_detected_before_imports(self):
        detect = HELPERS["_requested_device_from_argv"]
        self.assertEqual(detect(["--device", "cpu"]), "cpu")
        self.assertEqual(detect(["--device=gpu"]), "gpu")
        self.assertEqual(detect([]), "auto")

    def test_results_filename_includes_corpus_wer_percentage(self):
        filename = HELPERS["_results_filename_with_wer"](
            "/tmp/evaluation.txt", 0.1445421
        )
        self.assertEqual(filename, "/tmp/evaluation_14_45.txt")

    def test_results_start_with_summary_metrics_and_use_suffixed_filename(self):
        class FakeWERCallback:
            def __init__(self, **kwargs):
                pass

            def on_epoch_end(self, **kwargs):
                return 0.5, ["0 1"], ["0 0"]

        run_test = HELPERS["_run_word_level_test"]
        run_test.__globals__.update({
            "WERCallback": FakeWERCallback,
            "_results_filename_with_wer": HELPERS["_results_filename_with_wer"],
            "collapse_consecutive_duplicates": collapse_consecutive_duplicates,
            "word_error_statistics": word_error_statistics,
            "tqdm": lambda values: values,
        })
        args = types.SimpleNamespace(
            eval_method="naive",
            results_file=None,
            grid_grammar=None,
            navir_grammar=None,
            config=None,
        )
        zarr_dataset = types.SimpleNamespace(attrs={"vocabulary": ["a", "b", "sil"]})

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "results.txt"
            run_test(
                None,
                None,
                2,
                {"data_params": {}},
                args,
                str(base),
                zarr_dataset,
            )
            output = Path(directory) / "results_50_00.txt"
            lines = output.read_text(encoding="utf-8").splitlines()

        self.assertEqual(lines[0], "Corpus WER: 0.500000")
        self.assertEqual(lines[1], "Mean utterance WER: 0.500000")
        self.assertEqual(lines[4], "--------------------")
        self.assertEqual(lines[-4:], ["a b", "a a", "WER: 0.500", "--------------------"])

    def test_cpu_device_requires_gpus_to_be_hidden(self):
        fake_tf = types.SimpleNamespace(
            config=types.SimpleNamespace(
                list_physical_devices=lambda kind: [],
            )
        )
        configure = HELPERS["_configure_execution_device"]
        configure.__globals__["tf"] = fake_tf
        configure("cpu")

    def test_gpu_device_is_required_when_requested(self):
        fake_tf = types.SimpleNamespace(
            config=types.SimpleNamespace(
                list_physical_devices=lambda kind: [],
            )
        )
        configure = HELPERS["_configure_execution_device"]
        configure.__globals__["tf"] = fake_tf
        with self.assertRaisesRegex(RuntimeError, "detected no GPU"):
            configure("gpu")

    def test_detect_dataset_for_paper_paths(self):
        detect = HELPERS["_detect_dataset"]
        self.assertEqual(
            detect({"data_params": {"zarr_data_path": "data/GRID_data.zarr"}}),
            "GRID",
        )
        self.assertEqual(
            detect({"data_params": {"zarr_data_path": "data/NAVIR_data.zarr"}}),
            "NAVIR",
        )

    def test_cli_grammar_takes_priority(self):
        resolve = HELPERS["_resolve_grammar_path"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            grammar = root / "custom.txt"
            grammar.write_text("go home\n", encoding="utf-8")
            self.assertEqual(
                resolve("GRID", cli_path=str(grammar), repo_root=root),
                str(grammar.resolve()),
            )

    def test_repo_default_is_independent_of_working_directory(self):
        resolve = HELPERS["_resolve_grammar_path"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            grammar = root / "GRID_dataset" / "parsed_command_words_GRID.txt"
            grammar.parent.mkdir()
            grammar.write_text("go home\n", encoding="utf-8")
            self.assertEqual(resolve("GRID", repo_root=root), str(grammar.resolve()))

    def test_config_relative_path_is_runtime_fallback(self):
        resolve = HELPERS["_resolve_grammar_path"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            grammar = root / "grammars" / "navir.txt"
            grammar.parent.mkdir()
            grammar.write_text("pick up cube\n", encoding="utf-8")
            config = root / "config.yaml"
            config.write_text(
                "NAVIR_possible_sentences_file: grammars/navir.txt\n",
                encoding="utf-8",
            )
            self.assertEqual(
                resolve("NAVIR", config_path=config, repo_root=root / "empty"),
                str(grammar.resolve()),
            )


if __name__ == "__main__":
    unittest.main()
