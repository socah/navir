import unittest
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
RECIPE_DIR = ROOT / "recipes" / "paper"


class PaperRecipeTests(unittest.TestCase):
    def load(self, *parts):
        return OmegaConf.load(RECIPE_DIR.joinpath(*parts))

    def test_dataset_architectures_match_manuscript_table(self):
        expected = {
            "grid_unseen.yaml": (16, 15, 10, 60, 0.5, 0.5, 256, 1.0, [512, 256]),
            "grid_overlap.yaml": (16, 15, 10, 60, 0.5, 0.5, 256, 1.0, [512, 256]),
            "navir.yaml": (3, 18, 12, 60, 0.25, 0.25, 128, 0.5, [256]),
        }
        for filename, values in expected.items():
            with self.subTest(recipe=filename):
                recipe = self.load(filename)
                data = recipe.data_params
                modules = recipe.model.module_params
                actual = (
                    data.batch_size,
                    data.video_window_size,
                    data.video_frame_overlap,
                    data.audio_window_size,
                    modules.image_enc.alpha,
                    modules.spec_enc.alpha,
                    modules.video_enc.cnn.out_dim,
                    modules.video_enc.cnn.alpha,
                    list(modules.predictor_head.hidden_sizes),
                )
                self.assertEqual(actual, values)
                self.assertEqual(modules.bw_compat_override, 128)

    def test_all_modality_overlays_are_valid(self):
        expected = {
            "clean_audio.yaml": (False, True, 0.0, True, False),
            "noisy_audio.yaml": (False, True, 0.8, True, False),
            "video.yaml": (True, False, 0.0, False, True),
            "clean_audio_video.yaml": (True, True, 0.0, True, True),
            "noisy_audio_video.yaml": (True, True, 0.8, True, True),
        }
        base = self.load("grid_unseen.yaml")
        for filename, values in expected.items():
            with self.subTest(overlay=filename):
                merged = OmegaConf.merge(base, self.load("modalities", filename))
                data = merged.data_params
                modules = merged.model.module_params
                self.assertEqual(
                    (
                        data.use_video,
                        data.use_audio,
                        data.noise_aug_ratio,
                        modules.spec_enc is not None,
                        modules.image_enc is not None,
                    ),
                    values,
                )

    def test_qat_epoch_overlays(self):
        self.assertEqual(self.load("qat", "grid_unseen.yaml").training_params.epochs, 100)
        self.assertEqual(self.load("qat", "grid_overlap.yaml").training_params.epochs, 100)
        self.assertEqual(self.load("qat", "navir.yaml").training_params.epochs, 200)

    def test_input_pipeline_defaults(self):
        for filename in ("grid_unseen.yaml", "grid_overlap.yaml", "navir.yaml"):
            with self.subTest(recipe=filename):
                data = self.load(filename).data_params
                self.assertEqual(data.num_parallel_calls, 8)
                self.assertEqual(data.prefetch_buffer_size, 8)


if __name__ == "__main__":
    unittest.main()
