import types
import unittest
import random

import numpy as np

from tests.compat import (
    ORIGINAL_AVAILABLE,
    ORIGINAL_ROOT,
    REPRO_ROOT,
    load_module,
    optional_import_stub,
)


def load_audio_augmentation(root, suffix):
    try:
        import librosa
    except ImportError:
        librosa = optional_import_stub("librosa")
    return load_module(
        root,
        "utils/audio_augmentation.py",
        f"audio_augmentation_{suffix}",
        {"librosa": librosa},
    )


class AudioMixingCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repro = load_audio_augmentation(REPRO_ROOT, "repro")
        cls.original = (
            load_audio_augmentation(ORIGINAL_ROOT, "original")
            if ORIGINAL_AVAILABLE
            else None
        )

    def test_mixing_matches_original_and_requested_snr(self):
        clean = np.array([0.25, -0.5, 0.75, -1.0], dtype=np.float64)
        noise = np.array([1.0, 0.5, -0.25, -0.5, 99.0], dtype=np.float64)

        actual_mixed, actual_noise = self.repro.mix_audio_with_noise(clean, noise, 6.0)
        if self.original:
            expected_mixed, expected_noise = self.original.mix_audio_with_noise(clean, noise, 6.0)
            np.testing.assert_array_equal(actual_mixed, expected_mixed)
            np.testing.assert_array_equal(actual_noise, expected_noise)
        self.assertEqual(actual_mixed.dtype, np.float32)
        measured_snr = 20 * np.log10(self.repro.rms(clean) / self.repro.rms(actual_noise))
        self.assertAlmostEqual(measured_snr, 6.0, places=5)
        self.assertAlmostEqual(float(np.max(np.abs(actual_mixed))), 1.0, places=6)

    def test_returned_noise_is_intentionally_pre_normalization(self):
        clean = np.array([1.0, -1.0], dtype=np.float32)
        noise = np.array([1.0, 1.0], dtype=np.float32)
        mixed, scaled_noise = self.repro.mix_audio_with_noise(clean, noise, 0.0)

        # This historical API returns scaled noise before peak normalization.
        self.assertFalse(np.allclose(mixed, clean + scaled_noise))
        np.testing.assert_allclose(mixed, [1.0, 0.0])
        np.testing.assert_allclose(scaled_noise, [1.0, 1.0])

    def test_invalid_noise_inputs_match_original(self):
        for noise, message in [
            (np.ones(2), "shorter"),
            (np.zeros(4), "zero RMS"),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.repro.mix_audio_with_noise(np.ones(4), noise, 0)
                if self.original:
                    with self.assertRaisesRegex(ValueError, message):
                        self.original.mix_audio_with_noise(np.ones(4), noise, 0)


class LogMelCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import librosa
        except ImportError as error:
            raise unittest.SkipTest(f"librosa is not installed: {error}")

        fake_utils = types.ModuleType("utils")
        fake_augmentation = types.ModuleType("utils.audio_augmentation")
        fake_augmentation.mix_audio_with_noise = lambda *args: args[:2]
        replacements = {
            "librosa": librosa,
            "utils": fake_utils,
            "utils.audio_augmentation": fake_augmentation,
        }
        cls.repro = load_module(
            REPRO_ROOT, "utils/data_processing.py", "data_processing_repro", replacements
        )
        cls.original = (
            load_module(
                ORIGINAL_ROOT,
                "utils/data_processing.py",
                "data_processing_original",
                replacements,
            )
            if ORIGINAL_AVAILABLE
            else None
        )

    def test_audio_to_logmel_matches_original_on_synthetic_signal(self):
        sr = 8_000
        samples = np.arange(sr // 4, dtype=np.float32) / sr
        audio = (0.6 * np.sin(2 * np.pi * 440 * samples)).astype(np.float32)
        kwargs = dict(sr=sr, n_fft=256, hop_length=64, n_mels=24, fmin=40, fmax=3_800)

        actual = self.repro.audio_to_logmel(audio, **kwargs)
        self.assertEqual(actual.shape, (24, 32))
        self.assertTrue(np.isfinite(actual).all())
        self.assertAlmostEqual(float(actual.max()), 0.0, places=6)
        if self.original:
            expected = self.original.audio_to_logmel(audio, **kwargs)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)

    def test_seeded_noise_selection_is_independent_of_global_rng(self):
        class NoiseClip:
            audio = np.ones(16, dtype=np.float32), 8_000

        class NoiseDataset:
            def __init__(self):
                self.selected = []

            def clip(self, clip_id):
                self.selected.append(clip_id)
                return NoiseClip()

        noise = NoiseDataset()
        original_resample = self.repro.librosa.resample
        original_logmel = self.repro.audio_to_logmel
        self.repro.librosa.resample = lambda audio, **kwargs: audio
        self.repro.audio_to_logmel = lambda audio, **kwargs: np.asarray(audio)[None, :]
        try:
            kwargs = dict(
                grid_dataset_path="unused",
                urbansound_dataset=noise,
                noise_id_pool=[("a", "b"), ("c", "d"), ("e", "f")],
                speaker="s1",
                sample_id="sample1",
                logmel_params={},
                desired_snr_db=[0, -5, -10],
                grid_audio=np.ones(8, dtype=np.float32),
                random_seed="42:s1:sample1",
            )
            random.seed(1)
            self.repro.get_urbansound_sample_spectrogram(**kwargs)
            first = list(noise.selected)
            noise.selected.clear()
            random.seed(999)
            self.repro.get_urbansound_sample_spectrogram(**kwargs)
            self.assertEqual(noise.selected, first)
        finally:
            self.repro.librosa.resample = original_resample
            self.repro.audio_to_logmel = original_logmel

    def test_noise_loader_bypasses_clip_decode_and_resample(self):
        class NoiseDataset:
            def clip(self, clip_id):
                raise AssertionError("noise dataset should not be read")

        loaded = []
        original_logmel = self.repro.audio_to_logmel
        self.repro.audio_to_logmel = lambda audio, **kwargs: np.asarray(audio)[None, :]
        try:
            self.repro.get_urbansound_sample_spectrogram(
                grid_dataset_path="unused",
                urbansound_dataset=NoiseDataset(),
                noise_id_pool=[("a", "b")],
                speaker="s1",
                sample_id="sample1",
                logmel_params={},
                grid_audio=np.ones(8, dtype=np.float32),
                noise_audio_loader=lambda clip_id: loaded.append(clip_id) or np.ones(16),
                random_seed="fixed",
            )
            self.assertEqual(loaded, ["a"])
        finally:
            self.repro.audio_to_logmel = original_logmel


if __name__ == "__main__":
    unittest.main()
