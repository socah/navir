import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
import zarr

from dataset.dataset_sentence import SentenceDataset


class SentenceTemporalSamplingTests(unittest.TestCase):
    def extractor(self, width, reference=None):
        dataset = SentenceDataset.__new__(SentenceDataset)
        dataset.audio_window_size = width
        dataset.audio_window_reference_size = reference
        return dataset

    def test_context_windows_are_nested_at_identical_centers(self):
        audio = tf.constant(np.repeat(np.arange(300)[:, None], 112, axis=1), tf.float32)
        windows = {
            width: self.extractor(width, 72)._extract_audio_windows(audio, 13).numpy()
            for width in (48, 60, 72)
        }
        np.testing.assert_array_equal(windows[48], windows[72][:, 12:60])
        np.testing.assert_array_equal(windows[60], windows[72][:, 6:66])

    def test_short_clips_share_symmetric_silence_padding(self):
        audio = tf.ones([20, 112])
        narrow = self.extractor(48, 72)._extract_audio_windows(audio, 3).numpy()
        wide = self.extractor(72, 72)._extract_audio_windows(audio, 3).numpy()
        np.testing.assert_array_equal(narrow, wide[:, 12:60])
        self.assertEqual(float(wide[0].sum()), 20 * 112)

    def test_default_centers_preserve_historical_grid_inputs(self):
        audio = tf.constant(np.repeat(np.arange(293)[:, None], 112, axis=1), tf.float32)
        actual = self.extractor(60)._extract_audio_windows(audio, 13).numpy()
        centers = tf.cast(tf.linspace(30.0, 263.0, 13), tf.int32).numpy()
        expected = np.stack([audio.numpy()[center - 30:center + 30] for center in centers])
        np.testing.assert_array_equal(actual, expected)

    def test_variable_video_counts_match_audio_and_av_without_reading_audio_only_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            root = zarr.open_group(str(path / "data.zarr"), mode="w")
            root.attrs["vocabulary"] = ["a", "b"]
            for i, count in enumerate((53, 54, 75, 105)):
                sample = root.create_group(f"s1/clip{i}")
                sample.create_array("align", data=np.array([[0, 0, 0], [0, 1, 1], [1, 1, 0]], dtype=np.int32))
                sample.create_array("lips_mediapipe", data=np.zeros((count, 32, 64, 3), np.uint8))
                sample.create_array("spec", data=np.repeat(np.arange(300)[:, None], 112, axis=1).astype(np.float32) - 80)
            options = dict(
                zarr_data_path=str(path / "data.zarr"), idxs_path=str(path / "index.pkl"),
                file_index="write", split="test", split_factor="speaker",
                split_setting=-1, val_speakers=["s1"], test_speakers=["s1"],
                batch_size=1, shuffle=False, audio_key="spec", use_audio=True,
                video_window_size=18, video_frame_overlap=12, audio_window_size=60,
                concat_modalities=False, num_parallel_calls=1, prefetch_buffer_size=1,
            )
            results = {}
            for use_video in (False, True):
                options["file_index"] = "read" if use_video else "write"
                dataset = SentenceDataset(use_video=use_video, **options)
                if not use_video:
                    dataset._load_video = lambda *args: self.fail("Audio-only read video pixels")
                results[use_video] = list(dataset.create_tf_dataset().as_numpy_iterator())
            self.assertEqual(len(results[False]), 4)
            counts = []
            for audio_batch, av_batch in zip(results[False], results[True]):
                (audio_frames, audio_spec), audio_labels = audio_batch
                (av_frames, av_spec), av_labels = av_batch
                np.testing.assert_array_equal(audio_spec, av_spec)
                np.testing.assert_array_equal(audio_labels, av_labels)
                counts.append(int(audio_labels[0, -1]))
            self.assertEqual(sorted(counts), [6, 7, 10, 15])
            legacy = SentenceDataset(use_video=False, audio_window_count_policy="legacy_fixed_75", **options)
            legacy_counts = [int(labels[0, -1]) for _, labels in legacy.create_tf_dataset().as_numpy_iterator()]
            self.assertEqual(legacy_counts, [10, 10, 10, 10])
            options["tail_pad_video"] = True
            padded = {}
            for use_video in (False, True):
                dataset = SentenceDataset(use_video=use_video, **options)
                if not use_video:
                    dataset._load_video = lambda *args: self.fail("Audio-only read video pixels")
                padded[use_video] = list(dataset.create_tf_dataset(include_ctc_metadata=True).as_numpy_iterator())
            counts = []
            for audio_batch, av_batch in zip(padded[False], padded[True]):
                np.testing.assert_array_equal(audio_batch[0][1], av_batch[0][1])
                np.testing.assert_array_equal(audio_batch[1], av_batch[1])
                np.testing.assert_array_equal(audio_batch[2]["record_index"], av_batch[2]["record_index"])
                np.testing.assert_array_equal(audio_batch[2]["baseline_steps"], audio_batch[1][:, -1])
                counts.append(int(audio_batch[1][0, -1]))
            self.assertEqual(sorted(counts), [7, 7, 11, 16])


if __name__ == "__main__":
    unittest.main()
