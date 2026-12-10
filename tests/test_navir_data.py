import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import zarr

from NAVIR_dataset.make_lip_data import extract_video_features
from dataset.dataset_sentence import SentenceDataset, create_sample_indices


class FakeCapture:
    def __init__(self):
        self.frames = [np.zeros((16, 16, 3), dtype=np.uint8)]
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop()

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self):
        self.reset = False

    def reset_tracking(self):
        self.reset = True

    def image_to_lips(self, frame):
        return np.full((88, 176, 3), 127, dtype=np.uint8)


class NavirDataTests(unittest.TestCase):
    def test_numbered_folds_cover_each_speaker_without_logging_identifiers(self):
        speakers = [f"private_recording_{i}" for i in range(6)]
        samples = [{"speaker": speaker, "sample": j} for speaker in speakers for j in range(2)]
        dataset = SentenceDataset.__new__(SentenceDataset)
        output = io.StringIO()
        held_out_speakers = []
        with redirect_stdout(output):
            for fold in range(1, 7):
                options = {"speaker_fold": fold, "expected_num_speakers": 6}
                selections = {}
                for split in ("train", "val", "test"):
                    dataset.split = split
                    selected = dataset._split_samples(samples, "speaker", (5 / 6, 1 / 6), 42, options)
                    selections[split] = {sample["speaker"] for sample in selected}
                    # Fold identities must not depend on sample order or training seed.
                    other = dataset._split_samples(list(reversed(samples)), "speaker", (5 / 6, 1 / 6), 43, options)
                    self.assertEqual(selections[split], {sample["speaker"] for sample in other})
                self.assertEqual(len(selections["train"]), 5)
                self.assertEqual(selections["val"], {speakers[fold - 1]})
                self.assertEqual(selections["val"], selections["test"])
                self.assertFalse(selections["train"] & selections["test"])
                held_out_speakers.extend(selections["test"])
        self.assertEqual(set(held_out_speakers), set(speakers))
        for speaker in speakers:
            self.assertNotIn(speaker, output.getvalue())

    def test_numbered_folds_reject_invalid_or_ambiguous_protocols(self):
        dataset = SentenceDataset.__new__(SentenceDataset)
        dataset.split = "train"
        samples = [{"speaker": f"private_recording_{i}"} for i in range(6)]
        for fold in (0, 7, True, 1.5, "1"):
            with self.subTest(fold=fold), self.assertRaisesRegex(ValueError, "speaker_fold"):
                dataset._split_samples(samples, "speaker", (0.8, 0.2), 42, {"speaker_fold": fold})
        with self.assertRaisesRegex(ValueError, "Expected 6 speakers"):
            dataset._split_samples(samples[:-1], "speaker", (0.8, 0.2), 42,
                                   {"speaker_fold": 1, "expected_num_speakers": 6})
        with self.assertRaisesRegex(ValueError, "explicit speaker lists"):
            dataset._split_samples(samples, "speaker", (0.8, 0.2), 42,
                                   {"speaker_fold": 1, "val_speakers": ["private_recording_0"]})

    def test_explicit_speaker_splits_keep_private_identifiers_out_of_logs(self):
        dataset = SentenceDataset.__new__(SentenceDataset)
        dataset.split = "val"
        samples = [{"speaker": "private_recording"}]
        output = io.StringIO()
        with redirect_stdout(output):
            selected = dataset._split_samples(samples, "speaker", (0.8, 0.2), 42,
                                             {"split_setting": -1, "val_speakers": ["private_recording"]})
            missing = dataset._split_samples(samples, "speaker", (0.8, 0.2), 42,
                                            {"split_setting": -1, "val_speakers": ["missing_recording"]})
        self.assertEqual(selected, samples)
        self.assertEqual(missing, [])
        self.assertNotIn("private_recording", output.getvalue())
        self.assertNotIn("missing_recording", output.getvalue())

    def test_mixed_zarr_layout_resolves_each_indexed_sample(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = zarr.open_group(str(Path(temporary_directory) / "mixed.zarr"), mode="w")
            legacy = root.create_group("legacy/sample")
            legacy.create_array("align", data=np.array([[0, 0, 1]], dtype=np.int32))
            hierarchical = root.create_group("hierarchical/command/sample")
            hierarchical.create_array(
                "transcript_word_idx",
                data=np.array([1], dtype=np.uint32),
            )
            dataset = SentenceDataset.__new__(SentenceDataset)
            dataset.dataset_zarr = root

            self.assertEqual(dataset._detect_zarr_layout(), "mixed")
            self.assertEqual(
                dataset._resolve_sample_group("legacy", "", "sample").path,
                legacy.path,
            )
            self.assertEqual(
                dataset._resolve_sample_group("hierarchical", "command", "sample").path,
                hierarchical.path,
            )

    def test_lip_extraction_accepts_detector_crop_return_value(self):
        import cv2

        capture = FakeCapture()
        detector = FakeDetector()
        with mock.patch.object(cv2, "VideoCapture", return_value=capture):
            lips = extract_video_features("sample.avi", detector)

        self.assertTrue(detector.reset)
        self.assertTrue(capture.released)
        self.assertEqual(lips.shape, (1, 88, 176, 3))

    def test_index_creation_rejects_samples_without_required_lip_crops(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            zarr_path = root / "NAVIR_data.zarr"
            index_path = root / "navir_sentence.pkl"
            sample = zarr.open_group(str(zarr_path), mode="w").create_group(
                "speaker/command/sample"
            )
            sample.create_array(
                "transcript_word_idx",
                data=np.array([1, 2], dtype=np.uint32),
            )

            with self.assertRaisesRegex(ValueError, "missing video key 'lips_mediapipe'"):
                create_sample_indices(str(zarr_path), str(index_path), use_video=True)

            self.assertFalse(index_path.exists())


if __name__ == "__main__":
    unittest.main()
