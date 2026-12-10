import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import zarr

from data_gen.make_lip_data import (
    LANDMARKS_KEY,
    LIPS_KEY,
    MODEL_SHA256,
    extract_video_features,
    generate_lip_features,
)
from utils.lip_keypoints import ALL_80


class FakeCapture:
    def __init__(self):
        self.frames = [np.zeros((288, 360, 3), dtype=np.uint8) for _ in range(75)]
        self.released = False

    def isOpened(self):
        return True

    def get(self, property_id):
        import cv2

        return {
            cv2.CAP_PROP_FRAME_COUNT: 75,
            cv2.CAP_PROP_FPS: 25,
            cv2.CAP_PROP_FRAME_WIDTH: 360,
            cv2.CAP_PROP_FRAME_HEIGHT: 288,
        }[property_id]

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self):
        self.calls = []
        self.reset = False

    def reset_tracking(self):
        self.reset = True

    def image_to_lips(self, frame, **kwargs):
        self.calls.append(kwargs)
        return (
            np.full((32, 64, 3), 127, dtype=np.uint8),
            np.zeros((20, 2), dtype=np.float32),
            np.full((80, 2), 0.5, dtype=np.float32),
        )


class LipDataTests(unittest.TestCase):
    def test_extracts_crops_and_full_landmarks_for_every_frame(self):
        import cv2

        capture = FakeCapture()
        detector = FakeDetector()
        with mock.patch.object(cv2, "VideoCapture", return_value=capture):
            lips, landmarks = extract_video_features("sample.mpg", detector)

        self.assertTrue(detector.reset)
        self.assertTrue(capture.released)
        self.assertEqual(lips.shape, (75, 32, 64, 3))
        self.assertEqual(lips.dtype, np.uint8)
        self.assertEqual(landmarks.shape, (75, 80, 2))
        self.assertEqual(landmarks.dtype, np.float32)
        self.assertEqual(detector.calls, [{"return_landmarks": True}] * 75)

    def test_stores_both_arrays_and_backfills_only_the_missing_key(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_path = Path(temporary_directory)
            align_path = data_path / "GRID" / "s1" / "align"
            video_path = data_path / "GRID" / "s1" / "video"
            align_path.mkdir(parents=True)
            video_path.mkdir(parents=True)
            (align_path / "sample.align").touch()
            (video_path / "sample.mpg").touch()
            zarr_path = data_path / "GRID_data.zarr"

            lips = np.full((75, 32, 64, 3), 1, dtype=np.uint8)
            landmarks = np.full((75, 80, 2), 0.25, dtype=np.float32)
            with (
                mock.patch(
                    "models.lip_detector.LipDetectionModelInterface",
                    return_value=mock.Mock(),
                ),
                mock.patch(
                    "models.lip_detector.ensure_face_landmarker_model",
                    return_value=data_path / "tmp" / "model.task",
                ),
                mock.patch(
                    "data_gen.make_lip_data.file_sha256", return_value=MODEL_SHA256
                ),
                mock.patch(
                    "data_gen.make_lip_data.extract_video_features",
                    return_value=(lips, landmarks),
                ),
            ):
                generate_lip_features(
                    data_path, zarr_path=zarr_path, speaker_ids=["s1"]
                )

            sample = zarr.open(str(zarr_path), mode="a")["s1"]["sample"]
            np.testing.assert_array_equal(sample[LIPS_KEY][:], lips)
            np.testing.assert_array_equal(sample[LANDMARKS_KEY][:], landmarks)
            self.assertEqual(
                sample[LANDMARKS_KEY].attrs["landmark_ids"], list(ALL_80)
            )
            self.assertEqual(
                sample[LIPS_KEY].attrs["face_landmarker_sha256"], MODEL_SHA256
            )

            del sample[LANDMARKS_KEY]
            replacement_lips = np.full_like(lips, 2)
            replacement_landmarks = np.full_like(landmarks, 0.75)
            with (
                mock.patch(
                    "models.lip_detector.LipDetectionModelInterface",
                    return_value=mock.Mock(),
                ),
                mock.patch(
                    "models.lip_detector.ensure_face_landmarker_model",
                    return_value=data_path / "tmp" / "model.task",
                ),
                mock.patch(
                    "data_gen.make_lip_data.file_sha256", return_value=MODEL_SHA256
                ),
                mock.patch(
                    "data_gen.make_lip_data.extract_video_features",
                    return_value=(replacement_lips, replacement_landmarks),
                ),
            ):
                generate_lip_features(
                    data_path, zarr_path=zarr_path, speaker_ids=["s1"]
                )

            np.testing.assert_array_equal(sample[LIPS_KEY][:], lips)
            np.testing.assert_array_equal(
                sample[LANDMARKS_KEY][:], replacement_landmarks
            )

    def test_rejects_non_positive_worker_count(self):
        with self.assertRaisesRegex(ValueError, "workers must be at least 1"):
            generate_lip_features("unused", speaker_ids=[], workers=0)


if __name__ == "__main__":
    unittest.main()
