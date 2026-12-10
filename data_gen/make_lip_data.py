import argparse
import hashlib
import logging
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPEAKER_IDS = [f"s{i}" for i in range(1, 35) if i != 21]
LIPS_KEY = "lips_mediapipe"
LANDMARKS_KEY = "lip_landmarks_mediapipe"
MODEL_FILENAME = "face_landmarker_v2_with_blendshapes.task"
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
_WORKER_DETECTOR = None


def resolve_data_path(data_path=None, config_path=None):
    if data_path is not None:
        return Path(data_path).expanduser().resolve()
    config_path = Path(config_path or PROJECT_ROOT / "config.yaml")
    import yaml

    with config_path.open("r", encoding="utf-8") as config_file:
        configured_path = Path(yaml.safe_load(config_file)["data_path"]).expanduser()
    if not configured_path.is_absolute():
        configured_path = config_path.parent / configured_path
    return configured_path.resolve()


def extract_video_features(video_path, detector):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.error("Could not open video: %s", video_path)
        return None

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = (25, 75, 360, 288)
    if (fps, frame_count, width, height) != expected:
        logging.error(
            "Metadata assertion failed for %s: expected %s, got %s",
            video_path,
            expected,
            (fps, frame_count, width, height),
        )
        cap.release()
        return None

    detector.reset_tracking()
    cropped_lips = []
    landmark_tracks = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        try:
            detection = detector.image_to_lips(frame, return_landmarks=True)
            if detection is None:
                cap.release()
                return None
            lip_crop, _, full_landmarks = detection
            cropped_lips.append(lip_crop)
            landmark_tracks.append(full_landmarks)
        except AssertionError as error:
            logging.info("Skipping frame in %s due to error: %s", video_path, error)
            cap.release()
            return None
    cap.release()
    if not cropped_lips:
        return None
    if len(cropped_lips) != frame_count:
        logging.error(
            "Decoded %d of %d frames from %s", len(cropped_lips), frame_count, video_path
        )
        return None
    return np.stack(cropped_lips), np.stack(landmark_tracks).astype(np.float32)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def initialize_worker(model_dir):
    global _WORKER_DETECTOR

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from models.lip_detector import LipDetectionModelInterface

    _WORKER_DETECTOR = LipDetectionModelInterface(model_dir, kalman_enabled=False)


def process_video_job(job):
    video_path, speaker_id, sample_name, store_lips, store_landmarks = job
    features = extract_video_features(video_path, _WORKER_DETECTOR)
    return speaker_id, sample_name, store_lips, store_landmarks, features


def generate_lip_features(
    data_path,
    zarr_path=None,
    model_dir=None,
    speaker_ids=SPEAKER_IDS,
    overwrite=False,
    workers=1,
):
    import cv2
    import mediapipe
    from natsort import natsorted
    from tqdm import tqdm
    import zarr

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from models.lip_detector import (
        LipDetectionModelInterface,
        ensure_face_landmarker_model,
    )
    from utils.lip_keypoints import ALL_80

    if workers < 1:
        raise ValueError("workers must be at least 1")

    data_path = Path(data_path)
    model_dir = Path(model_dir) if model_dir else data_path / "tmp"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(ensure_face_landmarker_model(str(model_dir)))
    model_sha256 = file_sha256(model_path)
    if model_sha256 != MODEL_SHA256:
        raise RuntimeError(
            f"Unexpected MediaPipe model checksum for {model_path}: {model_sha256}"
        )
    dataset = zarr.open(str(zarr_path or data_path / "GRID_data.zarr"), mode="a")
    provenance = {
        "face_landmarker_sha256": model_sha256,
        "mediapipe_version": mediapipe.__version__,
        "opencv_version": cv2.__version__,
    }

    for speaker_id in speaker_ids:
        if speaker_id not in dataset:
            dataset.create_group(speaker_id, overwrite=False)
        alignments_path = data_path / "GRID" / speaker_id / "align"
        for alignment_file in sorted(alignments_path.glob("*.align")):
            if alignment_file.stem not in dataset[speaker_id]:
                dataset[speaker_id].create_group(alignment_file.stem, overwrite=False)

    jobs = []
    for speaker_id in natsorted(speaker_ids):
        videos_path = data_path / "GRID" / speaker_id / "video"
        for video_path in natsorted(videos_path.glob("*.mpg")):
            sample_group = dataset[speaker_id][video_path.stem]
            should_store_lips = overwrite or LIPS_KEY not in sample_group
            should_store_landmarks = overwrite or LANDMARKS_KEY not in sample_group
            if not should_store_lips and not should_store_landmarks:
                continue
            jobs.append(
                (
                    str(video_path),
                    speaker_id,
                    video_path.stem,
                    should_store_lips,
                    should_store_landmarks,
                )
            )

    def store_result(result):
        speaker_id, sample_name, should_store_lips, should_store_landmarks, features = result
        if features is None:
            return
        sample_group = dataset[speaker_id][sample_name]
        lips_array, landmarks_array = features
        if should_store_lips:
            lips = sample_group.create_array(
                LIPS_KEY, data=lips_array, chunks=lips_array.shape, overwrite=True
            )
            lips.attrs.update(provenance)
        if should_store_landmarks:
            landmarks = sample_group.create_array(
                LANDMARKS_KEY,
                data=landmarks_array,
                chunks=landmarks_array.shape,
                overwrite=True,
            )
            landmarks.attrs.update(provenance)
            landmarks.attrs["landmark_ids"] = list(ALL_80)

    if workers == 1:
        detector = LipDetectionModelInterface(str(model_dir), kalman_enabled=False)
        for job in tqdm(jobs, desc="Lip features", unit="video"):
            video_path, speaker_id, sample_name, store_lips, store_landmarks = job
            features = extract_video_features(video_path, detector)
            store_result(
                (speaker_id, sample_name, store_lips, store_landmarks, features)
            )
        detector.detector.close()
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=initialize_worker,
            initargs=(str(model_dir),),
        ) as executor:
            results = executor.map(process_video_job, jobs, chunksize=1)
            for result in tqdm(
                results, total=len(jobs), desc="Lip features", unit="video"
            ):
                store_result(result)
    return dataset


def build_parser():
    parser = argparse.ArgumentParser(description="Precompute GRID MediaPipe lip features.")
    parser.add_argument("--data-path", help="Dataset parent directory; overrides config.yaml.")
    parser.add_argument("--config", help="Config file used when --data-path is omitted.")
    parser.add_argument("--zarr-path", help="Zarr path (default: DATA_PATH/GRID_data.zarr).")
    parser.add_argument("--model-dir", help="MediaPipe model directory (default: DATA_PATH/tmp).")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate and replace both feature arrays for reproducibility checks.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel video workers (default: 1). Try 8 on a multicore workstation.",
    )
    parser.add_argument("--log-file", default="gen_lip_data.log")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, filename=args.log_file, filemode="a")
    generate_lip_features(
        resolve_data_path(args.data_path, args.config),
        args.zarr_path,
        args.model_dir,
        overwrite=args.overwrite,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
