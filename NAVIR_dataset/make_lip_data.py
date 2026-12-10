import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
LIPS_KEY = "lips_mediapipe"


def resolve_data_path(data_path=None, config_path=None):
    """Resolve the data directory without reading configuration during import."""
    if data_path is not None:
        return Path(data_path).expanduser().resolve()

    config_path = Path(config_path or PROJECT_ROOT / "config.yaml").expanduser().resolve()
    import yaml

    with config_path.open("r", encoding="utf-8") as config_file:
        configured_path = Path(yaml.safe_load(config_file)["data_path"]).expanduser()
    if not configured_path.is_absolute():
        configured_path = config_path.parent / configured_path
    return configured_path.resolve()


def iter_sample_groups(zarr_root):
    """Yield NAVIR's dataset/command/sample hierarchy in stable order."""
    for dataset_name in sorted(zarr_root.keys()):
        dataset_group = zarr_root[dataset_name]
        for command_name in sorted(dataset_group.keys()):
            command_group = dataset_group[command_name]
            for sample_name in sorted(command_group.keys()):
                yield dataset_name, command_name, sample_name, command_group[sample_name]


def resolve_video_path(data_path, video_path):
    """Resolve an absolute or data-directory-relative source video path."""
    video_path = Path(video_path).expanduser()
    if not video_path.is_absolute():
        video_path = Path(data_path) / video_path
    return video_path.resolve()


def extract_video_features(video_path, detector):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.warning("Could not open video: %s", video_path)
        return None

    detector.reset_tracking()
    cropped_lips = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            try:
                lip_crop = detector.image_to_lips(frame)
                if lip_crop is None:
                    return None
                cropped_lips.append(lip_crop)
            except Exception as error:
                logging.warning("Lip extraction failed for %s: %s", video_path, error)
                return None
    finally:
        cap.release()

    if not cropped_lips:
        return None
    return np.stack(cropped_lips)


def generate_lip_features(data_path, zarr_path=None, model_dir=None):
    from tqdm import tqdm
    import zarr

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from models.lip_detector import LipDetectionModelInterface

    data_path = Path(data_path)
    zarr_path = Path(zarr_path) if zarr_path else data_path / "NAVIR_data.zarr"
    model_dir = Path(model_dir) if model_dir else data_path / "tmp"
    model_dir.mkdir(parents=True, exist_ok=True)

    detector = LipDetectionModelInterface(
        str(model_dir),
        resize_height=88,
        resize_width=176,
    )
    dataset = zarr.open(str(zarr_path), mode="a")
    samples = list(iter_sample_groups(dataset))
    pending_samples = 0
    generated_samples = 0

    for _, _, _, sample_group in tqdm(samples, desc="Samples", unit="sample"):
        if LIPS_KEY in sample_group:
            continue
        pending_samples += 1
        if "source.avi" not in sample_group.attrs:
            continue

        video_path = resolve_video_path(data_path, sample_group.attrs["source.avi"])
        if not video_path.exists():
            logging.warning("Missing video file: %s", video_path)
            continue

        lips_array = extract_video_features(video_path, detector)
        if lips_array is None:
            continue
        sample_group.create_array(
            LIPS_KEY,
            shape=lips_array.shape,
            dtype="uint8",
            chunks=lips_array.shape,
            overwrite=True,
        )
        sample_group[LIPS_KEY][:] = lips_array
        generated_samples += 1

    if pending_samples and generated_samples == 0:
        raise RuntimeError(
            f"No lip crops were generated for {pending_samples} NAVIR samples; "
            "inspect the lip-generation log for missing videos or extraction errors."
        )

    return dataset


def build_parser():
    parser = argparse.ArgumentParser(
        description="Precompute NAVIR MediaPipe lip features."
    )
    parser.add_argument(
        "--data-path", help="Dataset parent directory; overrides config.yaml."
    )
    parser.add_argument("--config", help="Config file used when --data-path is omitted.")
    parser.add_argument(
        "--zarr-path", help="Zarr path (default: DATA_PATH/NAVIR_data.zarr)."
    )
    parser.add_argument(
        "--model-dir", help="MediaPipe model directory (default: DATA_PATH/tmp)."
    )
    parser.add_argument(
        "--log-file",
        default=str(SCRIPT_DIR / "gen_lip_data_navir.log"),
        help="Log file (default: NAVIR_dataset/gen_lip_data_navir.log).",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, filename=args.log_file, filemode="a")
    data_path = resolve_data_path(args.data_path, args.config)
    zarr_path = Path(args.zarr_path) if args.zarr_path else data_path / "NAVIR_data.zarr"
    generate_lip_features(data_path, zarr_path, args.model_dir)
    print(f"Lip feature generation completed for NAVIR zarr: {zarr_path}")


if __name__ == "__main__":
    main()
