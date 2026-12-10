import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPEAKER_IDS = [f"s{i}" for i in range(1, 35) if i != 21]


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


def logmel_parameters(sr, n_fft=2048, hop_length=512, n_mels=112, fmin=20, fmax=None):
    return {
        "sr": sr,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "n_mels": n_mels,
        "fmin": fmin,
        "fmax": sr // 2 if fmax is None else fmax,
    }


def generate_audio_features(
    data_path,
    zarr_path=None,
    speaker_ids=SPEAKER_IDS,
    sample_rate=50000,
    n_fft=2048,
    hop_length=512,
    n_mels=112,
    fmin=20,
    fmax=None,
):
    import librosa
    from tqdm import tqdm
    import zarr

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from utils.data_processing import audio_to_logmel

    data_path = Path(data_path)
    dataset = zarr.open(str(zarr_path or data_path / "GRID_data.zarr"), mode="a")
    for speaker_id in tqdm(speaker_ids, position=0, leave=False):
        audio_path = data_path / "GRID" / speaker_id / "audio_50k"
        for audio_file in tqdm(sorted(audio_path.glob("*.wav")), position=1, leave=False):
            audio, sr = librosa.load(str(audio_file), sr=sample_rate, mono=True)
            params = logmel_parameters(sr, n_fft, hop_length, n_mels, fmin, fmax)
            mel_spec = audio_to_logmel(audio, **params).T
            sample_group = dataset[speaker_id][audio_file.stem]
            sample_group.create_array(
                "audio_50k_spectrogram",
                shape=mel_spec.shape,
                dtype="f4",
                chunks=mel_spec.shape,
                overwrite=True,
            )
            sample_group["audio_50k_spectrogram"][:] = mel_spec
            sample_group.attrs["audio_50k_spectrogram_params"] = params
    return dataset


def build_parser():
    parser = argparse.ArgumentParser(description="Precompute GRID log-mel features.")
    parser.add_argument("--data-path", help="Dataset parent directory; overrides config.yaml.")
    parser.add_argument("--config", help="Config file used when --data-path is omitted.")
    parser.add_argument("--zarr-path", help="Zarr path (default: DATA_PATH/GRID_data.zarr).")
    parser.add_argument("--sample-rate", type=int, default=50000)
    parser.add_argument("--n-fft", type=int, default=2048)
    parser.add_argument("--hop-length", type=int, default=512)
    parser.add_argument("--n-mels", type=int, default=112)
    parser.add_argument("--fmin", type=float, default=20)
    parser.add_argument("--fmax", type=float)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    generate_audio_features(
        resolve_data_path(args.data_path, args.config),
        zarr_path=args.zarr_path,
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        fmin=args.fmin,
        fmax=args.fmax,
    )


if __name__ == "__main__":
    main()
