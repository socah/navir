"""Generate NAVIR acoustic features.

The paper-generation script historically stored 2048/512 in metadata and relied
on matching defaults in ``audio_to_logmel``. Those values remain the defaults and
are now passed explicitly so CLI overrides cannot diverge from stored metadata.
"""

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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


def iter_sample_groups(zarr_root):
    for dataset_name in sorted(zarr_root.keys()):
        dataset_group = zarr_root[dataset_name]
        for command_name in sorted(dataset_group.keys()):
            command_group = dataset_group[command_name]
            for sample_name in sorted(command_group.keys()):
                yield dataset_name, command_name, sample_name, command_group[sample_name]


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
    sample_rate=32000,
    n_fft=2048,
    hop_length=512,
    n_mels=112,
    fmin=20,
    fmax=None,
    overwrite=False,
):
    import librosa
    from tqdm import tqdm
    import zarr

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from utils.data_processing import audio_to_logmel

    data_path = Path(data_path)
    zarr_path = Path(zarr_path) if zarr_path else data_path / "NAVIR_data.zarr"
    dataset = zarr.open(str(zarr_path), mode="a")
    all_samples = list(iter_sample_groups(dataset))
    for _, _, _, sample_group in tqdm(all_samples, desc="Samples", unit="sample"):
        if "source.wav" not in sample_group.attrs:
            continue
        if "audio_50k_spectrogram" in sample_group and not overwrite:
            continue
        wav_path = Path(sample_group.attrs["source.wav"])
        if not wav_path.is_absolute():
            wav_path = data_path / wav_path
        if not wav_path.exists():
            print(f"Skipping missing audio: {wav_path}")
            continue

        audio, sr = librosa.load(str(wav_path), sr=sample_rate, mono=True)
        params = logmel_parameters(sr, n_fft, hop_length, n_mels, fmin, fmax)
        mel_spec = audio_to_logmel(audio, **params).T
        sample_group.create_array(
            "audio_50k_spectrogram",
            shape=mel_spec.shape,
            dtype="f4",
            chunks=mel_spec.shape,
            overwrite=True,
        )
        sample_group["audio_50k_spectrogram"][:] = mel_spec
        sample_group.attrs["audio_50k_spectrogram_params"] = params

    print(f"Audio feature generation completed for NAVIR zarr: {zarr_path}")
    return dataset


def build_parser():
    parser = argparse.ArgumentParser(description="Precompute NAVIR log-mel features.")
    parser.add_argument("--data-path", help="Dataset parent directory; overrides config.yaml.")
    parser.add_argument("--config", help="Config file used when --data-path is omitted.")
    parser.add_argument("--zarr-path", help="Zarr path (default: DATA_PATH/NAVIR_data.zarr).")
    parser.add_argument("--sample-rate", type=int, default=32000)
    parser.add_argument(
        "--n-fft",
        type=int,
        default=2048,
        help="FFT size (historical implementation: 2048; manuscript: 1024).",
    )
    parser.add_argument(
        "--hop-length",
        type=int,
        default=512,
        help="Hop length (historical implementation: 512; manuscript: 320).",
    )
    parser.add_argument("--n-mels", type=int, default=112)
    parser.add_argument("--fmin", type=float, default=20)
    parser.add_argument("--fmax", type=float)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing features.")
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
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
