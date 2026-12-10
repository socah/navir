import argparse
import shutil
import subprocess
from pathlib import Path


SPEAKER_IDS = [f"s{i}" for i in range(1, 35) if i != 21]


def resolve_data_path(data_path=None, config_path=None):
    if data_path is not None:
        return Path(data_path).expanduser().resolve()

    config_path = Path(config_path or Path(__file__).resolve().parents[1] / "config.yaml")
    import yaml

    with config_path.open("r", encoding="utf-8") as config_file:
        configured_path = Path(yaml.safe_load(config_file)["data_path"]).expanduser()
    if not configured_path.is_absolute():
        configured_path = config_path.parent / configured_path
    return configured_path.resolve()


def run_command(command):
    subprocess.run(command, check=True)


def speaker_complete(speaker_folder):
    speaker_folder = Path(speaker_folder)
    audio_dir = speaker_folder / "audio_50k"
    video_dir = speaker_folder / "video"
    align_dir = speaker_folder / "align"
    return (
        audio_dir.is_dir()
        and any(audio_dir.iterdir())
        and video_dir.is_dir()
        and any(video_dir.iterdir())
        and align_dir.is_dir()
    )


def move_matching_files(source, destination, pattern):
    destination.mkdir(parents=True, exist_ok=True)
    for source_file in source.glob(pattern):
        shutil.move(str(source_file), destination / source_file.name)


def download_grid(data_path, speaker_ids=SPEAKER_IDS):
    from tqdm import tqdm

    dataset_folder = Path(data_path) / "GRID"
    dataset_folder.mkdir(parents=True, exist_ok=True)

    for speaker_id in tqdm(speaker_ids):
        speaker_folder = dataset_folder / speaker_id
        speaker_folder.mkdir(parents=True, exist_ok=True)
        if speaker_complete(speaker_folder):
            print(f"Skipping {speaker_id}, already complete.")
            continue

        print(f"Processing {speaker_id}...")
        audio_dir = speaker_folder / "audio_50k"
        if not audio_dir.exists():
            archive = dataset_folder / f"{speaker_id}_50kHz.tar"
            print(f"Downloading audio for {speaker_id}")
            run_command([
                "wget", "-O", str(archive),
                f"https://spandh.dcs.shef.ac.uk/gridcorpus/{speaker_id}/audio/{speaker_id}_50kHz.tar",
            ])
            run_command(["tar", "-xf", str(archive), "-C", str(dataset_folder)])
            archive.unlink()
            move_matching_files(speaker_folder, audio_dir, "*.wav")

        video_dir = speaker_folder / "video"
        if not video_dir.exists():
            archive = dataset_folder / f"{speaker_id}.zip"
            print(f"Downloading video for {speaker_id}")
            run_command([
                "wget", "-O", str(archive),
                f"https://spandh.dcs.shef.ac.uk/gridcorpus/{speaker_id}/video/{speaker_id}.mpg_vcd.zip",
            ])
            run_command(["unzip", "-o", str(archive), "-d", str(dataset_folder)])
            archive.unlink()
            move_matching_files(speaker_folder, video_dir, "*.mpg")

        align_dir = speaker_folder / "align"
        if not align_dir.exists():
            archive = dataset_folder / f"{speaker_id}_align.tar"
            print(f"Downloading alignments for {speaker_id}")
            run_command([
                "wget", "-O", str(archive),
                f"https://spandh.dcs.shef.ac.uk/gridcorpus/{speaker_id}/align/{speaker_id}.tar",
            ])
            run_command(["tar", "-xf", str(archive), "-C", str(speaker_folder)])
            archive.unlink()

    print("Download complete.")


def build_parser():
    parser = argparse.ArgumentParser(description="Download the GRID corpus used by the paper.")
    parser.add_argument("--data-path", help="Dataset parent directory; overrides config.yaml.")
    parser.add_argument("--config", help="Config file used when --data-path is omitted.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    download_grid(resolve_data_path(args.data_path, args.config))


if __name__ == "__main__":
    main()
