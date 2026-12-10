import argparse
import os
import re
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


def is_hidden(path):
    return any(part.startswith(".") for part in Path(path).parts)


def normalize_text(text):
    text = text.lower().replace(".", " ").strip()
    return re.sub(r"\s+", " ", text)


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def get_dataset_dirs(root):
    root = Path(root)
    return sorted(
        (path for path in root.iterdir() if path.is_dir() and not is_hidden(path)),
        key=lambda path: path.name.lower(),
    )


def find_command_dirs(dataset_dir):
    command_dirs = []
    for folder in Path(dataset_dir).rglob("*"):
        if not folder.is_dir() or is_hidden(folder):
            continue
        suffixes = {
            child.suffix.lower()
            for child in folder.iterdir()
            if child.is_file() and not is_hidden(child)
        }
        if {".avi", ".wav", ".txt"}.issubset(suffixes):
            command_dirs.append(folder)
    return sorted(command_dirs, key=lambda path: str(path).lower())


def get_sample_file_map(command_dir):
    grouped = {}
    for file_path in Path(command_dir).iterdir():
        if not file_path.is_file() or is_hidden(file_path):
            continue
        suffix = file_path.suffix.lower()
        if suffix not in {".wav", ".avi", ".txt", ".json"}:
            continue
        grouped.setdefault(file_path.stem, {})[suffix] = str(file_path)
    return dict(sorted(grouped.items(), key=lambda item: item[0].lower()))


def read_transcript(txt_path):
    if not txt_path or not Path(txt_path).exists():
        return ""
    with Path(txt_path).open("r", encoding="utf-8") as transcript_file:
        return normalize_text(transcript_file.readline().strip())


def generate_zarr_dataset(data_path, navir_root=None, zarr_path=None):
    import numpy as np
    from tqdm import tqdm
    import zarr

    data_path = Path(data_path)
    navir_root = Path(navir_root) if navir_root else data_path / "NAVIR_dataset"
    zarr_path = Path(zarr_path) if zarr_path else data_path / "NAVIR_data.zarr"
    if not navir_root.exists():
        raise FileNotFoundError(f"NAVIR dataset root not found: {navir_root}")

    dataset = zarr.open(str(zarr_path), mode="a")
    dataset_dirs = get_dataset_dirs(navir_root)
    word_occurrences = {}
    all_samples = []

    for dataset_dir in tqdm(dataset_dirs, desc="Datasets", unit="dataset"):
        dataset_name = dataset_dir.name
        if dataset_name not in dataset:
            dataset.create_group(dataset_name, overwrite=False)
        for command_dir in tqdm(
            find_command_dirs(dataset_dir),
            desc=f"Commands {dataset_name}",
            unit="command",
            leave=False,
        ):
            command_name = command_dir.name
            if command_name not in dataset[dataset_name]:
                dataset[dataset_name].create_group(command_name, overwrite=False)
            for sample_name, sample_map in get_sample_file_map(command_dir).items():
                command_group = dataset[dataset_name][command_name]
                if sample_name not in command_group:
                    command_group.create_group(sample_name, overwrite=False)
                sample_group = command_group[sample_name]
                transcript = read_transcript(sample_map.get(".txt"))
                for suffix, absolute_path in sample_map.items():
                    sample_group.attrs[f"source{suffix}"] = os.path.relpath(absolute_path, data_path)
                sample_group.attrs.update(
                    {
                        "sample_name": sample_name,
                        "command_name": command_name,
                        "dataset_name": dataset_name,
                        "transcript": transcript,
                    }
                )
                for word in tokenize(transcript):
                    word_occurrences[word] = word_occurrences.get(word, 0) + 1
                all_samples.append((dataset_name, command_name, sample_name))

    vocabulary = sorted(set(word_occurrences) | {"sil"})
    word_to_idx = {word: index for index, word in enumerate(vocabulary)}
    dataset.attrs.update(
        {"vocabulary": vocabulary, "vocab_size": len(vocabulary), "dataset_type": "NAVIR"}
    )
    for dataset_name, command_name, sample_name in tqdm(
        all_samples, desc="Transcript indices", unit="sample"
    ):
        sample_group = dataset[dataset_name][command_name][sample_name]
        token_ids = np.array(
            [word_to_idx[token] for token in tokenize(sample_group.attrs.get("transcript", ""))],
            dtype=np.uint32,
        )
        sample_group.create_array(
            "transcript_word_idx",
            data=token_ids,
            chunks=token_ids.shape if token_ids.shape else (1,),
            overwrite=True,
        )

    print(f"Created/updated NAVIR zarr dataset at: {zarr_path}")
    print(f"Datasets: {len(dataset_dirs)}, samples: {len(all_samples)}, vocab size: {len(vocabulary)}")
    return dataset


def build_parser():
    parser = argparse.ArgumentParser(description="Create NAVIR_data.zarr from recordings.")
    parser.add_argument("--data-path", help="Dataset parent directory; overrides config.yaml.")
    parser.add_argument("--config", help="Config file used when --data-path is omitted.")
    parser.add_argument("--navir-root", help="Recording root (default: DATA_PATH/NAVIR_dataset).")
    parser.add_argument("--zarr-path", help="Output path (default: DATA_PATH/NAVIR_data.zarr).")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    generate_zarr_dataset(
        resolve_data_path(args.data_path, args.config), args.navir_root, args.zarr_path
    )


if __name__ == "__main__":
    main()
