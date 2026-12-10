import argparse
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


def read_alignment(path):
    alignments = []
    with Path(path).open("r", encoding="utf-8") as alignment_file:
        lines = alignment_file.readlines()
    for index, line in enumerate(lines):
        time_start, time_end, word = line.strip().split()
        if index == 0:
            assert int(time_start) == 0 and word == "sil"
        if index == len(lines) - 1:
            assert int(time_end) == 74500 and word == "sil"
        alignments.append((int(time_start), int(time_end), word))
    return alignments


def generate_zarr_dataset(data_path, zarr_path=None, speaker_ids=SPEAKER_IDS):
    import numpy as np
    from tqdm import tqdm
    import zarr

    data_path = Path(data_path)
    zarr_path = Path(zarr_path) if zarr_path else data_path / "GRID_data.zarr"
    dataset = zarr.open(str(zarr_path), mode="a")
    alignment_files = {}
    word_occurrences = {}

    for speaker_id in tqdm(speaker_ids):
        if speaker_id not in dataset:
            dataset.create_group(speaker_id, overwrite=False)
        alignments_path = data_path / "GRID" / speaker_id / "align"
        alignment_files[speaker_id] = sorted(alignments_path.glob("*.align"))
        for path in alignment_files[speaker_id]:
            if path.stem not in dataset[speaker_id]:
                dataset[speaker_id].create_group(path.stem, overwrite=False)
            with path.open("r", encoding="utf-8") as alignment_file:
                for line in alignment_file:
                    word = line.strip().split()[2]
                    word_occurrences[word] = word_occurrences.get(word, 0) + 1

    vocabulary = sorted(word_occurrences)
    dataset.attrs["vocabulary"] = vocabulary
    word_to_idx = {word: index for index, word in enumerate(vocabulary)}

    for speaker_id in tqdm(speaker_ids, position=0, leave=False):
        for path in tqdm(alignment_files[speaker_id], position=1, leave=False):
            sample_group = dataset[speaker_id][path.stem]
            if "align" in sample_group:
                continue
            alignments = read_alignment(path)
            align_array = np.zeros((len(alignments), 3), dtype=np.uint32)
            for index, (start, end, word) in enumerate(alignments):
                align_array[index] = [start, end, word_to_idx[word]]
            sample_group.create_array("align", data=align_array, chunks=align_array.shape)
    return dataset


def build_parser():
    parser = argparse.ArgumentParser(description="Create GRID_data.zarr and alignment arrays.")
    parser.add_argument("--data-path", help="Dataset parent directory; overrides config.yaml.")
    parser.add_argument("--config", help="Config file used when --data-path is omitted.")
    parser.add_argument("--zarr-path", help="Output zarr path (default: DATA_PATH/GRID_data.zarr).")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    data_path = resolve_data_path(args.data_path, args.config)
    generate_zarr_dataset(data_path, args.zarr_path)


if __name__ == "__main__":
    main()
