"""Prepare small, portable neural/replay workloads on the dataset host."""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dataset.dataset_sentence import SentenceDataset
from utils.general_utils import yaml_to_dict, set_random_seed
from utils.runtime_measurements import select_runtime_subset
from utils.experiment_provenance import provenance_record, file_record, write_json


def prepare(args):
    output = Path(args.output)
    if output.exists():
        raise ValueError(f"Refusing to overwrite workload directory: {output}")
    recipe = yaml_to_dict(str(args.recipe))
    params = dict(recipe["data_params"])
    params.update(batch_size=1, num_parallel_calls=1, noise_aug_ratio=0, noise_seed=args.seed)
    for key in list(params):
        if "memory_cache" in key:
            params[key] = 0
    if args.snr_db is not None:
        params.update(noise_aug_ratio=1, audio_snr_db=args.snr_db)
        if params.get("urbansound_test_fold") is None:
            params["urbansound_test_fold"] = 1
    set_random_seed(args.seed)
    dataset = SentenceDataset(file_index="read", split="test", shuffle=False, **params)
    subset = select_runtime_subset(dataset, args.samples, args.seed, args.sample_manifest)
    output.mkdir(parents=True)
    arrays = {}
    for number, (inputs, labels) in enumerate(dataset.create_tf_dataset()):
        suffix = f"{number:06d}"
        arrays[f"labels_{suffix}"] = np.asarray(labels)
        if isinstance(inputs, (tuple, list)):
            arrays[f"video_{suffix}"] = np.asarray(inputs[0])
            arrays[f"audio_{suffix}"] = np.asarray(inputs[1])
        else:
            arrays[f"inputs_{suffix}"] = np.asarray(inputs)
    cache = output / "neural_inputs.npz"
    np.savez_compressed(cache, **arrays)
    vocabulary = list(dataset.dataset_zarr.attrs["vocabulary"])
    metadata = {"schema": 1, "samples": len(dataset.sample_idxs), "data_params": params,
                "vocabulary": vocabulary, "subset": subset, "cache": file_record(cache),
                "condition": "clean" if args.snr_db is None else "snr", "snr_db": args.snr_db,
                "provenance": provenance_record(recipe, str(args.recipe), ROOT, datasets=(dataset,), settings=vars(args))}
    write_json(str(cache) + ".json", metadata)
    if args.include_raw:
        if dataset.zarr_layout != "hierarchical" or args.snr_db is not None:
            raise ValueError("Raw replay packing requires clean NAVIR recordings")
        recordings = []
        for number, sample in enumerate(dataset.sample_idxs):
            group = dataset._resolve_sample_group(sample["speaker"], sample.get("sample_group", ""), sample["sample"])
            record = {"sample_number": number, "reference": " ".join(vocabulary[int(token)] for token in sample["words"][:int(sample["word_seq_len"])])}
            for key, name in (("source.avi", "video"), ("source.wav", "audio")):
                source = Path(group.attrs[key])
                if not source.is_absolute():
                    source = Path(dataset.data_root_path) / source
                destination = output / "raw" / f"clip_{number:06d}{source.suffix}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                record[name] = str(destination.relative_to(output))
                record[name + "_sha256"] = file_record(destination)["sha256"]
            recordings.append(record)
        write_json(output / "replay.json", {"schema": 1, "data_params": params, "subset": subset,
                                            "vocabulary": vocabulary, "recordings": recordings,
                                            "privacy": "Private command recordings; do not publish without consent."})
    print(f"Prepared {len(dataset.sample_idxs)} recordings in {output}; transfer only this pack, recipe and model to the Pi")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-manifest", type=Path)
    parser.add_argument("--snr-db", type=float)
    parser.add_argument("--include-raw", action="store_true")
    prepare(parser.parse_args())
