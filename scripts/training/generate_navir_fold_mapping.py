#!/usr/bin/env python3
"""Generate a private Markdown correspondence table for NAVIR speaker folds."""

import argparse
import hashlib
import pickle
from collections import Counter
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]


def markdown_cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def generate_mapping(recipe_path, index_path, output_path):
    config = OmegaConf.load(recipe_path)
    params = config.data_params
    if params.split_factor != "speaker" or params.get("speaker_fold") is None:
        raise ValueError("The recipe must use numbered speaker folds")
    if any(params.get(key) for key in ("val_speakers", "test_speakers", "exclude_speakers")):
        raise ValueError("Numbered folds cannot be combined with explicit speaker lists")
    index_path = Path(index_path or params.idxs_path).resolve()
    with index_path.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        samples = pickle.load(source)
    counts = Counter(sample["speaker"] for sample in samples)
    # This is the same ordering used by SentenceDataset._split_samples.
    speakers = sorted(counts)
    expected = params.get("expected_num_speakers", 6)
    if len(speakers) != expected:
        raise ValueError(f"Expected {expected} speakers, found {len(speakers)} in the index")
    default_fold = params.speaker_fold
    if isinstance(default_fold, bool) or not isinstance(default_fold, int) or not 1 <= default_fold <= len(speakers):
        raise ValueError(f"speaker_fold must be an integer between 1 and {len(speakers)}")

    lines = [
        "# NAVIR private speaker-fold correspondence",
        "",
        "This artifact contains private dataset identifiers. It is generated from the",
        "training sample index; no speaker names are embedded in the public script or recipes.",
        "",
        f"- Source recipe: `{markdown_cell(Path(recipe_path).resolve())}`",
        f"- Source index: `{markdown_cell(index_path)}`",
        f"- Index SHA-256: `{fingerprint}`",
        f"- Indexed samples: {sum(counts.values())}",
        f"- Speakers: {len(speakers)}",
        "",
        "Fold numbers follow the lexicographically sorted unique speaker identifiers",
        "in the index, independently of the training seed. Validation and test use",
        "the same held-out speaker and samples. Counts are indexed sentence samples.",
        "",
        "| Fold | Validation/test speaker (recording-set identifier) | Validation/test samples | Training speakers | Training samples |",
        "| --- | --- | ---: | --- | ---: |",
    ]
    for fold, held_out in enumerate(speakers, start=1):
        training = [speaker for speaker in speakers if speaker != held_out]
        training_cell = "<br>".join(markdown_cell(speaker) for speaker in training)
        lines.append(
            f"| fold_{fold:02d} | {markdown_cell(held_out)} | {counts[held_out]} | "
            f"{training_cell} | {sum(counts[speaker] for speaker in training)} |"
        )
    lines.extend([
        "",
        f"The source recipe's single unseen-speaker experiment uses **fold_{default_fold:02d}**.",
        "",
        "Float/QAT recipe filenames use `paper_navir_cv_fold_<NN>_noisy_audio_video.yaml`",
        "and `paper_navir_cv_fold_<NN>_noisy_audio_video_qat.yaml`, respectively.",
        "Experiment names use `paper/navir_cv/fold_<NN>/noisy_audio_video`",
        "(with `_qat` for QAT).",
        "",
    ])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=ROOT / "recipes/paper/navir_unseen.yaml")
    parser.add_argument("--index", type=Path, help="Override the recipe's NAVIR sample index path")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/manifests/navir_speaker_folds.md")
    args = parser.parse_args()
    output = generate_mapping(args.recipe, args.index, args.output)
    print(f"Generated private fold correspondence: {output.resolve()}")


if __name__ == "__main__":
    main()
