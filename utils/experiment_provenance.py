"""Content-addressed experiment records; NAVIR sample manifests are private."""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import shutil
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_record(path):
    path = Path(path)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def artifact_records(path):
    path = Path(path)
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    return [file_record(file) for file in files if file.is_file() and file.suffix in (".keras", ".snn", ".tflite", ".h5")]


def code_record(root):
    root = Path(root)
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL)
    try:
        head = git("rev-parse", "HEAD").decode().strip()
        diff = git("diff", "HEAD", "--", "*.py", "*.yaml", "Makefile")
    except (OSError, subprocess.CalledProcessError):
        head, diff = None, b""
    # Includes relevant untracked source; a git commit alone is not the running code.
    sources = {}
    for folder in ("dataset", "models", "utils", "scripts", "benchmarking", "recipes"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".yaml"):
                sources[str(path.relative_to(root))] = sha256_file(path)
    if (root / "Makefile").is_file():
        sources["Makefile"] = sha256_file(root / "Makefile")
    compatibility = root / "utils/quantized_graph_compatibility.json"
    if compatibility.is_file():
        sources[str(compatibility.relative_to(root))] = sha256_file(compatibility)
    return {"git_head": head, "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
            "source_files": sources, "source_sha256": json_hash(sources)}


def environment_record():
    packages = {}
    for name in ("tensorflow", "tf-keras", "numpy", "zarr", "librosa", "akida", "cnn2snn", "quantizeml",
                 "mediapipe", "opencv-python", "sounddevice", "soundfile", "soundata", "hydra-core", "omegaconf"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"platform": platform.platform(), "python": platform.python_version(), "packages": packages}


def sample_record(sample):
    length = int(sample["word_seq_len"])
    return {"speaker": sample["speaker"], "sample_group": sample.get("sample_group", ""),
            "sample": sample["sample"], "tokens": [int(x) for x in sample["words"][:length]]}


def dataset_record(dataset):
    records = [sample_record(sample) for sample in dataset.sample_idxs]
    index = file_record(dataset.idxs_path) if hasattr(dataset, "idxs_path") else None
    return {"split": dataset.split, "index": index, "samples": records,
            "ordered_samples_sha256": json_hash(records), "count": len(records),
            "vocabulary": list(dataset.dataset_zarr.attrs.get("vocabulary", [])),
            "noise": {"seed": dataset.noise_seed, "held_out_fold": dataset.urbansound_test_fold,
                      "candidate_pairs": getattr(dataset, "noise_clip_ids", []),
                      "assignment_rule": "seed:speaker:sample when noise_seed is set; otherwise stochastic"},
            "sampling": {"count_policy": dataset.audio_window_count_policy,
                         "audio_reference_size": dataset.audio_window_reference_size,
                         "tail_pad_video": dataset.tail_pad_video}}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def provenance_record(recipe, recipe_path, root, datasets=(), artifact=None, settings=None):
    return {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "recipe": recipe, "recipe_file": file_record(recipe_path),
            "code": code_record(root), "environment": environment_record(),
            "datasets": [dataset_record(dataset) for dataset in datasets],
            "artifacts": artifact_records(artifact) if artifact else [], "settings": settings or {},
            "privacy": "Local/private: contains NAVIR recording identifiers. Do not publish unredacted."}


def snapshot_provenance_inputs(record, output, root):
    """Preserve small code/index inputs, not just hashes of mutable paths."""
    output = Path(output)
    for name in record["code"]["source_files"]:
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(root) / name, destination)
    for dataset in record["datasets"]:
        index = dataset.get("index")
        if index:
            destination = output / "indexes" / f"{index['sha256']}.pkl"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(index["path"], destination)


def training_signature(config):
    """Compare scientific settings, not machine paths or cache sizing.

    Historical GRID counts are equivalent (all clips have 75 frames). Historical
    NAVIR audio-only defaults are NOT equivalent to corrected variable counts.
    """
    value = json.loads(json.dumps(config, default=str))
    data = value.get("data_params", {})
    dataset = Path(str(data.get("zarr_data_path", ""))).name.lower()
    data["dataset_name"] = dataset
    if data.get("use_video", False) or dataset == "grid_data.zarr":
        data["audio_window_count_policy"] = "video_length"
    else:
        data.setdefault("audio_window_count_policy", "legacy_fixed_75")
    data.setdefault("audio_window_reference_size", None)
    data.setdefault("tail_pad_video", False)
    if dataset == "navir_data.zarr" and data.get("split_factor") == "speaker":
        # Fold 05 was originally named navir_unseen with an explicit private
        # speaker ID; numbered CV recipes represent the same selection.
        fold = data.get("speaker_fold")
        if fold is None and data.get("val_speakers") == data.get("test_speakers") and len(data.get("val_speakers", [])) == 1:
            path = Path(str(data.get("zarr_data_path", "")))
            if path.is_dir():
                import zarr
                root = zarr.open(str(path), mode="r")
                speakers = sorted(speaker for speaker in root.group_keys()
                                  if any(root[speaker].group_keys()))
                if len(speakers) == 6 and data["val_speakers"][0] in speakers:
                    fold = speakers.index(data["val_speakers"][0]) + 1
        if fold is not None:
            data.update(speaker_fold=fold, expected_num_speakers=6, split_setting=-1, split_ratios=[5, 1])
            data.pop("val_speakers", None)
            data.pop("test_speakers", None)
            data.setdefault("exclude_speakers", [])
    for key in list(data):
        if key.endswith("_path") or "memory_cache" in key or key in (
            "saving_modes", "num_parallel_calls", "prefetch_buffer_size", "blas_threads"
        ):
            data.pop(key)
    training = value.get("training_params", {})
    training.setdefault("ctc_mask_infeasible", False)
    training.pop("seed", None)  # training seed is compared separately
    return json_hash({"data_params": data, "model": value.get("model", {}), "training_params": training})


def recipe_signature_without_caching(config):
    """Match full recipe semantics except data-loader memory-cache sizing.

    Unlike training_signature, retain paths, runtime settings and all other
    fields: this signature is for reusing frozen deployment/workload bundles.
    """
    value = json.loads(json.dumps(config, default=str))
    if not isinstance(value, dict) or not isinstance(value.get("data_params", {}), dict):
        raise ValueError("Expected recipe and data_params mappings")
    data = value.get("data_params", {})
    for key in list(data):
        if key.endswith(("_memory_cache_samples", "_memory_cache_fraction")):
            data.pop(key)
    return json_hash(value)


def accuracy_compatible_implementation(implementation, manifest):
    """Reuse accuracy keys only for the exact reviewed runtime-only revision.

    Actual source hashes remain in provenance. Any later edit disables the
    entire mapping; unlisted scientific sources are never normalized.
    """
    current = manifest["current"]
    baseline = manifest["baseline"]
    if current.keys() == baseline.keys() and all(
            implementation.get(name) == digest for name, digest in current.items()):
        return {**implementation, **baseline}
    return implementation


def decoder_evaluation_key(checkpoint, recipe, grammar, beam_width, token_beam_size, seed, overrides=()):
    from omegaconf import OmegaConf
    from utils.recipe_overrides import apply_recipe_overrides
    config = OmegaConf.to_container(OmegaConf.load(recipe), resolve=True)
    apply_recipe_overrides(config, overrides)
    index = config["data_params"].get("idxs_path")
    root = Path(__file__).resolve().parents[1]
    implementation = {name: sha256_file(root / name) for name in (
        "scripts/evaluation/evaluate_runtime_variants.py", "utils/ctc_decoders.py",
        "dataset/dataset_sentence.py", "utils/inference_backends.py",
        "utils/akida_evaluation.py",
        "utils/data_processing.py", "utils/audio_augmentation.py", "utils/ctc_data.py",
        "utils/experiment_provenance.py",
        "utils/temporal_windowing.py",
    )}
    for path in sorted((root / "models").rglob("*.py")):
        implementation[str(path.relative_to(root))] = sha256_file(path)
    compatibility = root / "utils/quantized_graph_compatibility.json"
    if compatibility.is_file():
        implementation = accuracy_compatible_implementation(implementation, json.loads(compatibility.read_text()))
    return json_hash({"recipe": config, "artifacts": artifact_records(checkpoint),
                      "grammar": sha256_file(grammar), "beam_width": beam_width,
                      "token_beam_size": token_beam_size, "seed": seed,
                      "index_sha256": sha256_file(index) if index and Path(index).is_file() else None,
                      "implementation": implementation})
