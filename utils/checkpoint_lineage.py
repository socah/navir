"""Explicit continuation validation and non-destructive best-checkpoint carryover."""
import json
import math
from pathlib import Path
import re
import shutil

from omegaconf import OmegaConf

from utils.experiment_provenance import sha256_file, training_signature


def best_checkpoint(checkpoints):
    """Lowest-score `best_epoch_N_score_S` directory; the later epoch wins a tie.

    Evaluation result files share this name prefix and sit next to the
    checkpoints, so a candidate must hold a model and have a finite score.
    """
    candidates = []
    for path in Path(checkpoints).glob("best_epoch_*_score_*"):
        match = re.fullmatch(r"best_epoch_(\d+)_score_(.+)", path.name)
        if not match or not (path / "model.keras").is_file():
            continue
        try:
            score = float(match[2])
        except ValueError:
            continue
        if math.isfinite(score):
            candidates.append((score, -int(match[1]), path.name, path))
    return min(candidates)[3] if candidates else None


def load_config(path):
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def metadata(run):
    path = run / "run_metadata.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def inherited_checkpoint_names(run):
    try:
        return {Path(record["destination"]).name for record in
                json.loads((Path(run) / "lineage_selection.json").read_text()).get("inherited", [])}
    except (OSError, ValueError, KeyError):
        return set()


def compatible_continuation(source, target):
    """Ignore only the increased epoch budget, not optimizer/data/model policy."""
    source = json.loads(json.dumps(source))
    old = source.get("training_params", {}).get("epochs")
    new = target.get("training_params", {}).get("epochs")
    if not isinstance(old, int) or not isinstance(new, int) or old > new:
        return False
    source["training_params"]["epochs"] = new
    return training_signature(source) == training_signature(target)


def validate_continuation_checkpoint(checkpoint, target, seed):
    checkpoint = Path(checkpoint).resolve()
    if checkpoint.name == "model.keras":
        checkpoint = checkpoint.parent
    run = checkpoint.parent.parent
    config = load_config(run / "recipe.yaml")
    record = metadata(run)
    match = re.search(r"_seed(\d+)(?:_|$)", run.name)
    source_seed = record.get("seed", int(match.group(1)) if match else config.get("training_params", {}).get("seed", 42))
    allowed = {target["experiment_name"], target.get("continuation", {}).get("source_experiment")}
    if config.get("experiment_name") not in allowed or source_seed != seed or not compatible_continuation(config, target):
        raise ValueError(f"Incompatible continuation source: {checkpoint}")
    if not (checkpoint / "model.keras").is_file() or (checkpoint / "model.keras").stat().st_size == 0:
        raise ValueError(f"Missing/empty continuation model: {checkpoint}")
    if (run / "INVALIDATION.md").exists():
        raise ValueError(f"Invalidated continuation source: {run}")
    return config


def preserve_lineage_best(destination, checkpoint, target, seed, initial_epoch, quantized=False):
    """Copy past top-k into the NEW run only; never resume weights from best.

    Existing CustomCheckpointer top-k pruning then selects across old and new
    epochs. Stop at quantization/stage boundaries; do not mix float/QAT losses.
    """
    modes = target.get("data_params", {}).get("saving_modes", ["best 3"])
    topk = next((int(mode.split()[1]) for mode in modes if mode.startswith("best ")), 0)
    if topk < 1:
        raise ValueError("Lineage-best selection requires at least one best checkpoint")
    candidates, visited = [], set()
    current = Path(checkpoint).resolve()
    if current.name == "model.keras":
        current = current.parent
    while current:
        run = current.parent.parent
        if run in visited:
            raise ValueError(f"Cyclic continuation lineage: {run}")
        visited.add(run)
        if (current / "predictor_q.keras").is_file() != quantized:
            if len(visited) == 1:
                raise ValueError("Continuation changed precision stage")
            break
        try:
            validate_continuation_checkpoint(current, target, seed)
        except ValueError:
            if len(visited) == 1:
                raise
            break
        for path in (run / "checkpoints").glob("best_epoch_*_score_*"):
            match = re.fullmatch(r"best_epoch_(\d+)_score_(.+)", path.name)
            if not match or int(match[1]) >= initial_epoch or not (path / "model.keras").is_file():
                continue
            try:
                score = float(match[2])
            except ValueError:
                continue
            if math.isfinite(score) and (path / "predictor_q.keras").is_file() == quantized:
                candidates.append((score, -int(match[1]), str(path), path))
        resume = metadata(run).get("arguments", {}).get("resume_checkpoint")
        current = Path(resume).resolve() if resume else None
        if current is not None and current.name == "model.keras":
            current = current.parent
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    records, seen = [], {}
    for _, _, _, source in sorted(candidates):
        if source.name in seen:
            if sha256_file(source / "model.keras") != seen[source.name]:
                raise ValueError(f"Ambiguous inherited checkpoint identity: {source.name}")
            continue  # Identical inherited checkpoint names occur across segments.
        seen[source.name] = sha256_file(source / "model.keras")
        target_path = destination / source.name
        if target_path.exists():
            raise ValueError(f"Refusing to overwrite inherited checkpoint: {target_path}")
        if any(path.is_symlink() for path in source.rglob("*")):
            raise ValueError(f"Refusing symlink in inherited checkpoint: {source}")
        shutil.copytree(source, target_path)
        digest = sha256_file(source / "model.keras")
        if sha256_file(target_path / "model.keras") != digest:
            raise ValueError(f"Inherited checkpoint hash mismatch: {target_path}")
        records.append({"source": str(source), "destination": str(target_path), "model_sha256": digest})
        if len(records) == topk:
            break
    if not records:
        raise ValueError("No past best checkpoints available for lineage selection")
    return records
