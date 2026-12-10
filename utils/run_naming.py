"""Training-run display names, independent of checkpoint discovery and lineage."""
from pathlib import Path
import re


def resumed_friendly_name(checkpoint):
    """Keep the entire friendly name, excluding timestamp/seed/stage suffixes.

    Accept old seedless names, repeated seed/quant suffixes, and checkpoint
    directories or model files. Existing run directories are never renamed.
    Already-truncated legacy names remain usable; missing words are not guessed.
    """
    path = Path(checkpoint)
    if path.parent.parent.name == "checkpoints":
        path = path.parent  # A model file inside a checkpoint directory.
    run_name = path.parent.parent.name
    name = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", run_name)
    name = re.sub(r"(?:_seed\d+|_quant)+$", "", name)
    return name or run_name
