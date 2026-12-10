#!/usr/bin/env bash
# Invoked inside an owned home-directory workspace by pi_experiments.py.
set -euo pipefail
root="$1"
source_dir="$2"
export UV_CACHE_DIR="$root/cache/uv"
export UV_PYTHON_INSTALL_DIR="$root/python"
export UV_PYTHON_BIN_DIR="$root/bin"
export PIP_CACHE_DIR="$root/cache/pip"
test -f "$root/.navir-pi-workspace" || { echo 'Not a managed NAVIR Pi workspace'; exit 2; }
mkdir -p "$root/cache" "$root/environments"
if [[ ! -x "$root/bootstrap/bin/python" ]]; then
  python3 -m venv "$root/bootstrap" || {
    echo 'System Python venv support is missing. Install python3-venv, then retry; no system packages were changed.'
    exit 2
  }
fi
"$root/bootstrap/bin/python" -m pip install uv==0.8.22
uv="$root/bootstrap/bin/uv"
"$uv" python install 3.11
python_bin="$($uv python find --managed-python 3.11)"
# Each dependency specification owns its own environment; never alter other venvs.
env_id="$(cat "$source_dir/requirements-pi-neural.txt" "$source_dir/requirements.lock" | sha256sum | cut -c1-16)"
venv="$root/environments/neural-$env_id"
if [[ ! -x "$venv/bin/python" ]]; then
  "$uv" venv --python "$python_bin" "$venv"
fi
"$uv" pip install --python "$venv/bin/python" -r "$source_dir/requirements-pi-neural.txt"
"$uv" pip check --python "$venv/bin/python"
cd "$source_dir"
CUDA_VISIBLE_DEVICES='' "$venv/bin/python" -c 'import tensorflow, tf_keras, akida, hydra, akida_models; import benchmarking.benchmark_runtime; print("Pi neural imports OK")'
"$venv/bin/python" - "$root" "$source_dir" <<'PY'
import importlib.metadata, json, platform, sys
from pathlib import Path
root, source = map(Path, sys.argv[1:])
manifest = {"python": sys.executable, "source": str(source), "platform": platform.platform(),
            "machine": platform.machine(), "python_version": platform.python_version(),
            "packages": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}}
# These are NAVIR-owned registry files, not existing user directories.
(root / "environment.json").write_text(json.dumps(manifest, indent=2) + "\n")
PY
