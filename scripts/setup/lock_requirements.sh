#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${PYTHON:-python3.11}"
compile_env="${TMPDIR:-/tmp}/akida-requirements-compile"

"${python_bin}" -m venv "${compile_env}"
"${compile_env}/bin/python" -m pip install --quiet --upgrade pip==25.3 pip-tools==7.6.1
"${compile_env}/bin/pip-compile" \
    --output-file "${repo_root}/requirements.lock" \
    --no-annotate \
    --no-header \
    --resolver backtracking \
    --strip-extras \
    "${repo_root}/requirements.in"
