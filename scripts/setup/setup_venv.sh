#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
profile=""
python_bin="${PYTHON:-}"
venv_path="${VENV_PATH:-${repo_root}/.venv}"
install_system=true
dry_run=false

usage() {
    cat <<'EOF'
Usage: scripts/setup/setup_venv.sh --profile PROFILE [OPTIONS]

Create or update an idempotent Python 3.11 environment.

Profiles:
  full      Complete development environment with NVIDIA CUDA libraries
  minimal   Model development and regression-test dependencies, CPU only
  edge      Live CPU/Akida inference and benchmark dependencies

Options:
  --profile PROFILE       Required: full, minimal, or edge
  --python COMMAND        Python 3.11 interpreter (default: auto-detect/install)
  --venv PATH             Virtual environment path (default: .venv)
  --skip-system-packages  Do not install missing OS packages
  --dry-run               Print actions without changing the system
  -h, --help              Show this help

PYTHON and VENV_PATH environment variables are accepted for compatibility.
EOF
}

while (($#)); do
    case "$1" in
        --profile)
            [[ $# -ge 2 ]] || { printf '%s\n' 'Missing value for --profile.' >&2; exit 2; }
            profile="$2"
            shift 2
            ;;
        --python)
            [[ $# -ge 2 ]] || { printf '%s\n' 'Missing value for --python.' >&2; exit 2; }
            python_bin="$2"
            shift 2
            ;;
        --venv)
            [[ $# -ge 2 ]] || { printf '%s\n' 'Missing value for --venv.' >&2; exit 2; }
            venv_path="$2"
            shift 2
            ;;
        --skip-system-packages)
            install_system=false
            shift
            ;;
        --dry-run)
            dry_run=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "${profile}" in
    full|minimal|edge) ;;
    *)
        printf '%s\n' '--profile must be one of: full, minimal, edge.' >&2
        usage >&2
        exit 2
        ;;
esac

run() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    if [[ "${dry_run}" == false ]]; then
        "$@"
    fi
}

run_privileged() {
    if [[ "$(id -u)" -eq 0 ]]; then
        run "$@"
    elif command -v sudo >/dev/null 2>&1; then
        run sudo "$@"
    else
        printf 'Cannot install required system packages without root or sudo: %s\n' "$*" >&2
        exit 1
    fi
}

python_is_311() {
    command -v "$1" >/dev/null 2>&1 \
        && [[ "$("$1" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" == "3.11" ]]
}

install_python() {
    printf '%s\n' 'Python 3.11 was not found; installing it with the available package manager.'
    if command -v apt-get >/dev/null 2>&1 \
        && apt-cache show python3.11 >/dev/null 2>&1 \
        && apt-cache show python3.11-venv >/dev/null 2>&1; then
        run_privileged apt-get update
        run_privileged apt-get install -y python3.11 python3.11-venv
    elif command -v dnf >/dev/null 2>&1; then
        run_privileged dnf install -y python3.11
    elif command -v brew >/dev/null 2>&1; then
        run brew install python@3.11
        python_bin="$(brew --prefix python@3.11)/bin/python3.11"
    elif command -v pyenv >/dev/null 2>&1; then
        run pyenv install --skip-existing 3.11.14
        python_bin="$(pyenv root)/versions/3.11.14/bin/python"
    else
        printf '%s\n' \
            'No provider for Python 3.11 was found. Ubuntu 24.04 does not include it in the standard apt repositories; install it with Homebrew, pyenv, or a trusted external repository, then pass --python /path/to/python3.11.' >&2
        exit 1
    fi
}

if [[ -z "${python_bin}" ]]; then
    for candidate in python3.11 python3; do
        if python_is_311 "${candidate}"; then
            python_bin="$(command -v "${candidate}")"
            break
        fi
    done
fi

if [[ -z "${python_bin}" ]] || ! python_is_311 "${python_bin}"; then
    install_python
    if [[ "${dry_run}" == true ]]; then
        python_bin="python3.11"
    elif python_is_311 python3.11; then
        python_bin="$(command -v python3.11)"
    elif [[ -z "${python_bin}" ]] || ! python_is_311 "${python_bin}"; then
        printf '%s\n' 'Python 3.11 installation completed, but the interpreter was not found.' >&2
        exit 1
    fi
fi

install_apt_packages() {
    local missing=()
    local package
    for package in "$@"; do
        if ! dpkg-query -W -f='${Status}' "${package}" 2>/dev/null | grep -q 'install ok installed'; then
            missing+=("${package}")
        fi
    done
    if ((${#missing[@]})); then
        run_privileged apt-get update
        run_privileged apt-get install -y --no-install-recommends "${missing[@]}"
    else
        printf '%s\n' 'Required system packages are already installed.'
    fi
}

install_dnf_packages() {
    local missing=()
    local package
    for package in "$@"; do
        rpm -q "${package}" >/dev/null 2>&1 || missing+=("${package}")
    done
    if ((${#missing[@]})); then
        run_privileged dnf install -y "${missing[@]}"
    else
        printf '%s\n' 'Required system packages are already installed.'
    fi
}

if [[ "${install_system}" == true ]]; then
    if command -v apt-get >/dev/null 2>&1; then
        case "${profile}" in
            full)
                install_apt_packages ffmpeg git graphviz libgl1 libglib2.0-0 libsndfile1 libportaudio2 make portaudio19-dev wget
                ;;
            minimal)
                install_apt_packages git libsndfile1 make
                ;;
            edge)
                install_apt_packages ffmpeg libgl1 libglib2.0-0 libsndfile1 libportaudio2 make
                ;;
        esac
    elif command -v dnf >/dev/null 2>&1; then
        case "${profile}" in
            full)
                install_dnf_packages ffmpeg git graphviz make mesa-libGL glib2 libsndfile portaudio-devel wget
                ;;
            minimal)
                install_dnf_packages git libsndfile make
                ;;
            edge)
                install_dnf_packages ffmpeg make mesa-libGL glib2 libsndfile portaudio
                ;;
        esac
    else
        printf '%s\n' \
            'Warning: OS package installation is supported only on apt- and dnf-based systems; continuing.' >&2
    fi
fi

if [[ -x "${venv_path}/bin/python" ]]; then
    venv_version="$("${venv_path}/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    if [[ "${venv_version}" != "3.11" ]]; then
        printf 'Existing environment %s uses Python %s; select a different --venv path.\n' \
            "${venv_path}" "${venv_version}" >&2
        exit 1
    fi
    printf 'Reusing existing Python 3.11 environment: %s\n' "${venv_path}"
else
    run "${python_bin}" -m venv "${venv_path}"
fi

venv_python="${venv_path}/bin/python"
run "${venv_python}" -m pip install --upgrade pip==25.3 setuptools==80.9.0 wheel==0.48.0

case "${profile}" in
    full)
        if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
            printf '%s\n' 'The full CUDA profile requires Linux x86_64.' >&2
            exit 1
        fi
        run "${venv_python}" -m pip install -r "${repo_root}/requirements.lock"
        run "${venv_python}" -m pip install -r "${repo_root}/requirements-gpu.txt"
        ;;
    minimal)
        run "${venv_python}" -m pip install -r "${repo_root}/requirements-minimal.txt"
        ;;
    edge)
        run "${venv_python}" -m pip install -r "${repo_root}/requirements-edge.txt"
        ;;
esac

if [[ ! -e "${repo_root}/config.yaml" ]]; then
    run cp "${repo_root}/config.example.yaml" "${repo_root}/config.yaml"
    printf 'Created %s; adjust dataset paths if needed.\n' "${repo_root}/config.yaml"
fi

if [[ "${dry_run}" == false ]]; then
    printf '%s\n' "${profile}" > "${venv_path}/.navir-profile"
    "${venv_python}" -m pip check
fi

if [[ "${profile}" == full ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        if [[ "${dry_run}" == false ]]; then
            "${venv_python}" -c \
                'import tensorflow as tf; print("TensorFlow GPUs:", tf.config.list_physical_devices("GPU"))'
        fi
    else
        printf '%s\n' \
            'Warning: CUDA wheels are installed, but nvidia-smi is unavailable. Install a compatible NVIDIA driver to use the GPU.' >&2
    fi
fi

printf 'Installed profile: %s\n' "${profile}"
printf 'Environment ready. Activate it with: source %s/bin/activate\n' "${venv_path}"
