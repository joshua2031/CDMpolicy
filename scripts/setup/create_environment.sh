#!/usr/bin/env bash
# Build the project environment in <repo>/.venv with uv. No Conda, no global installs.
#
#   bash scripts/setup/create_environment.sh
#
# Already have an environment you want to use instead? Skip this script entirely and run every
# other wrapper with CDM_PYTHON=/path/to/python. Only the pins in environment/constraints.txt
# matter, not how they got installed.
set -euo pipefail
# This is the bootstrap, so it cannot source scripts/_env.sh: that file resolves an interpreter
# which does not exist yet. It repeats only the three settings the other wrappers share.
CDM_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${CDM_PROJECT_ROOT}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export HF_HOME="${HF_HOME:-${CDM_PROJECT_ROOT}/.cache/huggingface}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${CDM_PROJECT_ROOT}/.cache/lerobot}"

CDM_CUDA_INDEX_URL="${CDM_CUDA_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
CDM_VENV="${CDM_VENV:-${CDM_PROJECT_ROOT}/.venv}"

# System libraries LeRobot's LIBERO extra needs at import time. Checked, never installed for you:
# the command differs per image and this script must not need root.
ldconfig_binary=""
for candidate in ldconfig /sbin/ldconfig /usr/sbin/ldconfig; do
  command -v "${candidate}" >/dev/null 2>&1 && { ldconfig_binary="${candidate}"; break; }
done
if [[ -z "${ldconfig_binary}" ]]; then
  echo "note: ldconfig is unavailable, skipping the system library check" >&2
else
  cached="$("${ldconfig_binary}" -p 2>/dev/null || true)"
  missing=()
  for library in libEGL.so.1 libGL.so.1 libglib-2.0.so.0; do
    grep -q "${library}" <<<"${cached}" || missing+=("${library}")
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    echo "missing system libraries: ${missing[*]}" >&2
    echo "  Debian/Ubuntu:  apt-get install -y libegl1 libgl1 libglib2.0-0 libosmesa6 ffmpeg" >&2
    echo "  (training alone does not need these; they are for the LIBERO simulator)" >&2
    exit 1
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "==> installing uv into ${HOME}/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
command -v uv >/dev/null 2>&1 || { echo "uv is still not on PATH" >&2; exit 1; }

# uv fetches its own CPython, so the image's Python version is irrelevant.
uv venv --python 3.12 "${CDM_VENV}"
export VIRTUAL_ENV="${CDM_VENV}"

echo "==> torch from ${CDM_CUDA_INDEX_URL}"
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url "${CDM_CUDA_INDEX_URL}"

echo "==> lerobot 0.6.1 and the project"
uv pip install "lerobot[training,pi,smolvla,libero,evaluation]==0.6.1" \
  -c "${CDM_PROJECT_ROOT}/environment/constraints.txt"
uv pip install -e "${CDM_PROJECT_ROOT}[test]"

"${CDM_VENV}/bin/python" "${CDM_PROJECT_ROOT}/scripts/setup/verify_environment.py" \
  --config "${1:-configs/methods/cdm.yaml}"
