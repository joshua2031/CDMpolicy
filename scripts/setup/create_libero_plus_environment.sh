#!/usr/bin/env bash
# Build the second environment, in <repo>/.venv-libero-plus, for the LIBERO-Plus robustness suite.
#
# It exists only because the LIBERO-Plus fork exports the same `libero` import package as the
# standard distribution, so the two cannot share one interpreter. Everything else matches the
# project environment. Set CDM_LIBERO_PLUS_PYTHON to reuse an interpreter you built yourself.
set -euo pipefail
CDM_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${CDM_PROJECT_ROOT}"

CDM_LIBERO_PLUS_COMMIT="${CDM_LIBERO_PLUS_COMMIT:-4976dc30028e805ff8094b55501d532c48fec182}"
CDM_LIBERO_PLUS_ROOT="${CDM_PROJECT_ROOT}/.deps/LIBERO-plus"
CDM_CUDA_INDEX_URL="${CDM_CUDA_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
CDM_PLUS_VENV="${CDM_PLUS_VENV:-${CDM_PROJECT_ROOT}/.venv-libero-plus}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export HF_HOME="${HF_HOME:-${CDM_PROJECT_ROOT}/.cache/huggingface}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${CDM_PROJECT_ROOT}/.cache/lerobot}"

# System tools this script and the fork's renderer need. Checked, never installed for you.
missing=()
command -v unzip >/dev/null 2>&1 || missing+=("unzip")
command -v git >/dev/null 2>&1 || missing+=("git")
if [[ ${#missing[@]} -gt 0 ]]; then
  echo "missing system tools: ${missing[*]}" >&2
  echo "  Debian/Ubuntu:  apt-get install -y unzip git libmagickwand-dev fontconfig" >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi
command -v uv >/dev/null 2>&1 || {
  echo "uv is not installed; run scripts/setup/create_environment.sh first" >&2
  exit 1
}

mkdir -p "${CDM_PROJECT_ROOT}/.deps"
if [[ ! -d "${CDM_LIBERO_PLUS_ROOT}/.git" ]]; then
  git clone https://github.com/sylvestf/LIBERO-plus.git "${CDM_LIBERO_PLUS_ROOT}"
fi
if [[ "$(git -C "${CDM_LIBERO_PLUS_ROOT}" rev-parse HEAD)" != "${CDM_LIBERO_PLUS_COMMIT}" ]]; then
  git -C "${CDM_LIBERO_PLUS_ROOT}" fetch origin "${CDM_LIBERO_PLUS_COMMIT}"
  git -C "${CDM_LIBERO_PLUS_ROOT}" checkout --detach "${CDM_LIBERO_PLUS_COMMIT}"
fi

uv venv --python 3.12 "${CDM_PLUS_VENV}"
export VIRTUAL_ENV="${CDM_PLUS_VENV}"
CDM_PLUS_PYTHON="${CDM_PLUS_VENV}/bin/python"

uv pip install torch==2.11.0 torchvision==0.26.0 --index-url "${CDM_CUDA_INDEX_URL}"
uv pip install "lerobot[training,pi,smolvla,libero,evaluation]==0.6.1" \
  -c "${CDM_PROJECT_ROOT}/environment/constraints.txt"
uv pip install -r "${CDM_LIBERO_PLUS_ROOT}/extra_requirements.txt"
uv pip install "gym==0.26.2"
uv pip install -e "${CDM_PROJECT_ROOT}[test]"

# LeRobot's `libero` extra installs the hf-libero distribution, which exports the same `libero`
# import package as LIBERO-Plus. Install project dependencies first, remove both possible
# providers, and install LIBERO-Plus last so Python cannot resolve the standard package ahead of
# the editable fork.
uv pip uninstall hf-libero libero || true
uv pip install --no-deps -e "${CDM_LIBERO_PLUS_ROOT}"

# The fork's fog corruption calls np.empty(..., dtype=np.float_), an alias NumPy 2.0 removed. Only
# the Sensor Noise category reaches that line, so an unpatched checkout runs for tens of minutes
# before dying partway through an evaluation. Rewrite it in place rather than pinning NumPy below 2,
# which would drag the whole simulator stack backwards.
CDM_FOG_SOURCE="${CDM_LIBERO_PLUS_ROOT}/libero/libero/envs/env_wrapper.py"
if grep -q "dtype=np\.float_" "${CDM_FOG_SOURCE}"; then
  sed -i.bak "s/dtype=np\.float_/dtype=np.float64/g" "${CDM_FOG_SOURCE}"
  rm -f "${CDM_FOG_SOURCE}.bak"
  echo "patched np.float_ -> np.float64 in $(basename "${CDM_FOG_SOURCE}")"
fi

# LIBERO-Plus's setup.py searches for packages one directory too high and its editable wheel
# therefore contains no import mapping. Keep the repository root on sys.path so the outer `libero`
# namespace and the inner `libero.libero` package resolve exactly as the fork expects.
"${CDM_PLUS_PYTHON}" -c \
  'import site,sys; from pathlib import Path; Path(site.getsitepackages()[0], "libero_plus_repo.pth").write_text(str(Path(sys.argv[1]).resolve()) + "\n", encoding="utf-8")' \
  "${CDM_LIBERO_PLUS_ROOT}"

CDM_ASSET_ROOT="${CDM_LIBERO_PLUS_ROOT}/libero/libero/assets"
CDM_EMBEDDED_ASSET_ROOT="${CDM_LIBERO_PLUS_ROOT}/libero/libero/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets"
if [[ ! -d "${CDM_ASSET_ROOT}/textures" ]]; then
  # Older runs extracted the archive verbatim. Its entries carry a long build-machine prefix, so
  # recover that already-downloaded tree before downloading or extracting anything again.
  if [[ -d "${CDM_EMBEDDED_ASSET_ROOT}/textures" ]]; then
    if [[ -e "${CDM_ASSET_ROOT}" ]]; then
      echo "Refusing to replace incomplete LIBERO-Plus assets at ${CDM_ASSET_ROOT}" >&2
      exit 1
    fi
    mv -- "${CDM_EMBEDDED_ASSET_ROOT}" "${CDM_ASSET_ROOT}"
  else
    CDM_ASSET_ZIP="$("${CDM_PLUS_PYTHON}" -c \
      'from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id="Sylvest/LIBERO-plus", filename="assets.zip", repo_type="dataset"))' \
      | tail -n 1)"
    CDM_ASSET_STAGING="$(mktemp -d "${CDM_PROJECT_ROOT}/.deps/libero-plus-assets.XXXXXX")"
    trap 'rm -rf -- "${CDM_ASSET_STAGING}"' EXIT
    unzip -q -o "${CDM_ASSET_ZIP}" -d "${CDM_ASSET_STAGING}"
    CDM_STAGED_ASSET_ROOT="$(find "${CDM_ASSET_STAGING}" -type d -path '*/LIBERO-plus-0/assets' -print -quit)"
    if [[ -z "${CDM_STAGED_ASSET_ROOT}" || ! -d "${CDM_STAGED_ASSET_ROOT}/textures" ]]; then
      echo "Downloaded LIBERO-Plus archive does not contain the expected assets tree" >&2
      exit 1
    fi
    if [[ -e "${CDM_ASSET_ROOT}" ]]; then
      echo "Refusing to replace incomplete LIBERO-Plus assets at ${CDM_ASSET_ROOT}" >&2
      exit 1
    fi
    mv -- "${CDM_STAGED_ASSET_ROOT}" "${CDM_ASSET_ROOT}"
    rm -rf -- "${CDM_ASSET_STAGING}"
    trap - EXIT
  fi
fi

# LIBERO writes ~/.libero/config.yaml on first import and PROMPTS for a custom dataset path when
# it is missing, which makes any non-interactive run (nohup, CI, a remote shell) die on EOFError.
# Answering "N" once creates the default configuration; later imports are silent.
if [[ ! -f "${HOME}/.libero/config.yaml" ]]; then
  echo "N" | env -u LD_LIBRARY_PATH "${CDM_PLUS_PYTHON}" -c "import libero.libero" >/dev/null 2>&1 || true
fi
if [[ ! -f "${HOME}/.libero/config.yaml" ]]; then
  echo "LIBERO did not write ${HOME}/.libero/config.yaml; run 'python -c \"import libero.libero\"' once by hand" >&2
  exit 1
fi

env -u LD_LIBRARY_PATH "${CDM_PLUS_PYTHON}" "${CDM_PROJECT_ROOT}/scripts/setup/verify_libero_plus.py"
