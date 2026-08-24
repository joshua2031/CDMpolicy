# shellcheck shell=bash
# Shared environment resolution for every CDMpolicy wrapper. Source it, never run it.
#
# Interpreter selection, in order:
#   1. $CDM_PYTHON            -- any interpreter you already have (a Conda env, a container's
#                                system Python, a venv elsewhere). This is the escape hatch: the
#                                project never requires a particular environment manager.
#   2. <repo>/.venv/bin/python -- what scripts/setup/create_environment.sh builds with uv.
# Anything else fails closed with the command that fixes it.
#
# The caches are repo-local so a machine with a small home or root filesystem never fills up, and
# so two checkouts never share downloaded weights by accident. Point HF_HOME at an existing cache
# (or symlink .cache/huggingface) to reuse one.

set -euo pipefail

CDM_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${CDM_PROJECT_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
# The teacher device runs close to its ceiling for a whole training run, so allocator fragmentation
# can turn a configuration that fits into an out-of-memory failure hours in. Expandable segments are
# an allocation strategy only; they change no result.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-${CDM_PROJECT_ROOT}/.cache/huggingface}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${CDM_PROJECT_ROOT}/.cache/lerobot}"

# cdm_resolve_python <variable-name> <fallback-path> <label> <setup-script>
cdm_resolve_python() {
  local variable="${1}" fallback="${2}" label="${3}" hint="${4}"
  local override="${!variable:-}"
  if [[ -n "${override}" ]]; then
    if [[ ! -x "${override}" ]]; then
      echo "${variable} is set to ${override}, which is not an executable interpreter" >&2
      return 1
    fi
    printf '%s\n' "${override}"
    return 0
  fi
  if [[ -x "${fallback}" ]]; then
    printf '%s\n' "${fallback}"
    return 0
  fi
  echo "no ${label} interpreter found at ${fallback}" >&2
  echo "  build it:  bash ${hint}" >&2
  echo "  or reuse an existing one:  ${variable}=/path/to/python bash <this script>" >&2
  return 1
}

CDM_PYTHON="$(
  cdm_resolve_python CDM_PYTHON "${CDM_PROJECT_ROOT}/.venv/bin/python" \
    "project" "scripts/setup/create_environment.sh"
)"
export CDM_PYTHON

# The LIBERO-Plus evaluator needs the robustness fork of `libero`, which cannot coexist with the
# standard package in one interpreter. Wrappers that need it resolve this second one instead.
cdm_libero_plus_python() {
  cdm_resolve_python CDM_LIBERO_PLUS_PYTHON \
    "${CDM_PROJECT_ROOT}/.venv-libero-plus/bin/python" \
    "LIBERO-Plus" "scripts/setup/create_libero_plus_environment.sh"
}
