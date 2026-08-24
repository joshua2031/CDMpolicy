#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"

usage() {
  echo "Usage: $0 {smolvla10|smolvla4|smolvla1|pi05|all} [LIBERO-Plus options]"
  echo
  echo "Examples:"
  echo "  $0 smolvla10 --devices cuda:2 cuda:3 --sample-per-category 10"
  echo "  $0 pi05 --devices cuda:4 cuda:5 --output artifacts/evaluation/pi05_plus"
  echo "  $0 all --devices cuda:2 cuda:3 --resume"
  echo
  echo "The 'all' selector uses each config's independent default output directory."
}

if [[ $# -eq 0 || "${1}" == "-h" || "${1}" == "--help" ]]; then
  usage
  exit 0
fi

selector="$1"
shift

smolvla10_config="configs/evaluation/libero_plus_smolvla_official10.yaml"
smolvla4_config="configs/evaluation/libero_plus_smolvla_4step_ablation.yaml"
smolvla1_config="configs/evaluation/libero_plus_smolvla_1step_ablation.yaml"
pi05_config="configs/evaluation/libero_plus_pi05_official.yaml"

plus_python="$(cdm_libero_plus_python)"

run_config() {
  local config="$1"
  shift
  # A global LD_LIBRARY_PATH lets Mesa libEGL shadow NVIDIA EGL; Wand is preloaded narrowly instead.
  env -u LD_LIBRARY_PATH "${plus_python}" -m cdm_policy.cli evaluate libero-plus \
    --config "${config}" \
    "$@"
}

case "${selector}" in
  smolvla10)
    run_config "${smolvla10_config}" "$@"
    ;;
  smolvla4)
    run_config "${smolvla4_config}" "$@"
    ;;
  smolvla1)
    run_config "${smolvla1_config}" "$@"
    ;;
  pi05)
    run_config "${pi05_config}" "$@"
    ;;
  all)
    for argument in "$@"; do
      if [[ "${argument}" == "--output" || "${argument}" == --output=* ]]; then
        echo "error: 'all' cannot share --output; use the four independent default output directories" >&2
        exit 2
      fi
    done
    run_config "${smolvla10_config}" "$@"
    run_config "${smolvla4_config}" "$@"
    run_config "${smolvla1_config}" "$@"
    run_config "${pi05_config}" "$@"
    ;;
  *)
    echo "error: unknown baseline '${selector}'" >&2
    usage >&2
    exit 2
    ;;
esac
