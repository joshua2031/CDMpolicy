#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"
plus_python="$(cdm_libero_plus_python)"
# A global LD_LIBRARY_PATH lets Mesa libEGL shadow NVIDIA EGL; the evaluator preloads Wand narrowly.
env -u LD_LIBRARY_PATH "${plus_python}" -m cdm_policy.cli evaluate libero-plus \
  --config configs/evaluation/libero_plus_cdm.yaml "$@"
