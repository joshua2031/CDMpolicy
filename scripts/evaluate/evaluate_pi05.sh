#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"
"${CDM_PYTHON}" -m cdm_policy.cli evaluate libero \
  --config configs/evaluation/pi05_official.yaml "$@"
