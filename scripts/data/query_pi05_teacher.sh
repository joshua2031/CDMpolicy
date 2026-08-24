#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"
"${CDM_PYTHON}" -m cdm_policy.cli teacher validate-pi05-flow \
  --config configs/teacher/pi05_flow_parity.yaml "$@"
