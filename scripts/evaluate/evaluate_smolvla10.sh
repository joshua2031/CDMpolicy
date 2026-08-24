#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"
"${CDM_PYTHON}" -m cdm_policy.cli evaluate libero \
  --config configs/evaluation/smolvla_official10.yaml "$@"
