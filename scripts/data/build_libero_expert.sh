#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"
"${CDM_PYTHON}" -m cdm_policy.cli data build-expert --config configs/data/libero.yaml "$@"
