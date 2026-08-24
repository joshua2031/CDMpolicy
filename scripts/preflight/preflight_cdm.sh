#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"
config="${1:-configs/methods/cdm.yaml}"
"${CDM_PYTHON}" scripts/setup/verify_environment.py --config "${config}"
"${CDM_PYTHON}" -m cdm_policy.training.preflight --config "${config}"
