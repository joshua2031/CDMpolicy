#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"
config="configs/evaluation/cdm.yaml"
if [[ $# -gt 0 && "${1}" != --* ]]; then config="${1}"; shift; fi
"${CDM_PYTHON}" -m cdm_policy.cli evaluate libero --config "$config" "$@"
