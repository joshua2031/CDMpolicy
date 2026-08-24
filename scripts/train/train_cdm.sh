#!/usr/bin/env bash
# Train CDM. Pass a configuration as the first argument to use one other than the default:
#
#   bash scripts/train/train_cdm.sh
#   bash scripts/train/train_cdm.sh configs/methods/cdm_low_variance.yaml
#   bash scripts/train/train_cdm.sh configs/methods/cdm_low_variance.yaml --resume artifacts/...
#
# The configuration is resolved once and handed to both the preflight and the trainer. Hardcoding it
# for the preflight while letting the trainer take an overriding --config meant the checks ran
# against a file the run never used: a job could clear a preflight sized for one device split, one
# precision and one batch, then train under another.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"

config="configs/methods/cdm.yaml"
if [[ $# -gt 0 && "${1}" != --* ]]; then config="${1}"; shift; fi
[[ -f "${config}" ]] || { echo "no such configuration: ${config}" >&2; exit 1; }

bash scripts/preflight/preflight_cdm.sh "${config}"
"${CDM_PYTHON}" -m cdm_policy.cli train cdm --config "${config}" "$@"
