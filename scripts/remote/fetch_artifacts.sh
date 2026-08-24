#!/usr/bin/env bash
# Pull training artifacts down from a remote training machine (for example a rented vast.ai box).
#
#   CDM_REMOTE=root@ssh5.vast.ai CDM_REMOTE_PORT=12345 \
#   CDM_REMOTE_ROOT=/workspace/CDMpolicy CDM_REMOTE_SSH_KEY=~/.ssh/vastai_key \
#     bash scripts/remote/fetch_artifacts.sh [--metrics|--generator|--exported|--full] [--dry-run]
#
# Modes (repeatable; default: --metrics --exported):
#   --metrics    resolved_config.yaml, provenance.json, metrics.jsonl, training_progress.png (kilobytes)
#   --generator  inference_checkpoints/  (~0.8 GiB per checkpoint, one every inference_checkpoint_interval)
#   --exported   exported/               (generator + fake score written by scripts/remote/export_weights.py)
#   --full       checkpoints/latest.pt and final.pt (~10 GiB each; resume state, not needed to evaluate)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${CDM_REMOTE:?set CDM_REMOTE to user@host of the training machine}"
: "${CDM_REMOTE_ROOT:?set CDM_REMOTE_ROOT to the repository path on the training machine}"
remote_port="${CDM_REMOTE_PORT:-22}"
run_directory="${CDM_RUN_DIRECTORY:-artifacts/training/cdm}"

ssh_command=(ssh -p "${remote_port}")
if [[ -n "${CDM_REMOTE_SSH_KEY:-}" ]]; then ssh_command+=(-i "${CDM_REMOTE_SSH_KEY}"); fi

modes=()
dry_run=()
for argument in "$@"; do
  case "${argument}" in
    --metrics|--generator|--exported|--full) modes+=("${argument#--}") ;;
    --dry-run) dry_run=(--dry-run) ;;
    *) echo "unknown argument: ${argument}" >&2; exit 2 ;;
  esac
done
if [[ ${#modes[@]} -eq 0 ]]; then modes=(metrics exported); fi

source_root="${CDM_REMOTE}:${CDM_REMOTE_ROOT}/${run_directory}"
mkdir -p "${run_directory}"

pull() {
  echo "==> ${1}"
  rsync -az --partial --progress "${dry_run[@]}" -e "${ssh_command[*]}" "$@"
}

for mode in "${modes[@]}"; do
  case "${mode}" in
    metrics)
      pull "${source_root}/./resolved_config.yaml" "${source_root}/./provenance.json" \
           "${source_root}/./metrics.jsonl" "${run_directory}/" || true
      pull "${source_root}/./training_progress.png" "${run_directory}/" || true
      ;;
    generator) pull "${source_root}/inference_checkpoints/" "${run_directory}/inference_checkpoints/" ;;
    exported)  pull "${source_root}/exported/" "${run_directory}/exported/" ;;
    full)
      echo "warning: full resume checkpoints are ~10 GiB each and are not required to evaluate" >&2
      pull "${source_root}/checkpoints/latest.pt" "${source_root}/checkpoints/final.pt" \
           "${run_directory}/checkpoints/" || true
      ;;
  esac
done

echo "fetched ${modes[*]} into ${run_directory}"
