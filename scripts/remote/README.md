# Splitting a training run across machines

These two helpers exist for the case where the CDM trainer runs on a rented
two-GPU box and evaluation runs somewhere else. Nothing here is required for a
single-machine run.

## What each artifact holds

`training.output.directory` (default `artifacts/training/cdm`) accumulates:

| Path | Format | Size | Contents |
| --- | --- | --- | --- |
| `inference_checkpoints/*.pt` | `cdmpolicy.inference/v1` | ~0.8 GiB | trained generator only (student delta, raw and EMA) |
| `checkpoints/*.pt` | `cdmpolicy.training/v1` | ~10 GiB | student, PI0.5-clone fake score, both AdamW states, sampler cursor, RNG |
| `metrics.jsonl`, `resolved_config.yaml`, `provenance.json` | — | kilobytes | run identity and history |

Evaluation reads either checkpoint format, so **the 10 GiB files are only ever
needed to resume training**. The trained fake score, however, appears nowhere
except those 10 GiB files.

## `export_weights.py`

Run it on the training machine to extract the two trained networks:

```bash
.venv/bin/python scripts/remote/export_weights.py \
  artifacts/training/cdm/checkpoints/final.pt
```

It writes `artifacts/training/cdm/exported/generator-step-XXXXXXXX.pt` and
`.../fake_score-step-XXXXXXXX.pt`, refuses to overwrite without `--overwrite`,
and prints a JSON report with exact tensor counts and byte sizes. `--include`
limits it to one of the two networks. The generator export is byte-compatible
with `cdm-policy evaluate libero --checkpoint ...`; the fake-score export is a
plain `PI05CloneFakeScore` state dict under `payload["program"]`.

## `fetch_artifacts.sh`

Run it on the receiving machine:

```bash
CDM_REMOTE=root@ssh5.vast.ai CDM_REMOTE_PORT=12345 \
CDM_REMOTE_ROOT=/workspace/CDMpolicy CDM_REMOTE_SSH_KEY=~/.ssh/vastai_key \
  bash scripts/remote/fetch_artifacts.sh --metrics --exported
```

`--metrics` (kilobytes) and `--exported` are the default pair. `--generator`
pulls every periodic inference checkpoint, and `--full` pulls the resume state
only when explicitly asked. `--dry-run` forwards to `rsync`.

Both sides must sit on the same repository revision: the evaluation loader
compares the checkpoint's `models` block and `dataset.revision` against the
local configuration and fails closed when they differ.
