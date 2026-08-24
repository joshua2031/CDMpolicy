# Experiment protocol

1. Build the immutable episode manifest and run PI0.5 fixed-noise parity.
2. Run the CDM preflight.
3. Train CDM (`scripts/train/train_cdm.sh`), monitoring `metrics.jsonl` and the
   fixed probe; resume from `checkpoints/latest.pt` after interruptions.
4. Evaluate PI0.5 official and SmolVLA official-10 before trained arms, then the
   CDM student at 4 steps (EMA) and at 1 step as an explicit override; optional
   `--weights raw` and 2/10-step arms are additional labeled runs.
5. Run the paired comparison over identical `(suite, task_id, reset_seed)` grids.
6. Optionally run LIBERO-Plus in the cloned environment.

Main evaluation is all 40 tasks; use multiple training seeds for training
variance and paired reset seeds for within-checkpoint comparisons. No
validation/test oversampling is allowed.

Minimal validation command:

```bash
.venv/bin/pytest -q -m 'not integration'
```

Opt-in real integration commands load pinned checkpoints and one real batch:

```bash
CDM_RUN_INTEGRATION=1 .venv/bin/pytest -q -m integration
bash scripts/data/query_pi05_teacher.sh --output artifacts/pi05_flow_parity
```

Do not use these commands as performance experiments. Full training and
evaluation are launched only by the explicit scripts in the root README.
