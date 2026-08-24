# Tests

Fast tests run on a CPU without LeRobot installed (tests that need the pinned
LeRobot package skip themselves) and cover: the dynamic continuous schedule and
gradient-free Euler backward simulation, the target-shifted DM kernel and its
closed-form gradient, off-trajectory extrapolation, the fake-score regression,
FP32 master promotion, EMA warmup/update/round trip, the CDM program phases and
gradient ownership, the fixed-seed validation probe, config whitelists and
removed fields, the CLI tree and override rules, the CDM policy loader (EMA/raw
deltas, step overrides, SHA-256 `auto`), the plain-Euler inference sampler,
exact checkpoint resume, and the repository structure. Fakes are small private
modules under `tests/_toys.py`; no synthetic result is presented as research.

`test_real_integration.py` is separately marked and skipped unless
`CDM_RUN_INTEGRATION=1`, CUDA (two devices for the default layout), an expert
manifest, and cached/authenticated Hub assets are present. It runs the real
PI0.5 parity check, one real fake+generator CDM update, and an inference
checkpoint round trip.

```bash
.venv/bin/python -m pytest -q -m 'not integration'      # Mac/CPU
.venv/bin/pytest -q -m 'not integration'   # GPU server
CDM_RUN_INTEGRATION=1 .venv/bin/pytest -q -m integration
```
