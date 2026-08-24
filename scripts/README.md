# Executable scripts

`setup/create_environment.sh` creates the fixed vanilla-LIBERO environment;
`setup/create_libero_plus_environment.sh` clones that Conda environment and
replaces only its LIBERO package with the pinned robustness fork.
`data/build_libero_expert.sh` builds the immutable split manifest and
`data/query_pi05_teacher.sh` runs the real PI0.5 parity check.
`preflight/preflight_cdm.sh` verifies the two-GPU memory floors;
`train/train_cdm.sh` runs preflight and then the one concrete CDM trainer.
`evaluate/evaluate_cdm.sh` evaluates a CDM checkpoint (optional first positional
config, then CLI overrides such as `--num-steps 1 --weights raw`);
`evaluate/evaluate_pi05.sh` and `evaluate/evaluate_smolvla10.sh` run the frozen
baselines; `evaluate/evaluate_policy.sh` is the generic `evaluate libero` entry;
`evaluate/evaluate_libero_plus_cdm.sh` and
`evaluate/evaluate_libero_plus_baselines.sh` run LIBERO-Plus in the second
environment; `evaluate/compare_methods.sh` performs paired statistics. Arguments
after the script name are forwarded to the CLI, including `--output` and
`--resume`.

`remote/export_weights.py` splits a full `cdmpolicy.training/v1` checkpoint into
a standalone generator file (a normal `cdmpolicy.inference/v1` payload) and a
standalone fake-score file, so a ~10 GiB resume state never has to leave the
training machine; `remote/fetch_artifacts.sh` pulls the small results down over
`rsync` when training and evaluation run on different hosts.

Every wrapper sources `_env.sh`, which resolves one interpreter and exports headless EGL plus
repo-local Hugging Face/LeRobot caches. The interpreter is `$CDM_PYTHON` if set -- any environment
with the pins installed -- and otherwise `.venv/bin/python` from
`setup/create_environment.sh`. A missing environment fails with the command that builds it; no
wrapper installs anything. The LIBERO-Plus launchers resolve `$CDM_LIBERO_PLUS_PYTHON` or
`.venv-libero-plus/bin/python` instead, because that fork cannot share an interpreter with the
standard `libero` package.
