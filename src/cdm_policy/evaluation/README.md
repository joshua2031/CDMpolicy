# LIBERO evaluation

`PI05InferencePolicy` constructs no SmolVLA model. It uses official processing,
one immutable condition cache, deterministic seeded `[B,50,32]` noise, configured
PI0.5 Euler steps, official postprocessing, and returns `[B,50,7]`.

SmolVLA `sampler_mode: official` rejects overrides and checks the checkpoint
default is 10 steps; `sampler_mode: override` requires an explicit ablation
label. CDM checkpoints (`cdmpolicy.training/v1` or `cdmpolicy.inference/v1`)
are loaded by replaying the checkpoint's `cdm.student_fine_tuning`, promoting
the trainable set to FP32, and applying the selected `weights` (`ema` default,
`raw`) delta; `num_steps` defaults to the checkpoint's `cdm.inference.num_steps`
and any override is recorded. Inference is deterministic Euler on the shifted
uniform grid from seeded Gaussian noise.

The environment loop uses `policy.device`, plans a 50-step chunk, executes
`horizons.execution` actions, and replans synchronously; it records immutable
locator/revisions, step count, coordinate contract, and seed rule. The
reportable suite horizons are fixed to Spatial/Object/Goal/Long
`280/280/300/520`. Simulator RNG seed and fixed-init-state index are explicit;
evaluation trial `k` uses init state `k % 50`. Comparisons fail unless every arm
has identical `(suite,task_id,reset_seed)` keys, then report paired
overall/suite/task results.

LIBERO-Plus runs in the separate `cdmpolicy-libero-plus` environment because
its fork replaces vanilla LIBERO. The evaluator verifies the classification
mapping and exact 10,030-task counts, creates only one task environment at a
time, appends each completed episode to `episodes.jsonl`, and supports exact
`--resume`. The baseline wrapper selects official SmolVLA-10, explicit
SmolVLA-4/1 ablations, or official 10-step PI0.5 under the same contract.
