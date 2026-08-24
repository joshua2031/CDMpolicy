# Configuration reference

All assets require immutable 40-character Hub revisions and LeRobot `0.6.1`.
Every section is a whitelist: unknown fields, removed fields from other
distillation codebases (`guidance_scale`, `cfg`, `gan_weight`, `discriminator`,
`data_weight`, `student_rollout_replay`, `discrete_outer_steps`, `vsd_*`,
`student_time_shift_gamma`, ...), and invalid values fail before model loading
with a message that names the field and the reason.

`configs/methods/cdm.yaml` is the single training config. Its `cdm:` section:

- `student_fine_tuning`: `expert_only` (default); `head_only`/`lora` are allowed
  only when `classification` contains "ablation"; `full` is rejected because the
  SmolVLA VLM prefix is cached without gradient.
- `fake_score_variant: pi05_clone`, `fake_score_master_dtype: float32|bfloat16`,
  `fake_score_device` must equal `teacher_device` (shared prefix cache).
- `fake_updates_per_generator` (TTUR, paper 2), `generator_learning_rate`,
  `fake_score_learning_rate`.
- `schedule: {kind: dynamic|fixed, max_steps: N_max, inner_minimum_time,
  inner_maximum_time, time_shift_gamma}`; `fixed` requires an ablation label.
- `time_sampling: {minimum_time, maximum_time}` for `tau`, `tau_hat`, `t'`, and
  `tau_psi` (`0 < min < max < 1`).
- `losses: {dm_weight, cdm_weight, normalizer_floor, normalizer_epsilon}`; a
  zero weight requires an ablation label, both zero is rejected.
- `ema: {enabled, decay}` and `inference: {num_steps}` (default evaluation steps).
- `resource_estimate` is free-form documentation.

`training` adds `lr_schedule: constant|cosine` to the shared trainer fields
(`betas`, `warmup_steps`, `minimum_lr_scale`, intervals, ...). Per-phase
learning rates live under `cdm`, so `training.learning_rate` is unused.

Evaluation configs distinguish `pi05` (`num_steps`), SmolVLA `official`
(no step overrides) / `override` (ablation label required), and `cdm`
(`checkpoint`, `checkpoint_sha256`, optional `num_steps`, `weights: ema|raw`).
`evaluation.save_rollouts` was removed: this repository stores no replan
records. `libero_plus_*.yaml` keep the 10,030-task contract of the four
robustness suites.

Checkpoint hashes may be `auto`: the exact file SHA-256 is computed, validated,
inserted into the in-memory config, and written to the run's resolved YAML.
`preflight.minimum_total_memory_gib` is a per-device hard floor; a failed
preflight never substitutes a lighter model.
