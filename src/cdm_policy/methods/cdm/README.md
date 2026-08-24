# CDM

`schedule.py` samples the dynamic continuous schedule (`N~U{1,N_max}`, `t_1=1`,
inner anchors `U(inner_min,inner_max)` sorted descending, optional rational
shift) or the fixed shifted grid, plus per-sample anchor indices.
`simulation.py` runs gradient-free Euler on the student velocity through every
anchor and returns `[N,B,50,32]` states/velocities. `losses.py` holds the
target-shifted distribution-matching kernel, the off-trajectory extrapolation
`x_{t'}=x_{t_i}+(t'-t_i)v_{t_i}`, and the fake-score regression, all masked to
valid executable coordinates. `fake_scores.py` is the PI0.5-suffix clone that
shares the teacher's immutable prefix cache. `ema.py` keeps FP32 shadows of the
trainable student delta. `precision.py` promotes trainable parameters to FP32
masters. `program.py` is the `CDMProgram`.

Phase schedule is `("fake",) * fake_updates_per_generator + ("generator",)`.
Each phase preprocesses the batch with both official processors, obtains one
SmolVLA prefix cache and one PI0.5 prefix cache (shared by real teacher and fake
score), and runs its own gradient-free backward simulation.

`conditions.py` is why "obtains" is not "encodes". The trainer fetches
`gradient_accumulation` microbatches once per global step and replays that same
list through every phase, so without help each frozen prefix is encoded once per
phase. `PhaseConditionCache` keeps one condition per `(kind, microbatch_index)`
for the duration of a global step, which turns `phases x accumulation` prefix
forwards into `accumulation` of them; with the default layout that is 12 to 4 for
each of the two backbones. The reuse is the operation the simulation already
performs -- a condition is queried `N ~ U{1,N_max}` times per `loss()` and
`denoise_step` restores the KV cache with `crop(prefix_len)` -- so it changes no
result. Safety is enforced rather than assumed: the cache is armed only by
`begin_microbatch`, dropped when the global step advances or the program moves
device, disarmed for the validation probe, and every hit is checked against a
fingerprint of the batch rows. `cdm.condition_cache.enabled: false` restores
per-phase encoding. The counters accumulate over a global step and are published
once, from the last phase, as `train/generator/condition_cache/step_hits`,
`step_misses`, `step_hit_rate`, `resident_entries`, and `resident_megabytes`;
reported per phase they would be sampled while the cache is still cold. The generator loss
is `dm_weight*L_DM + cdm_weight*L_CDM` on clean predictions mapped through the
differentiable 7→32 bridge to PI0.5 coordinates; the fake loss regresses the
clone's velocity onto `eps - x_0` for the re-noised anchor prediction. The CA
term, GAN, SFT/data loss, and replay are absent by design.

Gradients: the student receives gradients only through its clean predictions
(teacher and fake score outputs are detached); the fake score receives gradients
only in fake phases; the teacher is frozen and checked. Randomness: schedule,
simulation noise, anchors, and all re-noising times come from the global RNG
(the validation probe forks and seeds it). Checkpoints: full state includes the
student, bridge buffers, fake clone, and EMA buffers; inference checkpoints
store the raw delta under `program` and the EMA delta under
`auxiliary.student_ema`. Provenance records the objective, precision report,
sampler identity, conditioning statement, and reference deviations.
