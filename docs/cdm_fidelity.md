# CDM fidelity and operations

## Theory implemented here

With `t=1` Gaussian noise and `t=0` the clean action chunk:

```text
x_t = (1-t) x_0 + t epsilon,   v = epsilon - x_0,   D(x_t, t) = x_t - t v
```

Paper Algorithm 1 (Appendix F) maps onto the program as follows.

| Algorithm 1 | CDMpolicy |
|---|---|
| prompt `c ~ C`; `N ~ U{1, N_max}`; `1 = t_1 > ... > t_N > 0` | expert observation batch; `schedule.max_steps`; inner anchors `U(inner_min, inner_max)` sorted (`methods/cdm/schedule.py`) |
| `x_{t_1} ~ N(0, I)`; run `theta` for `N` Euler steps | `simulate_backward_euler` on `student.velocity`, gradient-free (`methods/cdm/simulation.py`) |
| anchor `i ~ U{1..N}` | per-sample `sample_anchor_indices`, shared by DM and CDM |
| fake update on `z = (1-tau_psi) sg[x̂_0^(i)] + tau_psi eps` | `_fake_loss`: anchor clean prediction from the rollout → bridge → `fake_score_velocity_loss`; `fake_updates_per_generator` phases per generator update |
| CA loss | omitted: `alpha = 0`, no unconditional PI0.5 forward, no code path |
| DM loss (eq. 4) | `_distribution_matching_term(label="dm")` on `D_theta(x_{t_i}, t_i)` with the target-shifted kernel and `normalizer_floor` |
| `t' ~ U`, `x_{t'} = x_{t_i} + (t' - t_i) v_theta(x_{t_i}, t_i)`, CDM loss (eq. 9) | `off_trajectory_point` with the rollout velocity, fresh student forward, `_distribution_matching_term(label="cdm")` |
| `theta <- theta - eta grad(L_CA + L_DM + L_CDM)` | one backward of `dm_weight L_DM + cdm_weight L_CDM`, AdamW `1e-5`, betas `(0.9, 0.999)`, wd `1e-4`, clip 1.0, warmup 100 then constant |

Reference-code details that are reproduced: the per-sample normalizer
`1/clamp(mean|D_real - sg[x]| + 1e-8, 0.1)`, the `mse` target-shift form, time
samples independent of the anchor, the student EMA with decay
`min((1+s)/(10+s), 0.999)`, two fake updates per student update, and the
four-step inference grid `[1, .75, .5, .25]`.

## Deviations from the reference (all deliberate, recorded in provenance)

- The CA term is disabled (user decision): PI0.5 has no natural unconditional
  branch, so `s_real^cond - s_fake^cond` replaces `s_real^CFG - s_fake^cond`.
- The reference clamps `U(0,1)` to `[0.02, 0.98]`; this repository samples the
  continuous open interval `(minimum_time, maximum_time)`.
- The reference merges student weights into the fake teacher with an EMA after
  every fake update; the PI0.5 clone and SmolVLA are different architectures, so
  no merge exists.
- The reference anchors are implicitly SD3-shifted (`shift=3`); the VLA models
  use unshifted uniform grids, so `schedule.time_shift_gamma: 1.0`.
- Each engine phase runs its own gradient-free simulation (TTUR phases share a
  microbatch but not a rollout), whereas the reference reuses one rollout per
  batch.
- Trainable parameters use FP32 masters; the reference trains BF16 masters.
- The reference draws one anchor schedule `N ~ U{1, N_max}` per batch. Gradient
  accumulation draws one per microbatch, so a global step averages
  `gradient_accumulation` draws instead of one. This leaves the objective
  unchanged and only lowers the variance the reference accepts. The shipped
  `batch_size: 16, gradient_accumulation: 2` therefore sits closer to the
  reference than a smaller microbatch would; `gradient_accumulation: 1` would
  match it exactly but does not fit in 24 GiB (measured: batch 32 with
  accumulation 1 exhausts the teacher device).
- Conditioning states come from the expert dataset only; no student replay.

## Performance measures that change no result

These two are pure throughput work. Both are configurable, both are recorded in
provenance, and both leave the objective, the schedule, and the gradients exactly
as specified above.

- `cdm.condition_cache.enabled` reuses one frozen SmolVLA prefix and one frozen
  PI0.5 prefix per microbatch across the phases of a single global step, instead
  of re-encoding them in each phase. The trainer replays the identical microbatch
  list through every phase, and a condition is already queried many times inside
  one `loss()`, so this is repetition of an existing operation rather than a new
  one. Prefix forwards fall from `phases x accumulation` to `accumulation`, which
  is 12 to 4 per backbone at the default layout. Hits are verified against a
  fingerprint of the batch rows, so a mismatched condition raises.
- `cdm.drop_empty_cameras` removes `observation.images.empty_camera_0` from the
  PI0.5 teacher's declared visual inputs. LIBERO never supplies that feature, so
  LeRobot synthesises an all `-1` image with an all-zero pad mask on every
  forward: SigLIP encodes it and its tokens occupy the KV cache, but attention
  discards them. Removal is numerically neutral because prefix positions come
  from `cumsum(prefix_pad_masks)` and the suffix offset from
  `sum(prefix_pad_masks)`, so no surviving token moves and no surviving token
  ever attended to the placeholder. It removes one of three vision-tower forwards
  and roughly a third of the prefix sequence. Only the floating-point reduction
  order over a shorter key sequence differs; the gated integration test asserts a
  maximum velocity deviation below `5e-3`, the same envelope as the PI0.5 flow
  parity check. Evaluation configs carry no `cdm` section, so the published PI0.5
  baseline keeps the checkpoint's declared inputs exactly as shipped.

## Precision and gradient contract

Public flow coordinates, corruptions, clean predictions, DM normalization, and
the EMA are FP32. The PI0.5 teacher and the clone compute at the prefix-cache
precision (BF16) with FP32 action/time projections; the clone's master weights
are FP32 by default (`cdm.fake_score_master_dtype`). The fake phase backward is
scaled by `2^-8` and unscaled before clipping and AdamW. `validate_phase_gradients`
asserts a frozen teacher, a clean frozen student, a nonzero fake-score gradient
in fake phases, and a nonzero SmolVLA action-expert gradient in generator phases.

## Training and monitoring

`metrics.jsonl` rows carry `train/fake/{loss,velocity_mse,timestep_fake_mse/*,
teacher_fake_velocity_cosine,backward/*}`, `train/generator/{loss,dm/*,cdm/*,
backward/*,generated/*,ema/*,dm_cdm_gradient_cosine}`, per-phase learning rates,
`gradient/*` group norms, `fake_score/parameter_update_ratio` and
`student/parameter_update_ratio` (the live detector for rounded-away updates),
and `validation/fixed_probe/*` every `validation_interval` steps.
`training_progress.png` plots every `/loss` series.

## Evaluation

`cdm-policy evaluate libero --config configs/evaluation/cdm.yaml` evaluates the
EMA delta with the checkpoint's `cdm.inference.num_steps`; `--num-steps` and
`--weights raw` are explicit overrides recorded in the evaluation identity.
`configs/evaluation/libero_main.yaml` is the 50-seed main grid;
`configs/experiments/main.yaml` pairs PI0.5 official, SmolVLA official-10, the
SmolVLA 4/1-step ablations, and the CDM 4-step and 1-step arms.
