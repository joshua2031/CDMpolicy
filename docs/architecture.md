# Architecture and mathematical contract

Backends own official processors, model calls, immutable condition caches, and
coordinate conversion. The CDM program owns losses and optimizer phases. The
training engine owns deterministic sampling, accumulation, checkpoints, RNG,
and resume. No production path patches LeRobot.

The large PI0.5/SmolVLA backbones retain checkpoint-native mixed precision for
frozen parameters. Trainable parameters — the SmolVLA action expert plus
action/time projections and the PI0.5-clone suffix — are promoted in place to
FP32 masters at program construction (the clone can be kept in BF16 with
`cdm.fake_score_master_dtype: bfloat16`). Flow coordinates, corruptions, clean
predictions, loss kernels, and the EMA are FP32; the PI0.5 expert computes at
the prefix-cache precision (BF16) under an explicit autocast.

## Coordinates and cache identity

Canonical LIBERO actions are `[B,50,7]`. SmolVLA and PI0.5 internal flow values
are float32 `[B,50,32]`. `ActionCoordinateBridge` unnormalizes the student,
renormalizes for PI0.5, pads dimensions 7–31, and preserves autograd. Scalar
losses mask terminal timesteps and dimensions 7–31.

PI0.5 prefix vision/language computation and KV state are cached once per
observation; storage, shape, dtype, and tensor-version fingerprints detect
mutation. The fake score shares that immutable prefix and deep-copies only the
Gemma action expert plus action/time projections; its parameters are checked
against the teacher at initialization and are the only fake-score optimizer
parameters. The SmolVLA prefix cache holds frozen-VLM keys/values only, so
`expert_only` gradients flow through `velocity` while `encode_condition` is
gradient-free.

Both prefixes are also cached *across phases*. The trainer replays one fetched
microbatch list through `("fake", "fake", "generator")`, so `PhaseConditionCache`
serves one condition per `(backbone, microbatch_index)` for the length of a
global step and drops it when the step advances, when the program changes device,
or when the validation probe runs. That turns `phases x accumulation` prefix
forwards into `accumulation` of them. Nothing about the result changes: a PI0.5
condition is never mutated at all (its `denoise_step` clones the cache and runs
with `use_cache=False`), and a SmolVLA condition is already reused once per
backward-simulation anchor. Every hit is checked against a fingerprint of the
batch rows, so a mismatched condition raises rather than conditioning a loss on
the wrong observations.

`cdm.drop_empty_cameras` removes PI0.5's declared
`observation.images.empty_camera_0`, which LIBERO never supplies and which
LeRobot therefore synthesises as an all `-1` image with an all-zero pad mask on
every forward. Its tokens are excluded from attention but still pass through
SigLIP and still occupy the KV cache. Prefix positions come from
`cumsum(prefix_pad_masks)` and the suffix offset from `sum(prefix_pad_masks)`, so
removing it moves no surviving token.

## Objectives

For each valid coordinate, corruption is `x_t=(1-t)x+t epsilon`; `t=1` is noise.

Dynamic schedule: `N ~ U{1, N_max}`, `t_1 = 1`, inner anchors i.i.d.
`U(inner_min, inner_max)` sorted descending, optional rational shift
`gamma t / ((gamma-1) t + 1)`, shared by the batch; anchor index `i ~ U{0..N-1}`
per sample. Backward simulation is gradient-free Euler on the student velocity:

```text
x_{t_{n+1}} = x_{t_n} + (t_{n+1} - t_n) v_theta(x_{t_n}, t_n)
```

DM kernel (reference `compute_dm_loss`), evaluated on the teacher-coordinate
clean prediction `x` of the student with `D_real`, `D_fake` the real and fake
clean predictions at the re-noised point `z_tau = (1-tau) sg[x] + tau epsilon`:

```text
w      = 1 / clamp(mean_valid|D_real - sg[x]| + eps, min=floor)
target = sg[x] + w (D_real - D_fake)
L      = mean_b mean_valid (x - target)^2          # dL/dx = -(2/(B N_b)) w (D_real - D_fake)
```

`L_DM` applies the kernel to `D_theta(x_{t_i}, t_i)`; `L_CDM` applies it to
`D_theta(x_{t'}, t')` at `x_{t'} = x_{t_i} + (t' - t_i) v_{t_i}` with
`t' ~ U(min, max)` independent of `t_i`. The generator loss is
`dm_weight L_DM + cdm_weight L_CDM`. The CA term is absent (`alpha = 0`). The
fake score minimizes `mean_valid ||v_psi(z, tau_psi) - (epsilon - x_0)||^2` on
the re-noised on-trajectory anchor prediction `x_0 = sg[D_theta(x_{t_i}, t_i)]`.

Scheduler time is optimizer-local: for a phase appearing `k` times in the
global phase schedule, total and warmup updates are `max_steps*k` and
`warmup_steps*k`; `lr_schedule: constant` holds the rate after warmup.
Checkpoint counters persist the actual update count of every optimizer. The
student EMA updates after every generator step with
`min((1+s)/(10+s), decay)` and is stored as program buffers (full checkpoints)
and as `auxiliary.student_ema` (inference checkpoints).

## Inference and resume

Evaluation integrates the student velocity with deterministic Euler on the
shifted uniform grid of `num_steps` (default 4) from seeded Gaussian noise, plans
`[B,50,7]`, executes `horizons.execution` actions, and replans synchronously.
Checkpoints contain program, every optimizer/scheduler/scaler, trainable names,
epoch and exact batch cursor, Python/NumPy/Torch/CUDA RNG, resolved config, and
provenance; resume at a saved boundary is exact.
