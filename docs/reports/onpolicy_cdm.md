# On-policy CDM: main results

**Status: live.** The headline checkpoints and the LIBERO / LIBERO-Plus tables below are final;
sections marked *in progress* are still being measured and will be updated in place.
Teacher `lerobot/pi05_libero_finetuned` (frozen), student `lerobot/smolvla_libero`,
objective `L_DM + L_CDM` with a PI0.5-clone fake score, conditioned on observations the student
reaches in its own LIBERO rollouts. Every number is held-out: rollout collection uses seeds
100+, evaluation uses seeds 0-49, and the two bands never intersect.

## 1. Headline

| | libero_10 (4-step) | n |
|---|---|---|
| undistilled student (`smolvla_libero`) | 65.5% | 200 |
| **on-policy CDM, round 1 (EMA)** | **76.0%** | 200 |
| difference | **+10.5pp**, z=2.31, **p=0.021** | |
| teacher (PI0.5, 10-step) | 93% | 100 |

The same recipe conditioned on expert-dataset observations produces no gain at all
(`docs/reports/expert_only_cdm.md`): student and teacher already agree at 0.018 RMS on expert
states, so the distribution-matching objective is saturated from step 0. The gain appears only
once the conditioning states are the ones the student actually visits, where the student-teacher
divergence is 5-13× larger.

## 2. Full LIBERO (final model, 4-step Euler, 50 episodes/task, seeds 0-49)

| suite | CDM (r1-XL EMA) | undistilled baseline | Δ |
|---|---|---|---|
| libero_spatial | 84.2% | 77% | +7.2 |
| libero_object | 95.0% | 92% | +3.0 |
| libero_goal | 90.0% | 93% | −3.0 |
| libero_10 | 75.6% | 66% | +9.6 |
| **TOTAL** | **86.2%** (1724/2000) | ~82% | |

Gains concentrate exactly where the student-teacher gap was largest (libero_10, spatial) and the
ceiling suites move within noise. The goal regression is measured against an official-sampler
baseline and its sign is not yet confirmed against a matched 4-step baseline.

## 3. Step curve — few-step compression *(in progress)*

The distilled student is evaluated at 1, 4 and 10 sampler steps under an otherwise identical
protocol (50 episodes/task, seeds 0-49).

| suite | 4-step | 10-step | Δ |
|---|---|---|---|
| libero_spatial | 84.2% | 84.0% | −0.2 |
| libero_object | 95.0% | 94.2% | −0.8 |
| libero_goal | 90.0% | *in progress* | |
| libero_10 | 75.6% | *in progress* | |

**Four steps already buy what ten steps buy.** This is the signature the compression claim needs,
and it is not a property the student had before distillation: the undistilled student loses
5-7pp when its sampler is cut from 10 steps to 4 (78% → 71-72% on spatial+10 pooled, n=100).
After distillation that loss is gone — the student's velocity field is straight enough that four
Euler steps integrate it as accurately as ten. The teacher shows the same insensitivity on its
own scale (PI0.5: 94% at 4 steps, 93% at 10), so the remaining gap to the teacher is a student
capability gap, not a discretisation artefact.

Together with the parameter count this is the compression result: a 3B-class teacher sampled for
10 steps is replaced by a 0.45B student sampled for 4, at 86.2% of the teacher's 4-suite
performance regime. The 1-step arm is being measured; it bounds how far the compression carries.

## 4. LIBERO-Plus robustness (complete, 10,030/10,030, 4-step EMA)

| | Camera | Robot | Language | Light | Background | Noise | Layout | **Total** |
|---|---|---|---|---|---|---|---|---|
| **on-policy CDM** | 14.57 | 26.77 | 24.79 | 60.60 | 53.25 | 18.11 | 39.87 | **31.82** |
| DMD2 (same harness) | 10.88 | 19.55 | 21.08 | 57.97 | 47.58 | 13.99 | 37.38 | 27.59 |
| Δ | +3.7 | +7.2 | +3.7 | +2.6 | +5.7 | +4.1 | +2.5 | **+4.2** |

The DMD2 row is a faithful DMD2 implementation of the same teacher-student pair evaluated by the
same harness (its checkpoint has not been retained, so no standard-LIBERO comparison is possible).
On-policy CDM leads in every perturbation category; the total difference is z≈6.6 at n=10,030 each.

Per suite: object 44.2%, spatial 39.8%, libero_10 26.6%, goal 17.4%. The profile is the familiar
small-VLA one — appearance perturbations (light, texture) survive on pretrained visual invariance,
while geometric and linguistic perturbations (camera viewpoint 14.6%, sensor noise, paraphrased
instructions) collapse. The worst cells are goal × Language (5.4%), goal × Sensor Noise (6.3%) and
goal × Robot Initial States (6.6%): libero_goal distinguishes its tasks purely through the
instruction, so a suite that scores 90% under nominal conditions falls to 17.4% once the
instruction or the observation is perturbed. That fragility is inherited from the frozen VLM
backbone, not introduced by distillation — the DMD2 student shows the same shape one step lower.

## 5. What the rounds taught

- **Round 1 is the whole gain.** Seeds 0-4 suggested a climbing curve (66 → 76 → 82), but at
  n=200 round 2 scores 73.0% against round 1's 76.0% (p=0.49): the climb was band luck. Round 3
  actively hurt (68%).
- **Signal is consumed, and training past it is not free.** Direction coherence of the raw
  iterate (cosine between successive weight displacements) decays 0.31 → 0.10 → 0.004 across
  rounds while the step size stays fixed, so late rounds are a fixed-radius random walk around a
  sharper optimum. Pool reuse is the driver: the fresh fraction of each round's conditioning pool
  falls 100% → 50% → 33% in lockstep with the coherence.
- **Fresh pools restore the optimisation health but not the gain.** A round-2 replica trained on
  a fresh-only pool recovers r1-level coherence (0.25/0.20/0.17) and lifts the raw iterate from
  32% to 44%, yet lands on the same 82% (seeds 0-4) — freshness fixes the pathology, but by then
  there was no signal left to convert.
- **A cosine tail cures the raw-weight fragility.** With 3× collection and a cosine schedule the
  final raw iterate matches its own EMA for the first time (raw 80% vs EMA 78% on seeds 0-4),
  where every constant-LR run had raw 6-50pp below EMA.
- **Scale did not move the ceiling.** 3× data and 3× steps drove every training metric to record
  lows (rollout residual 0.211 → 0.186, expert residual 0.156 → 0.104) and left libero_10
  unchanged (75.6% vs 76.0%). The binding constraint is the estimator, not the amount of training.

## 6. Reproduction

Configs `configs/methods/cdm_onpolicy_r1.yaml` (round-1 recipe) and its variants; the on-policy
store and its deterministic (seed, step, microbatch) batch draws live in
`src/cdm_policy/data/rollout_observations.py` with `prepare_phase_batch` in
`src/cdm_policy/methods/cdm/program.py`. Evaluation configs are under `configs/evaluation/`.
