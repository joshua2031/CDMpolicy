# Expert-conditioned CDM: archived negative result

**Status: archived 2026-08-22.** The two training runs documented here (`cdm`, `cdm_low_variance`)
conditioned every CDM/DM loss batch on expert-dataset observations only. Neither produced a net
distillation gain, the mechanism of failure was identified and measured, and the method was
superseded by iterated on-policy conditioning (`configs/methods/cdm_onpolicy_r*.yaml`), whose
round curve on libero_10 (tasks 0-9, seeds 0-4) is 66% → 76% (round 1) → 82% (round 2).
Per the project decision of 2026-08-22, the checkpoints of both archived runs were **deleted**;
`metrics.jsonl`, `resolved_config.yaml`, `provenance.json`, `training_report.json`,
`trainable_parameters.json`, `training_progress.png`, and every evaluation artifact are retained
under `artifacts/` on the training instance.

Teacher `lerobot/pi05_libero_finetuned` (PI0.5, frozen), student `lerobot/smolvla_libero`,
objective `L_DM + L_CDM` with the PI0.5-clone fake score — see `docs/cdm_fidelity.md`.

## 1. The runs

| | `cdm` (12,000-step run) | `cdm_low_variance` |
|---|---|---|
| samples per generator update | 16 × 2 = 32 | 16 × 4 = 64 |
| fake updates per generator (TTUR) | 2 | 5 |
| learning rates (gen / fake) | 1e-5 / 5e-6 | same |
| student EMA decay | 0.999 | same |
| steps completed | 12,000 | 875 (stopped after convergence check) |
| conditioning | expert observations only | expert observations only |

`cdm_low_variance` existed to test hypothesis D (the 12k run failed because its per-update
gradient was too noisy): it doubled the effective batch and raised TTUR. Its trajectory and
evaluations reproduced the 12k run's behaviour, rejecting the hypothesis.

## 2. Results

Evaluation: LIBERO libero_10, tasks 0-9, seeds 0-4 (n=50), deterministic 4-step Euler unless
noted. Undistilled student baseline: **33/50 = 66%** (`s_smolvla4_l10`). Teacher: 93-94/100 on
spatial+10 (`pi05_s10`, `pi05_s4`).

**`cdm` (12k run), student EMA weights by checkpoint** (artifacts `s_*`, `c_*`):

| step | 500 | 1500 | 2500 | 3500 | 5500 | 6500 | 8000 | 9500 | 11000 | 12000 |
|---|---|---|---|---|---|---|---|---|---|---|
| success | 72% | 68% | 56% | 60% | 70% | 62% | 66% | 58% | 68% | 62% |

Pooled EMA: **321/500 = 64.2%** — statistically indistinguishable from, and pointwise mostly at or
below, the 66% baseline. Raw (non-EMA) weights at step 4500: **40%** (`c_4500raw`), 25-30pp below
the EMA arm. Paired spatial+10 evals (n=100): step 500 77% vs undistilled 71-72% (`p_00000500`,
`p_smolvla4`, `sv_euler4`); step 4500 66%.

**`cdm_low_variance` at step 600** (`lv600_*`): EMA **68%**, raw **42%** — same picture at 64
samples/update and TTUR 5, so gradient variance was not the binding constraint (hypothesis D
rejected). Training-time diagnostics saturated by step ~750 in both runs.

## 3. Why it failed (measured 2026-08-21)

**The objective was saturated from step 0.** Student and teacher are both BC-finetunes of the same
LIBERO demos, so on expert-dataset observations they already agree: canonical-action RMS
difference **0.018** at matched noise. The DM/CDM target shift `w(D_real − D_fake)` is then noise,
and 12,000 steps of it moved the student **away** from the teacher on those same states
(0.018 → 0.043 RMS) — pure adversarial-game noise, no distillation signal.

**The weight trajectory confirms training was diffusive.** Direction coherence of the student's
movement between consecutive inference checkpoints (cosine between successive weight-space
displacements; measured before deletion, 2026-08-22):

| run (interval) | raw cosines | raw path/net | EMA cosines | ‖raw − EMA‖ end |
|---|---|---|---|---|
| `cdm` steps 500-2500 (Δ500) | 0.02, −0.01, −0.04 | 1.90 | 0.18, 0.23, 0.30 | 0.78 |
| `cdm` steps 10000-12000 (Δ500) | −0.06, −0.09, −0.09 | 2.13 | 0.70, 0.70, 0.70 | 1.56 |
| `cdm_low_variance` 200-800 (Δ200) | 0.10, 0.05 | 1.59 | 0.24, 0.28 | 0.42 |
| on-policy round 1, 150-750 (Δ150) | 0.31, 0.25, 0.21 | 1.51 | 0.45-0.49 | 0.48 |
| on-policy round 2, 150-750 (Δ150) | 0.10, 0.14, 0.10 | 1.71 | 0.24-0.39 | 0.48 |

The expert-only raw iterate is a random walk (cosine ≈ 0, slightly negative late — an orbit, not a
direction), and by step 12000 sits 1.56 away from its own EMA; its late EMA still drifts smoothly
(cosine 0.70) but that drift is the smoothed game noise — the 0.018 → 0.043 move away from the
teacher. On-policy round 1 is the contrast: positive raw coherence, raw evaluation above baseline.
(Cosines at wider intervals overstate drift for coherent motion, so compare the raw≈0 rows
qualitatively, not numerically, against the Δ150 rows.)

**Where the real signal lives.** At states the student actually visits in its own rollouts, the
student-teacher gap is 5-13× larger: RMS 0.09 on successful episodes, 0.25 late in failures
(gripper coordinate |Δ| up to 0.32). Distribution matching can only teach where the distributions
differ; for this teacher-student pair that is off the demo manifold. Hypothesis E (SmolVLA
architecture ceiling) was refuted externally: SmolVLA base + BC on ~1,000 teacher rollouts reaches
92.5% on this benchmark.

## 4. Disposition

| artifact | decision |
|---|---|
| `artifacts/training/{cdm,cdm_low_variance}/inference_checkpoints/` (~24 GB) | **deleted 2026-08-22** |
| fat resume checkpoints of both runs | already deleted 2026-08-21 (disk incident) |
| metrics, resolved configs, provenance, training reports, progress plots | retained |
| all evaluation artifacts (`s_*`, `c_*`, `p_*`, `lv600_*`, `diag_*`, baselines, teacher) | retained |
| LIBERO-Plus full run (`libero_plus_full_final`, 623/10,030 episodes) | retained but **no longer resumable** (its checkpoint was deleted) |

Consequence of the deletion: no further evaluation of any expert-only checkpoint is possible.
Every number in this report is backed by a retained artifact.
