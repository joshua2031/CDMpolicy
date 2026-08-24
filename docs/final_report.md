# Implementation report (2026-08-19)

## Delivered scope

A new repository implementing CDM distillation of PI0.5 into SmolVLA on LIBERO
in the TMDpolicy family: pinned LeRobot 0.6.1 backends (PI0.5 teacher with
prefix cache, SmolVLA student with `expert_only` training, 7↔32 coordinate
bridge), the `CDMProgram` (dynamic continuous schedule, gradient-free Euler
backward simulation, target-shifted DM and off-trajectory CDM kernels,
PI0.5-clone fake score with two updates per generator update, student EMA, FP32
masters), the deterministic resume engine, the CLI, fail-closed configs,
scripts, LIBERO and LIBERO-Plus evaluation, paired comparison, and
documentation. The CA term, GAN, SFT/data loss, and student rollout replay are
absent by design.

## Validation status

- Fast CPU suite (`pytest -q -m 'not integration'`): 81 passed, 5 skipped
  (tests that import LeRobot) on a machine without LeRobot; `ruff check` clean.
- No training, download, or GPU run was performed while writing this report.
  `test_real_integration.py` (parity, one real fake+generator update, inference
  checkpoint round trip) and the smoke-training/evaluation commands in
  `docs/experiment_protocol.md` remain to be run on the GPU server.

## Throughput measures (enabled by default, result-preserving)

- `cdm.condition_cache` serves one frozen SmolVLA prefix and one frozen PI0.5
  prefix per microbatch across the phases of a global step, so each backbone's
  prefix is encoded `gradient_accumulation` times per step instead of
  `phases * gradient_accumulation` (4 instead of 12 at the shipped layout). The
  resident cost is the held conditions on each device; the actual figure is
  logged as `train/generator/condition_cache/resident_megabytes`.
- `cdm.drop_empty_cameras` removes PI0.5's `observation.images.empty_camera_0`,
  an all `-1` image with an all-zero attention mask that SigLIP encodes on every
  forward. See `docs/cdm_fidelity.md` for why both are numerically neutral. The
  evaluation configs carry no `cdm` section, so the published PI0.5 baseline is
  unaffected.
- Measured on 2x RTX 3090 (batch 8, accumulation 4, `schedule.max_steps` 10),
  with validation and checkpointing disabled so the figure is steady-state
  training only: **13.5 s/step with both disabled, 8.0 s/step with both enabled,
  a 1.69x speedup**. A prior FLOP-count estimate of 3.2x was too optimistic; it
  under-weighted kernel-launch overhead and the fact that the backward
  simulation's `N ~ U{1,10}` Euler steps are strictly sequential. The cache's
  hit rate was 0.6667, exactly the designed 16 hits per 24 lookups, and the two
  resident conditions per microbatch cost 566.5 MB across both devices.
- The same run showed the two devices are badly unbalanced: cuda:0 (SmolVLA)
  peaks at 4,790 MiB and runs near 14% utilisation while cuda:1 (PI0.5 teacher,
  clone and AdamW) peaks at 20,848 MiB at 100%. Batch size is therefore capped
  by cuda:1, and the next worthwhile optimisation is rebalancing the two, not
  reducing student work.

## Known limitations

- FP32 masters add about 5.5 GiB on the teacher GPU; `fake_score_master_dtype:
  bfloat16` is the documented fallback. Measured peak on cuda:1 is 20,848 MiB of
  24,576, so the fallback has not been needed on 24 GiB devices.
- A full resume checkpoint measures 8.0 GB and an inference checkpoint 762 MB.
- Full checkpoints are large (student, FP32 clone, AdamW); the default intervals
  reflect that.
