# CDMpolicy

Repository-owned **Continuous-Time Distribution Matching (CDM)** distillation of
the PI0.5 action policy into SmolVLA on the immutable `lerobot/libero` dataset
(paper: arXiv 2605.06376). Production runs use LeRobot exactly `0.6.1` and never
modify installed LeRobot or site-packages.

Pinned assets:

- PI0.5 teacher: `lerobot/pi05_libero_finetuned@8e174154ef5f6c60a8da12ae99c303d8963138c1`
- SmolVLA student: `lerobot/smolvla_libero@31d453f7edd78c839a8bbc39744a292686daf0de`
- LIBERO data: `lerobot/libero@a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`

## What is implemented

The student is SmolVLA with its action expert and action/time projections
trainable (`expert_only`); the real teacher is the frozen PI0.5 flow model; the
fake score (the paper's online fake teacher) is a PI0.5 action-expert suffix
clone that shares the frozen PI0.5 prefix cache. Both flows use `x_t=(1-t)x_0+tε`,
`v=ε-x_0`, and the clean prediction `D(x_t,t)=x_t-t·v`.

Each generator update follows the paper's Algorithm 1 without the CA term:

1. **Dynamic continuous schedule.** `N~U{1,N_max}` (`N_max=10`, the PI0.5/SmolVLA
   native step count), anchors `1=t_1>t_2>…>t_N>0` with inner anchors i.i.d.
   `U(0.25,0.95)`, shared by the batch; per-sample anchor index `i~U{0..N-1}`.
2. **Backward simulation.** Gradient-free Euler on the student velocity from
   Gaussian noise through every anchor; `(x_{t_i},v_{t_i},t_i)` are gathered.
3. **DM loss** at the on-trajectory anchor: `x̂_0=D_θ(x_{t_i},t_i)`, re-noised
   at `τ~U(0.02,0.98)`, target `sg[x̂_0]+w(D_real-D_fake)` with the reference
   normalizer `w=1/clamp(mean|D_real-sg[x̂_0]|+ε,0.1)`, masked MSE.
4. **CDM loss** at the off-trajectory point `x_{t'}=x_{t_i}+(t'-t_i)v_{t_i}`
   (`t'~U(0.02,0.98)`, independent of `t_i`), same kernel on `D_θ(x_{t'},t')`.
5. `L = L_DM + L_CDM`, AdamW `1e-5`, warmup 100 then constant, clip 1.0, and an
   EMA (0.999, reference warmup) of the trainable delta.

Two fake-score updates precede every generator update (flow-matching regression
of the clone onto re-noised on-trajectory student predictions, AdamW `5e-6`).
The CA term is disabled (`α=0`, no unconditional PI0.5 forward), there is no GAN
and no SFT/data loss, and every phase conditions on expert observations only
(no student rollout replay). Trainable parameters are promoted to FP32 masters
because the BF16 experts would otherwise round away `1e-5` updates. Inference is
plain Euler on the student velocity with four steps (`[1,.75,.5,.25]`) and any
other step count is an explicit evaluation override.

Action chunks are 50 steps; evaluation executes 10 steps per plan and replans
synchronously.

## Environment

```bash
cd /path/to/CDMpolicy
bash scripts/setup/create_environment.sh   # uv builds .venv with its own Python 3.12
.venv/bin/hf auth login
```

That is the whole setup. The wrappers resolve the interpreter and export `MUJOCO_GL=egl` and the
repo-local Hugging Face/LeRobot caches themselves. If you would rather use an environment you
already have -- a Conda env, a container's system Python -- set `CDM_PYTHON=/path/to/python` and
skip the setup script entirely. See `environment/README.md`.

Accept access to `google/paligemma-3b-pt-224`. Every model, processor, dataset,
checkpoint, and LeRobot source identity is recorded. Checkpoint SHA-256 fields
set to `auto` are computed before use and persisted into the resolved run config.

## Data and parity

```bash
bash scripts/data/build_libero_expert.sh
bash scripts/data/query_pi05_teacher.sh --output artifacts/pi05_flow_parity
```

## Training

Preflight never changes the requested algorithm; insufficient memory/device
fails explicitly. The default layout uses `cuda:0` for SmolVLA and `cuda:1` for
the PI0.5 teacher plus the trainable PI0.5-clone suffix.

```bash
bash scripts/preflight/preflight_cdm.sh
bash scripts/train/train_cdm.sh                       # writes artifacts/training/cdm
bash scripts/train/train_cdm.sh --resume artifacts/training/cdm/checkpoints/latest.pt
```

Every run writes `resolved_config.yaml`, `provenance.json`, `metrics.jsonl`,
`training_progress.png`, full resume checkpoints under `checkpoints/`
(`cdmpolicy.training/v1`), and lightweight student deltas (raw and EMA) under
`inference_checkpoints/` (`cdmpolicy.inference/v1`). Generator phases log
`dm/*`, `cdm/*`, `backward/*`, `generated/*`, and `ema/*`; fake phases log
`velocity_mse`, time-binned MSE, and teacher/fake agreement. Every 50 steps a
fixed-seed probe reports `validation/fixed_probe/*`.

## Evaluation

```bash
bash scripts/evaluate/evaluate_pi05.sh
bash scripts/evaluate/evaluate_smolvla10.sh
bash scripts/evaluate/evaluate_cdm.sh                                   # 4-step EMA student
bash scripts/evaluate/evaluate_cdm.sh --num-steps 1 --output artifacts/evaluation/cdm_1step
bash scripts/evaluate/evaluate_cdm.sh --weights raw --output artifacts/evaluation/cdm_raw
bash scripts/evaluate/compare_methods.sh --output artifacts/experiments/main_comparison
```

Evaluate an intermediate inference checkpoint on two spatial tasks:

```bash
bash scripts/evaluate/evaluate_cdm.sh \
  --checkpoint artifacts/training/cdm/inference_checkpoints/step-00000500.pt \
  --checkpoint-sha256 auto --device cuda:2 \
  --suite libero_spatial --task-ids 0 5 --reset-seeds 0 \
  --output artifacts/evaluation/cdm_step500_spatial_0_5
```

LIBERO-Plus replaces the Python `libero` package, so it has a separate cloned
Conda environment. Full evaluation is streamed one task at a time and resumes
from `episodes.jsonl`:

```bash
bash scripts/setup/create_libero_plus_environment.sh
bash scripts/evaluate/evaluate_libero_plus_cdm.sh --checkpoint-sha256 auto \
  --output artifacts/evaluation/libero_plus_cdm
bash scripts/evaluate/evaluate_libero_plus_baselines.sh smolvla10 --devices cuda:2 cuda:3
```

Evaluation actions are canonical `[B,50,7]` and comparison requires identical
`(suite, task_id, reset_seed)` grids. A shortened episode horizon is a smoke
test, not a reportable LIBERO success-rate evaluation.

## Memory and fidelity

The PI0.5 suffix clone has ~693M trainable parameters and shares ~3.45B frozen
teacher parameters. With FP32 masters the clone, its gradients, and AdamW state
need roughly 11 GiB on top of the BF16 teacher on `cuda:1`; set
`cdm.fake_score_master_dtype: bfloat16` to fall back to BF16 masters (~5.5 GiB
less, TMDpolicy-style, documented as lossy for small updates). The SmolVLA
expert is FP32 on `cuda:0`. Preflight records detected devices and fails rather
than selecting a lighter configuration.

See [architecture](docs/architecture.md), [CDM fidelity](docs/cdm_fidelity.md),
[experiment protocol](docs/experiment_protocol.md), the
[config reference](configs/README.md), and the per-package READMEs.
