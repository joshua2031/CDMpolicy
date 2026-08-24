# Training engine

`engine.py` runs the concrete `TrainingProgram` graph on real PyTorch
DataLoaders. It supports BF16/FP16 autocast, gradient accumulation and clipping,
separate ordered optimizer phases, warmup with cosine or constant decay,
periodic validation, JSONL metrics, and safe non-overwriting outputs. A terminal
progress bar reports completed global steps and current phase losses; the
engine atomically replaces `training_progress.png` after every completed step.

Checkpoints contain the whole program, every optimizer/scheduler/scaler, global
step, sampler epoch and consumed-batch offset, Python/NumPy/Torch CPU and CUDA
RNG, resolved config, exact trainable names, and asset/source provenance.
Permutations are pure functions of seed and epoch; counters advance only after
a completed optimizer cycle, so resume at a saved boundary is exact.

Programs may expose a minimal inference state plus named auxiliary states. CDM
writes its trained SmolVLA delta (raw and EMA) periodically as
`cdmpolicy.inference/v1`; the immutable hub revision in the resolved config
supplies all frozen weights. These files are valid for evaluation but invalid
for exact training resume, which requires `cdmpolicy.training/v1`.

Multi-rate phase schedulers use actual optimizer counts: the fake optimizer sees
`fake_updates_per_generator` updates per global step. `after_optimizer_step` is
called after every completed update (the CDM EMA hooks into generator updates).
`TrainingProgram` defines phase/loss/optimizer hooks; `DeterministicBatchSampler`
owns epoch permutations; `seed_everything` owns global seeds; `run_training`
executes and checkpoints. `TrainingBundle` plus `build_student`, `build_teacher`,
`build_fake_score`, `build_expert_datasets`, and `build_training_bundle`
construct the real CDM graph. `preflight.py` enforces per-device memory floors.
