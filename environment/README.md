# Environment

The project is a normal Python package. Nothing here manages your machine: pick an interpreter,
install the pins, run the wrappers.

## Requirements

Native Linux x86_64, Python 3.10–3.13 (3.12 is what the pins were validated on), an NVIDIA GPU, and
PyTorch 2.11.0 / torchvision 0.26.0 from the CUDA wheel index that matches the host driver
(`CDM_CUDA_INDEX_URL`, default CUDA 12.8). `constraints.txt` records the validated runtime versions.

BF16 is **not** a requirement. It is needed only if a training configuration selects
`training.mixed_precision: bf16`; on a pre-Ampere GPU set `fp16` instead. Evaluation runs in the
checkpoint's native precision and needs neither.

The LIBERO simulator additionally needs a headless GL stack. Training does not.

```bash
apt-get install -y libegl1 libgl1 libglib2.0-0 libosmesa6 ffmpeg   # Debian/Ubuntu
```

## Build it

```bash
cd /path/to/CDMpolicy
bash scripts/setup/create_environment.sh
```

`uv` is installed if missing, `.venv` is created with its own CPython 3.12 regardless of the
machine's Python, the pins are installed, and `scripts/setup/verify_environment.py` reports what the
machine can actually do. The whole environment lives inside the checkout, which also keeps it off a
full root filesystem.

For the LIBERO-Plus robustness suite, `bash scripts/setup/create_libero_plus_environment.sh` builds
a second interpreter in `.venv-libero-plus`. It exists only because the LIBERO-Plus fork exports the
same `libero` import package as the standard distribution.

## Already have an environment?

Every wrapper honours `CDM_PYTHON`, so any interpreter with the pins installed works — a Conda env,
a container's system Python, a venv elsewhere:

```bash
CDM_PYTHON=/opt/conda/envs/mine/bin/python bash scripts/train/train_cdm.sh
export CDM_PYTHON=/opt/conda/envs/mine/bin/python   # or set it once
```

`CDM_LIBERO_PLUS_PYTHON` does the same for the LIBERO-Plus wrappers. Nothing else in the project
cares how the packages got there.

## Verify a machine before committing to it

```bash
.venv/bin/python scripts/setup/verify_environment.py                                # capabilities
.venv/bin/python scripts/setup/verify_environment.py --config configs/methods/cdm.yaml     # training
.venv/bin/python scripts/setup/verify_environment.py --config configs/evaluation/cdm.yaml  # evaluation
```

Each form checks only what that job needs, so a machine that can evaluate is never rejected for
lacking a training capability.

## Credentials and caches

```bash
.venv/bin/hf auth login   # or: export HF_TOKEN=...
```

`huggingface-cli` is deprecated in the pinned `huggingface_hub`; `hf` is the current entry point.
Export `HF_HOME` first, or the credential lands somewhere the wrappers do not read.

The account must have accepted the gated `google/paligemma-3b-pt-224` license; PI0.5 tokenization
and model loading otherwise fail.

The wrappers default `MUJOCO_GL=egl` (NVIDIA EGL rather than a desktop display), `HF_HOME` to
`.cache/huggingface` (Hub models and tokenizers) and `HF_LEROBOT_HOME` to `.cache/lerobot`
(datasets). Export either variable, or symlink the directory, to reuse a cache that already exists
on the machine. Model weights stay external immutable assets; no site-packages file is modified.
