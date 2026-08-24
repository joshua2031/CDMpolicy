#!/usr/bin/env python
"""Verify the runtime contract, checking only what the requested work actually needs.

Run it bare for a capability report, or point it at a configuration so the checks match the job:

    python scripts/setup/verify_environment.py
    python scripts/setup/verify_environment.py --config configs/methods/cdm.yaml
    python scripts/setup/verify_environment.py --config configs/evaluation/cdm.yaml

Training needs the mixed precision its configuration selects; evaluation needs the LIBERO simulator
and headless EGL but no particular arithmetic. Requiring both of everything is how a machine that
can evaluate perfectly well gets rejected for lacking BF16.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch

#: Validated interpreter. Others in the supported range work but are not what the pins were tested on.
VALIDATED_PYTHON = (3, 12)
SUPPORTED_PYTHON = ((3, 10), (3, 14))

#: Which capabilities each configuration method depends on.
TRAINING_METHODS = {"cdm", "pi05_flow_parity"}
EVALUATION_METHODS = {"evaluate_libero", "evaluate_libero_plus"}


def _devices() -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        return []
    report = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        report.append(
            {
                "index": index,
                "name": properties.name,
                "capability": f"{properties.major}.{properties.minor}",
                "total_memory_gib": round(properties.total_memory / 2**30, 2),
            }
        )
    return report


def _precision_support() -> dict[str, bool]:
    available = torch.cuda.is_available()
    return {
        "no": True,
        "fp16": available,
        # Native BF16 arithmetic starts at compute capability 8.0 (Ampere). Turing runs BF16 only
        # through slow emulation, which is why fp16 is the right choice there.
        "bf16": available and torch.cuda.is_bf16_supported(),
    }


def _load_config(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="check what this configuration needs")
    parser.add_argument(
        "--require",
        choices=("auto", "training", "evaluation", "both", "none"),
        default="auto",
        help="override the role inferred from --config (default: auto)",
    )
    arguments = parser.parse_args(argv)

    configuration = _load_config(arguments.config) if arguments.config else {}
    method = str(configuration.get("method", ""))
    if arguments.require != "auto":
        role = arguments.require
    elif method in TRAINING_METHODS:
        role = "training"
    elif method in EVALUATION_METHODS:
        role = "evaluation"
    else:
        role = "none"

    precision_support = _precision_support()
    checks: dict[str, Any] = {
        "role": role,
        "config": str(arguments.config) if arguments.config else None,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "precision_support": precision_support,
        "devices": _devices(),
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "hf_home": os.environ.get("HF_HOME"),
        "hf_lerobot_home": os.environ.get("HF_LEROBOT_HOME"),
    }

    errors: list[str] = []
    warnings: list[str] = []

    if platform.machine() != "x86_64" or sys.platform != "linux":
        errors.append("native Linux x86_64 is required: LeRobot, MuJoCo and the CUDA wheels ship no other build")
    if not SUPPORTED_PYTHON[0] <= sys.version_info[:2] < SUPPORTED_PYTHON[1]:
        low = ".".join(str(part) for part in SUPPORTED_PYTHON[0])
        high = ".".join(str(part) for part in SUPPORTED_PYTHON[1])
        errors.append(f"Python must be >= {low} and < {high}")
    elif sys.version_info[:2] != VALIDATED_PYTHON:
        warnings.append(
            f"Python {platform.python_version()} is supported but the pins were validated on "
            f"{VALIDATED_PYTHON[0]}.{VALIDATED_PYTHON[1]}"
        )
    if not checks["cuda_available"]:
        errors.append("CUDA is unavailable")

    try:
        installed = version("lerobot")
    except PackageNotFoundError:
        installed = None
    checks["lerobot"] = installed
    if installed != "0.6.1":
        errors.append(f"LeRobot must be 0.6.1, found {installed}")
    else:
        from cdm_policy.backends.lerobot.compatibility import verify_installed_lerobot
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.pi05 import PI05Policy
        from lerobot.policies.smolvla import SmolVLAPolicy

        checks["imports"] = {
            "PI05Policy": PI05Policy.__module__,
            "SmolVLAPolicy": SmolVLAPolicy.__module__,
            "LeRobotDataset": LeRobotDataset.__module__,
        }
        checks["compatibility"] = verify_installed_lerobot()

    if role in {"training", "both"}:
        precision = str(configuration.get("training", {}).get("mixed_precision", "bf16"))
        checks["required_precision"] = precision
        if precision not in precision_support:
            errors.append(f"unknown training.mixed_precision {precision!r}")
        elif not precision_support[precision]:
            alternative = "fp16" if precision == "bf16" and precision_support["fp16"] else "no"
            errors.append(
                f"this device does not support training.mixed_precision {precision!r}; "
                f"set it to {alternative!r} in {arguments.config}"
            )

    if role in {"evaluation", "both"}:
        # Only the simulator needs a headless GL stack, so this is not asked of training machines.
        if checks["mujoco_gl"] != "egl":
            errors.append("set MUJOCO_GL=egl for headless LIBERO")
        try:
            checks.setdefault("imports", {})["libero"] = importlib.import_module("libero").__file__
        except Exception as error:  # noqa: BLE001 - the import failure text is the diagnostic
            errors.append(f"the LIBERO simulator is not importable: {error}")

    checks["warnings"] = warnings
    checks["errors"] = errors
    print(json.dumps(checks, indent=2, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
