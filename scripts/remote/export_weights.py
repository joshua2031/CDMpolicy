#!/usr/bin/env python
"""Split a full CDM training checkpoint into standalone generator and fake-score weight files.

A ``cdmpolicy.training/v1`` checkpoint exists to resume training: it carries the student, the
PI0.5-clone fake score, both AdamW states, the sampler cursor and the RNG state, which is why it is
roughly 10 GiB. Only two parts are worth keeping once a run ends, and both are small:

* the trained **generator** (the student delta, raw and EMA), written as a normal
  ``cdmpolicy.inference/v1`` payload that ``cdm-policy evaluate`` loads directly;
* the trained **fake score** (the PI0.5 suffix clone), which lives in no other artifact.

Run this on the training machine so only the small files cross the network.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from cdm_policy.evaluation.policy import select_checkpoint_delta

TRAINING_FORMAT = "cdmpolicy.training/v1"
INFERENCE_FORMAT = "cdmpolicy.inference/v1"
FAKE_SCORE_FORMAT = "cdmpolicy.fake-score/v1"
FAKE_SCORE_PREFIX = "fake_score."


def _materialize(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Copy out of the memory-mapped checkpoint storage so the export owns its tensors."""

    return {name: value.detach().clone() for name, value in state.items()}


def _nbytes(state: dict[str, Tensor]) -> int:
    return sum(value.numel() * value.element_size() for value in state.values())


def _load_training_checkpoint(checkpoint: Path) -> dict[str, Any]:
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    actual = str(payload.get("format", ""))
    if actual != TRAINING_FORMAT:
        raise SystemExit(
            f"{checkpoint} has format {actual!r}, but this tool reads {TRAINING_FORMAT}. "
            "Pass a file from checkpoints/, not from inference_checkpoints/ "
            "(those already contain only the generator)."
        )
    return payload


def _generator_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = _materialize(select_checkpoint_delta(payload, weights="raw"))
    try:
        ema = _materialize(select_checkpoint_delta(payload, weights="ema"))
    except ValueError:
        ema = None
    auxiliary = {"student_ema": ema} if ema is not None else {}
    exported = {
        "format": INFERENCE_FORMAT,
        "program": raw,
        "auxiliary": auxiliary,
        "counters": {
            "global_step": payload["counters"]["global_step"],
            "epoch": payload["counters"]["epoch"],
        },
        "config": payload["config"],
        "provenance": payload["provenance"],
        "trainable_parameter_names": sorted(raw),
        "base_model_contract": "immutable hub revision plus saved trainable delta",
    }
    return exported, {"tensors": len(raw), "bytes": _nbytes(raw), "has_ema": ema is not None}


def _fake_score_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    program = payload["program"]
    state = _materialize(
        {
            name.removeprefix(FAKE_SCORE_PREFIX): value
            for name, value in program.items()
            if name.startswith(FAKE_SCORE_PREFIX)
        }
    )
    if not state:
        raise SystemExit(f"checkpoint carries no {FAKE_SCORE_PREFIX}* tensors; nothing to export")
    trainable = sorted(
        str(name).removeprefix(FAKE_SCORE_PREFIX)
        for name in payload.get("trainable_parameter_names", ())
        if str(name).startswith(FAKE_SCORE_PREFIX)
    )
    exported = {
        "format": FAKE_SCORE_FORMAT,
        "program": state,
        "counters": {
            "global_step": payload["counters"]["global_step"],
            "epoch": payload["counters"]["epoch"],
        },
        "config": payload["config"],
        "provenance": payload["provenance"],
        "trainable_parameter_names": trainable,
        "base_model_contract": (
            "PI0.5 suffix clone initialised from the teacher hub revision; keys are relative to "
            "PI05CloneFakeScore, so load with fake_score.load_state_dict(payload['program'])"
        ),
    }
    return exported, {"tensors": len(state), "bytes": _nbytes(state), "trainable_tensors": len(trainable)}


def _write(payload: dict[str, Any], target: Path, *, overwrite: bool) -> None:
    if target.exists() and not overwrite:
        raise SystemExit(f"{target} already exists; pass --overwrite to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    torch.save(payload, temporary)
    temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="full training checkpoint under checkpoints/")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="destination directory (default: <checkpoint parent>/../exported)",
    )
    parser.add_argument(
        "--include",
        choices=("generator", "fake-score", "both"),
        default="both",
        help="which trained network to export (default: both)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing export files")
    arguments = parser.parse_args()

    payload = _load_training_checkpoint(arguments.checkpoint)
    step = int(payload["counters"]["global_step"])
    output = arguments.output_dir or arguments.checkpoint.parent.parent / "exported"
    report: dict[str, Any] = {
        "source_checkpoint": str(arguments.checkpoint.resolve()),
        "source_bytes": arguments.checkpoint.stat().st_size,
        "global_step": step,
        "exported": {},
    }

    if arguments.include in {"generator", "both"}:
        exported, statistics = _generator_payload(payload)
        target = output / f"generator-step-{step:08d}.pt"
        _write(exported, target, overwrite=arguments.overwrite)
        report["exported"]["generator"] = {"path": str(target.resolve()), "format": INFERENCE_FORMAT, **statistics}

    if arguments.include in {"fake-score", "both"}:
        exported, statistics = _fake_score_payload(payload)
        target = output / f"fake_score-step-{step:08d}.pt"
        _write(exported, target, overwrite=arguments.overwrite)
        report["exported"]["fake_score"] = {"path": str(target.resolve()), "format": FAKE_SCORE_FORMAT, **statistics}

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
