"""The remote export tool must split a training checkpoint without changing either payload contract."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_tool():
    path = ROOT / "scripts/remote/export_weights.py"
    spec = importlib.util.spec_from_file_location("cdm_export_weights", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _training_payload() -> dict[str, Any]:
    raw = torch.tensor([1.0, 2.0])
    averaged = torch.tensor([1.5, 2.5])
    return {
        "format": "cdmpolicy.training/v1",
        "program": {
            "student.policy.model.weight": raw,
            "fake_score.gemma_expert.weight": torch.tensor([3.0]),
            "fake_score.action_out_proj.bias": torch.tensor([4.0]),
            "ema.slot_00000": averaged,
            "ema._extra_state": {"keys": ["policy.model.weight"], "decay": 0.999},
        },
        "optimizers": {"generator": {"large": torch.zeros(1024)}},
        "counters": {"global_step": 8000, "epoch": 3, "next_batch": 0},
        "config": {"method": "cdm"},
        "provenance": {"run": "test"},
        "trainable_parameter_names": [
            "student.policy.model.weight",
            "fake_score.gemma_expert.weight",
        ],
    }


def test_export_splits_generator_and_fake_score_into_loadable_payloads(tmp_path: Path) -> None:
    tool = _load_tool()
    checkpoint = tmp_path / "checkpoints" / "final.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(_training_payload(), checkpoint)
    output = tmp_path / "exported"

    sys.argv = ["export_weights.py", str(checkpoint), "--output-dir", str(output)]
    tool.main()

    generator = torch.load(output / "generator-step-00008000.pt", map_location="cpu", weights_only=False)
    assert generator["format"] == "cdmpolicy.inference/v1"
    assert set(generator["program"]) == {"student.policy.model.weight"}
    assert torch.equal(generator["program"]["student.policy.model.weight"], torch.tensor([1.0, 2.0]))
    assert torch.equal(generator["auxiliary"]["student_ema"]["student.policy.model.weight"], torch.tensor([1.5, 2.5]))
    assert generator["config"] == {"method": "cdm"} and generator["counters"]["global_step"] == 8000

    fake_score = torch.load(output / "fake_score-step-00008000.pt", map_location="cpu", weights_only=False)
    assert fake_score["format"] == "cdmpolicy.fake-score/v1"
    assert set(fake_score["program"]) == {"gemma_expert.weight", "action_out_proj.bias"}
    assert fake_score["trainable_parameter_names"] == ["gemma_expert.weight"]
    # Optimizer state is the bulk of a resume checkpoint and must never reach either export.
    assert "optimizers" not in generator and "optimizers" not in fake_score


def test_export_refuses_overwrites_and_non_training_checkpoints(tmp_path: Path) -> None:
    tool = _load_tool()
    checkpoint = tmp_path / "final.pt"
    torch.save(_training_payload(), checkpoint)
    output = tmp_path / "exported"

    sys.argv = ["export_weights.py", str(checkpoint), "--output-dir", str(output), "--include", "fake-score"]
    tool.main()
    with pytest.raises(SystemExit, match="already exists"):
        tool.main()

    inference = tmp_path / "inference.pt"
    torch.save({"format": "cdmpolicy.inference/v1", "program": {}}, inference)
    sys.argv = ["export_weights.py", str(inference), "--output-dir", str(output)]
    with pytest.raises(SystemExit, match="cdmpolicy.training/v1"):
        tool.main()
