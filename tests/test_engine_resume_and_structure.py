from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

import cdm_policy.training.engine as engine_module
from cdm_policy.training.engine import TrainingProgram, _scheduler, run_training, validate_optimizer_parameter_ownership

ROOT = Path(__file__).resolve().parents[1]
_LEGACY_TOKENS = tuple("".join(("tm", "d", suffix)) for suffix in ("_policy", "-policy", "policy"))


class _Dataset(Dataset):
    def __len__(self) -> int:
        return 16

    def __getitem__(self, index: int):
        x = torch.tensor([float(index % 5)])
        return {"x": x, "y": 3 * x - 1}


class _Program(TrainingProgram):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def phase_schedule(self):
        return ("generator",)

    def loss(self, batch, phase):
        prediction = self.linear(batch["x"])
        loss = (prediction - batch["y"]).square().mean()
        return loss, {}

    def make_optimizers(self, training):
        return {"generator": torch.optim.AdamW(self.parameters(), lr=training["learning_rate"])}


class _SnapshotProgram(_Program):
    def inference_state_dict(self):
        return {"linear.weight": self.linear.weight.detach().cpu().clone()}

    def inference_auxiliary_state_dict(self):
        return {"student_ema": {"linear.weight": torch.zeros_like(self.linear.weight).cpu()}}


class _TwoPhaseProgram(TrainingProgram):
    def __init__(self) -> None:
        super().__init__()
        self.fake = nn.Linear(1, 1)
        self.linear = nn.Linear(1, 1)
        self.hook_calls: list[tuple[str, int]] = []
        self.microbatch_calls: list[tuple[int, str, int]] = []

    def phase_schedule(self):
        return ("fake", "generator")

    def loss(self, batch, phase):
        module = self.fake if phase == "fake" else self.linear
        return (module(batch["x"]) - batch["y"]).square().mean(), {}

    def make_optimizers(self, training):
        return {
            "fake": torch.optim.AdamW(self.fake.parameters(), lr=training["learning_rate"]),
            "generator": torch.optim.AdamW(self.linear.parameters(), lr=training["learning_rate"]),
        }

    def after_optimizer_step(self, phase, *, optimizer_update_count):
        self.hook_calls.append((phase, optimizer_update_count))
        return {"hook/count": float(optimizer_update_count)}

    def begin_microbatch(self, phase, *, global_step, microbatch_index):
        self.microbatch_calls.append((global_step, phase, microbatch_index))


def _config(manifest: Path) -> dict:
    return {
        "method": "unit_resume",
        "backend": {"lerobot_version": "0.6.1", "expected_source_hashes": None},
        "models": {
            "student": {"id": "unit", "revision": "a" * 40, "processor_revision": "a" * 40},
            "teacher": {"id": "unit", "revision": "b" * 40, "processor_revision": "b" * 40},
        },
        "dataset": {"id": "lerobot/libero", "revision": "c" * 40, "manifest": str(manifest)},
        "training": {
            "seed": 5,
            "device": "cpu",
            "batch_size": 2,
            "num_workers": 0,
            "mixed_precision": "no",
            "gradient_accumulation": 1,
            "gradient_clip_norm": 10.0,
            "learning_rate": 0.02,
            "weight_decay": 0.0,
            "warmup_steps": 0,
            "minimum_lr_scale": 1.0,
            "max_steps": 4,
            "validation_interval": 2,
            "validation_batches": 1,
            "checkpoint_interval": 2,
        },
    }


@pytest.fixture(autouse=True)
def _no_lerobot_required(monkeypatch):
    monkeypatch.setattr(engine_module, "verify_installed_lerobot", lambda **kwargs: {"lerobot_version": "unit"})


def test_uninterrupted_and_resumed_training_match(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"unit": True}), encoding="utf-8")
    config = _config(manifest)
    data = _Dataset()
    uninterrupted = _Program()
    run_training(uninterrupted, data, data, config=config, output_dir=tmp_path / "full")
    progress_plot = tmp_path / "full" / "training_progress.png"
    assert progress_plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    checkpoint = tmp_path / "full" / "checkpoints" / "step-00000002.pt"
    resumed = _Program()
    run_training(resumed, data, data, config=config, output_dir=tmp_path / "resumed", resume=checkpoint)
    full_state = torch.load(tmp_path / "full" / "checkpoints" / "final.pt", weights_only=False)
    resumed_state = torch.load(tmp_path / "resumed" / "checkpoints" / "final.pt", weights_only=False)
    assert full_state["format"] == resumed_state["format"] == "cdmpolicy.training/v1"
    full_program, resumed_program = full_state["program"], resumed_state["program"]
    assert full_program.keys() == resumed_program.keys()
    assert all(torch.equal(full_program[key], resumed_program[key]) for key in full_program)
    assert (tmp_path / "full" / "provenance.json").exists()
    assert (tmp_path / "full" / "resolved_config.yaml").exists()


def test_lightweight_intermediate_inference_checkpoints_carry_auxiliary_states(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"unit": True}), encoding="utf-8")
    config = _config(manifest)
    config["training"].update(max_steps=1, checkpoint_interval=2, inference_checkpoint_interval=1)
    report = run_training(_SnapshotProgram(), _Dataset(), _Dataset(), config=config, output_dir=tmp_path / "snapshot")
    intermediate = tmp_path / "snapshot/inference_checkpoints/step-00000001.pt"
    payload = torch.load(intermediate, weights_only=False)
    assert payload["format"] == "cdmpolicy.inference/v1"
    assert payload["counters"]["global_step"] == 1
    assert set(payload["program"]) == {"linear.weight"}
    assert set(payload["auxiliary"]) == {"student_ema"} and set(payload["auxiliary"]["student_ema"]) == {"linear.weight"}
    assert payload["trainable_parameter_names"] == ["linear.weight"]
    assert Path(report["inference_checkpoint"]).name == "final.pt"


def test_after_optimizer_step_hook_fires_once_per_update_with_phase_and_count(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"unit": True}), encoding="utf-8")
    config = _config(manifest)
    # Accumulate two microbatches so the per-microbatch hook contract is actually exercised.
    config["training"].update(
        max_steps=3, checkpoint_interval=10, validation_interval=10, gradient_accumulation=2
    )
    program = _TwoPhaseProgram()
    run_training(program, _Dataset(), _Dataset(), config=config, output_dir=tmp_path / "hooks")
    assert program.hook_calls == [("fake", 1), ("generator", 1), ("fake", 2), ("generator", 2), ("fake", 3), ("generator", 3)]
    # Every phase must replay the identical microbatch identities, which is what makes a per-batch
    # prefix cache correct: the same (global_step, microbatch_index) denotes the same observations.
    accumulation = config["training"]["gradient_accumulation"]
    expected = [
        (step, phase, index)
        for step in range(3)
        for phase in ("fake", "generator")
        for index in range(1, accumulation + 1)
    ]
    assert program.microbatch_calls == expected
    rows = [json.loads(line) for line in (tmp_path / "hooks" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["train/generator/hook/count"] == 3.0 and rows[-1]["train/fake/hook/count"] == 3.0


def test_ttur_scheduler_is_expressed_in_actual_optimizer_updates_and_supports_constant_rate() -> None:
    parameter = nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    scheduler = _scheduler(
        optimizer, {"warmup_steps": 2, "max_steps": 10, "minimum_lr_scale": 0.05}, updates_per_global_step=5
    )
    factor = scheduler.lr_lambdas[0]
    assert factor(0) == 0.1
    assert factor(9) == 1.0
    assert factor(10) == 1.0
    assert factor(50) == 0.05
    constant = _scheduler(
        torch.optim.AdamW([nn.Parameter(torch.tensor(1.0))], lr=1.0),
        {"warmup_steps": 2, "max_steps": 10, "minimum_lr_scale": 0.05, "lr_schedule": "constant"},
        updates_per_global_step=1,
    ).lr_lambdas[0]
    assert constant(0) == 0.5 and constant(1) == 1.0 and constant(9) == 1.0 and constant(10_000) == 1.0
    with pytest.raises(ValueError):
        _scheduler(optimizer, {"warmup_steps": 0, "max_steps": 1, "lr_schedule": "linear"}, updates_per_global_step=1)


def test_optimizer_parameter_ownership_rejects_cross_optimizer_overlap() -> None:
    shared = nn.Parameter(torch.tensor(1.0))
    other = nn.Parameter(torch.tensor(2.0))
    with pytest.raises(RuntimeError, match="overlap"):
        validate_optimizer_parameter_ownership(
            {"a": torch.optim.AdamW([shared], lr=1.0), "b": torch.optim.AdamW([shared, other], lr=1.0)}
        )
    validate_optimizer_parameter_ownership({"a": torch.optim.AdamW([shared], lr=1.0), "b": torch.optim.AdamW([other], lr=1.0)})


def test_repository_structure_has_no_dmd2_tmd_or_rollout_code_and_scripts_are_concrete() -> None:
    for relative in (
        "src/cdm_policy/methods/tmd",
        "src/cdm_policy/methods/dmd2_flow",
        "src/cdm_policy/methods/occupancy_tmd",
        "src/cdm_policy/methods/flow_sft",
        "src/cdm_policy/methods/discriminators.py",
        "src/cdm_policy/rollout",
        "src/cdm_policy/training/rollout_replay.py",
        "src/cdm_policy/data/occupancy.py",
        "configs/rollout",
    ):
        assert not (ROOT / relative).exists(), relative
    for relative in (
        "src/cdm_policy/methods/cdm/program.py",
        "src/cdm_policy/methods/cdm/losses.py",
        "src/cdm_policy/methods/cdm/schedule.py",
        "src/cdm_policy/methods/cdm/simulation.py",
        "configs/methods/cdm.yaml",
        "scripts/train/train_cdm.sh",
        "scripts/evaluate/evaluate_cdm.sh",
    ):
        assert (ROOT / relative).exists(), relative
    offenders = []
    for folder in ("src", "configs", "scripts", "tests"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in {".py", ".yaml", ".sh", ".toml"} and path.is_file():
                text = path.read_text(encoding="utf-8")
                if any(token in text for token in _LEGACY_TOKENS):
                    offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, offenders
    scripts = list((ROOT / "scripts/train").glob("*.sh"))
    assert {script.name for script in scripts} == {"train_cdm.sh"}
    for script in scripts:
        text = script.read_text(encoding="utf-8").lower()
        assert "train cdm" in text
        assert "dry-run" not in text and "--execute" not in text


def test_wrappers_resolve_one_interpreter_and_name_no_environment_manager() -> None:
    """Every wrapper must go through scripts/_env.sh so any interpreter can run the project."""

    wrappers = [
        path
        for folder in ("data", "preflight", "train", "evaluate")
        for path in (ROOT / "scripts" / folder).glob("*.sh")
    ]
    assert wrappers
    for wrapper in wrappers:
        text = wrapper.read_text(encoding="utf-8")
        assert 'source "$(dirname "${BASH_SOURCE[0]}")/../_env.sh"' in text, wrapper.name
        assert "${CDM_PYTHON}" in text or "cdm_libero_plus_python" in text, wrapper.name

    # No shell script may hardcode an environment manager: the project is installed, not managed.
    offenders = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "scripts").rglob("*.sh")
        if "conda" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, offenders


def test_cdm_python_lets_any_existing_interpreter_run_a_wrapper(tmp_path: Path) -> None:
    """The escape hatch is the portability contract, so exercise it rather than trusting the docs."""

    stub = tmp_path / "python"
    stub.write_text('#!/bin/sh\necho "STUB $*"\n', encoding="utf-8")
    stub.chmod(0o755)
    completed = subprocess.run(
        ["bash", str(ROOT / "scripts/evaluate/evaluate_pi05.sh"), "--num-steps", "1"],
        capture_output=True,
        text=True,
        env={**os.environ, "CDM_PYTHON": str(stub)},
        check=True,
    )
    assert completed.stdout.startswith("STUB -m cdm_policy.cli evaluate libero")
    assert "--config configs/evaluation/pi05_official.yaml" in completed.stdout
    assert "--num-steps 1" in completed.stdout


def test_a_missing_environment_fails_with_the_command_that_fixes_it(tmp_path: Path) -> None:
    completed = subprocess.run(
        ["bash", str(ROOT / "scripts/evaluate/evaluate_pi05.sh")],
        capture_output=True,
        text=True,
        env={**os.environ, "CDM_PYTHON": str(tmp_path / "absent")},
    )
    assert completed.returncode != 0
    assert "not an executable interpreter" in completed.stderr
