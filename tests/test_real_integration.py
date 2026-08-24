from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

RUN_REAL = os.environ.get("CDM_RUN_INTEGRATION") == "1"
ROOT = Path(__file__).resolve().parents[1]
GATE = pytest.mark.skipif(
    not RUN_REAL or not torch.cuda.is_available(),
    reason="set CDM_RUN_INTEGRATION=1 with cached real assets and CUDA",
)


def _require_manifest() -> Path:
    manifest = ROOT / "artifacts/data/libero_expert/episode_manifest.json"
    if not manifest.exists():
        pytest.skip("build the immutable lerobot/libero episode manifest first")
    return manifest


@pytest.mark.integration
@GATE
def test_real_pi05_fixed_noise_flow_parity(tmp_path: Path) -> None:
    from cdm_policy.integration.pi05_flow_parity import run

    _require_manifest()
    report = run(ROOT / "configs/teacher/pi05_flow_parity.yaml", tmp_path / "parity", sample_index=0)
    assert report["cache_unchanged"]
    assert report["deterministic_repeatability"]["maximum_absolute"] == 0.0
    # The cached-prefix suffix path and official full wrapper differ only by
    # BF16 execution ordering; the measured pinned-checkpoint envelope is <5e-3.
    assert report["normalized_32d"]["maximum_absolute"] < 5e-3
    assert report["score"]["finite_fraction"] == 1.0


@pytest.mark.integration
@GATE
def test_real_cdm_program_one_fake_and_generator_update_on_two_gpus(tmp_path: Path) -> None:
    """One real CDM step: losses finite, gradients reach the clone and the SmolVLA expert, EMA moves."""

    from torch.utils.data import DataLoader

    from cdm_policy.config import load_config
    from cdm_policy.methods.cdm.precision import assert_trainable_parameters_float32
    from cdm_policy.training.builders import build_training_bundle
    from cdm_policy.training.engine import _inference_checkpoint_payload

    _require_manifest()
    if torch.cuda.device_count() < 2:
        pytest.skip("the default CDM layout needs cuda:0 (student) and cuda:1 (teacher + fake score)")
    config = load_config(ROOT / "configs/methods/cdm.yaml", expected_method="cdm")
    bundle = build_training_bundle(config)
    program = bundle.program.to(torch.device(config["training"]["device"]))
    assert_trainable_parameters_float32(program.student, "student")
    assert_trainable_parameters_float32(program.fake_score, "fake score")
    print("precision report:", program.precision_report)
    batch = next(iter(DataLoader(bundle.validation_dataset, batch_size=2, shuffle=False)))
    optimizers = program.make_optimizers(config["training"])
    for phase in program.phase_schedule():
        optimizers[phase].zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, metrics = program.loss(batch, phase)
        assert torch.isfinite(loss), phase
        (loss * program.backward_loss_scale(phase)).backward()
        program.validate_phase_gradients(phase)
        print(phase, float(loss), {k: v for k, v in metrics.items() if k.endswith("/loss") or k == "velocity_mse"})
    before = {key: value.clone() for key, value in program.ema.tensors().items()}
    optimizers["generator"].step()
    program.after_optimizer_step("generator", optimizer_update_count=1)
    assert any(not torch.equal(before[key], value) for key, value in program.ema.tensors().items())
    payload = _inference_checkpoint_payload(program, config=config, provenance={}, global_step=1, epoch=0)
    assert payload is not None and set(payload["auxiliary"]) == {"student_ema"}
    assert set(payload["program"]) == set(payload["auxiliary"]["student_ema"])
    torch.save(payload, tmp_path / "inference.pt")
    with torch.no_grad():
        _, probe = program.validation_loss(batch)
    assert all(torch.isfinite(torch.tensor(float(value))) for value in probe.values())


@pytest.mark.integration
@GATE
def test_real_cdm_inference_checkpoint_round_trip_plans_one_chunk(tmp_path: Path) -> None:
    from torch.utils.data import DataLoader

    from cdm_policy.config import load_config
    from cdm_policy.evaluation.policy import load_inference_policy
    from cdm_policy.training.builders import build_training_bundle
    from cdm_policy.training.engine import _inference_checkpoint_payload

    _require_manifest()
    if torch.cuda.device_count() < 2:
        pytest.skip("the default CDM layout needs cuda:0 (student) and cuda:1 (teacher + fake score)")
    config = load_config(ROOT / "configs/methods/cdm.yaml", expected_method="cdm")
    bundle = build_training_bundle(config)
    payload = _inference_checkpoint_payload(bundle.program, config=config, provenance={}, global_step=0, epoch=0)
    checkpoint = tmp_path / "inference.pt"
    torch.save(payload, checkpoint)
    evaluation = load_config(ROOT / "configs/evaluation/cdm.yaml", expected_method="evaluate_libero")
    evaluation["policy"].update(checkpoint=str(checkpoint), checkpoint_sha256="auto")
    batch = next(iter(DataLoader(bundle.validation_dataset, batch_size=1, shuffle=False)))
    for weights, num_steps in (("ema", 4), ("raw", 1)):
        evaluation["policy"].update(weights=weights, num_steps=num_steps)
        policy, identity = load_inference_policy(evaluation)
        assert identity["weights"] == weights and identity["sampling_grid"]["num_steps"] == num_steps
        plan = policy.plan(batch, noise_seed=3)
        assert plan.shape == (1, 50, 7) and torch.isfinite(plan).all()


@pytest.mark.integration
@GATE
def test_real_dropping_pi05_empty_cameras_preserves_the_teacher_velocity(tmp_path: Path) -> None:
    """The placeholder camera is attention-masked, so removing it must not move the teacher field."""

    from torch.utils.data import DataLoader

    from cdm_policy.config import load_config
    from cdm_policy.training.builders import build_expert_datasets, build_teacher

    _require_manifest()
    config = load_config(ROOT / "configs/methods/cdm.yaml", expected_method="cdm")
    device = torch.device(config["cdm"]["teacher_device"])
    _, validation = build_expert_datasets(config)
    batch = next(iter(DataLoader(validation, batch_size=2, shuffle=False)))

    baseline_config = {**config, "cdm": {**config["cdm"], "drop_empty_cameras": False}}
    baseline = build_teacher(baseline_config)
    assert baseline.dropped_camera_features == ()
    processed = baseline.preprocess_observation(batch)
    x_t = torch.randn(2, 50, 32, device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(3))
    time = torch.full((2,), 0.5, device=device, dtype=torch.float32)
    full_condition = baseline.encode_condition(processed)
    full_velocity = baseline.velocity(full_condition, x_t, time)

    trimmed = build_teacher(config)
    assert trimmed.dropped_camera_features == ("observation.images.empty_camera_0",)
    trimmed_condition = trimmed.encode_condition(trimmed.preprocess_observation(batch))
    trimmed_velocity = trimmed.velocity(trimmed_condition, x_t, time)

    # One of three cameras leaves the prefix; only masked tokens disappear.
    assert trimmed_condition.prefix_length < full_condition.prefix_length
    deviation = float((full_velocity - trimmed_velocity).abs().max())
    print(
        "prefix tokens", full_condition.prefix_length, "->", trimmed_condition.prefix_length,
        "| max |dv| =", deviation,
    )
    # Mathematically identical; only the BF16 reduction order over a shorter key sequence differs.
    assert deviation < 5e-3
