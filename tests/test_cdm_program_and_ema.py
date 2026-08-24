from __future__ import annotations

import pytest
import torch
from torch import nn

from cdm_policy.backends.lerobot.smolvla_student import resolve_trainable_state_keys
from cdm_policy.methods.cdm.ema import StudentEMA
from cdm_policy.methods.cdm.losses import off_trajectory_point
from cdm_policy.methods.cdm.precision import (
    assert_trainable_parameters_float32,
    promote_trainable_parameters_to_float32,
)
from cdm_policy.methods.cdm.schedule import AnchorSchedule
from cdm_policy.methods.cdm.simulation import BackwardTrajectory
from cdm_policy.methods.flow_objectives import rectified_flow_clean_prediction

from _toys import ToyStudent, cdm_section, toy_batch, toy_program


def test_phase_schedule_is_k_fake_updates_then_one_generator_update() -> None:
    program, _, _ = toy_program()
    assert program.phase_schedule() == ("fake", "fake", "generator")
    three, _, _ = toy_program(fake_updates_per_generator=3)
    assert three.phase_schedule() == ("fake", "fake", "fake", "generator")
    assert program.backward_loss_scale("fake") == 2.0**-8
    assert program.backward_loss_scale("generator") == 1.0


def test_program_rejects_removed_ca_gan_sft_and_replay_fields() -> None:
    for field in ("guidance_scale", "gan_weight", "data_weight", "student_rollout_replay", "discrete_outer_steps"):
        with pytest.raises(ValueError, match=field):
            toy_program(**{field: 1})
    with pytest.raises(ValueError):
        toy_program(losses={"dm_weight": 0.0, "cdm_weight": 0.0})


def test_optimizers_partition_fake_and_student_parameters() -> None:
    program, student, _ = toy_program()
    optimizers = program.make_optimizers({"weight_decay": 1e-4, "betas": [0.9, 0.999], "epsilon": 1e-8})
    assert set(optimizers) == set(program.phase_schedule())
    fake_ids = {id(p) for group in optimizers["fake"].param_groups for p in group["params"]}
    generator_ids = {id(p) for group in optimizers["generator"].param_groups for p in group["params"]}
    assert fake_ids == {id(p) for p in program.fake_score.parameters()}
    assert generator_ids == {id(p) for p in student.parameters() if p.requires_grad}
    assert not fake_ids & generator_ids
    assert optimizers["fake"].param_groups[0]["lr"] == 5.0e-6
    assert optimizers["generator"].param_groups[0]["lr"] == 1.0e-5
    names = set(student.trainable_parameter_names)
    assert any("lm_expert" in name for name in names)
    assert not any("vlm_with_expert.vlm" in name or "state_proj" in name for name in names)


def test_generator_loss_backpropagates_into_student_only_and_reuses_one_teacher_condition(monkeypatch) -> None:
    program, student, teacher = toy_program()
    batch = toy_batch()
    schedule = AnchorSchedule(times=torch.tensor([1.0, 0.7, 0.4]), kind="dynamic", time_shift_gamma=1.0)
    states = torch.randn(3, 3, 50, 32)
    velocities = torch.randn(3, 3, 50, 32)
    trajectory = BackwardTrajectory(times=schedule.times, states=states, velocities=velocities)
    indices = torch.tensor([0, 2, 1])
    monkeypatch.setattr(program, "_simulate", lambda condition, generator=None: (schedule, trajectory, indices, {}))
    target_time = torch.tensor([0.5, 0.9, 0.1])
    monkeypatch.setattr(program, "_sample_time", lambda batch_size, device: target_time.clone())
    recorded: list[tuple[str, torch.Tensor]] = []
    original = program._distribution_matching_term

    def spy(student_clean, valid_student, teacher_condition, *, label):
        recorded.append((label, student_clean.detach().clone()))
        return original(student_clean, valid_student, teacher_condition, label=label)

    monkeypatch.setattr(program, "_distribution_matching_term", spy)
    loss, metrics = program.loss(batch, "generator")
    assert torch.isfinite(loss)
    loss.backward()
    assert teacher.encode_calls == 1
    assert all(p.grad is None for p in program.fake_score.parameters())
    assert all(p.grad is None for p in teacher.policy.parameters())
    trainable = [p for p in student.parameters() if p.requires_grad]
    assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in trainable)
    assert all(p.grad is None for p in student.parameters() if not p.requires_grad)
    program.validate_phase_gradients("generator")

    labels = [label for label, _ in recorded]
    assert labels == ["dm", "cdm"]
    anchor_state, anchor_velocity, anchor_time = trajectory.at(indices)
    with torch.no_grad():
        # Go through student.velocity, not student.flow.velocity: the toy backbone reads its
        # condition, exactly so that a wrongly cached condition would change these expectations.
        condition = student.encode_condition(student.preprocess_observation(batch))
        expected_dm = rectified_flow_clean_prediction(
            anchor_state, anchor_time, student.velocity(condition, anchor_state, anchor_time)
        )
        off_state = off_trajectory_point(anchor_state, anchor_velocity, anchor_time, target_time)
        expected_cdm = rectified_flow_clean_prediction(
            off_state, target_time, student.velocity(condition, off_state, target_time)
        )
    assert torch.allclose(recorded[0][1], expected_dm, atol=1e-6)
    assert torch.allclose(recorded[1][1], expected_cdm, atol=1e-6)
    assert {"dm/loss", "cdm/loss", "generator_total_loss", "cdm/stride_mean", "generated/chunk_smoothness"} <= set(metrics)
    assert metrics["cdm/stride_mean"] == pytest.approx(float((target_time - anchor_time).mean()))


def test_fake_loss_targets_on_trajectory_anchor_prediction_and_updates_fake_only(monkeypatch) -> None:
    program, student, teacher = toy_program()
    batch = toy_batch()
    captured: dict[str, torch.Tensor] = {}
    import cdm_policy.methods.cdm.program as module

    original = module.fake_score_velocity_loss

    def spy(predicted_velocity, clean, noise, valid):
        captured["clean"] = clean.detach().clone()
        return original(predicted_velocity, clean, noise, valid)

    monkeypatch.setattr(module, "fake_score_velocity_loss", spy)
    loss, metrics = program.loss(batch, "fake")
    loss.backward()
    assert all(p.grad is None for p in student.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in program.fake_score.parameters())
    program.validate_phase_gradients("fake")
    # The clean target is an on-trajectory anchor prediction mapped through the bridge. The 25 padded
    # DIMENSIONS are structural zeros, but the padded TIMESTEPS must keep the student's prediction:
    # this tensor is re-noised and fed to PI0.5, whose suffix attention is dense over all 50 action
    # tokens, so zeroing the tail would corrupt the velocity at the executable timesteps.
    assert torch.all(captured["clean"][..., 7:] == 0)
    assert torch.count_nonzero(captured["clean"][:, -4:, :7]) > 0
    assert {"velocity_mse", "backward/num_steps", "teacher_fake_velocity_cosine"} <= set(metrics)
    assert teacher.encode_calls == 1


def test_generator_loss_weights_select_dm_and_cdm_terms() -> None:
    only_cdm, _, _ = toy_program(losses={"dm_weight": 0.0, "cdm_weight": 1.0})
    loss, metrics = only_cdm.loss(toy_batch(), "generator")
    assert torch.isfinite(loss) and "cdm/loss" in metrics and "dm/loss" not in metrics
    only_dm, _, _ = toy_program(losses={"dm_weight": 1.0, "cdm_weight": 0.0})
    loss, metrics = only_dm.loss(toy_batch(), "generator")
    assert torch.isfinite(loss) and "dm/loss" in metrics and "cdm/loss" not in metrics
    both, _, _ = toy_program(losses={"dm_weight": 2.0, "cdm_weight": 3.0})
    torch.manual_seed(0)
    loss, metrics = both.loss(toy_batch(), "generator")
    assert float(loss.detach()) == pytest.approx(2.0 * metrics["dm/loss"] + 3.0 * metrics["cdm/loss"], rel=1e-5)


def test_runtime_gradient_contract_requires_nonzero_expert_gradient() -> None:
    program, student, _ = toy_program()
    with pytest.raises(RuntimeError):
        program.validate_phase_gradients("generator")
    loss, _ = program.loss(toy_batch(), "generator")
    loss.backward()
    program.validate_phase_gradients("generator")
    for name, parameter in student.named_parameters():
        if "lm_expert" in name and parameter.grad is not None:
            parameter.grad.zero_()
    with pytest.raises(RuntimeError, match="action-expert gradient"):
        program.validate_phase_gradients("generator")
    with pytest.raises(ValueError):
        program.validate_phase_gradients("discriminator")


def test_inference_state_dicts_contain_only_raw_and_ema_trainable_deltas_on_cpu() -> None:
    program, student, _ = toy_program()
    expected = {f"student.{key}" for key in resolve_trainable_state_keys(student)}
    raw = program.inference_state_dict()
    auxiliary = program.inference_auxiliary_state_dict()
    assert set(raw) == expected
    assert set(auxiliary) == {"student_ema"} and set(auxiliary["student_ema"]) == expected
    assert all(value.device.type == "cpu" and value.dtype == torch.float32 for value in raw.values())
    assert all(torch.equal(raw[key], auxiliary["student_ema"][key]) for key in expected)
    disabled, _, _ = toy_program(ema={"enabled": False, "decay": 0.0})
    assert disabled.inference_auxiliary_state_dict() is None
    assert disabled.ema is None


def test_ema_uses_reference_warmup_decay_and_lerp_update() -> None:
    assert StudentEMA.effective_decay(0, 0.999) == pytest.approx(0.1)
    assert StudentEMA.effective_decay(1, 0.999) == pytest.approx(2.0 / 11.0)
    assert StudentEMA.effective_decay(100_000, 0.999) == pytest.approx(0.999)
    student = ToyStudent()
    student.configure_trainable("expert_only")
    ema = StudentEMA(student, decay=0.999)
    before = {key: value.clone() for key, value in ema.tensors().items()}
    with torch.no_grad():
        for parameter in student.parameters():
            if parameter.requires_grad:
                parameter.add_(1.0)
    decay = ema.update(student, step=1)
    assert decay == pytest.approx(2.0 / 11.0)
    state = student.state_dict()
    for key, shadow in ema.tensors().items():
        expected = decay * before[key] + (1.0 - decay) * state[key]
        assert torch.allclose(shadow, expected, atol=1e-6)
    assert int(ema.update_count) == 1
    payload = ema.state_dict()
    assert "ema._extra_state" not in payload and "_extra_state" in payload
    fresh = StudentEMA(student, decay=0.999)
    fresh.load_state_dict(payload)
    assert all(torch.equal(a, b) for a, b in zip(fresh.tensors().values(), ema.tensors().values(), strict=True))
    assert int(fresh.update_count) == 1
    mismatched = StudentEMA(student, decay=0.9)
    with pytest.raises(RuntimeError):
        mismatched.load_state_dict(payload)


def test_after_optimizer_step_updates_ema_only_for_generator_updates() -> None:
    program, student, _ = toy_program()
    assert program.after_optimizer_step("fake", optimizer_update_count=1) == {}
    before = {key: value.clone() for key, value in program.ema.tensors().items()}
    with torch.no_grad():
        for parameter in student.parameters():
            if parameter.requires_grad:
                parameter.mul_(0.0)
    metrics = program.after_optimizer_step("generator", optimizer_update_count=1)
    assert metrics["ema/decay"] == pytest.approx(2.0 / 11.0) and metrics["ema/update_count"] == 1.0
    assert any(not torch.equal(before[key], value) for key, value in program.ema.tensors().items())


def test_validation_probe_is_deterministic_and_leaves_training_rng_untouched() -> None:
    program, _, _ = toy_program()
    batch = toy_batch()
    torch.manual_seed(123)
    rng_before = torch.get_rng_state()
    with torch.no_grad():
        first_loss, first = program.validation_loss(batch)
        assert torch.equal(torch.get_rng_state(), rng_before)
        second_loss, second = program.validation_loss(batch)
    assert float(first_loss) == pytest.approx(float(second_loss))
    assert first.keys() == second.keys()
    for key in first:
        assert first[key] == pytest.approx(second[key], rel=1e-5, abs=1e-7), key
    assert {"fixed_probe/fake_score_loss", "fixed_probe/generator_loss", "fixed_probe/generator/dm/loss"} <= set(first)
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_promotion_to_float32_masters_makes_small_adamw_updates_effective() -> None:
    torch.manual_seed(0)
    frozen = nn.Linear(4, 4).to(torch.bfloat16).requires_grad_(False)
    stuck = nn.Linear(4, 4).to(torch.bfloat16)
    with torch.no_grad():
        stuck.weight.fill_(0.5)
    optimizer = torch.optim.AdamW(stuck.parameters(), lr=1e-5)
    stuck(torch.randn(2, 4, dtype=torch.bfloat16)).float().sum().backward()
    optimizer.step()
    assert torch.all(stuck.weight == 0.5)  # the update is below half a BF16 ulp and rounds away
    promoted = nn.Linear(4, 4).to(torch.bfloat16)
    with torch.no_grad():
        promoted.weight.fill_(0.5)
    container = nn.ModuleDict({"frozen": frozen, "promoted": promoted})
    report = promote_trainable_parameters_to_float32(container)
    assert report["promoted_parameters_by_source_dtype"] == {"torch.bfloat16": 20}
    assert frozen.weight.dtype == torch.bfloat16 and promoted.weight.dtype == torch.float32
    assert_trainable_parameters_float32(container, "toy")
    optimizer = torch.optim.AdamW(promoted.parameters(), lr=1e-5)
    promoted(torch.randn(2, 4)).sum().backward()
    optimizer.step()
    assert torch.any(promoted.weight != 0.5)


def test_program_promotes_bf16_student_expert_and_records_the_report() -> None:
    from cdm_policy.methods.cdm.program import CDMProgram
    from _toys import ToyFakeScore, ToyTeacher, toy_bridge

    student = ToyStudent()
    student.flow.vlm_with_expert.lm_expert.to(torch.bfloat16)
    teacher = ToyTeacher()
    program = CDMProgram(
        student=student, teacher=teacher, bridge=toy_bridge(), config=cdm_section(), fake_score=ToyFakeScore(teacher)
    )
    assert all(p.dtype == torch.float32 for p in student.parameters() if p.requires_grad)
    assert program.precision_report["student"]["promoted_parameters_by_source_dtype"]["torch.bfloat16"] > 0
    provenance = program.extra_provenance()
    assert "L_DM" in provenance["objective"] and "no GAN" in provenance["objective"]
    assert provenance["conditioning_states"].startswith("expert dataset observations only")
