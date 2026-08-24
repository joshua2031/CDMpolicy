"""Language-CFG on the frozen PI0.5 teacher: exact mixing math, gated configuration, plain-path parity."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor

from cdm_policy.config import ConfigError, load_config, validate_config
from cdm_policy.evaluation.policy import PI05InferencePolicy


class _StubTeacher:
    """Constant-velocity teacher whose conditional and unconditional branches differ."""

    conditional_velocity = 0.3
    unconditional_velocity = 0.1

    def __init__(self, batch_size: int = 2) -> None:
        self.device = torch.device("cpu")
        self.policy = object()  # no .reset attribute, exercised by PI05InferencePolicy.reset
        self.batch_size = batch_size
        self.encode_calls: list[bool] = []
        self.sample_calls = 0

    def preprocess_observation(self, canonical_batch: dict[str, Any]) -> dict[str, Any]:
        return canonical_batch

    def encode_condition(self, processed: dict[str, Any], *, language_free: bool = False) -> Any:
        self.encode_calls.append(language_free)
        return SimpleNamespace(batch_size=self.batch_size, language_free=language_free)

    def velocity(self, condition: Any, x_t: Tensor, t: Tensor) -> Tensor:
        base = self.unconditional_velocity if condition.language_free else self.conditional_velocity
        return torch.full_like(x_t, base)

    def sample(self, condition: Any, noise: Tensor, num_steps: int, step_callback=None) -> Tensor:
        self.sample_calls += 1
        for _ in range(num_steps):
            if step_callback is not None:
                step_callback()
        # Exact integral of the constant conditional velocity from t=1 to t=0.
        return noise - self.conditional_velocity

    def postprocess_action(self, normalized: Tensor) -> Tensor:
        return normalized[..., :7]


def test_guided_plan_matches_the_velocity_mixing_formula_exactly() -> None:
    scale = 2.5
    teacher = _StubTeacher()
    policy = PI05InferencePolicy(teacher, num_steps=4, guidance_scale=scale)
    ticks = []
    actions = policy.plan({"observation.state": torch.zeros(2, 8)}, noise_seed=11, step_callback=lambda: ticks.append(1))

    # Constant velocities integrate exactly: x0 = z - (v_u + scale * (v_c - v_u)).
    mixed = _StubTeacher.unconditional_velocity + scale * (
        _StubTeacher.conditional_velocity - _StubTeacher.unconditional_velocity
    )
    generator = torch.Generator(device="cpu").manual_seed(11)
    noise = torch.randn(2, 50, 32, dtype=torch.float32, generator=generator)
    assert torch.allclose(actions, (noise - mixed)[..., :7], atol=1e-6)
    assert teacher.sample_calls == 0, "the guided path must not use the plain sampler"
    assert teacher.encode_calls == [False, True], "one conditional and one language-free encode"
    assert len(ticks) == 4


@pytest.mark.parametrize("scale", [None, 1.0])
def test_plain_and_unit_scale_take_the_official_sampler_path(scale) -> None:
    teacher = _StubTeacher()
    policy = PI05InferencePolicy(teacher, num_steps=3, guidance_scale=scale)
    actions = policy.plan({"observation.state": torch.zeros(2, 8)}, noise_seed=11)
    generator = torch.Generator(device="cpu").manual_seed(11)
    noise = torch.randn(2, 50, 32, dtype=torch.float32, generator=generator)
    assert torch.allclose(actions, (noise - _StubTeacher.conditional_velocity)[..., :7], atol=1e-6)
    assert teacher.sample_calls == 1
    assert teacher.encode_calls == [False], "no language-free encode on the plain path"


def test_guidance_scale_must_be_positive() -> None:
    with pytest.raises(ValueError, match="guidance_scale"):
        PI05InferencePolicy(_StubTeacher(), num_steps=4, guidance_scale=0.0)


def test_probe_config_is_valid_and_gates_are_fail_closed() -> None:
    base = load_config("configs/evaluation/pi05_guidance_probe.yaml")
    assert base["policy"]["guidance_scale"] == 1.0

    guided = copy.deepcopy(base)
    guided["policy"]["guidance_scale"] = 2.0
    validate_config(guided)  # classified as a guidance experiment, so any positive scale is fine

    unclassified = copy.deepcopy(base)
    unclassified["policy"]["guidance_scale"] = 2.0
    unclassified["policy"]["classification"] = "just a run"
    with pytest.raises(ConfigError, match="guidance experiment"):
        validate_config(unclassified)

    negative = copy.deepcopy(base)
    negative["policy"]["guidance_scale"] = -1.0
    with pytest.raises(ConfigError, match="positive"):
        validate_config(negative)

    # The official teacher configuration stays pure: no guidance fields allowed elsewhere.
    smolvla = load_config("configs/evaluation/smolvla_official10.yaml")
    smolvla["policy"]["guidance_scale"] = 2.0
    with pytest.raises(ConfigError):
        validate_config(smolvla)


def test_official_sampler_progress_hook_never_replaces_the_velocity() -> None:
    """A forward hook that returns a value replaces the module output; tqdm.update() returns True."""

    from cdm_policy.evaluation.policy import InferencePolicy

    class _Flow(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_out_proj = torch.nn.Identity()

    class _Policy:
        def __init__(self, flow: _Flow) -> None:
            self.model = flow

        def reset(self) -> None:
            return None

        def predict_action_chunk(self, batch: dict[str, Any], noise: Tensor) -> Tensor:
            # Route a known tensor through the hooked module the way denoise_step does.
            return self.model.action_out_proj(torch.full((noise.shape[0], 50, 7), 0.25))

    class _Student(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.flow = _Flow()
            self.policy = _Policy(self.flow)
            self.device = torch.device("cpu")

        def preprocess_observation(self, batch: dict[str, Any]) -> dict[str, Any]:
            return batch

        def postprocessor(self, values: Tensor) -> Tensor:
            return values

    student = _Student()
    policy = InferencePolicy(student, method="smolvla", num_steps=10, time_shift_gamma=1.0, sampler_mode="official")
    ticks = []

    # A callback that returns a truthy value, exactly like tqdm.update() on a redraw.
    def truthy_callback() -> bool:
        ticks.append(1)
        return True

    actions = policy.plan({"observation.state": torch.zeros(2, 8)}, noise_seed=3, step_callback=truthy_callback)
    assert isinstance(actions, Tensor), "the progress hook replaced the module output"
    assert torch.allclose(actions, torch.full((2, 50, 7), 0.25))
    assert ticks, "the progress callback never fired"
    assert not student.flow.action_out_proj._forward_hooks, "the hook outlived the plan call"
