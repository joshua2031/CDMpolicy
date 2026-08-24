"""Small CPU fakes shared by the fast CDM tests (never presented as research results)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor, nn

from cdm_policy.backends.action_coordinates import ActionCoordinateBridge, ActionNormalizer
from cdm_policy.backends.lerobot.smolvla_student import LeRobotSmolVLAStudent, SmolVLAConditionCache
from cdm_policy.methods.cdm.fake_scores import PI05CloneFakeScore

REVISION_A = "a" * 40
REVISION_B = "b" * 40


class _ToyFlowModel(nn.Module):
    """Stands in for ``policy.model``: heads, a tiny expert, and a frozen VLM proxy."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.action_in_proj = nn.Linear(32, hidden)
        self.action_time_mlp_in = nn.Linear(1, hidden)
        self.action_time_mlp_out = nn.Linear(hidden, hidden)
        self.action_out_proj = nn.Linear(hidden, 32)
        self.vlm_with_expert = nn.Module()
        self.vlm_with_expert.lm_expert = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.vlm_with_expert.vlm = nn.Linear(4, 4)
        self.state_proj = nn.Linear(8, hidden)

    def velocity(self, x_t: Tensor, time: Tensor) -> Tensor:
        embedding = self.action_time_mlp_out(torch.tanh(self.action_time_mlp_in(time.float()[:, None])))
        hidden = self.action_in_proj(x_t.float()) + embedding[:, None, :]
        hidden = self.vlm_with_expert.lm_expert(hidden)
        return self.action_out_proj(hidden)


class _ToyPolicy(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.model = _ToyFlowModel(hidden)
        self.config = SimpleNamespace(chunk_size=50, max_action_dim=32, num_steps=10)
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


def _identity_processor(batch: dict[str, Any]) -> dict[str, Any]:
    return batch


def _identity_postprocessor(value: Tensor) -> Tensor:
    return value


def _observation_signature(state: Tensor) -> Tensor:
    """A per-row [B,1,1] value derived from the observation, broadcastable over [B,50,32]."""

    return 0.01 * state.float().sum(dim=-1)[:, None, None]


class ToyStudent(LeRobotSmolVLAStudent):
    """A SmolVLA-shaped student whose velocity is a tiny MLP; the prefix cache is a placeholder."""

    def __init__(self, policy: nn.Module | None = None) -> None:
        super().__init__(
            policy or _ToyPolicy(),
            _identity_processor,
            _identity_postprocessor,
            model_id="toy/smolvla",
            model_revision=REVISION_A,
            processor_revision=REVISION_A,
            device="cpu",
        )
        self.velocity_calls: list[Tensor] = []
        self.encode_calls = 0

    def preprocess_observation(self, canonical_batch: dict[str, Any]) -> dict[str, Any]:
        return canonical_batch

    def encode_condition(self, processed_batch: dict[str, Any]) -> SmolVLAConditionCache:
        self.encode_calls += 1
        state = torch.as_tensor(processed_batch["observation.state"]).float()
        batch_size = int(state.shape[0])
        return SmolVLAConditionCache(
            prefix_pad_masks=torch.ones(batch_size, 1, dtype=torch.bool),
            # Stand-in for a real prefix cache: a per-row signature of the observation, so a velocity
            # evaluated against the wrong microbatch's condition produces a different answer.
            past_key_values=_observation_signature(state),
            batch_size=batch_size,
            prefix_length=1,
            model_revision=self.model_revision,
            processor_revision=self.processor_revision,
            dtype="torch.float32",
            device="cpu",
        )

    def velocity(self, condition: SmolVLAConditionCache, x_t: Tensor, t: Tensor) -> Tensor:
        if t.ndim == 0:
            t = t.expand(condition.batch_size)
        self.velocity_calls.append(t.detach().clone())
        return self.flow.velocity(x_t, t) + condition.past_key_values


class ToyTeacher:
    """Frozen PI0.5-shaped teacher with a deterministic affine velocity and a call counter."""

    def __init__(self, scale: float = 0.5) -> None:
        self.policy = nn.Module()
        self.policy.model = nn.Linear(32, 32)
        self.policy.requires_grad_(False)
        self.device = torch.device("cpu")
        self.model_id = "toy/pi05"
        self.model_revision = REVISION_B
        self.processor_revision = REVISION_B
        self.scale = scale
        self.encode_calls = 0
        self.dropped_camera_features: tuple[str, ...] = ()

    def preprocess_observation(self, canonical_batch: dict[str, Any]) -> dict[str, Any]:
        return canonical_batch

    def encode_condition(self, processed_batch: dict[str, Any]) -> SimpleNamespace:
        self.encode_calls += 1
        state = torch.as_tensor(processed_batch["observation.state"]).float()
        batch_size = int(state.shape[0])
        return SimpleNamespace(
            batch_size=batch_size,
            prefix_pad_masks=torch.ones(batch_size, 1, dtype=torch.bool),
            fingerprint=(),
            signature=_observation_signature(state),
        )

    @torch.no_grad()
    def velocity(self, condition: Any, x_t: Tensor, t: Tensor) -> Tensor:
        return (self.scale * x_t + condition.signature).detach()


class ToyFakeScore(PI05CloneFakeScore):
    """PI0.5-clone-typed fake score implemented as one trainable linear map."""

    classification = "toy fake score"

    def __init__(self, teacher: ToyTeacher) -> None:  # noqa: D107 - deliberately skips the clone constructor
        nn.Module.__init__(self)
        self._condition_builder = teacher
        self.linear = nn.Linear(32, 32)
        self.device = teacher.device
        self.model_id = teacher.model_id
        self.model_revision = teacher.model_revision
        self.processor_revision = teacher.processor_revision
        self.parameter_report = {"trainable_fake_score_parameters": sum(p.numel() for p in self.parameters())}

    def verify_initialization(self) -> None:
        return None

    def forward(self, condition: Any, x_t: Tensor, time: Tensor) -> Tensor:
        return self.linear(x_t.float()) + 0.1 * time.float()[:, None, None] + condition.signature


def toy_bridge() -> ActionCoordinateBridge:
    student = ActionNormalizer("MEAN_STD", {"mean": torch.zeros(7), "std": torch.ones(7)})
    teacher = ActionNormalizer("MEAN_STD", {"mean": 0.1 * torch.arange(7.0), "std": torch.full((7,), 2.0)})
    return ActionCoordinateBridge(student, teacher)


def cdm_section(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "student_fine_tuning": "expert_only",
        "fake_score_variant": "pi05_clone",
        "fake_score_master_dtype": "float32",
        "fake_updates_per_generator": 2,
        "generator_learning_rate": 1.0e-5,
        "fake_score_learning_rate": 5.0e-6,
        "teacher_device": "cpu",
        "teacher_dtype": "float32",
        "fake_score_device": "cpu",
        "schedule": {
            "kind": "dynamic",
            "max_steps": 4,
            "inner_minimum_time": 0.25,
            "inner_maximum_time": 0.95,
            "time_shift_gamma": 1.0,
        },
        "time_sampling": {"minimum_time": 0.02, "maximum_time": 0.98},
        "losses": {"dm_weight": 1.0, "cdm_weight": 1.0, "normalizer_floor": 0.1, "normalizer_epsilon": 1.0e-8},
        "ema": {"enabled": True, "decay": 0.999},
        "inference": {"num_steps": 4},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    return config


def toy_batch(batch_size: int = 3, padded: int = 4) -> dict[str, Any]:
    is_pad = torch.zeros(batch_size, 50, dtype=torch.bool)
    if padded:
        is_pad[:, -padded:] = True
    return {
        "observation.state": torch.randn(batch_size, 8),
        "action_is_pad": is_pad,
        "task": ["toy task"] * batch_size,
    }


def toy_program(**overrides: Any):
    from cdm_policy.methods.cdm.program import CDMProgram

    teacher = ToyTeacher()
    student = ToyStudent()
    program = CDMProgram(
        student=student,
        teacher=teacher,
        bridge=toy_bridge(),
        config=cdm_section(**overrides),
        fake_score=ToyFakeScore(teacher),
    )
    return program, student, teacher


__all__ = [
    "REVISION_A",
    "REVISION_B",
    "ToyFakeScore",
    "ToyStudent",
    "ToyTeacher",
    "cdm_section",
    "toy_batch",
    "toy_bridge",
    "toy_program",
]
