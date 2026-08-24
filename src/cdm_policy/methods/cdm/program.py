"""Continuous-Time Distribution Matching program: dynamic-schedule Euler simulation, DM + CDM, PI0.5 fake score.

The generator objective is ``L = dm_weight * L_DM + cdm_weight * L_CDM`` (paper eq. 4 and 9) with the CA
term disabled (guidance alpha = 0, so no unconditional PI0.5 forward exists). The fake score is a PI0.5
suffix clone trained with the flow-matching loss on re-noised on-trajectory student predictions. There
is no GAN, no SFT/data loss, and no student rollout replay: every phase conditions on expert observations.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from cdm_policy.backends.action_coordinates import ActionCoordinateBridge, safe_device_transfer
from cdm_policy.backends.lerobot.pi05_teacher import LeRobotPI05Teacher, PI05ConditionCache
from cdm_policy.backends.lerobot.smolvla_student import (
    LeRobotSmolVLAStudent,
    SmolVLAConditionCache,
    resolve_trainable_state_keys,
)
from cdm_policy.data.rollout_observations import (
    CONDITIONING_SOURCE_KEY,
    RolloutObservationStore,
    rollout_batch_seed,
)
from cdm_policy.methods.cdm.conditions import PhaseConditionCache
from cdm_policy.methods.cdm.ema import StudentEMA
from cdm_policy.methods.cdm.fake_scores import PI05CloneFakeScore
from cdm_policy.methods.cdm.losses import (
    distribution_matching_loss,
    fake_score_velocity_loss,
    masked_mean,
    off_trajectory_point,
)
from cdm_policy.methods.cdm.precision import (
    assert_trainable_parameters_float32,
    promote_trainable_parameters_to_float32,
)
from cdm_policy.methods.cdm.schedule import (
    AnchorSchedule,
    fixed_anchor_schedule,
    sample_anchor_indices,
    sample_dynamic_anchor_schedule,
)
from cdm_policy.methods.cdm.simulation import BackwardTrajectory, simulate_backward_euler
from cdm_policy.methods.flow_objectives import (
    corrupt_rectified_flow,
    executable_coordinate_mask,
    rectified_flow_clean_prediction,
    sample_uniform_time,
)
from cdm_policy.training.engine import TrainingProgram

_REMOVED_FIELDS = {
    "data_weight": "CDM has no SFT/data loss",
    "gan_weight": "CDM for VLA has no GAN",
    "discriminator": "CDM for VLA has no discriminator",
    "guidance_classifier_weight": "CDM for VLA has no classifier guidance",
    "guidance_scale": "the CA term is disabled (alpha=0); no unconditional PI0.5 forward exists",
    "cfg": "the CA term is disabled (alpha=0); no unconditional PI0.5 forward exists",
    "ca_weight": "the CA term is disabled (alpha=0); no unconditional PI0.5 forward exists",
    "student_rollout_replay": "conditioning uses expert observations only",
    "discrete_outer_steps": "use schedule.max_steps and inference.num_steps",
    "student_time_shift_gamma": "use schedule.time_shift_gamma",
    "student_training_mode": "CDM always uses dynamic-schedule Euler backward simulation",
    "vsd_normalization": "CDM uses the target-shifted kernel with losses.normalizer_floor",
}
_PROBE_SEED = 0xC0D1


def _cosine(left: Tensor, right: Tensor, valid: Tensor | None = None) -> Tensor:
    """Cosine over the executable coordinates only.

    Unmasked, 25 of the 32 action dimensions are structural padding where any two PI0.5-shaped
    tensors agree trivially, which floors the statistic near 1 and hides real divergence. Zeros
    contribute to neither the dot product nor the norms, so masking is exact rather than a reweighting.
    """

    a = left.detach().float()
    b = right.detach().float()
    if valid is not None:
        mask = valid.to(a.dtype)
        a, b = a * mask, b * mask
    return F.cosine_similarity(a.flatten(1), b.flatten(1))


def _time_binned_metrics(prefix: str, time: Tensor, values: Tensor, *, bins: int = 5) -> dict[str, float]:
    if time.ndim != 1 or values.shape != time.shape:
        raise ValueError("time-binned diagnostics require [B] times and values")
    indices = torch.clamp((time.detach().float() * bins).long(), max=bins - 1)
    result: dict[str, float] = {}
    for index in range(bins):
        selected = indices == index
        result[f"{prefix}/bin_{index}_fraction"] = float(selected.float().mean())
        if bool(torch.any(selected)):
            result[f"{prefix}/bin_{index}_value"] = float(values.detach().float()[selected].mean())
    return result


def _tensor_metrics(prefix: str, value: Tensor) -> dict[str, float]:
    detached = value.detach().float()
    return {
        f"{prefix}/mean": float(detached.mean()),
        f"{prefix}/std": float(detached.std(unbiased=False)),
        f"{prefix}/norm": float(torch.linalg.vector_norm(detached.flatten(1), dim=1).mean()),
    }


def _quantile_metrics(prefix: str, value: Tensor) -> dict[str, float]:
    flat = value.detach().float().flatten()
    quantiles = torch.quantile(flat, torch.tensor([0.5, 0.95], device=flat.device))
    return {
        f"{prefix}_mean": float(flat.mean()),
        f"{prefix}_min": float(flat.min()),
        f"{prefix}_p50": float(quantiles[0]),
        f"{prefix}_p95": float(quantiles[1]),
    }


class CDMProgram(TrainingProgram):
    """CDM distillation of a frozen PI0.5 teacher into a SmolVLA student with a PI0.5-clone fake score."""

    def __init__(
        self,
        *,
        student: LeRobotSmolVLAStudent,
        teacher: LeRobotPI05Teacher,
        bridge: ActionCoordinateBridge,
        config: dict[str, Any],
        fake_score: PI05CloneFakeScore,
        rollout_store: RolloutObservationStore | None = None,
    ) -> None:
        super().__init__()
        for field, reason in _REMOVED_FIELDS.items():
            if field in config:
                raise ValueError(f"cdm.{field} is not a CDM field: {reason}")
        if str(config.get("fake_score_variant", "pi05_clone")) != "pi05_clone":
            raise ValueError("CDM requires fake_score_variant pi05_clone")
        if not isinstance(fake_score, PI05CloneFakeScore):
            raise TypeError("CDM requires a PI05CloneFakeScore fake score")
        self.student = student
        self.teacher = teacher
        self.bridge = bridge
        self.fake_score = fake_score
        self.cdm_config = dict(config)
        self.schedule_config = dict(config["schedule"])
        self.time_config = dict(config["time_sampling"])
        self.loss_config = dict(config["losses"])
        self.ema_config = dict(config.get("ema", {"enabled": False, "decay": 0.0}))
        self.inference_config = dict(config.get("inference", {"num_steps": 4}))
        self.fake_classification = fake_score.classification
        self.student_fine_tuning = str(config["student_fine_tuning"])
        self.fake_score_master_dtype = str(config.get("fake_score_master_dtype", "float32"))
        if self.fake_score_master_dtype not in {"float32", "bfloat16"}:
            raise ValueError("fake_score_master_dtype must be float32 or bfloat16")
        if self.schedule_config.get("kind", "dynamic") not in {"dynamic", "fixed"}:
            raise ValueError("schedule.kind must be dynamic or fixed")
        if int(config["fake_updates_per_generator"]) < 1:
            raise ValueError("fake_updates_per_generator must be positive")
        self.dm_weight = float(self.loss_config["dm_weight"])
        self.cdm_weight = float(self.loss_config["cdm_weight"])
        if self.dm_weight < 0 or self.cdm_weight < 0 or (self.dm_weight == 0 and self.cdm_weight == 0):
            raise ValueError("dm_weight and cdm_weight must be nonnegative and not both zero")

        self.student.configure_trainable(self.student_fine_tuning)
        self.precision_report: dict[str, Any] = {
            "student": promote_trainable_parameters_to_float32(self.student),
            "fake_score": (
                promote_trainable_parameters_to_float32(self.fake_score)
                if self.fake_score_master_dtype == "float32"
                else {"promoted_parameters_by_source_dtype": {}, "kept_master_dtype": "bfloat16"}
            ),
        }
        initialize = dict(config.get("initialize_student_from", {}))
        self.student_initialization: dict[str, Any] | None = None
        if initialize:
            self.student_initialization = self._load_student_initialization(
                checkpoint=str(initialize["checkpoint"]),
                weights=str(initialize.get("weights", "ema")),
            )
        self._fake_score_device = next(self.fake_score.parameters()).device
        if self._fake_score_device != torch.device(self.teacher.device):
            raise RuntimeError("the PI0.5 fake score must live on the teacher device to share the prefix cache")
        self.ema: StudentEMA | None = (
            StudentEMA(self.student, decay=float(self.ema_config["decay"]))
            if bool(self.ema_config.get("enabled", False))
            else None
        )
        self._step_context: dict[str, Any] = {
            "global_step": 0,
            "phase": "initialization",
            "phase_occurrence": 0,
            "diagnostics_enabled": True,
        }
        cache_config = dict(config.get("condition_cache", {"enabled": False, "maximum_entries": 8}))
        self._condition_cache_step: int | None = None
        self.condition_cache = PhaseConditionCache(
            enabled=bool(cache_config.get("enabled", False)),
            maximum_entries=int(cache_config.get("maximum_entries", 8)),
        )
        on_policy = dict(config.get("on_policy", {"enabled": False}))
        self._on_policy_enabled = bool(on_policy.get("enabled", False))
        self._on_policy_fraction = float(on_policy.get("fraction", 0.5))
        self._on_policy_seed = int(on_policy.get("batch_seed", 0))
        self.rollout_store = rollout_store
        if self._on_policy_enabled and rollout_store is None:
            raise ValueError("cdm.on_policy.enabled requires a rollout observation store")
        if rollout_store is not None and not self._on_policy_enabled:
            raise ValueError("a rollout store was provided but cdm.on_policy is disabled")
        self._rollout_batch_cache: dict[tuple[int, int], dict[str, Any]] = {}
        self._microbatch_slot: tuple[int, int] | None = None
        self._validate_freezing_contract()

    def _load_student_initialization(self, *, checkpoint: str, weights: str) -> dict[str, Any]:
        """Warm-start the trainable student delta from a previous run's inference checkpoint.

        Must run after ``configure_trainable`` and the FP32 promotion, so the float32 delta lands in
        float32 masters, and before the EMA shadows are created, so they start at the loaded
        weights rather than the hub ones. The evaluation loader's selection logic is imported
        lazily: at module scope it would close an import cycle (evaluation.policy imports
        training.builders, which imports this module).
        """

        from cdm_policy.evaluation.policy import select_checkpoint_delta

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        delta = select_checkpoint_delta(payload, weights=weights)
        state = {key.removeprefix("student."): value for key, value in delta.items()}
        expected = set(resolve_trainable_state_keys(self.student))
        if set(state) != expected:
            raise ValueError(
                "cdm.initialize_student_from delta does not match this configuration's "
                "fine-tuning contract"
            )
        incompatible = self.student.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys or expected.intersection(incompatible.missing_keys):
            raise RuntimeError(
                "failed to apply the complete initialization delta: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        return {"checkpoint": checkpoint, "weights": weights, "format": str(payload.get("format"))}

    # ------------------------------------------------------------------ contracts

    def _validate_freezing_contract(self) -> None:
        teacher_parameters = list(self.teacher.policy.parameters())
        if not teacher_parameters or any(parameter.requires_grad for parameter in teacher_parameters):
            raise RuntimeError("PI0.5 teacher must be completely frozen")
        if any(parameter.grad is not None for parameter in teacher_parameters):
            raise RuntimeError("PI0.5 teacher contains stale gradients")
        if not any(parameter.requires_grad for parameter in self.fake_score.parameters()):
            raise RuntimeError("fake-score model contains no trainable parameters")
        if not any(parameter.requires_grad for parameter in self.student.parameters()):
            raise RuntimeError("SmolVLA student contains no trainable parameters")
        assert_trainable_parameters_float32(self.student, "SmolVLA student")
        if self.fake_score_master_dtype == "float32":
            assert_trainable_parameters_float32(self.fake_score, "PI0.5 fake score")

    @staticmethod
    def _require_module_gradient(module: nn.Module, label: str) -> None:
        gradients = [
            parameter.grad
            for parameter in module.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        if not gradients:
            raise RuntimeError(f"{label} received no gradient")
        if not any(torch.count_nonzero(gradient) > 0 for gradient in gradients):
            raise RuntimeError(f"{label} received only zero gradients")
        if any(not torch.isfinite(gradient).all() for gradient in gradients):
            raise RuntimeError(f"{label} gradient contains NaN/Inf")

    def validate_phase_gradients(self, phase: str) -> None:
        self._validate_freezing_contract()
        frozen_student = [parameter for parameter in self.student.parameters() if not parameter.requires_grad]
        if any(parameter.grad is not None for parameter in frozen_student):
            raise RuntimeError("frozen SmolVLA parameters unexpectedly received gradients")
        if phase == "fake":
            self._require_module_gradient(self.fake_score, "fake-score model")
        elif phase == "generator":
            self._require_module_gradient(self.student, "SmolVLA student")
            if self.student_fine_tuning == "expert_only":
                expert_gradients = [
                    parameter.grad
                    for name, parameter in self.student.named_parameters()
                    if "lm_expert" in name and parameter.requires_grad and parameter.grad is not None
                ]
                if not expert_gradients or not any(torch.count_nonzero(g) > 0 for g in expert_gradients):
                    raise RuntimeError("expert_only fine-tuning produced no SmolVLA action-expert gradient")
        else:
            raise ValueError(f"unknown CDM phase: {phase}")

    # ------------------------------------------------------------------ engine hooks

    def phase_schedule(self) -> tuple[str, ...]:
        return ("fake",) * int(self.cdm_config["fake_updates_per_generator"]) + ("generator",)

    def backward_loss_scale(self, phase: str) -> float:
        # The fake phase differentiates through the PI0.5 suffix whose compute precision is BF16.
        # A downscale avoids overflowing intermediate backward values; the engine removes it before
        # clipping and AdamW.
        return 2.0**-8 if phase == "fake" else 1.0

    def to(self, *args: Any, **kwargs: Any) -> CDMProgram:
        # Deliberately model-parallel: moving the parent module would migrate the PI0.5 fake suffix
        # off its designated GPU. Only student-owned state moves.
        # Cached conditions hold tensors on the pre-move devices; drop them rather than serve them.
        self.condition_cache.clear()
        self._condition_cache_step = None
        self.student.to(*args, **kwargs)
        self.bridge.to(*args, **kwargs)
        if self.ema is not None:
            self.ema.to(*args, **kwargs)
        fake_devices = {parameter.device for parameter in self.fake_score.parameters()}
        if fake_devices != {self._fake_score_device}:
            raise RuntimeError(
                f"fake-score parameters left their designated device {self._fake_score_device}: "
                f"{sorted(map(str, fake_devices))}"
            )
        return self

    @property
    def student_device(self) -> torch.device:
        return next(self.student.parameters()).device

    def set_step_context(self, **values: Any) -> None:
        self._step_context = dict(values)

    def make_optimizers(self, training: dict[str, Any]) -> dict[str, torch.optim.Optimizer]:
        common = {
            "betas": tuple(training.get("betas", [0.9, 0.999])),
            "weight_decay": float(training["weight_decay"]),
            "eps": float(training.get("epsilon", 1.0e-8)),
        }
        return {
            "fake": torch.optim.AdamW(
                [parameter for parameter in self.fake_score.parameters() if parameter.requires_grad],
                lr=float(self.cdm_config["fake_score_learning_rate"]),
                **common,
            ),
            "generator": torch.optim.AdamW(
                [parameter for parameter in self.student.parameters() if parameter.requires_grad],
                lr=float(self.cdm_config["generator_learning_rate"]),
                **common,
            ),
        }

    def loss(self, batch: dict[str, Any], phase: str) -> tuple[Tensor, dict[str, float]]:
        if phase == "fake":
            return self._fake_loss(batch)
        if phase == "generator":
            return self._generator_loss(batch)
        raise ValueError(f"unknown CDM phase: {phase}")

    def begin_microbatch(self, phase: str, *, global_step: int, microbatch_index: int) -> None:
        """Arm the prefix-condition cache for this microbatch of this global step.

        The trainer replays one fetched microbatch list through every phase, so the frozen prefix of
        a given microbatch is identical in ``fake`` and ``generator``. Arming on the index lets the
        second and third visit reuse the first visit's VLM forwards; advancing the global step drops
        the whole cache so a condition can never outlive the batch it was built from.
        """

        if self._microbatch_slot is not None and self._microbatch_slot[0] != int(global_step):
            self._rollout_batch_cache.clear()
        self._microbatch_slot = (int(global_step), int(microbatch_index))
        if self.condition_cache.enabled and global_step != self._condition_cache_step:
            self.condition_cache.reset_counters()
            self._condition_cache_step = int(global_step)
        self.condition_cache.begin(global_step=global_step, microbatch_index=microbatch_index)

    def prepare_phase_batch(self, batch: dict[str, Any], phase: str) -> dict[str, Any]:
        """Serve rollout-conditioned batches on a deterministic subset of microbatch slots.

        On-policy conditioning replaces the expert observations of some slots with observations the
        student reached in its own rollouts, where the student-teacher divergence the losses close
        actually lives. The slot decision and the batch drawn for it are pure functions of
        (batch_seed, global_step, microbatch_index) -- never of the phase -- so the trainer's replay
        of one microbatch list through every phase presents identical conditioning to each (the
        prefix-condition cache fingerprints exactly that invariant) and a resumed run regenerates
        the same stream with no sampler state in the checkpoint. Rollout batches carry no actions;
        the losses never read them, and the validity mask correctly defaults to all-valid because a
        live observation never straddles an episode boundary the way a dataset window does.
        """

        if not self._on_policy_enabled:
            return batch
        if self._microbatch_slot is None:
            raise RuntimeError("prepare_phase_batch called before begin_microbatch")
        step, micro = self._microbatch_slot
        gate = torch.Generator().manual_seed(
            rollout_batch_seed(self._on_policy_seed + 1, step, micro)
        )
        if float(torch.rand(1, generator=gate)) >= self._on_policy_fraction:
            marked = dict(batch)
            marked[CONDITIONING_SOURCE_KEY] = "expert"
            return marked
        key = (step, micro)
        cached = self._rollout_batch_cache.get(key)
        if cached is None:
            batch_size = int(torch.as_tensor(batch["observation.state"]).shape[0])
            cached = self.rollout_store.sample_batch(
                batch_size, seed=rollout_batch_seed(self._on_policy_seed, step, micro)
            )
            self._rollout_batch_cache[key] = cached
        return cached

    def after_optimizer_step(self, phase: str, *, optimizer_update_count: int) -> dict[str, float]:
        if phase != "generator" or self.ema is None:
            return {}
        decay = self.ema.update(self.student, step=int(optimizer_update_count))
        return {"ema/decay": float(decay), "ema/update_count": float(self.ema.update_count)}

    def inference_state_dict(self) -> dict[str, Tensor]:
        """Save only the trained student delta on top of the immutable hub model."""

        student_state = self.student.state_dict()
        selected = resolve_trainable_state_keys(self.student)
        return {f"student.{name}": student_state[name].detach().cpu() for name in selected}

    def inference_auxiliary_state_dict(self) -> dict[str, dict[str, Tensor]] | None:
        if self.ema is None:
            return None
        return {"student_ema": {f"student.{key}": value for key, value in self.ema.delta_state_dict().items()}}

    def extra_provenance(self) -> dict[str, Any]:
        return {
            "cdm": self.cdm_config,
            "objective": (
                "L = dm_weight * L_DM + cdm_weight * L_CDM with the target-shifted distribution-matching "
                "kernel (frozen PI0.5 real score vs PI0.5-clone fake score); separate fake-score "
                "flow-matching loss; CA term disabled (guidance alpha=0), no GAN, no SFT/data loss"
            ),
            "fake_score_classification": self.fake_classification,
            "fake_score_parameters": getattr(self.fake_score, "parameter_report", None),
            "teacher_device": str(self.teacher.device),
            "student_device": str(self.student_device),
            "precision": {
                "student_master_dtype": "float32",
                "fake_score_master_dtype": self.fake_score_master_dtype,
                **self.precision_report,
            },
            "sampler_identity": (
                "training: dynamic-schedule Euler backward simulation on the student velocity; "
                "evaluation: deterministic Euler on the shifted uniform grid; independent Gaussian noise"
            ),
            "conditioning_states": (
                "expert dataset observations mixed with student rollout observations "
                f"(rollout fraction {self._on_policy_fraction})"
                if self._on_policy_enabled
                else "expert dataset observations only; no student rollout replay"
            ),
            "on_policy_conditioning": (
                {
                    "enabled": True,
                    "fraction": self._on_policy_fraction,
                    "batch_seed": self._on_policy_seed,
                    **self.rollout_store.summary(),
                }
                if self._on_policy_enabled
                else {"enabled": False}
            ),
            "student_initialization": self.student_initialization,
            "prefix_condition_cache": {
                "enabled": self.condition_cache.enabled,
                "maximum_entries": self.condition_cache.maximum_entries,
                "contract": (
                    "one frozen SmolVLA and PI0.5 prefix condition per microbatch, reused across the "
                    "phases of a single global step and dropped when the step advances; every hit is "
                    "verified against a fingerprint of the batch rows"
                ),
            },
            "dropped_teacher_camera_features": list(self.teacher.dropped_camera_features),
            "ema": {"enabled": self.ema is not None, **({"decay": self.ema.decay} if self.ema else {})},
            "reference_deviations": [
                "CA loss omitted (alpha=0)",
                "continuous uniform times on (minimum_time, maximum_time) instead of clamped U(0,1)",
                "no fake-teacher<-student EMA merge (cross-architecture)",
                "no SD3 timestep shift (time_shift_gamma applies instead)",
                "FP32 master weights for trainable parameters",
            ],
            "resource_model": self.cdm_config.get("resource_estimate", {}),
        }

    # ------------------------------------------------------------------ diagnostics hooks

    @staticmethod
    def _gradient_group_metrics(prefix: str, parameters: list[Tensor]) -> dict[str, float]:
        gradients = [parameter.grad.detach().float() for parameter in parameters if parameter.grad is not None]
        if not gradients:
            return {f"gradient/{prefix}/norm": 0.0, f"gradient/{prefix}/nonfinite_fraction": 0.0}
        squared = torch.stack([gradient.square().sum() for gradient in gradients]).sum()
        nonfinite = torch.stack([(~torch.isfinite(gradient)).sum() for gradient in gradients]).sum()
        elements = sum(gradient.numel() for gradient in gradients)
        return {
            f"gradient/{prefix}/norm": float(squared.sqrt()),
            f"gradient/{prefix}/nonfinite_fraction": float(nonfinite.float() / max(1, elements)),
        }

    def gradient_diagnostics(self, phase: str) -> dict[str, float]:
        if not bool(self._step_context.get("diagnostics_enabled", False)):
            return {}
        metrics: dict[str, float] = {}
        # Counters accumulate over a whole global step, so publish them once, from the last phase.
        # Reported per phase they would be sampled mid-step: the first "fake" occurrence is exactly
        # the pass that populates a cold cache, so its hit rate is structurally zero and reads as a
        # broken optimisation.
        if self.condition_cache.enabled and phase == self.phase_schedule()[-1]:
            metrics.update(self.condition_cache.statistics().as_metrics())
        if phase == "fake":
            metrics.update(
                self._gradient_group_metrics(
                    "fake_pi05_suffix",
                    [parameter for parameter in self.fake_score.parameters() if parameter.requires_grad],
                )
            )
        if phase == "generator":
            named = dict(self.student.named_parameters())
            groups = {
                "student_lm_expert": ("lm_expert",),
                "student_action_in_proj": ("action_in_proj",),
                "student_time_mlp": ("action_time_mlp_in", "action_time_mlp_out"),
                "student_action_out_proj": ("action_out_proj",),
            }
            for label, fragments in groups.items():
                parameters = [
                    parameter
                    for name, parameter in named.items()
                    if parameter.requires_grad and any(fragment in name for fragment in fragments)
                ]
                metrics.update(self._gradient_group_metrics(label, parameters))
        return metrics

    def optimizer_step_diagnostics(self, phase: str, optimizer: torch.optim.Optimizer) -> dict[str, float]:
        """Reconstruct the pre-step AdamW parameters analytically to report the relative update size."""

        if not bool(self._step_context.get("diagnostics_enabled", False)):
            return {}
        if phase == "fake":
            module, label = self.fake_score, "fake_score"
        elif phase == "generator":
            module, label = self.student, "student"
        else:
            return {}
        owned = {id(parameter) for parameter in module.parameters() if parameter.requires_grad}
        delta_squares: list[Tensor] = []
        before_squares: list[Tensor] = []
        for group in optimizer.param_groups:
            beta1, beta2 = group["betas"]
            learning_rate = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            decay = 1.0 - learning_rate * weight_decay
            for parameter in group["params"]:
                if id(parameter) not in owned or parameter not in optimizer.state:
                    continue
                state = optimizer.state[parameter]
                if "exp_avg" not in state or "exp_avg_sq" not in state:
                    continue
                step = int(torch.as_tensor(state["step"]).item())
                variance = state.get("max_exp_avg_sq", state["exp_avg_sq"])
                denominator = variance.float().sqrt() / math.sqrt(1.0 - beta2**step)
                denominator = denominator + float(group["eps"])
                adam_update = learning_rate / (1.0 - beta1**step) * state["exp_avg"].float() / denominator
                before = (parameter.detach().float() + adam_update) / decay
                delta = parameter.detach().float() - before
                delta_squares.append(delta.square().sum())
                before_squares.append(before.square().sum())
        if not delta_squares:
            return {f"{label}/parameter_update_ratio": 0.0}
        delta_norm = torch.stack(delta_squares).sum().sqrt()
        parameter_norm = torch.stack(before_squares).sum().sqrt().clamp_min(1.0e-30)
        return {f"{label}/parameter_update_ratio": float(delta_norm / parameter_norm)}

    # ------------------------------------------------------------------ shared pieces

    def _student_condition(self, batch: dict[str, Any]) -> SmolVLAConditionCache:
        return self.condition_cache.get(
            "student",
            batch,
            lambda: self.student.encode_condition(self.student.preprocess_observation(batch)),
        )

    def _teacher_condition(self, batch: dict[str, Any]) -> PI05ConditionCache:
        return self.condition_cache.get(
            "teacher",
            batch,
            lambda: self.teacher.encode_condition(self.teacher.preprocess_observation(batch)),
        )

    def _valid(self, batch: dict[str, Any], device: torch.device) -> Tensor:
        value = batch.get("action_is_pad")
        if value is None:
            batch_size = int(torch.as_tensor(batch["observation.state"]).shape[0])
            return torch.ones(batch_size, 50, device=device, dtype=torch.bool)
        return ~torch.as_tensor(value, device=device).bool()

    def _sample_schedule(self, generator: torch.Generator | None = None) -> AnchorSchedule:
        kind = str(self.schedule_config.get("kind", "dynamic"))
        gamma = float(self.schedule_config.get("time_shift_gamma", 1.0))
        if kind == "fixed":
            return fixed_anchor_schedule(
                num_steps=int(self.schedule_config["max_steps"]), time_shift_gamma=gamma, device=self.student_device
            )
        return sample_dynamic_anchor_schedule(
            max_steps=int(self.schedule_config["max_steps"]),
            inner_minimum_time=float(self.schedule_config["inner_minimum_time"]),
            inner_maximum_time=float(self.schedule_config["inner_maximum_time"]),
            time_shift_gamma=gamma,
            device=self.student_device,
            generator=generator,
        )

    def _sample_time(self, batch_size: int, device: torch.device) -> Tensor:
        return sample_uniform_time(
            batch_size,
            minimum_time=float(self.time_config["minimum_time"]),
            maximum_time=float(self.time_config["maximum_time"]),
            device=device,
        )

    def _simulate(
        self,
        condition: SmolVLAConditionCache,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[AnchorSchedule, BackwardTrajectory, Tensor, dict[str, float]]:
        """Dynamic schedule, gradient-free Euler rollout of the student, and per-sample anchors."""

        schedule = self._sample_schedule(generator)
        noise = torch.randn(
            condition.batch_size,
            self.student.chunk_size,
            self.student.internal_action_dim,
            device=self.student_device,
            dtype=torch.float32,
            generator=generator,
        )
        trajectory = simulate_backward_euler(
            lambda x_t, time: self.student.velocity(condition, x_t, time),
            noise=noise,
            times=schedule.times,
        )
        indices = sample_anchor_indices(
            condition.batch_size, schedule.num_steps, device=self.student_device, generator=generator
        )
        metrics = {
            "backward/num_steps": float(schedule.num_steps),
            "backward/anchor_index_mean": float(indices.float().mean()),
            "backward/anchor_time_mean": float(schedule.times[indices].mean()),
            "backward/pure_noise_anchor_fraction": float((indices == 0).float().mean()),
            "backward/final_state_norm": float(
                torch.linalg.vector_norm(trajectory.states[-1].flatten(1), dim=1).mean()
            ),
        }
        return schedule, trajectory, indices, metrics

    def _distribution_matching_term(
        self,
        student_clean: Tensor,
        valid_student: Tensor,
        teacher_condition: PI05ConditionCache,
        *,
        label: str,
    ) -> tuple[Tensor, dict[str, float], Tensor]:
        """Target-shifted DM kernel on one student clean prediction (student coordinates, with gradient).

        Returns the loss (teacher device), metrics, and the teacher-coordinate prediction that carries the
        student gradient, so callers can probe the first-order gradient cheaply.
        """

        teacher_device = torch.device(self.teacher.device)
        clean_teacher = safe_device_transfer(
            self.bridge.student_to_teacher(student_clean, valid_student).values, teacher_device
        )
        valid = executable_coordinate_mask(safe_device_transfer(valid_student, teacher_device), 32)
        time = self._sample_time(clean_teacher.shape[0], teacher_device)
        noise = torch.randn_like(clean_teacher)
        noised = corrupt_rectified_flow(clean_teacher.detach(), time, noise)
        real_velocity = self.teacher.velocity(teacher_condition, noised, time)
        with torch.no_grad():
            fake_velocity = self.fake_score(
                teacher_condition,
                safe_device_transfer(noised, self._fake_score_device),
                safe_device_transfer(time, self._fake_score_device),
            )
        fake_velocity = safe_device_transfer(fake_velocity.detach(), teacher_device)
        real_clean = rectified_flow_clean_prediction(noised, time, real_velocity)
        fake_clean = rectified_flow_clean_prediction(noised, time, fake_velocity)
        loss, values = distribution_matching_loss(
            clean_teacher,
            real_clean,
            fake_clean,
            valid,
            normalizer_floor=float(self.loss_config["normalizer_floor"]),
            normalizer_epsilon=float(self.loss_config.get("normalizer_epsilon", 1.0e-8)),
        )
        metrics = {
            f"{label}/loss": float(loss.detach()),
            f"{label}/tau_mean": float(time.mean()),
            f"{label}/residual_mean": float(values["residual"].mean()),
            f"{label}/real_fake_l1": float(values["real_fake_l1"].mean()),
            f"{label}/real_fake_cosine": float(values["real_fake_cosine"].mean()),
            f"{label}/target_shift_norm": float(values["target_shift_norm"].mean()),
            f"{label}/weight_at_floor_fraction": float(values["weight_at_floor"].mean()),
            f"{label}/real_clean_norm": float(torch.linalg.vector_norm(real_clean.flatten(1), dim=1).mean()),
            **_quantile_metrics(f"{label}/weight", values["weight"]),
        }
        return loss, metrics, clean_teacher

    # ------------------------------------------------------------------ phases

    def _fake_loss(self, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        """Flow-matching update of the fake score on re-noised on-trajectory student predictions."""

        student_condition = self._student_condition(batch)
        teacher_condition = self._teacher_condition(batch)
        valid_student = self._valid(batch, self.student_device)
        conditioning = str(batch.get(CONDITIONING_SOURCE_KEY, "expert"))
        _, trajectory, indices, simulation_metrics = self._simulate(student_condition)
        anchor_state, anchor_velocity, anchor_time = trajectory.at(indices)
        clean_student = rectified_flow_clean_prediction(anchor_state, anchor_time, anchor_velocity)
        fake_device = self._fake_score_device
        clean = safe_device_transfer(
            self.bridge.student_to_teacher(clean_student, valid_student).values.detach(), fake_device
        )
        valid = executable_coordinate_mask(safe_device_transfer(valid_student, fake_device), 32)
        time = self._sample_time(clean.shape[0], fake_device)
        noise = torch.randn_like(clean)
        noised = corrupt_rectified_flow(clean, time, noise)
        prediction = self.fake_score(teacher_condition, noised, time)
        loss, values = fake_score_velocity_loss(prediction, clean, noise, valid)
        metrics = {
            "velocity_mse": float(loss.detach()),
            f"conditioning/{conditioning}/velocity_mse": float(loss.detach()),
            "target_abs_mean": float(values["target_abs_mean"].mean()),
            **_time_binned_metrics("timestep_fake_mse", time, values["per_sample"]),
            **simulation_metrics,
        }
        if bool(self._step_context.get("diagnostics_enabled", False)):
            with torch.no_grad():
                teacher_velocity = self.teacher.velocity(
                    teacher_condition,
                    safe_device_transfer(noised.detach().float(), torch.device(self.teacher.device)),
                    safe_device_transfer(time.detach().float(), torch.device(self.teacher.device)),
                )
            teacher_velocity = safe_device_transfer(teacher_velocity, prediction.device)
            teacher_clean = rectified_flow_clean_prediction(noised, time, teacher_velocity)
            fake_clean = rectified_flow_clean_prediction(noised, time, prediction.detach())
            metrics.update(
                {
                    "teacher_fake_velocity_cosine": float(
                        _cosine(teacher_velocity, prediction, valid).mean()
                    ),
                    "teacher_fake_clean_prediction_l1": float(
                        masked_mean((teacher_clean - fake_clean).abs(), valid).mean()
                    ),
                }
            )
        return loss, metrics

    def _generator_loss(self, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        """``dm_weight * L_DM`` at the on-trajectory anchor plus ``cdm_weight * L_CDM`` at the extrapolated point."""

        student_condition = self._student_condition(batch)
        teacher_condition = self._teacher_condition(batch)
        valid_student = self._valid(batch, self.student_device)
        conditioning = str(batch.get(CONDITIONING_SOURCE_KEY, "expert"))
        _, trajectory, indices, simulation_metrics = self._simulate(student_condition)
        anchor_state, anchor_velocity, anchor_time = trajectory.at(indices)
        diagnostics_enabled = bool(self._step_context.get("diagnostics_enabled", False))
        metrics: dict[str, float] = dict(simulation_metrics)
        total = torch.zeros((), device=torch.device(self.teacher.device), dtype=torch.float32)
        gradients: dict[str, Tensor] = {}
        canonical_source: Tensor | None = None

        if self.dm_weight > 0:
            dm_velocity = self.student.velocity(student_condition, anchor_state, anchor_time)
            dm_clean = rectified_flow_clean_prediction(anchor_state, anchor_time, dm_velocity)
            dm_loss, dm_metrics, dm_clean_teacher = self._distribution_matching_term(
                dm_clean, valid_student, teacher_condition, label="dm"
            )
            total = total + self.dm_weight * dm_loss
            metrics.update(dm_metrics)
            # Split the two decision-driving diagnostics by conditioning source. Averaged together
            # they would hide exactly what on-policy conditioning is supposed to show: a large
            # real-fake gap on rollout states beside a saturated one on expert states.
            metrics[f"conditioning/{conditioning}/dm_residual"] = dm_metrics["dm/residual_mean"]
            metrics[f"conditioning/{conditioning}/dm_real_fake_l1"] = dm_metrics["dm/real_fake_l1"]
            canonical_source = dm_clean
            if diagnostics_enabled and torch.is_grad_enabled() and dm_clean_teacher.requires_grad:
                gradients["dm"] = torch.autograd.grad(dm_loss, dm_clean_teacher, retain_graph=True)[0]

        if self.cdm_weight > 0:
            target_time = self._sample_time(anchor_state.shape[0], self.student_device)
            off_state = off_trajectory_point(anchor_state, anchor_velocity, anchor_time, target_time)
            cdm_velocity = self.student.velocity(student_condition, off_state, target_time)
            cdm_clean = rectified_flow_clean_prediction(off_state, target_time, cdm_velocity)
            cdm_loss, cdm_metrics, cdm_clean_teacher = self._distribution_matching_term(
                cdm_clean, valid_student, teacher_condition, label="cdm"
            )
            total = total + self.cdm_weight * cdm_loss
            metrics.update(cdm_metrics)
            metrics.update(
                {
                    "cdm/t_prime_mean": float(target_time.mean()),
                    "cdm/stride_mean": float((target_time - anchor_time).mean()),
                    "cdm/stride_abs_mean": float((target_time - anchor_time).abs().mean()),
                    "cdm/extrapolation_l2": float(
                        torch.linalg.vector_norm((off_state - anchor_state).flatten(1), dim=1).mean()
                    ),
                }
            )
            if canonical_source is None:
                canonical_source = cdm_clean
            if diagnostics_enabled and torch.is_grad_enabled() and cdm_clean_teacher.requires_grad:
                gradients["cdm"] = torch.autograd.grad(cdm_loss, cdm_clean_teacher, retain_graph=True)[0]

        for name, gradient in gradients.items():
            metrics[f"{name}/clean_gradient_norm"] = float(
                torch.linalg.vector_norm(gradient.flatten(1), dim=1).mean()
            )
        if len(gradients) == 2:
            metrics["dm_cdm_gradient_cosine"] = float(_cosine(gradients["dm"], gradients["cdm"]).mean())

        if canonical_source is not None:
            canonical = self.bridge.student_to_canonical(canonical_source.detach()).detach().float()
            metrics.update(_tensor_metrics("generated/action", canonical))
            for index in range(canonical.shape[-1]):
                metrics[f"generated/action_dim_{index}_mean"] = float(canonical[..., index].mean())
                metrics[f"generated/action_dim_{index}_std"] = float(canonical[..., index].std(unbiased=False))
            adjacent_valid = valid_student[:, 1:] & valid_student[:, :-1]
            smoothness = torch.linalg.vector_norm(canonical[:, 1:] - canonical[:, :-1], dim=-1)
            metrics["generated/chunk_smoothness"] = float(
                (smoothness * adjacent_valid.float()).sum() / adjacent_valid.float().sum().clamp_min(1.0)
            )
            metrics["generated/valid_fraction"] = float(valid_student.float().mean())
        metrics["generator_total_loss"] = float(total.detach())
        return total, metrics

    def validation_loss(self, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        """Fixed-seed probe of the fake-score, DM, and CDM losses that leaves the training RNG untouched."""

        devices = sorted(
            {
                device.index
                for device in (self.student_device, torch.device(self.teacher.device), self._fake_score_device)
                if device.type == "cuda" and device.index is not None
            }
        )
        previous_context = self._step_context
        self._step_context = {**previous_context, "diagnostics_enabled": True, "phase": "validation"}
        # The probe runs outside the trainer's microbatch loop on batches the cache never saw, so it
        # must encode its own conditions instead of inheriting whichever microbatch was armed last.
        self.condition_cache.disarm()
        try:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(_PROBE_SEED)
                for device_index in devices:
                    with torch.cuda.device(device_index):
                        torch.cuda.manual_seed(_PROBE_SEED)
                fake_loss, fake_metrics = self._fake_loss(batch)
                generator_loss, generator_metrics = self._generator_loss(batch)
        finally:
            self._step_context = previous_context
        return fake_loss, {
            **{f"fixed_probe/fake_score/{name}": value for name, value in fake_metrics.items()},
            **{f"fixed_probe/generator/{name}": value for name, value in generator_metrics.items()},
            "fixed_probe/fake_score_loss": float(fake_loss.detach()),
            "fixed_probe/generator_loss": float(generator_loss.detach()),
        }


__all__ = ["CDMProgram"]
