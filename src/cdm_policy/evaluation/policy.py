"""Load a trained student checkpoint without constructing training-only teachers."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from cdm_policy.backends.lerobot.smolvla_student import resolve_trainable_state_keys
from cdm_policy.config import project_path
from cdm_policy.methods.cdm.precision import promote_trainable_parameters_to_float32
from cdm_policy.training.builders import build_student, build_teacher, file_sha256

INFERENCE_FORMATS = ("cdmpolicy.training/v1", "cdmpolicy.inference/v1")


def _substate(state: dict[str, Tensor], prefix: str) -> dict[str, Tensor]:
    return {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}


def _seeded_noise(
    seeds: int | Sequence[int],
    *,
    batch_size: int,
    device: torch.device,
    shape: tuple[int, ...],
    offset: int = 0,
) -> Tensor:
    normalized = [int(seeds)] if isinstance(seeds, int) else [int(seed) for seed in seeds]
    if len(normalized) == 1 and batch_size > 1:
        # Preserve the historical one-generator stream for callers that pass a
        # scalar seed with a batch. Episode batching passes one seed per item.
        generator = torch.Generator(device=device).manual_seed(normalized[0] + offset)
        return torch.randn(
            batch_size,
            *shape,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
    if len(normalized) != batch_size:
        raise ValueError(f"received {len(normalized)} noise seeds for batch size {batch_size}")
    return torch.stack(
        [
            torch.randn(
                *shape,
                device=device,
                dtype=torch.float32,
                generator=torch.Generator(device=device).manual_seed(seed + offset),
            )
            for seed in normalized
        ]
    )


def _load_student_delta(
    student: Any,
    delta: dict[str, Tensor],
    *,
    trainable_parameter_names: list[str] | tuple[str, ...],
) -> None:
    """Apply a ``student.``-prefixed trainable delta and fail closed on any key mismatch."""

    student_state = _substate(delta, "student.")
    expected_delta = set(resolve_trainable_state_keys(student))
    if set(student_state) != expected_delta:
        raise ValueError(
            "checkpoint student delta does not match the checkpoint's fine-tuning contract: "
            f"{sorted(student_state)} != {sorted(expected_delta)}"
        )
    if set(trainable_parameter_names) != {f"student.{name}" for name in expected_delta}:
        raise ValueError("checkpoint trainable-parameter manifest is inconsistent with the student delta")
    incompatible = student.load_state_dict(student_state, strict=False)
    if incompatible.unexpected_keys or expected_delta.intersection(incompatible.missing_keys):
        raise RuntimeError(
            "failed to apply the complete trained student delta: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )


def select_checkpoint_delta(payload: dict[str, Any], *, weights: str) -> dict[str, Tensor]:
    """Return the ``student.``-prefixed delta for ``weights`` (``raw`` or ``ema``) from either checkpoint format."""

    if weights not in {"ema", "raw"}:
        raise ValueError("weights must be ema or raw")
    checkpoint_format = str(payload.get("format", ""))
    state = payload["program"]
    if checkpoint_format == "cdmpolicy.inference/v1":
        if weights == "raw":
            return dict(state)
        auxiliary = payload.get("auxiliary") or {}
        if "student_ema" not in auxiliary:
            raise ValueError("inference checkpoint contains no EMA delta; evaluate with weights: raw")
        return dict(auxiliary["student_ema"])
    if checkpoint_format != "cdmpolicy.training/v1":
        raise ValueError(f"unsupported inference checkpoint format: {checkpoint_format!r}")
    names = [name for name in payload.get("trainable_parameter_names", ()) if str(name).startswith("student.")]
    if not names:
        raise ValueError("training checkpoint lists no trainable student parameters")
    if weights == "raw":
        return {name: state[name] for name in names}
    extra = state.get("ema._extra_state")
    if extra is None:
        raise ValueError("training checkpoint contains no EMA state; evaluate with weights: raw")
    keys = [str(key) for key in extra["keys"]]
    return {f"student.{key}": state[f"ema.slot_{index:05d}"] for index, key in enumerate(keys)}


class InferencePolicy(nn.Module):
    """Deterministic Euler evaluation of a SmolVLA-based student on the shifted uniform time grid."""

    def __init__(
        self,
        student: Any,
        *,
        method: str,
        num_steps: int,
        time_shift_gamma: float,
        sampler_mode: str = "euler",
    ) -> None:
        super().__init__()
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        if sampler_mode not in {"euler", "official"}:
            raise ValueError("sampler_mode must be euler or official")
        self.student = student
        self.method = method
        self.num_steps = num_steps
        self.time_shift_gamma = time_shift_gamma
        self.sampler_mode = sampler_mode

    @property
    def device(self) -> torch.device:
        return self.student.device

    def reset(self) -> None:
        self.student.policy.reset()

    @property
    def inference_work_units(self) -> int:
        return self.num_steps

    @torch.no_grad()
    def plan(
        self,
        canonical_batch: dict[str, Any],
        *,
        noise_seed: int | Sequence[int],
        step_callback: Callable[[], None] | None = None,
    ) -> Tensor:
        processed = self.student.preprocess_observation(canonical_batch)
        batch_size = int(torch.as_tensor(processed["observation.state"]).shape[0])
        noise = _seeded_noise(noise_seed, batch_size=batch_size, device=self.student.device, shape=(50, 32))
        if self.sampler_mode == "official":
            handle = None
            if step_callback is not None:
                # A forward hook REPLACES the module output whenever it returns a value, and
                # tqdm.update() returns True on the calls that redraw the bar. Returning the
                # callback's value here silently substituted the boolean for the velocity tensor,
                # so Euler integration added a constant instead of the learned field. Swallow it.
                def _tick(_module: Any, _inputs: Any, _output: Any) -> None:
                    step_callback()

                handle = self.student.flow.action_out_proj.register_forward_hook(_tick)
            try:
                normalized = self.student.policy.predict_action_chunk(processed, noise=noise)
            finally:
                if handle is not None:
                    handle.remove()
            return self.student.postprocessor(normalized)
        condition = self.student.encode_condition(processed)
        normalized = self.student.sample(
            condition,
            noise,
            self.num_steps,
            student_time_shift_gamma=self.time_shift_gamma,
            step_callback=step_callback,
        )
        return self.student.postprocessor(normalized[..., :7])


class PI05InferencePolicy(nn.Module):
    """Direct deterministic official PI0.5 Euler evaluation policy.

    ``guidance_scale`` enables language classifier-free guidance on the frozen teacher:
    ``v = v_uncond + scale * (v_cond - v_uncond)`` per Euler step, where the unconditional branch
    conditions on vision and state only (the instruction is attention-masked away). ``None`` and
    ``1.0`` are the plain conditional sampler.
    """

    def __init__(self, teacher: Any, *, num_steps: int, guidance_scale: float | None = None) -> None:
        super().__init__()
        if num_steps < 1:
            raise ValueError("PI0.5 evaluation steps must be positive")
        if guidance_scale is not None and not float(guidance_scale) > 0:
            raise ValueError("PI0.5 guidance_scale must be positive")
        self.teacher = teacher
        self.num_steps = num_steps
        self.guidance_scale = None if guidance_scale is None else float(guidance_scale)

    @property
    def device(self) -> torch.device:
        return self.teacher.device

    def reset(self) -> None:
        if hasattr(self.teacher.policy, "reset"):
            self.teacher.policy.reset()

    @property
    def inference_work_units(self) -> int:
        return self.num_steps

    @torch.no_grad()
    def plan(
        self,
        canonical_batch: dict[str, Any],
        *,
        noise_seed: int | Sequence[int],
        step_callback: Callable[[], None] | None = None,
    ) -> Tensor:
        processed = self.teacher.preprocess_observation(canonical_batch)
        condition = self.teacher.encode_condition(processed)
        noise = _seeded_noise(
            noise_seed,
            batch_size=condition.batch_size,
            device=self.device,
            shape=(50, 32),
        )
        if self.guidance_scale is None or self.guidance_scale == 1.0:
            normalized = self.teacher.sample(
                condition,
                noise,
                self.num_steps,
                step_callback=step_callback,
            )
        else:
            unconditional = self.teacher.encode_condition(processed, language_free=True)
            time_grid = torch.linspace(
                1.0, 0.0, self.num_steps + 1, device=noise.device, dtype=torch.float32
            )
            scale = self.guidance_scale
            value = noise
            for current, target in zip(time_grid[:-1], time_grid[1:], strict=True):
                times = current.expand(condition.batch_size)
                conditional = self.teacher.velocity(condition, value, times)
                marginal = self.teacher.velocity(unconditional, value, times)
                value = value + (target - current).to(value.dtype) * (
                    marginal + scale * (conditional - marginal)
                )
                if step_callback is not None:
                    step_callback()
            normalized = value
        canonical = self.teacher.postprocess_action(normalized)
        if canonical.shape != (condition.batch_size, 50, 7):
            raise RuntimeError(f"PI0.5 postprocessor returned {tuple(canonical.shape)}, expected [B,50,7]")
        return canonical


def load_inference_policy(
    config: dict[str, Any],
) -> tuple[InferencePolicy | PI05InferencePolicy, dict[str, Any]]:
    policy_config = config["policy"]
    method = str(policy_config["method"])
    device = str(policy_config["device"])
    if method == "pi05":
        teacher = build_teacher(config, device=device)
        steps = int(policy_config.get("num_steps", teacher.policy.config.num_inference_steps))
        guidance_scale = policy_config.get("guidance_scale")
        if guidance_scale is not None:
            guidance_scale = float(guidance_scale)
            if guidance_scale != 1.0 and "guidance" not in str(policy_config.get("classification", "")).lower():
                raise ValueError(
                    "guided PI0.5 evaluation must be explicitly classified as a guidance experiment"
                )
        locator = f"hf://{teacher.model_id}@{teacher.model_revision}"
        return PI05InferencePolicy(teacher, num_steps=steps, guidance_scale=guidance_scale).eval(), {
            "method": method,
            "checkpoint": locator,
            "checkpoint_sha256": hashlib.sha256(locator.encode("utf-8")).hexdigest(),
            "checkpoint_identity_kind": "sha256-of-immutable-hub-locator",
            "model_revision": teacher.model_revision,
            "processor_revision": teacher.processor_revision,
            "num_steps": steps,
            "guidance": (
                None
                if guidance_scale is None
                else {
                    "scale": guidance_scale,
                    "unconditional": "instruction attention-masked away; vision and state kept",
                    "formula": "v = v_uncond + scale * (v_cond - v_uncond) per Euler step",
                }
            ),
            "seed_rule": "100000007*global_task_index + 10007*reset_seed + replan_index",
            "coordinate_contract": "PI0.5 [B,50,32] internal -> official postprocessor [B,50,7]",
        }
    student = build_student(config, device=device)
    if method == "smolvla":
        mode = str(policy_config.get("sampler_mode", "official"))
        if mode not in {"official", "override"}:
            raise ValueError("SmolVLA sampler_mode must be official or override")
        checkpoint_steps = int(student.policy.config.num_steps)
        if mode == "official":
            if checkpoint_steps != 10:
                raise RuntimeError(
                    f"official SmolVLA baseline requires checkpoint num_steps==10, got {checkpoint_steps}"
                )
            if "num_steps" in policy_config:
                raise ValueError("official SmolVLA mode forbids step overrides")
            steps = checkpoint_steps
            classification = "official checkpoint sampler"
        else:
            steps = int(policy_config["num_steps"])
            classification = str(policy_config["classification"])
            if not classification or "ablation" not in classification.lower():
                raise ValueError("SmolVLA override mode must be explicitly classified as an ablation")
        locator = f"hf://{student.model_id}@{student.model_revision}"
        return (
            InferencePolicy(
                student,
                method=method,
                num_steps=steps,
                time_shift_gamma=1.0,
                sampler_mode="official" if mode == "official" else "euler",
            ).eval(),
            {
                "method": method,
                "checkpoint": locator,
                "checkpoint_sha256": hashlib.sha256(locator.encode("utf-8")).hexdigest(),
                "checkpoint_identity_kind": "sha256-of-immutable-hub-locator",
                "model_revision": student.model_revision,
                "processor_revision": student.processor_revision,
                "num_steps": steps,
                "sampler_mode": mode,
                "classification": classification,
            },
        )
    if method != "cdm":
        raise ValueError(f"unsupported inference policy method: {method}")
    checkpoint = project_path(policy_config["checkpoint"])
    actual_sha = file_sha256(checkpoint)
    expected_sha = policy_config["checkpoint_sha256"]
    if str(expected_sha).lower() == "auto":
        policy_config["checkpoint_sha256"] = actual_sha
        expected_sha = actual_sha
    if actual_sha != expected_sha:
        raise RuntimeError(f"policy checkpoint SHA-256 mismatch: {actual_sha} != {expected_sha}")
    # Full resume checkpoints contain large fake-score/optimizer tensors that inference never
    # reads. Memory-map their storages so evaluating an intermediate checkpoint does not
    # materialize the whole training state in host RAM.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    checkpoint_format = str(payload.get("format", ""))
    if checkpoint_format not in INFERENCE_FORMATS:
        raise ValueError(f"unsupported inference checkpoint format: {checkpoint_format!r}")
    checkpoint_config = payload["config"]
    if checkpoint_config["method"] != method:
        raise ValueError(f"checkpoint method {checkpoint_config['method']} does not match requested {method}")
    if checkpoint_config["models"] != config["models"] or checkpoint_config["dataset"]["revision"] != config["dataset"]["revision"]:
        raise ValueError("evaluation model/dataset identities differ from the checkpoint")
    cdm_config = checkpoint_config["cdm"]
    fine_tuning = str(cdm_config["student_fine_tuning"])
    student.configure_trainable(fine_tuning)
    promote_trainable_parameters_to_float32(student)
    weights = str(policy_config.get("weights", "ema"))
    delta = select_checkpoint_delta(payload, weights=weights)
    manifest_names = [
        str(name) for name in payload.get("trainable_parameter_names", ()) if str(name).startswith("student.")
    ]
    _load_student_delta(student, delta, trainable_parameter_names=manifest_names)
    num_steps = int(policy_config.get("num_steps", cdm_config["inference"]["num_steps"]))
    time_shift_gamma = float(cdm_config["schedule"].get("time_shift_gamma", 1.0))
    policy = InferencePolicy(
        student,
        method=method,
        num_steps=num_steps,
        time_shift_gamma=time_shift_gamma,
        sampler_mode="euler",
    ).to(device).eval()
    return policy, {
        "method": method,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": actual_sha,
        "checkpoint_identity_kind": "sha256-of-checkpoint-file",
        "checkpoint_format": checkpoint_format,
        "training_global_step": payload["counters"]["global_step"],
        "model_revision": student.model_revision,
        "processor_revision": student.processor_revision,
        "weights": weights,
        "student_fine_tuning": fine_tuning,
        "student_master_dtype": "float32",
        "sampling_grid": {
            "num_steps": num_steps,
            "time_shift_gamma": time_shift_gamma,
            "source": (
                "evaluation override"
                if "num_steps" in policy_config
                else "checkpoint cdm.inference.num_steps"
            ),
            "sampler": "deterministic Euler on the shifted uniform grid from independent Gaussian noise",
        },
        "seed_rule": "100000007*global_task_index + 10007*reset_seed + replan_index",
    }


__all__ = [
    "INFERENCE_FORMATS",
    "InferencePolicy",
    "PI05InferencePolicy",
    "load_inference_policy",
    "select_checkpoint_delta",
]
