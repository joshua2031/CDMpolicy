"""CDM loss kernels on masked action chunks (paper eq. 4, 7-9; reference ``compute_dm_loss``).

All functions are pure tensor operations over ``[B,H,D]`` float32 action tensors with a boolean
``[B,H,D]`` validity mask (padded timesteps and non-executable dimensions are excluded). Each
returns ``(loss, diagnostics)`` with detached diagnostics.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812


def _validate_masked(values: Tensor, valid: Tensor, name: str) -> None:
    if values.ndim != 3:
        raise ValueError(f"{name} must be [B,H,D]")
    if valid.shape != values.shape or valid.dtype != torch.bool:
        raise ValueError(f"valid mask must be a boolean tensor shaped like {name}")


def masked_mean(values: Tensor, valid: Tensor) -> Tensor:
    """Per-sample mean of ``values`` over valid coordinates; every sample needs at least one."""

    _validate_masked(values, valid, "values")
    mask = valid.to(values.dtype)
    count = mask.flatten(1).sum(dim=1)
    if bool(torch.any(count == 0)):
        raise ValueError("each sample needs at least one valid executable coordinate")
    return (values * mask).flatten(1).sum(dim=1) / count


def distribution_matching_loss(
    student_clean: Tensor,
    real_clean: Tensor,
    fake_clean: Tensor,
    valid: Tensor,
    *,
    normalizer_floor: float,
    normalizer_epsilon: float = 1.0e-8,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Target-shifted distribution-matching loss with the reference per-sample normalizer.

    ``w = 1 / clamp(mean_valid|D_real - sg[x]| + eps, min=floor)``,
    ``target = sg[x] + w (D_real - D_fake)``, ``loss = mean_b mean_valid (x - target)^2``.
    The gradient with respect to ``x`` is ``-(2/(B N_b)) w_b (D_real - D_fake)`` on valid coordinates.
    """

    _validate_masked(student_clean, valid, "student_clean")
    if real_clean.shape != student_clean.shape or fake_clean.shape != student_clean.shape:
        raise ValueError("student, real, and fake clean predictions must share one shape")
    if normalizer_floor <= 0 or normalizer_epsilon <= 0:
        raise ValueError("normalizer_floor and normalizer_epsilon must be positive")
    student = student_clean.float()
    real = real_clean.detach().float()
    fake = fake_clean.detach().float()
    mask = valid.to(torch.float32)
    difference = (real - fake) * mask
    residual = masked_mean((real - student.detach()).abs(), valid)
    denominator = (residual + normalizer_epsilon).clamp_min(normalizer_floor)
    weight = 1.0 / denominator
    shift = torch.nan_to_num(weight[:, None, None] * difference)
    target = student.detach() + shift
    per_sample = masked_mean((student - target).square(), valid)
    loss = per_sample.mean()
    count = mask.flatten(1).sum(dim=1)
    flat_difference = difference.flatten(1)
    cosine = F.cosine_similarity(
        (real * mask).flatten(1), (fake * mask).flatten(1), dim=1, eps=1.0e-8
    )
    diagnostics = {
        "weight": weight.detach(),
        "residual": residual.detach(),
        "per_sample": per_sample.detach(),
        "real_fake_l1": (flat_difference.abs().sum(dim=1) / count).detach(),
        "real_fake_cosine": cosine.detach(),
        "target_shift_norm": shift.flatten(1).norm(dim=1).detach(),
        "weight_at_floor": (residual + normalizer_epsilon <= normalizer_floor).to(torch.float32).detach(),
        "valid_coordinate_count": count.detach(),
    }
    return loss, diagnostics


def off_trajectory_point(
    anchor_state: Tensor,
    anchor_velocity: Tensor,
    anchor_time: Tensor,
    target_time: Tensor,
) -> Tensor:
    """First-order Euler extrapolation ``x_{t'} = x_{t_i} + (t' - t_i) v_{t_i}`` (paper eq. 7)."""

    if anchor_state.shape != anchor_velocity.shape or anchor_state.ndim < 2:
        raise ValueError("anchor state and velocity must share a [B,...] shape")
    batch = (anchor_state.shape[0],)
    if anchor_time.shape != batch or target_time.shape != batch:
        raise ValueError("anchor_time and target_time must be [B]")
    stride = (target_time.float() - anchor_time.float()).view(-1, *([1] * (anchor_state.ndim - 1)))
    return anchor_state.float() + stride * anchor_velocity.float()


def fake_score_velocity_loss(
    predicted_velocity: Tensor,
    clean: Tensor,
    noise: Tensor,
    valid: Tensor,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Flow-matching regression of the fake score onto ``eps - x_0`` over valid coordinates."""

    _validate_masked(predicted_velocity, valid, "predicted_velocity")
    if clean.shape != predicted_velocity.shape or noise.shape != predicted_velocity.shape:
        raise ValueError("predicted velocity, clean target, and noise must share one shape")
    target = (noise.float() - clean.detach().float())
    per_sample = masked_mean((predicted_velocity.float() - target).square(), valid)
    loss = per_sample.mean()
    diagnostics = {
        "per_sample": per_sample.detach(),
        "target_abs_mean": masked_mean(target.abs(), valid).detach(),
        "prediction_abs_mean": masked_mean(predicted_velocity.detach().float().abs(), valid).detach(),
    }
    return loss, diagnostics


__all__ = [
    "distribution_matching_loss",
    "fake_score_velocity_loss",
    "masked_mean",
    "off_trajectory_point",
]
