"""Shared rectified-flow corruption, timestep, and clean-prediction utilities.

Conventions used throughout the repository: ``t=1`` is pure noise, ``t=0`` is the
clean action, ``x_t=(1-t)x_0+t*eps``, the network predicts ``v=eps-x_0``, and the
clean prediction is ``D(x_t,t)=x_t-t*v``.
"""

from __future__ import annotations

import torch
from torch import Tensor


def validate_time_distribution(
    minimum_time: float,
    maximum_time: float,
    time_shift_gamma: float = 1.0,
) -> None:
    if not 0.0 <= minimum_time < maximum_time <= 1.0:
        raise ValueError("minimum_time and maximum_time must satisfy 0 <= min < max <= 1")
    if time_shift_gamma < 1.0:
        raise ValueError("time_shift_gamma must be at least 1")


def shift_time(unit_time: Tensor, gamma: float) -> Tensor:
    """Apply the rational timestep shift ``gamma*t/((gamma-1)*t+1)`` to values in ``[0, 1]``."""

    if gamma < 1.0:
        raise ValueError("time shift gamma must be at least 1")
    if torch.any((unit_time < 0) | (unit_time > 1)):
        raise ValueError("unshifted timestep must lie in [0,1]")
    return gamma * unit_time / ((gamma - 1.0) * unit_time + 1.0)


def shifted_time_grid(
    num_steps: int,
    gamma: float,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    descending: bool = False,
) -> Tensor:
    """Return the rationally shifted uniform grid, including both endpoints ``0`` and ``1``."""

    if num_steps < 1:
        raise ValueError("shifted time-grid step count must be positive")
    if gamma < 1.0:
        raise ValueError("time shift gamma must be at least 1")
    grid = shift_time(
        torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype),
        gamma,
    )
    return grid.flip(0) if descending else grid


def sample_uniform_time(
    batch_size: int,
    *,
    minimum_time: float,
    maximum_time: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Draw ``[B]`` float32 times uniformly from the open interval ``(minimum_time, maximum_time)``."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not 0.0 < minimum_time < maximum_time < 1.0:
        raise ValueError("uniform time sampling requires 0 < minimum_time < maximum_time < 1")
    unit = torch.rand(batch_size, device=device, dtype=torch.float32, generator=generator)
    return minimum_time + (maximum_time - minimum_time) * unit


def corrupt_rectified_flow(clean: Tensor, time: Tensor, noise: Tensor) -> Tensor:
    """Return ``a_tau=(1-tau)*a+tau*epsilon`` without detaching ``clean``."""

    if clean.shape != noise.shape:
        raise ValueError("clean action and corruption noise must have identical shapes")
    if time.shape != (clean.shape[0],):
        raise ValueError("corruption time must be [B]")
    weight = time
    while weight.ndim < clean.ndim:
        weight = weight.unsqueeze(-1)
    return (1.0 - weight) * clean + weight * noise


def rectified_flow_clean_prediction(x_t: Tensor, time: Tensor, velocity: Tensor) -> Tensor:
    """Return ``D(x_t,t)=x_t-t*v`` in float32 for ``x_t,v`` of shape ``[B,...]`` and ``time`` of shape ``[B]``."""

    if time.ndim == 0:
        time = time.expand(x_t.shape[0])
    if time.shape != (x_t.shape[0],) or velocity.shape != x_t.shape:
        raise ValueError("clean prediction expects x/velocity [B,...] and time [B]")
    weight = time.float()
    while weight.ndim < x_t.ndim:
        weight = weight.unsqueeze(-1)
    return x_t.float() - weight * velocity.float()


def executable_coordinate_mask(valid_timesteps: Tensor, width: int, *, executable_dim: int = 7) -> Tensor:
    """Return the boolean ``[B,H,width]`` mask of valid timesteps on the executable action dimensions."""

    if valid_timesteps.ndim != 2:
        raise ValueError("valid timestep mask must be [B,H]")
    if not 0 < executable_dim <= width:
        raise ValueError("executable_dim must be in [1,width]")
    dimensions = torch.arange(width, device=valid_timesteps.device) < executable_dim
    return valid_timesteps.bool().unsqueeze(-1) & dimensions[None, None]


__all__ = [
    "corrupt_rectified_flow",
    "executable_coordinate_mask",
    "rectified_flow_clean_prediction",
    "sample_uniform_time",
    "shift_time",
    "shifted_time_grid",
    "validate_time_distribution",
]
