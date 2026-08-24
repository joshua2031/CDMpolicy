"""Gradient-free Euler backward simulation along the student velocity (CDM Algorithm 1, line 4)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from cdm_policy.methods.cdm.schedule import gather_anchor, validate_anchor_times
from cdm_policy.methods.flow_objectives import rectified_flow_clean_prediction


@dataclass(frozen=True)
class BackwardTrajectory:
    """States ``x_{t_n}`` and velocities ``v_theta(x_{t_n},t_n)`` at every anchor of one schedule.

    ``states`` and ``velocities`` are ``[N,B,...]`` float32 constants (no autograd history);
    ``times`` is the ``[N]`` schedule that produced them.
    """

    times: Tensor
    states: Tensor
    velocities: Tensor

    def __post_init__(self) -> None:
        validate_anchor_times(self.times)
        if self.states.shape != self.velocities.shape or self.states.ndim < 3:
            raise ValueError("trajectory states and velocities must share a [N,B,...] shape")
        if int(self.states.shape[0]) != int(self.times.shape[0]):
            raise ValueError("trajectory length must match the schedule length")
        if self.states.requires_grad or self.velocities.requires_grad:
            raise ValueError("backward-simulation trajectories must be gradient-free constants")

    @property
    def num_steps(self) -> int:
        return int(self.times.shape[0])

    @property
    def batch_size(self) -> int:
        return int(self.states.shape[1])

    def clean_predictions(self) -> Tensor:
        """Return ``x_{t_n} - t_n v_{t_n}`` for every anchor, shaped ``[N,B,...]``."""

        weight = self.times.view(-1, *([1] * (self.states.ndim - 1)))
        return self.states - weight * self.velocities

    def at(self, indices: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Gather ``(x_{t_i}, v_{t_i}, t_i)`` per sample for anchor indices ``[B]``."""

        states = gather_anchor(self.states, indices)
        velocities = gather_anchor(self.velocities, indices)
        times = self.times[indices]
        return states, velocities, times


@torch.no_grad()
def simulate_backward_euler(
    velocity_fn: Callable[[Tensor, Tensor], Tensor],
    *,
    noise: Tensor,
    times: Tensor,
) -> BackwardTrajectory:
    """Run ``x_{t_{n+1}} = x_{t_n} + (t_{n+1}-t_n) v(x_{t_n},t_n)`` from ``x_{t_1}=noise`` through every anchor.

    The velocity is evaluated exactly ``N`` times, once per anchor; the terminal hop to ``t=0`` is not
    simulated because no loss queries the clean endpoint.
    """

    validate_anchor_times(times)
    if noise.ndim < 2 or noise.dtype != torch.float32:
        raise ValueError("backward simulation noise must be a float32 [B,...] tensor")
    if times.device != noise.device:
        raise ValueError("schedule and noise must live on the same device")
    batch_size = int(noise.shape[0])
    value = noise.detach().clone()
    states: list[Tensor] = []
    velocities: list[Tensor] = []
    for index in range(int(times.shape[0])):
        time = times[index].expand(batch_size)
        velocity = velocity_fn(value, time).detach().float()
        if velocity.shape != value.shape:
            raise RuntimeError(f"student velocity changed shape: {tuple(velocity.shape)} vs {tuple(value.shape)}")
        states.append(value)
        velocities.append(velocity)
        if index + 1 < int(times.shape[0]):
            value = value + (times[index + 1] - times[index]) * velocity
    return BackwardTrajectory(
        times=times.detach().clone(),
        states=torch.stack(states).detach(),
        velocities=torch.stack(velocities).detach(),
    )


def anchor_clean_prediction(trajectory: BackwardTrajectory, indices: Tensor) -> Tensor:
    """Return the gradient-free on-trajectory prediction ``x_{t_i}-t_i v_{t_i}`` at per-sample anchors."""

    states, velocities, times = trajectory.at(indices)
    return rectified_flow_clean_prediction(states, times, velocities)


__all__ = ["BackwardTrajectory", "anchor_clean_prediction", "simulate_backward_euler"]
