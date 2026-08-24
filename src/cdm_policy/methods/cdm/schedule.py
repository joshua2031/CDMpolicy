"""Dynamic continuous time schedules for CDM backward simulation (paper Section 3.2)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from cdm_policy.methods.flow_objectives import shift_time, shifted_time_grid

SCHEDULE_KINDS = ("dynamic", "fixed")


def validate_anchor_times(times: Tensor) -> None:
    """Require a non-increasing float32 ``[N]`` schedule that starts at pure noise and never reaches 0."""

    if not isinstance(times, Tensor) or times.ndim != 1 or times.numel() < 1:
        raise ValueError("anchor times must be a one-dimensional tensor with at least one entry")
    if times.dtype != torch.float32:
        raise ValueError("anchor times must be float32")
    if abs(float(times[0]) - 1.0) > 1e-6:
        raise ValueError("the first anchor must be pure noise, t=1")
    if bool(torch.any(times <= 0)):
        raise ValueError("anchor times must be strictly positive; the clean endpoint t=0 is never an anchor")
    if bool(torch.any(times[1:] > times[:-1])):
        raise ValueError("anchor times must be non-increasing")


@dataclass(frozen=True)
class AnchorSchedule:
    """One backward-simulation schedule ``1=t_1 > t_2 > ... > t_N > 0`` shared by a batch."""

    times: Tensor
    kind: str
    time_shift_gamma: float

    def __post_init__(self) -> None:
        validate_anchor_times(self.times)
        if self.kind not in SCHEDULE_KINDS:
            raise ValueError(f"unknown schedule kind: {self.kind}")

    @property
    def num_steps(self) -> int:
        return int(self.times.shape[0])


def sample_dynamic_anchor_schedule(
    *,
    max_steps: int,
    inner_minimum_time: float,
    inner_maximum_time: float,
    time_shift_gamma: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> AnchorSchedule:
    """Draw ``N ~ U{1..max_steps}`` and ``N-1`` inner anchors i.i.d. ``U(inner_min, inner_max)``, sorted descending.

    The first anchor is always ``1.0``. An optional rational shift is applied after sorting; it keeps
    the endpoint at 1, preserves the order, and keeps every anchor strictly positive.
    """

    if max_steps < 1:
        raise ValueError("max_steps (N_max) must be a positive integer")
    if not 0.0 < inner_minimum_time < inner_maximum_time < 1.0:
        raise ValueError("inner anchors require 0 < inner_minimum_time < inner_maximum_time < 1")
    if time_shift_gamma < 1.0:
        raise ValueError("time_shift_gamma must be at least 1")
    num_steps = int(torch.randint(1, max_steps + 1, (1,), device=device, generator=generator).item())
    inner = torch.rand(num_steps - 1, device=device, dtype=torch.float32, generator=generator)
    inner = inner_minimum_time + (inner_maximum_time - inner_minimum_time) * inner
    inner = torch.sort(inner, descending=True).values
    raw = torch.cat((torch.ones(1, device=device, dtype=torch.float32), inner))
    times = shift_time(raw, time_shift_gamma).to(torch.float32)
    return AnchorSchedule(times=times, kind="dynamic", time_shift_gamma=float(time_shift_gamma))


def fixed_anchor_schedule(*, num_steps: int, time_shift_gamma: float, device: torch.device) -> AnchorSchedule:
    """Return the shifted uniform inference grid without its terminal ``0`` (e.g. ``[1,.75,.5,.25]``)."""

    grid = shifted_time_grid(num_steps, time_shift_gamma, device=device, dtype=torch.float32, descending=True)
    return AnchorSchedule(times=grid[:-1].contiguous(), kind="fixed", time_shift_gamma=float(time_shift_gamma))


def sample_anchor_indices(
    batch_size: int,
    num_steps: int,
    *,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Per-sample anchor indices ``i ~ U{0..N-1}`` (index 0 is pure noise)."""

    if batch_size < 1 or num_steps < 1:
        raise ValueError("batch_size and num_steps must be positive")
    return torch.randint(0, num_steps, (batch_size,), device=device, generator=generator)


def gather_anchor(values: Tensor, indices: Tensor) -> Tensor:
    """Select ``values[indices[b], b]`` from a ``[N,B,...]`` stack, returning ``[B,...]``."""

    if values.ndim < 2:
        raise ValueError("gather_anchor expects values shaped [N,B,...]")
    batch_size = int(values.shape[1])
    if indices.shape != (batch_size,) or indices.dtype != torch.long:
        raise ValueError("anchor indices must be a long tensor of shape [B]")
    if bool(torch.any(indices < 0)) or bool(torch.any(indices >= values.shape[0])):
        raise ValueError("anchor indices out of range")
    return values[indices, torch.arange(batch_size, device=values.device)]


__all__ = [
    "SCHEDULE_KINDS",
    "AnchorSchedule",
    "fixed_anchor_schedule",
    "gather_anchor",
    "sample_anchor_indices",
    "sample_dynamic_anchor_schedule",
    "validate_anchor_times",
]
