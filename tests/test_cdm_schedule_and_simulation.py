from __future__ import annotations

import pytest
import torch

from cdm_policy.methods.cdm.schedule import (
    AnchorSchedule,
    fixed_anchor_schedule,
    gather_anchor,
    sample_anchor_indices,
    sample_dynamic_anchor_schedule,
    validate_anchor_times,
)
from cdm_policy.methods.cdm.simulation import (
    BackwardTrajectory,
    anchor_clean_prediction,
    simulate_backward_euler,
)
from cdm_policy.methods.flow_objectives import shift_time, shifted_time_grid

CPU = torch.device("cpu")


def test_dynamic_schedule_starts_at_pure_noise_and_sorts_inner_anchors_descending() -> None:
    generator = torch.Generator().manual_seed(3)
    lengths = set()
    for _ in range(200):
        schedule = sample_dynamic_anchor_schedule(
            max_steps=10,
            inner_minimum_time=0.25,
            inner_maximum_time=0.95,
            time_shift_gamma=1.0,
            device=CPU,
            generator=generator,
        )
        lengths.add(schedule.num_steps)
        assert schedule.kind == "dynamic"
        assert float(schedule.times[0]) == 1.0
        assert torch.all(schedule.times[1:] <= schedule.times[:-1])
        assert torch.all(schedule.times[1:] >= 0.25) and torch.all(schedule.times[1:] <= 0.95)
        assert torch.all(schedule.times > 0)
    assert lengths == set(range(1, 11))


def test_dynamic_schedule_time_shift_keeps_endpoint_order_and_positivity() -> None:
    generator = torch.Generator().manual_seed(11)
    raw_generator = torch.Generator().manual_seed(11)
    shifted = sample_dynamic_anchor_schedule(
        max_steps=6, inner_minimum_time=0.1, inner_maximum_time=0.9, time_shift_gamma=3.0,
        device=CPU, generator=generator,
    )
    unshifted = sample_dynamic_anchor_schedule(
        max_steps=6, inner_minimum_time=0.1, inner_maximum_time=0.9, time_shift_gamma=1.0,
        device=CPU, generator=raw_generator,
    )
    assert torch.allclose(shifted.times, shift_time(unshifted.times, 3.0))
    assert float(shifted.times[0]) == 1.0
    assert torch.all(shifted.times > 0)
    assert torch.all(shifted.times[1:] <= shifted.times[:-1])


def test_fixed_schedule_is_shifted_uniform_grid_without_terminal_zero() -> None:
    schedule = fixed_anchor_schedule(num_steps=4, time_shift_gamma=1.0, device=CPU)
    assert schedule.kind == "fixed"
    assert torch.allclose(schedule.times, torch.tensor([1.0, 0.75, 0.5, 0.25]))
    gamma = fixed_anchor_schedule(num_steps=4, time_shift_gamma=5.0, device=CPU)
    assert torch.allclose(gamma.times, shifted_time_grid(4, 5.0, device=CPU, descending=True)[:-1])
    assert torch.all(gamma.times > 0)


def test_schedule_and_anchor_draws_are_reproducible_with_a_seeded_generator() -> None:
    first = sample_dynamic_anchor_schedule(
        max_steps=10, inner_minimum_time=0.25, inner_maximum_time=0.95, time_shift_gamma=1.0,
        device=CPU, generator=torch.Generator().manual_seed(5),
    )
    second = sample_dynamic_anchor_schedule(
        max_steps=10, inner_minimum_time=0.25, inner_maximum_time=0.95, time_shift_gamma=1.0,
        device=CPU, generator=torch.Generator().manual_seed(5),
    )
    assert torch.equal(first.times, second.times)
    indices_a = sample_anchor_indices(8, first.num_steps, device=CPU, generator=torch.Generator().manual_seed(9))
    indices_b = sample_anchor_indices(8, first.num_steps, device=CPU, generator=torch.Generator().manual_seed(9))
    assert torch.equal(indices_a, indices_b)


def test_anchor_schedule_validation_rejects_bad_time_sequences() -> None:
    with pytest.raises(ValueError):
        validate_anchor_times(torch.tensor([0.9, 0.5]))
    with pytest.raises(ValueError):
        validate_anchor_times(torch.tensor([1.0, 0.5, 0.7]))
    with pytest.raises(ValueError):
        validate_anchor_times(torch.tensor([1.0, 0.5, 0.0]))
    with pytest.raises(ValueError):
        AnchorSchedule(times=torch.tensor([1.0, 0.5]), kind="weird", time_shift_gamma=1.0)


def test_anchor_indices_are_per_sample_and_gather_returns_matching_rows() -> None:
    values = torch.arange(3 * 4 * 2, dtype=torch.float32).view(3, 4, 2)
    indices = torch.tensor([2, 0, 1, 2])
    gathered = gather_anchor(values, indices)
    for sample, index in enumerate(indices.tolist()):
        assert torch.equal(gathered[sample], values[index, sample])
    with pytest.raises(ValueError):
        gather_anchor(values, torch.tensor([0, 1]))
    with pytest.raises(ValueError):
        gather_anchor(values, torch.tensor([0, 1, 2, 3]))
    drawn = sample_anchor_indices(512, 7, device=CPU, generator=torch.Generator().manual_seed(1))
    assert drawn.dtype == torch.long and drawn.shape == (512,)
    assert set(drawn.tolist()) == set(range(7))


def test_backward_simulation_is_pure_euler_on_the_student_velocity() -> None:
    times = torch.tensor([1.0, 0.6, 0.3], dtype=torch.float32)
    noise = torch.randn(5, 50, 32, generator=torch.Generator().manual_seed(0))
    constant = torch.full((5, 50, 32), 0.7)
    queried: list[torch.Tensor] = []

    def velocity(x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        queried.append(time.clone())
        return constant

    trajectory = simulate_backward_euler(velocity, noise=noise, times=times)
    assert trajectory.states.shape == (3, 5, 50, 32)
    assert trajectory.velocities.shape == (3, 5, 50, 32)
    assert not trajectory.states.requires_grad and not trajectory.velocities.requires_grad
    for index, time in enumerate(times.tolist()):
        assert torch.allclose(trajectory.states[index], noise + 0.7 * (time - 1.0), atol=1e-6)
        assert torch.all(queried[index] == time)
    assert len(queried) == 3
    clean = trajectory.clean_predictions()
    assert torch.allclose(clean[1], trajectory.states[1] - 0.6 * constant, atol=1e-6)
    indices = torch.tensor([0, 2, 1, 2, 0])
    state, velocity_at, anchor_time = trajectory.at(indices)
    assert torch.equal(anchor_time, times[indices])
    assert torch.allclose(anchor_clean_prediction(trajectory, indices), state - anchor_time[:, None, None] * velocity_at)


def test_backward_simulation_handles_one_step_schedules_and_never_queries_time_zero() -> None:
    noise = torch.randn(2, 50, 32)
    queried: list[float] = []

    def velocity(x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        queried.append(float(time[0]))
        return torch.zeros_like(x_t)

    trajectory = simulate_backward_euler(velocity, noise=noise, times=torch.tensor([1.0]))
    assert trajectory.num_steps == 1 and torch.equal(trajectory.states[0], noise)
    assert queried == [1.0]
    with pytest.raises(ValueError):
        simulate_backward_euler(velocity, noise=noise, times=torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError):
        BackwardTrajectory(
            times=torch.tensor([1.0, 0.5]),
            states=torch.zeros(2, 2, 50, 32, requires_grad=True),
            velocities=torch.zeros(2, 2, 50, 32),
        )
