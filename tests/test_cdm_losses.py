from __future__ import annotations

import pytest
import torch

from cdm_policy.methods.cdm.losses import (
    distribution_matching_loss,
    fake_score_velocity_loss,
    masked_mean,
    off_trajectory_point,
)
from cdm_policy.methods.flow_objectives import (
    executable_coordinate_mask,
    rectified_flow_clean_prediction,
    sample_uniform_time,
)


def _valid(batch: int = 4, padded: int = 0) -> torch.Tensor:
    valid_timesteps = torch.ones(batch, 50, dtype=torch.bool)
    if padded:
        valid_timesteps[:, -padded:] = False
    return executable_coordinate_mask(valid_timesteps, 32)


def test_dm_target_shift_gradient_equals_negative_weighted_real_minus_fake_over_valid_count() -> None:
    generator = torch.Generator().manual_seed(1)
    student = torch.randn(4, 50, 32, generator=generator, requires_grad=True)
    real = torch.randn(4, 50, 32, generator=generator)
    fake = torch.randn(4, 50, 32, generator=generator)
    valid = _valid(padded=5)
    loss, diagnostics = distribution_matching_loss(
        student, real, fake, valid, normalizer_floor=1e-6, normalizer_epsilon=1e-8
    )
    loss.backward()
    mask = valid.float()
    count = mask.flatten(1).sum(dim=1)
    residual = ((real - student.detach()).abs() * mask).flatten(1).sum(dim=1) / count
    weight = 1.0 / (residual + 1e-8)
    expected = -(2.0 / (4 * count))[:, None, None] * weight[:, None, None] * (real - fake) * mask
    assert torch.allclose(student.grad, expected, atol=1e-6)
    assert torch.allclose(diagnostics["weight"], weight, atol=1e-6)
    assert torch.all(student.grad[:, -5:] == 0) and torch.all(student.grad[..., 7:] == 0)


def test_dm_normalizer_is_teacher_residual_mean_with_floor_and_epsilon() -> None:
    student = torch.zeros(2, 50, 32)
    real = torch.full((2, 50, 32), 0.05)
    fake = torch.zeros(2, 50, 32)
    valid = _valid(batch=2)
    loss, diagnostics = distribution_matching_loss(
        student, real, fake, valid, normalizer_floor=0.1, normalizer_epsilon=1e-8
    )
    # residual 0.05 is below the floor 0.1, so the weight is exactly 1/0.1
    assert torch.allclose(diagnostics["weight"], torch.full((2,), 10.0))
    assert torch.all(diagnostics["weight_at_floor"] == 1.0)
    # target = 0 + 10 * 0.05 = 0.5 on valid coordinates, loss = mean of 0.25
    assert torch.allclose(loss, torch.tensor(0.25))
    _, high = distribution_matching_loss(
        student, real * 10, fake, valid, normalizer_floor=0.1, normalizer_epsilon=1e-8
    )
    assert torch.allclose(high["weight"], torch.full((2,), 1.0 / (0.5 + 1e-8)), atol=1e-6)
    assert torch.all(high["weight_at_floor"] == 0.0)


def test_dm_loss_ignores_padded_timesteps_and_nonexecutable_dimensions() -> None:
    generator = torch.Generator().manual_seed(2)
    student = torch.randn(3, 50, 32, generator=generator)
    real = torch.randn(3, 50, 32, generator=generator)
    fake = torch.randn(3, 50, 32, generator=generator)
    valid = _valid(batch=3, padded=10)
    loss, _ = distribution_matching_loss(student, real, fake, valid, normalizer_floor=0.1)
    noisy_real = real.clone()
    noisy_real[:, -10:] += 100.0
    noisy_real[..., 7:] -= 100.0
    noisy_fake = fake.clone()
    noisy_fake[:, -10:] += 50.0
    other, _ = distribution_matching_loss(student, noisy_real, noisy_fake, valid, normalizer_floor=0.1)
    assert torch.allclose(loss, other)
    with pytest.raises(ValueError):
        masked_mean(student, torch.zeros(3, 50, 32, dtype=torch.bool))


def test_off_trajectory_point_is_first_order_euler_from_recorded_anchor() -> None:
    anchor = torch.randn(3, 50, 32)
    velocity = torch.randn(3, 50, 32)
    anchor_time = torch.tensor([1.0, 0.6, 0.4])
    same = off_trajectory_point(anchor, velocity, anchor_time, anchor_time)
    assert torch.equal(same, anchor)
    forward = off_trajectory_point(anchor, velocity, anchor_time, torch.tensor([0.5, 0.1, 0.2]))
    assert torch.allclose(forward, anchor + torch.tensor([-0.5, -0.5, -0.2])[:, None, None] * velocity, atol=1e-6)
    backward = off_trajectory_point(anchor, velocity, anchor_time, torch.tensor([1.0, 0.9, 0.9]))
    assert torch.allclose(backward, anchor + torch.tensor([0.0, 0.3, 0.5])[:, None, None] * velocity, atol=1e-6)
    with pytest.raises(ValueError):
        off_trajectory_point(anchor, velocity, anchor_time, torch.tensor([0.5]))


def test_fake_score_loss_regresses_noise_minus_clean_under_mask() -> None:
    clean = torch.randn(2, 50, 32)
    noise = torch.randn(2, 50, 32)
    valid = _valid(batch=2, padded=3)
    exact, diagnostics = fake_score_velocity_loss(noise - clean, clean, noise, valid)
    assert torch.allclose(exact, torch.tensor(0.0))
    prediction = torch.zeros(2, 50, 32)
    loss, _ = fake_score_velocity_loss(prediction, clean, noise, valid)
    expected = masked_mean((noise - clean).square(), valid).mean()
    assert torch.allclose(loss, expected)
    assert torch.all(diagnostics["per_sample"] == 0)


def test_uniform_time_sampler_stays_inside_open_interval_and_validates_bounds() -> None:
    times = sample_uniform_time(4096, minimum_time=0.02, maximum_time=0.98, device=torch.device("cpu"))
    assert times.shape == (4096,) and times.dtype == torch.float32
    assert float(times.min()) >= 0.02 and float(times.max()) <= 0.98
    with pytest.raises(ValueError):
        sample_uniform_time(2, minimum_time=0.0, maximum_time=0.5, device=torch.device("cpu"))
    with pytest.raises(ValueError):
        sample_uniform_time(2, minimum_time=0.5, maximum_time=1.0, device=torch.device("cpu"))


def test_rectified_clean_prediction_identity() -> None:
    clean = torch.randn(3, 50, 32)
    noise = torch.randn(3, 50, 32)
    time = torch.tensor([0.2, 0.5, 0.9])
    x_t = (1 - time)[:, None, None] * clean + time[:, None, None] * noise
    assert torch.allclose(rectified_flow_clean_prediction(x_t, time, noise - clean), clean, atol=1e-6)
    assert torch.allclose(rectified_flow_clean_prediction(x_t, torch.tensor(0.5), noise - clean)[1], clean[1], atol=1e-6)
