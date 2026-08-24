"""Continuous-Time Distribution Matching for action-chunk flow policies."""

from .ema import StudentEMA
from .fake_scores import PI05CloneFakeScore
from .losses import distribution_matching_loss, fake_score_velocity_loss, masked_mean, off_trajectory_point
from .precision import assert_trainable_parameters_float32, promote_trainable_parameters_to_float32
from .program import CDMProgram
from .schedule import (
    AnchorSchedule,
    fixed_anchor_schedule,
    gather_anchor,
    sample_anchor_indices,
    sample_dynamic_anchor_schedule,
    validate_anchor_times,
)
from .simulation import BackwardTrajectory, anchor_clean_prediction, simulate_backward_euler

__all__ = [
    "AnchorSchedule",
    "BackwardTrajectory",
    "CDMProgram",
    "PI05CloneFakeScore",
    "StudentEMA",
    "anchor_clean_prediction",
    "assert_trainable_parameters_float32",
    "distribution_matching_loss",
    "fake_score_velocity_loss",
    "fixed_anchor_schedule",
    "gather_anchor",
    "masked_mean",
    "off_trajectory_point",
    "promote_trainable_parameters_to_float32",
    "sample_anchor_indices",
    "sample_dynamic_anchor_schedule",
    "simulate_backward_euler",
    "validate_anchor_times",
]
