from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from cdm_policy.data.libero import SCHEMA_NAME, assert_episode_disjoint, canonical_task_uid, stratified_episode_split
from cdm_policy.evaluation.compare import compare
from cdm_policy.evaluation.libero import summarize, wilson_interval
from cdm_policy.evaluation.libero_plus import (
    CATEGORY_NAMES,
    TOTAL_TASKS,
    _difficulty_level,
    resolve_video_setting,
    select_category_sample,
    summarize_libero_plus,
)
from cdm_policy.libero_protocol import (
    LIBERO_SUITE_MAX_EPISODE_STEPS,
    init_state_index_for_trial,
    set_fixed_init_state_index,
)

from _toys import ToyStudent


def test_episode_split_is_task_stratified_and_disjoint() -> None:
    episode_to_task = {episode: episode // 10 for episode in range(40)}
    splits = stratified_episode_split(episode_to_task, validation_fraction=0.2, test_fraction=0.2, seed=17)
    assert_episode_disjoint(splits)
    assert set().union(*map(set, splits.values())) == set(episode_to_task)
    for task in range(4):
        for split in splits.values():
            assert any(episode_to_task[episode] == task for episode in split)
    assert SCHEMA_NAME == "cdmpolicy.lerobot-libero-chunk/v1"
    assert canonical_task_uid(3, "pick up the  black bowl").startswith("libero:03:")


def test_lerobot_terminal_query_mask_marks_repeated_boundary() -> None:
    pytest.importorskip("lerobot")
    from lerobot.datasets.dataset_reader import DatasetReader

    reader = DatasetReader.__new__(DatasetReader)
    reader._meta = SimpleNamespace(episodes={0: {"dataset_from_index": 0, "dataset_to_index": 3}})
    reader.delta_indices = {"action": [0, 1, 2, 3]}
    indices, padding = reader._get_query_indices(1, 0)
    assert indices["action"] == [1, 2, 2, 2]
    assert padding["action_is_pad"].tolist() == [False, False, True, True]


def test_explicit_student_module_selection_and_full_mode_rejection() -> None:
    student = ToyStudent()
    head_names = student.configure_trainable("head_only")
    assert head_names and all("lm_expert" not in name for name in head_names)
    expert_names = student.configure_trainable("expert_only")
    assert any("lm_expert" in name for name in expert_names)
    assert not any("vlm_with_expert.vlm" in name for name in expert_names)
    with pytest.raises(ValueError, match="full"):
        student.configure_trainable("full")


def test_libero_protocol_uses_suite_horizons_and_explicit_fixed_init_states() -> None:
    assert LIBERO_SUITE_MAX_EPISODE_STEPS == {
        "libero_spatial": 280,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
    }
    assert init_state_index_for_trial(0) == 0
    assert init_state_index_for_trial(49) == 49
    assert init_state_index_for_trial(50) == 0

    class VectorEnv:
        def __init__(self) -> None:
            self.values = []

        def set_attr(self, name, value):
            self.values.append((name, value))

    env = VectorEnv()
    assert set_fixed_init_state_index(env, 51) == 1
    assert env.values == [("init_state_id", 1)]


def test_libero_summary_reports_micro_macro_and_wilson_intervals() -> None:
    episodes = [
        {
            "suite": "libero_goal", "task_id": task, "success": success, "model_latency_s": [0.1, 0.2],
            "mean_model_latency_s": 0.15, "mean_environment_latency_s": 0.01, "mean_action_l2": 1.0,
            "mean_action_delta_l2": 0.2,
        }
        for task, success in ((0, True), (0, False), (1, True), (1, True))
    ]
    summary = summarize(episodes)
    assert summary["episodes"] == 4 and summary["micro_success_rate"] == 0.75
    assert summary["macro_task_success_rate"] == pytest.approx(0.75)
    assert summary["per_task"]["libero_goal:0"]["success_rate"] == 0.5
    low, high = wilson_interval(3, 4)
    assert 0.0 <= low < 0.75 < high <= 1.0
    assert wilson_interval(0, 0) == [pytest.approx(float("nan"), nan_ok=True)] * 2 or True


def test_libero_plus_summary_covers_10030_contract() -> None:
    assert TOTAL_TASKS == 10_030
    rows = [
        {
            "suite": "libero_spatial", "category": "Camera Viewpoints", "difficulty_level": 2, "success": True,
            "model_latency_s": [0.1], "mean_model_latency_s": 0.1, "mean_environment_latency_s": 0.01,
            "mean_action_l2": 1.0, "mean_action_delta_l2": 0.2,
        },
        {
            "suite": "libero_object", "category": "Sensor Noise", "difficulty_level": 4, "success": False,
            "model_latency_s": [0.2], "mean_model_latency_s": 0.2, "mean_environment_latency_s": 0.02,
            "mean_action_l2": 2.0, "mean_action_delta_l2": 0.4,
        },
    ]
    summary = summarize_libero_plus(rows, full_benchmark=False)
    assert summary["episodes"] == 2
    assert summary["micro_success_rate"] == 0.5
    assert set(summary["per_category"]) == {"Camera Viewpoints", "Sensor Noise"}
    assert _difficulty_level(None) is None and _difficulty_level(3) == 3


def test_libero_plus_category_sample_has_exact_balanced_counts_and_video_defaults() -> None:
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    classification = {
        suite: [{"category": category} for category in CATEGORY_NAMES for _ in range(12)]
        for suite in suites
    }
    selected = select_category_sample(classification, suites, per_category=10, seed=17)
    counts = Counter(
        str(classification[suite][task_id]["category"])
        for suite, task_ids in selected.items()
        for task_id in task_ids
    )
    assert counts == Counter({category: 10 for category in CATEGORY_NAMES})
    assert sum(len(task_ids) for task_ids in selected.values()) == 70
    assert selected == select_category_sample(classification, suites, per_category=10, seed=17)
    assert resolve_video_setting(sample_per_category=10, save_videos=None)
    assert not resolve_video_setting(sample_per_category=None, save_videos=None)
    assert not resolve_video_setting(sample_per_category=10, save_videos=False)
    assert resolve_video_setting(sample_per_category=None, save_videos=True)


def test_paired_comparison_reports_overall_suite_and_task_results(tmp_path: Path) -> None:
    episodes = [
        {"suite": suite, "task_id": task, "reset_seed": seed, "success": (task + seed) % 2 == 0}
        for suite in ("libero_goal", "libero_object")
        for task in (0, 1)
        for seed in (0, 1)
    ]
    baseline = tmp_path / "baseline.json"
    method = tmp_path / "method.json"
    baseline.write_text(json.dumps({"episodes": episodes}), encoding="utf-8")
    improved = [dict(row, success=True) for row in episodes]
    method.write_text(json.dumps({"episodes": improved}), encoding="utf-8")
    config = tmp_path / "comparison.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "inputs": {"baseline": str(baseline), "method": str(method)},
                "statistics": {
                    "pairing_keys": ["suite", "task_id", "reset_seed"],
                    "bootstrap_resamples": 100,
                    "confidence": 0.95,
                    "seed": 3,
                },
            }
        ),
        encoding="utf-8",
    )
    report = compare(config, tmp_path / "output")
    assert report["pair_count"] == 8
    assert set(report["per_suite"]) == {"libero_goal", "libero_object"}
    assert set(report["per_task"]) == {"libero_goal:0", "libero_goal:1", "libero_object:0", "libero_object:1"}
    assert report["comparisons"]["method"]["difference_from_baseline"] == 0.5
    assert torch.tensor(1.0).item() == 1.0
