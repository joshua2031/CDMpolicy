"""Cross-phase prefix reuse must be free: identical losses, fewer encodes, and no stale conditions."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch

from cdm_policy.config import ConfigError, load_config, validate_config
from cdm_policy.methods.cdm.conditions import (
    PhaseConditionCache,
    batch_fingerprint,
    condition_bytes,
)

from _toys import toy_batch, toy_program


def _run_step(program: Any, batches: list[dict[str, Any]], *, global_step: int) -> list[float]:
    """Replay one global step the way the trainer does: every phase over the same microbatch list."""

    losses = []
    for phase in program.phase_schedule():
        for index, batch in enumerate(batches, start=1):
            program.begin_microbatch(phase, global_step=global_step, microbatch_index=index)
            loss, _ = program.loss(program.prepare_phase_batch(batch, phase), phase)
            losses.append(float(loss.detach()))
    return losses


def _seeded_step(program: Any, batches: list[dict[str, Any]], *, global_step: int) -> list[float]:
    torch.manual_seed(1234)
    return _run_step(program, batches, global_step=global_step)


# ----------------------------------------------------------------------- cache primitives


def test_fingerprint_distinguishes_batches_and_survives_row_identities() -> None:
    first = {"observation.state": torch.zeros(2, 4), "index": torch.tensor([7, 8])}
    same = {"observation.state": torch.ones(2, 4), "index": torch.tensor([7, 8])}
    other = {"observation.state": torch.zeros(2, 4), "index": torch.tensor([7, 9])}
    # Row indices identify the microbatch, so they dominate the observation content.
    assert batch_fingerprint(first) == batch_fingerprint(same)
    assert batch_fingerprint(first) != batch_fingerprint(other)

    # Batches without row indices fall back to the observation digest.
    assert batch_fingerprint({"observation.state": torch.zeros(2, 4)}) != batch_fingerprint(
        {"observation.state": torch.ones(2, 4)}
    )
    with pytest.raises(KeyError, match="batch identity"):
        batch_fingerprint({"action": torch.zeros(2, 4)})


def test_cache_serves_one_encode_per_microbatch_and_drops_the_previous_step() -> None:
    cache = PhaseConditionCache(enabled=True, maximum_entries=4)
    calls = {"n": 0}

    def encode() -> object:
        calls["n"] += 1
        return object()

    batches = [{"observation.state": torch.full((2, 3), float(i))} for i in range(2)]
    for phase_repeat in range(3):
        for index, batch in enumerate(batches, start=1):
            cache.begin(global_step=0, microbatch_index=index)
            cache.get("teacher", batch, encode)
        assert calls["n"] == 2, f"repeat {phase_repeat} recomputed a cached prefix"

    statistics = cache.statistics()
    assert (statistics.hits, statistics.misses, statistics.entries) == (4, 2, 2)

    # Advancing the global step must discard everything held for the previous one.
    cache.begin(global_step=1, microbatch_index=1)
    cache.get("teacher", batches[0], encode)
    assert calls["n"] == 3
    assert cache.statistics().entries == 1


def test_cache_refuses_a_condition_built_from_a_different_batch() -> None:
    cache = PhaseConditionCache(enabled=True, maximum_entries=4)
    cache.begin(global_step=0, microbatch_index=1)
    cache.get("student", {"observation.state": torch.zeros(2, 3)}, object)
    cache.begin(global_step=0, microbatch_index=1)
    with pytest.raises(RuntimeError, match="different batch"):
        cache.get("student", {"observation.state": torch.ones(2, 3)}, object)


def test_disabled_and_disarmed_caches_always_recompute() -> None:
    calls = {"n": 0}

    def encode() -> object:
        calls["n"] += 1
        return object()

    batch = {"observation.state": torch.zeros(2, 3)}
    disabled = PhaseConditionCache(enabled=False, maximum_entries=4)
    disabled.begin(global_step=0, microbatch_index=1)
    disabled.get("student", batch, encode)
    disabled.get("student", batch, encode)
    assert calls["n"] == 2 and not disabled.armed

    armed = PhaseConditionCache(enabled=True, maximum_entries=4)
    armed.begin(global_step=0, microbatch_index=1)
    armed.get("student", batch, encode)
    armed.disarm()
    armed.get("student", batch, encode)
    assert calls["n"] == 4


def test_condition_bytes_counts_shared_storage_once() -> None:
    shared = torch.zeros(4, 8)
    assert condition_bytes([shared, shared]) == shared.numel() * shared.element_size()
    assert condition_bytes({"a": torch.zeros(2), "b": None, "c": "text"}) == 8


# ----------------------------------------------------------------------- program integration


def test_cached_and_uncached_steps_produce_identical_losses() -> None:
    batches = [toy_batch(batch_size=2), toy_batch(batch_size=2)]
    for index, batch in enumerate(batches):
        batch["index"] = torch.tensor([2 * index, 2 * index + 1])

    torch.manual_seed(0)
    uncached, _, _ = toy_program(condition_cache={"enabled": False, "maximum_entries": 8})
    torch.manual_seed(0)
    cached, _, _ = toy_program(condition_cache={"enabled": True, "maximum_entries": 8})

    plain = _seeded_step(uncached, copy.deepcopy(batches), global_step=0)
    reused = _seeded_step(cached, copy.deepcopy(batches), global_step=0)
    assert plain == reused, "caching the frozen prefix changed the losses"


def test_program_encodes_each_prefix_once_per_microbatch_instead_of_once_per_phase() -> None:
    batches = [toy_batch(batch_size=2), toy_batch(batch_size=2)]
    for index, batch in enumerate(batches):
        batch["index"] = torch.tensor([2 * index, 2 * index + 1])

    uncached, plain_student, plain_teacher = toy_program(
        condition_cache={"enabled": False, "maximum_entries": 8}
    )
    _seeded_step(uncached, copy.deepcopy(batches), global_step=0)
    phases = len(uncached.phase_schedule())
    assert plain_student.encode_calls == phases * len(batches)
    assert plain_teacher.encode_calls == phases * len(batches)

    cached, reuse_student, reuse_teacher = toy_program(
        condition_cache={"enabled": True, "maximum_entries": 8}
    )
    _seeded_step(cached, copy.deepcopy(batches), global_step=0)
    assert reuse_student.encode_calls == len(batches)
    assert reuse_teacher.encode_calls == len(batches)


def test_advancing_the_global_step_reencodes_and_reports_cache_metrics() -> None:
    batches = [toy_batch(batch_size=2)]
    batches[0]["index"] = torch.tensor([0, 1])
    program, _, teacher = toy_program(condition_cache={"enabled": True, "maximum_entries": 8})

    _seeded_step(program, copy.deepcopy(batches), global_step=0)
    assert teacher.encode_calls == 1
    _seeded_step(program, copy.deepcopy(batches), global_step=1)
    assert teacher.encode_calls == 2, "the cache outlived the global step that built it"

    program.set_step_context(diagnostics_enabled=True)
    metrics = program.gradient_diagnostics("generator")
    assert metrics["condition_cache/step_hits"] > 0
    assert metrics["condition_cache/step_misses"] > 0
    assert 0.0 < metrics["condition_cache/step_hit_rate"] <= 1.0
    assert metrics["condition_cache/resident_megabytes"] > 0.0
    # Published once per step from the last phase; a mid-step sample of a cold cache would read 0%.
    assert not any(key.startswith("condition_cache/") for key in program.gradient_diagnostics("fake"))


def test_validation_probe_never_serves_a_training_condition() -> None:
    training_batch = toy_batch(batch_size=2)
    training_batch["index"] = torch.tensor([0, 1])
    probe_batch = toy_batch(batch_size=2)
    probe_batch["index"] = torch.tensor([90, 91])

    program, _, teacher = toy_program(condition_cache={"enabled": True, "maximum_entries": 8})
    program.begin_microbatch("fake", global_step=0, microbatch_index=1)
    program.loss(training_batch, "fake")
    before = teacher.encode_calls

    program.validation_loss(probe_batch)
    assert teacher.encode_calls > before
    assert not program.condition_cache.armed


def test_device_migration_drops_cached_conditions() -> None:
    batch = toy_batch(batch_size=2)
    batch["index"] = torch.tensor([0, 1])
    program, _, _ = toy_program(condition_cache={"enabled": True, "maximum_entries": 8})
    program.begin_microbatch("fake", global_step=0, microbatch_index=1)
    program.loss(batch, "fake")
    assert program.condition_cache.statistics().entries > 0
    program.to("cpu")
    assert program.condition_cache.statistics().entries == 0


def test_provenance_records_both_optimizations() -> None:
    program, _, _ = toy_program(condition_cache={"enabled": True, "maximum_entries": 8})
    provenance = program.extra_provenance()
    assert provenance["prefix_condition_cache"]["enabled"] is True
    assert provenance["prefix_condition_cache"]["maximum_entries"] == 8
    assert provenance["dropped_teacher_camera_features"] == []


# ----------------------------------------------------------------------- configuration


def test_default_config_enables_both_optimizations() -> None:
    config = load_config("configs/methods/cdm.yaml")
    assert config["cdm"]["condition_cache"] == {"enabled": True, "maximum_entries": 8}
    assert config["cdm"]["drop_empty_cameras"] is True
    # A cache smaller than the accumulation window would silently recompute prefixes.
    assert config["cdm"]["condition_cache"]["maximum_entries"] >= config["training"]["gradient_accumulation"]


def test_config_rejects_incoherent_cache_settings() -> None:
    base = load_config("configs/methods/cdm.yaml")

    unknown = copy.deepcopy(base)
    unknown["cdm"]["condition_cache"]["reuse_across_steps"] = True
    with pytest.raises(ConfigError, match="cdm.condition_cache"):
        validate_config(unknown)

    too_small = copy.deepcopy(base)
    too_small["cdm"]["condition_cache"]["maximum_entries"] = 1
    with pytest.raises(ConfigError, match="gradient_accumulation"):
        validate_config(too_small)

    not_boolean = copy.deepcopy(base)
    not_boolean["cdm"]["drop_empty_cameras"] = "yes"
    with pytest.raises(ConfigError, match="drop_empty_cameras must be a boolean"):
        validate_config(not_boolean)


def test_cache_raises_instead_of_silently_outgrowing_its_budget() -> None:
    cache = PhaseConditionCache(enabled=True, maximum_entries=2)
    for index in range(1, 3):
        cache.begin(global_step=0, microbatch_index=index)
        cache.get("teacher", {"observation.state": torch.full((2, 3), float(index))}, object)
    cache.begin(global_step=0, microbatch_index=3)
    with pytest.raises(RuntimeError, match="maximum_entries"):
        cache.get("teacher", {"observation.state": torch.full((2, 3), 3.0)}, object)
    # The budget is per kind, so the other backbone still has its full allowance.
    cache.get("student", {"observation.state": torch.full((2, 3), 3.0)}, object)


def test_disarming_releases_the_held_conditions() -> None:
    cache = PhaseConditionCache(enabled=True, maximum_entries=4)
    cache.begin(global_step=0, microbatch_index=1)
    cache.get("teacher", {"observation.state": torch.zeros(2, 3)}, lambda: torch.zeros(64))
    assert cache.statistics().entries == 1
    cache.disarm()
    assert cache.statistics().entries == 0 and not cache.armed


def test_the_equivalence_assertion_would_notice_a_wrong_condition(monkeypatch) -> None:
    """A negative control: if a wrong condition did not move the loss, the equivalence test is vacuous."""

    program, student, teacher = toy_program(condition_cache={"enabled": True, "maximum_entries": 8})
    first = toy_batch(batch_size=2)
    first["index"] = torch.tensor([0, 1])
    second = toy_batch(batch_size=2)
    second["index"] = torch.tensor([2, 3])

    torch.manual_seed(7)
    program.begin_microbatch("fake", global_step=0, microbatch_index=1)
    honest = float(program.loss(second, "fake")[0].detach())

    # Hand the second batch the first batch's conditions, bypassing the fingerprint guard entirely.
    wrong_student = student.encode_condition(student.preprocess_observation(first))
    wrong_teacher = teacher.encode_condition(teacher.preprocess_observation(first))
    monkeypatch.setattr(program, "_student_condition", lambda batch: wrong_student)
    monkeypatch.setattr(program, "_teacher_condition", lambda batch: wrong_teacher)
    torch.manual_seed(7)
    program.begin_microbatch("fake", global_step=1, microbatch_index=1)
    corrupted = float(program.loss(second, "fake")[0].detach())

    assert corrupted != pytest.approx(honest), (
        "the toy backbones ignore their condition, so the cached-vs-uncached equivalence test proves nothing"
    )
