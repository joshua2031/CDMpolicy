"""On-policy conditioning: the rollout store, the deterministic slot swap, and its config contract."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cdm_policy.config import ConfigError, load_config
from cdm_policy.data.rollout_observations import (
    CONDITIONING_SOURCE_KEY,
    RolloutObservationStore,
    rollout_batch_seed,
)
from cdm_policy.methods.cdm.program import CDMProgram


def _episode(suite: str, task_id: int, seed: int, *, success: bool, observations: int) -> dict:
    return {
        "suite": suite,
        "task_id": task_id,
        "seed": seed,
        "success": success,
        "replans": observations,
        "instruction": f"{suite} task {task_id}",
        "observations": [
            {
                "observation.images.image": torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8),
                "observation.images.image2": torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8),
                "observation.state": torch.randn(1, 8),
            }
            for _ in range(observations)
        ],
    }


@pytest.fixture()
def shard(tmp_path):
    path = tmp_path / "obs_test.pt"
    torch.save(
        [
            _episode("libero_10", 0, 100, success=False, observations=4),
            _episode("libero_10", 1, 101, success=True, observations=3),
        ],
        path,
    )
    return path


def test_store_loads_pools_and_summarizes(shard):
    store = RolloutObservationStore([shard])
    assert len(store) == 7
    summary = store.summary()
    assert summary["episodes"] == 2
    assert summary["successful_episodes"] == 1
    assert summary["observations_from_failures"] == 4


def test_store_rejects_malformed_shards(tmp_path):
    bad = tmp_path / "obs_bad.pt"
    episode = _episode("libero_10", 0, 100, success=False, observations=1)
    episode["observations"][0]["observation.images.image"] = torch.zeros(1, 3, 256, 256)  # float32
    torch.save([episode], bad)
    with pytest.raises(ValueError, match="uint8"):
        RolloutObservationStore([bad])
    with pytest.raises(FileNotFoundError):
        RolloutObservationStore([tmp_path / "missing.pt"])


def test_sample_batch_is_deterministic_and_carries_conditioning_contract(shard):
    store = RolloutObservationStore([shard])
    first = store.sample_batch(4, seed=rollout_batch_seed(7, 3, 2))
    second = store.sample_batch(4, seed=rollout_batch_seed(7, 3, 2))
    other = store.sample_batch(4, seed=rollout_batch_seed(7, 3, 3))
    assert torch.equal(first["observation.state"], second["observation.state"])
    assert not torch.equal(first["observation.state"], other["observation.state"])
    # The batch carries exactly what the losses read: observations and task, no actions, and the
    # images restored to the float [0,1] convention the preprocessors expect.
    assert first[CONDITIONING_SOURCE_KEY] == "rollout"
    assert "action" not in first and "action_is_pad" not in first
    image = first["observation.images.image"]
    assert image.dtype == torch.float32 and image.shape == (4, 3, 256, 256)
    assert 0.0 <= float(image.min()) and float(image.max()) <= 1.0
    assert len(first["task"]) == 4
    with pytest.raises(ValueError, match="fewer than"):
        store.sample_batch(100, seed=1)


def _bare_program(store, *, fraction: float) -> SimpleNamespace:
    """The attributes prepare_phase_batch actually reads, without the two-GPU construction cost."""

    return SimpleNamespace(
        _on_policy_enabled=True,
        _on_policy_fraction=fraction,
        _on_policy_seed=11,
        _microbatch_slot=None,
        _rollout_batch_cache={},
        rollout_store=store,
    )


def test_prepare_phase_batch_swaps_deterministically_and_phase_independently(shard):
    store = RolloutObservationStore([shard])
    program = _bare_program(store, fraction=0.5)
    expert = {"observation.state": torch.zeros(4, 8), "task": ["t"] * 4}

    with pytest.raises(RuntimeError, match="begin_microbatch"):
        CDMProgram.prepare_phase_batch(program, expert, "fake")

    outcomes = {}
    for step in range(12):
        for micro in (1, 2, 3, 4):
            program._microbatch_slot = (step, micro)
            served_fake = CDMProgram.prepare_phase_batch(program, expert, "fake")
            served_generator = CDMProgram.prepare_phase_batch(program, expert, "generator")
            # The same slot must serve the identical object in every phase: the prefix-condition
            # cache fingerprints the batch it conditioned, and a phase-dependent swap would trip it.
            assert served_fake[CONDITIONING_SOURCE_KEY] == served_generator[CONDITIONING_SOURCE_KEY]
            if served_fake[CONDITIONING_SOURCE_KEY] == "rollout":
                assert served_fake is served_generator
                assert torch.equal(
                    served_fake["observation.state"], served_generator["observation.state"]
                )
            outcomes[(step, micro)] = served_fake[CONDITIONING_SOURCE_KEY]
    sources = set(outcomes.values())
    assert sources == {"rollout", "expert"}, "fraction 0.5 over 48 slots must produce both sources"

    # Replaying a slot after a cache clear (a resume) regenerates the identical batch.
    program._microbatch_slot = (3, 2)
    before = CDMProgram.prepare_phase_batch(program, expert, "fake")
    program._rollout_batch_cache.clear()
    after = CDMProgram.prepare_phase_batch(program, expert, "fake")
    assert before[CONDITIONING_SOURCE_KEY] == after[CONDITIONING_SOURCE_KEY]
    if before[CONDITIONING_SOURCE_KEY] == "rollout":
        assert torch.equal(before["observation.state"], after["observation.state"])


def test_prepare_phase_batch_disabled_passes_through():
    program = SimpleNamespace(_on_policy_enabled=False)
    batch = {"observation.state": torch.zeros(2, 8)}
    assert CDMProgram.prepare_phase_batch(program, batch, "fake") is batch


def test_config_validates_on_policy_and_initialization(tmp_path, monkeypatch):
    base = load_config("configs/methods/cdm_low_variance.yaml")

    def reload(mutate):
        import copy

        config = copy.deepcopy(base)
        mutate(config)
        from cdm_policy.config import validate_config

        validate_config(config)

    with pytest.raises(ConfigError, match="stores"):
        reload(lambda c: c["cdm"].update(on_policy={"enabled": True}))
    with pytest.raises(ConfigError, match="fraction"):
        reload(lambda c: c["cdm"].update(on_policy={"enabled": True, "stores": ["x.pt"], "fraction": 1.0}))
    with pytest.raises(ConfigError, match="unknown"):
        reload(lambda c: c["cdm"].update(on_policy={"enabled": True, "stores": ["x.pt"], "refresh": 1}))
    with pytest.raises(ConfigError, match="checkpoint"):
        reload(lambda c: c["cdm"].update(initialize_student_from={"weights": "ema"}))
    with pytest.raises(ConfigError, match="ema or raw"):
        reload(lambda c: c["cdm"].update(initialize_student_from={"checkpoint": "a.pt", "weights": "avg"}))
    # Valid shapes pass.
    reload(lambda c: c["cdm"].update(on_policy={"enabled": True, "stores": ["x.pt"], "fraction": 0.5}))
    reload(lambda c: c["cdm"].update(initialize_student_from={"checkpoint": "a.pt", "weights": "ema"}))
