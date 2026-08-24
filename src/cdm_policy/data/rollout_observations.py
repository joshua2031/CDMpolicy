"""On-policy conditioning observations collected from student rollouts.

The distribution-matching losses condition on observations and never read actions, so a rollout
store holds only what conditioning needs: the two camera frames, the proprioceptive state, and the
instruction, tagged with where the observation came from. Measured on the pretrained student, the
student-teacher divergence these losses exist to close is 4.7x larger on its own successful rollout
states than on expert-dataset states, and 13x larger late in its failures -- expert states, where
the original run conditioned, carry almost none of it.

Batches drawn here are deterministic functions of (seed, global_step, microbatch_index), so the
same microbatch slot yields the same batch in every phase of a training step -- the trainer replays
one microbatch list through all phases and the prefix-condition cache fingerprints what it serves --
and a resumed run regenerates identical batches without any iterator state in the checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor

#: The keys a stored observation must carry, with their per-observation shapes.
OBSERVATION_IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
OBSERVATION_STATE_KEY = "observation.state"
#: Marker key added to batches so losses can attribute metrics to their conditioning source.
CONDITIONING_SOURCE_KEY = "conditioning_source"

_EPISODE_FIELDS = {"suite", "task_id", "seed", "success", "replans", "instruction", "observations"}


def _validate_episode(episode: dict[str, Any], path: Path, index: int) -> None:
    missing = _EPISODE_FIELDS.difference(episode)
    if missing:
        raise ValueError(f"{path} episode {index} lacks fields {sorted(missing)}")
    if not isinstance(episode["observations"], list) or not episode["observations"]:
        raise ValueError(f"{path} episode {index} holds no observations")
    for position, observation in enumerate(episode["observations"]):
        for key in OBSERVATION_IMAGE_KEYS:
            value = observation.get(key)
            if not isinstance(value, Tensor) or value.dtype != torch.uint8 or value.shape != (1, 3, 256, 256):
                raise ValueError(
                    f"{path} episode {index} observation {position}: {key} must be uint8 [1,3,256,256]"
                )
        state = observation.get(OBSERVATION_STATE_KEY)
        if not isinstance(state, Tensor) or state.dtype != torch.float32 or state.ndim != 2 or state.shape[0] != 1:
            raise ValueError(
                f"{path} episode {index} observation {position}: {OBSERVATION_STATE_KEY} must be float32 [1,D]"
            )


class RolloutObservationStore:
    """Flat pool of rollout observations loaded eagerly from one or more collector shards.

    Images stay uint8 in memory (a 7,000-observation pool is ~2.7 GiB; float32 would quadruple it)
    and are converted per batch. Episodes from every shard are pooled; failure episodes replan more
    often before their horizon, so hard states arrive naturally over-represented.
    """

    def __init__(self, paths: list[str | Path]) -> None:
        if not paths:
            raise ValueError("rollout observation store requires at least one shard path")
        self.paths = [Path(p) for p in paths]
        self._observations: list[dict[str, Any]] = []
        counts = {"episodes": 0, "successes": 0}
        for path in self.paths:
            if not path.exists():
                raise FileNotFoundError(f"rollout observation shard missing: {path}")
            episodes = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(episodes, list) or not episodes:
                raise ValueError(f"{path} does not contain a non-empty episode list")
            for index, episode in enumerate(episodes):
                _validate_episode(episode, path, index)
                counts["episodes"] += 1
                counts["successes"] += bool(episode["success"])
                for replan_index, observation in enumerate(episode["observations"]):
                    self._observations.append(
                        {
                            "images": {key: observation[key] for key in OBSERVATION_IMAGE_KEYS},
                            "state": observation[OBSERVATION_STATE_KEY],
                            "task": str(episode["instruction"]),
                            "episode_success": bool(episode["success"]),
                            "replan_index": int(replan_index),
                        }
                    )
        self.episode_count = counts["episodes"]
        self.success_count = counts["successes"]

    def __len__(self) -> int:
        return len(self._observations)

    def summary(self) -> dict[str, Any]:
        return {
            "shards": [str(p) for p in self.paths],
            "episodes": self.episode_count,
            "successful_episodes": self.success_count,
            "observations": len(self._observations),
            "observations_from_failures": sum(
                1 for o in self._observations if not o["episode_success"]
            ),
        }

    def sample_batch(self, batch_size: int, *, seed: int) -> dict[str, Any]:
        """Draw a conditioning batch, deterministically for ``seed``.

        The batch carries exactly what the CDM losses read from a batch -- the observation keys and
        ``task`` -- plus the source marker. It deliberately carries no ``action`` or
        ``action_is_pad``: rollout observations have no ground-truth chunk, and the program's
        validity mask correctly defaults to all-valid for them (a rollout window never straddles an
        episode boundary the way a dataset window does).
        """

        if batch_size < 1:
            raise ValueError("rollout batch_size must be positive")
        if batch_size > len(self._observations):
            raise ValueError(
                f"rollout pool holds {len(self._observations)} observations, fewer than "
                f"batch_size {batch_size}"
            )
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(self._observations), generator=generator)[:batch_size]
        chosen = [self._observations[int(i)] for i in indices]
        batch: dict[str, Any] = {
            key: torch.cat(
                [c["images"][key].to(torch.float32).div_(255.0) for c in chosen], dim=0
            )
            for key in OBSERVATION_IMAGE_KEYS
        }
        batch[OBSERVATION_STATE_KEY] = torch.cat([c["state"] for c in chosen], dim=0)
        batch["task"] = [c["task"] for c in chosen]
        batch[CONDITIONING_SOURCE_KEY] = "rollout"
        return batch


def rollout_batch_seed(base_seed: int, global_step: int, microbatch_index: int) -> int:
    """Stable seed for the batch served to one microbatch slot of one global step.

    Pure function of its arguments so every phase of a step sees the identical batch and a resumed
    run regenerates the exact stream. The multipliers are odd primes to keep slots from colliding
    across the ranges involved.
    """

    return (int(base_seed) * 1_000_003 + int(global_step) * 8_191 + int(microbatch_index)) % (2**63 - 1)


__all__ = [
    "CONDITIONING_SOURCE_KEY",
    "OBSERVATION_IMAGE_KEYS",
    "OBSERVATION_STATE_KEY",
    "RolloutObservationStore",
    "rollout_batch_seed",
]
