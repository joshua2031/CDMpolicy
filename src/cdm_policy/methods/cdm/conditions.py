"""Reuse of frozen prefix conditions across the phases of one training step.

The trainer fetches ``gradient_accumulation`` microbatches once per global step and replays that same
list through every phase of ``phase_schedule()``. Under the CDM schedule ``("fake", "fake",
"generator")`` each microbatch is therefore conditioned three times on identical observations, and
both VLM prefix forwards -- SmolVLA's and PI0.5's -- are recomputed identically each time. The PI0.5
prefix is the most expensive single operation in a step, so serving one condition per microbatch
removes two thirds of that work.

Reuse is safe because a condition is *already* reused many times inside one ``loss()`` call: the
backward simulation queries the student velocity ``N ~ U{1, max_steps}`` times against the same KV
cache, and ``denoise_step`` restores the cache with ``crop(prefix_len)`` after appending the suffix.
Serving the same object again in a later phase is that identical operation, not a new one.

Nothing here is best-effort. The cache is armed only by an explicit :meth:`PhaseConditionCache.begin`
call from the training loop, it is dropped whenever the global step advances, and every hit is
verified against a fingerprint of the batch. A stale or mismatched condition raises instead of
silently conditioning the losses on the wrong observations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

#: Row identities carried by a LeRobot sample, in decreasing order of strength.
IDENTITY_KEYS = ("index", "episode_index", "frame_index")

Fingerprint = tuple[Any, ...]


def batch_fingerprint(batch: dict[str, Any]) -> Fingerprint:
    """Return an exact identity for the rows of ``batch``.

    LeRobot samples carry integer row indices, which identify the microbatch exactly. Batches that
    lack them (the toy fixtures in the test suite) fall back to a deterministic digest of the
    observation state. A batch with neither is rejected rather than cached unchecked.
    """

    parts: list[Any] = []
    for name in IDENTITY_KEYS:
        value = batch.get(name)
        if value is None:
            continue
        parts.append((name, tuple(torch.as_tensor(value).detach().cpu().flatten().tolist())))
    if parts:
        return tuple(parts)
    state = batch.get("observation.state")
    if state is None:
        raise KeyError(
            "condition caching requires a batch identity: none of "
            f"{IDENTITY_KEYS} nor observation.state is present"
        )
    tensor = torch.as_tensor(state).detach().float()
    return (
        (
            "observation.state",
            tuple(int(size) for size in tensor.shape),
            float(tensor.sum()),
            float(tensor.abs().sum()),
        ),
    )


def condition_bytes(value: Any, seen: set[int] | None = None) -> int:
    """Sum the distinct tensor storage reachable from a condition object, for VRAM diagnostics."""

    if seen is None:
        seen = set()
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (list, tuple, set, frozenset)):
        return sum(condition_bytes(item, seen) for item in value)
    if isinstance(value, dict):
        return sum(condition_bytes(item, seen) for item in value.values())
    attributes = getattr(value, "__dict__", None)
    if attributes:
        return sum(condition_bytes(item, seen) for item in attributes.values())
    return 0


@dataclass(frozen=True)
class ConditionCacheStatistics:
    """Counters describing one global step's cache behaviour."""

    hits: int
    misses: int
    entries: int
    bytes: int

    def as_metrics(self) -> dict[str, float]:
        """Name the scope in the keys: hits/misses accumulate over a global step, sizes are current.

        ``step_hit_rate`` is omitted rather than reported as zero when nothing was looked up, so an
        idle cache is never indistinguishable from one that is missing every time.
        """

        lookups = self.hits + self.misses
        metrics = {
            "condition_cache/step_hits": float(self.hits),
            "condition_cache/step_misses": float(self.misses),
            "condition_cache/resident_entries": float(self.entries),
            "condition_cache/resident_megabytes": float(self.bytes) / (1024.0 * 1024.0),
        }
        if lookups:
            metrics["condition_cache/step_hit_rate"] = float(self.hits) / float(lookups)
        return metrics


class PhaseConditionCache:
    """One global step's worth of prefix conditions, keyed by kind and microbatch index.

    ``maximum_entries`` bounds the microbatches held *per kind*, so it is compared against
    ``training.gradient_accumulation`` by the configuration validator. Exceeding it raises: a cache
    that quietly stopped covering the accumulation window would look like a performance regression
    with no diagnostic.
    """

    def __init__(self, *, enabled: bool, maximum_entries: int) -> None:
        if maximum_entries < 1:
            raise ValueError("condition cache maximum_entries must be positive")
        self.enabled = bool(enabled)
        self.maximum_entries = int(maximum_entries)
        self._entries: dict[tuple[str, int], tuple[Fingerprint, Any]] = {}
        self._global_step: int | None = None
        self._microbatch_index: int | None = None
        self._hits = 0
        self._misses = 0

    @property
    def armed(self) -> bool:
        return self.enabled and self._microbatch_index is not None

    def begin(self, *, global_step: int, microbatch_index: int) -> None:
        """Arm the cache for one microbatch, dropping everything held for an earlier global step."""

        if microbatch_index < 0:
            raise ValueError("microbatch_index must be non-negative")
        if not self.enabled:
            return
        if self._global_step != global_step:
            self.clear()
            self._global_step = int(global_step)
        self._microbatch_index = int(microbatch_index)

    def disarm(self) -> None:
        """Force every subsequent lookup to recompute and release the held conditions.

        Used by the validation probe, which runs after a completed global step on batches the cache
        never saw. Releasing here also keeps the resident prefixes from competing for VRAM with the
        probe's own forward passes.
        """

        self._entries.clear()
        self._microbatch_index = None

    def clear(self) -> None:
        self._entries.clear()
        self._microbatch_index = None
        self._global_step = None

    def reset_counters(self) -> None:
        self._hits = 0
        self._misses = 0

    def get(self, kind: str, batch: dict[str, Any], encode: Callable[[], Any]) -> Any:
        """Return the cached condition for ``kind`` and the armed microbatch, or encode and store it."""

        if not self.armed:
            return encode()
        key = (kind, int(self._microbatch_index))
        fingerprint = batch_fingerprint(batch)
        cached = self._entries.get(key)
        if cached is not None:
            stored_fingerprint, condition = cached
            if stored_fingerprint != fingerprint:
                raise RuntimeError(
                    f"cached {kind} condition for microbatch {key[1]} belongs to a different batch; "
                    "the trainer must replay the identical microbatch list across the phases of a step"
                )
            self._hits += 1
            return condition
        held = sum(1 for existing_kind, _ in self._entries if existing_kind == kind)
        if held >= self.maximum_entries:
            raise RuntimeError(
                f"a global step presented more than maximum_entries={self.maximum_entries} distinct "
                f"microbatches for {kind!r}; raise cdm.condition_cache.maximum_entries rather than "
                "letting the cache silently stop covering the accumulation window"
            )
        condition = encode()
        self._misses += 1
        self._entries[key] = (fingerprint, condition)
        return condition

    def statistics(self) -> ConditionCacheStatistics:
        seen: set[int] = set()
        total = sum(condition_bytes(condition, seen) for _, condition in self._entries.values())
        return ConditionCacheStatistics(
            hits=self._hits,
            misses=self._misses,
            entries=len(self._entries),
            bytes=total,
        )


__all__ = [
    "ConditionCacheStatistics",
    "Fingerprint",
    "IDENTITY_KEYS",
    "PhaseConditionCache",
    "batch_fingerprint",
    "condition_bytes",
]
