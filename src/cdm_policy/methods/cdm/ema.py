"""Exponential moving average of the student's trainable delta (reference ``EMAModuleWrapper``)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from cdm_policy.backends.lerobot.smolvla_student import resolve_trainable_state_keys


class StudentEMA(nn.Module):
    """Shadow copies of the trainable student tensors, stored as buffers so full checkpoints resume exactly.

    The decay follows the reference warmup ``min((1+step)/(10+step), decay)``; ``step`` counts completed
    generator updates. Keys and decay travel in the module's extra state so a checkpoint is self-describing.
    """

    def __init__(self, student: nn.Module, *, decay: float) -> None:
        super().__init__()
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = float(decay)
        self.keys: tuple[str, ...] = tuple(resolve_trainable_state_keys(student))
        state = student.state_dict()
        for index, key in enumerate(self.keys):
            self.register_buffer(f"slot_{index:05d}", state[key].detach().clone().float())
        self.register_buffer("update_count", torch.zeros((), dtype=torch.int64))

    @staticmethod
    def effective_decay(step: int, decay: float) -> float:
        if step < 0:
            raise ValueError("EMA step must be nonnegative")
        return min((1.0 + step) / (10.0 + step), decay)

    def _slots(self) -> list[Tensor]:
        return [getattr(self, f"slot_{index:05d}") for index in range(len(self.keys))]

    @torch.no_grad()
    def update(self, student: nn.Module, *, step: int) -> float:
        """Blend the current trainable tensors into the shadows; returns the decay that was applied."""

        decay = self.effective_decay(step, self.decay)
        state = student.state_dict()
        for key, slot in zip(self.keys, self._slots(), strict=True):
            value = state[key]
            if value.shape != slot.shape:
                raise RuntimeError(f"EMA shadow shape changed for {key}")
            slot.lerp_(value.detach().to(device=slot.device, dtype=torch.float32), 1.0 - decay)
        self.update_count += 1
        return decay

    def tensors(self) -> dict[str, Tensor]:
        return dict(zip(self.keys, self._slots(), strict=True))

    def delta_state_dict(self) -> dict[str, Tensor]:
        return {key: slot.detach().cpu() for key, slot in self.tensors().items()}

    def get_extra_state(self) -> dict[str, Any]:
        return {"keys": list(self.keys), "decay": self.decay}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        keys = tuple(str(key) for key in state["keys"])
        if keys != self.keys:
            raise RuntimeError("EMA checkpoint keys do not match the current student fine-tuning contract")
        if float(state["decay"]) != self.decay:
            raise RuntimeError("EMA checkpoint decay does not match the configured decay")


__all__ = ["StudentEMA"]
