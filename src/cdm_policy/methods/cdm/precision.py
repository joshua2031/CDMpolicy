"""FP32 master weights for trainable parameters of BF16 checkpoints.

LeRobot keeps the PI0.5 Gemma action expert and the SmolVLA action expert in BF16. AdamW updates at
learning rates around 1e-5 are smaller than half a BF16 ulp for typical weights and would be rounded
away, so trainable parameters are promoted in place to FP32 masters; compute precision is still
governed by the backends' own casts and the trainer autocast.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def promote_trainable_parameters_to_float32(module: nn.Module) -> dict[str, Any]:
    """Cast every trainable floating-point parameter of ``module`` to float32 in place and report."""

    promoted: dict[str, int] = {}
    frozen: dict[str, int] = {}
    trainable = 0
    for parameter in module.parameters():
        if not parameter.is_floating_point():
            continue
        if parameter.requires_grad:
            trainable += parameter.numel()
            if parameter.dtype != torch.float32:
                promoted[str(parameter.dtype)] = promoted.get(str(parameter.dtype), 0) + parameter.numel()
                parameter.data = parameter.data.to(torch.float32)
                if parameter.grad is not None:
                    parameter.grad = None
        else:
            frozen[str(parameter.dtype)] = frozen.get(str(parameter.dtype), 0) + parameter.numel()
    return {
        "trainable_float32_parameters": trainable,
        "promoted_parameters_by_source_dtype": promoted,
        "frozen_parameters_by_dtype": frozen,
    }


def assert_trainable_parameters_float32(module: nn.Module, label: str) -> None:
    offending = [
        str(parameter.dtype)
        for parameter in module.parameters()
        if parameter.requires_grad and parameter.is_floating_point() and parameter.dtype != torch.float32
    ]
    if offending:
        raise RuntimeError(
            f"{label} has trainable parameters outside float32 ({sorted(set(offending))}); "
            "promote them before optimization so small AdamW updates are not rounded away"
        )


__all__ = ["assert_trainable_parameters_float32", "promote_trainable_parameters_to_float32"]
