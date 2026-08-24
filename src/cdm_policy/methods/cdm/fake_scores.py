"""PI0.5-initialized fake score (the online fake teacher psi) sharing the frozen teacher prefix."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from cdm_policy.backends.lerobot.pi05_teacher import (
    LeRobotPI05Teacher,
    PI05ConditionCache,
    cache_fingerprint,
)


def _cache_dtype(cache: Any) -> torch.dtype | None:
    stack = [cache]
    seen: set[int] = set()
    while stack:
        value = stack.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, Tensor):
            return value.dtype
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
        elif hasattr(value, "__dict__"):
            stack.extend(vars(value).values())
    return None


class PI05CloneFakeScore(nn.Module):
    """Trainable deep copy of the PI0.5 action-expert suffix evaluated against the immutable prefix cache.

    Only suffix computation is cloned: the Gemma action expert plus the action/time projections. The
    frozen vision/language prefix stays owned by the teacher and its KV cache is cloned per query so
    the shared cache is never mutated.
    """

    classification = "PI0.5-initialized fake score (action-expert suffix) with shared immutable prefix"

    def __init__(self, teacher: LeRobotPI05Teacher) -> None:
        super().__init__()
        self._condition_builder = teacher
        source = teacher.policy.model
        self.gemma_expert = copy.deepcopy(source.paligemma_with_expert.gemma_expert)
        self.action_in_proj = copy.deepcopy(source.action_in_proj)
        self.action_out_proj = copy.deepcopy(source.action_out_proj)
        self.time_mlp_in = copy.deepcopy(source.time_mlp_in)
        self.time_mlp_out = copy.deepcopy(source.time_mlp_out)
        self.config = copy.deepcopy(source.config)
        self.model_id = teacher.model_id
        self.model_revision = teacher.model_revision
        self.processor_revision = teacher.processor_revision
        self.device = teacher.device
        self.requires_grad_(True)
        full = sum(parameter.numel() for parameter in teacher.policy.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters())
        self.parameter_report = {
            "total_teacher_parameters": full,
            "trainable_fake_score_parameters": trainable,
            "shared_frozen_parameters": full - trainable,
            "expected_parameter_memory_bytes": sum(
                parameter.numel() * parameter.element_size() for parameter in self.parameters()
            ),
            "device": str(self.device),
        }

    def verify_initialization(self) -> None:
        source = self._condition_builder.policy.model
        source_modules = {
            "gemma_expert": source.paligemma_with_expert.gemma_expert,
            "action_in_proj": source.action_in_proj,
            "action_out_proj": source.action_out_proj,
            "time_mlp_in": source.time_mlp_in,
            "time_mlp_out": source.time_mlp_out,
        }
        reference = {
            f"{prefix}.{name}": parameter
            for prefix, module in source_modules.items()
            for name, parameter in module.named_parameters()
        }
        current = dict(self.named_parameters())
        if current.keys() != reference.keys():
            raise RuntimeError("PI0.5 fake-score clone does not match the teacher suffix structure")
        for name, parameter in current.items():
            expected = reference[name]
            if parameter.shape != expected.shape or not torch.equal(
                parameter.detach().to(expected.dtype), expected.detach().to(parameter.device)
            ):
                raise RuntimeError(f"PI0.5 fake-score parameter changed before initialization check: {name}")

    def condition(self, raw_batch: dict[str, Any]) -> PI05ConditionCache:
        return self._condition_builder.encode_condition(
            self._condition_builder.preprocess_observation(raw_batch)
        )

    def forward(self, condition: PI05ConditionCache, x_t: Tensor, time: Tensor) -> Tensor:
        from lerobot.policies.pi05.modeling_pi05 import (
            clone_past_key_values,
            create_sinusoidal_pos_embedding,
            make_att_2d_masks,
            prepare_attention_masks_4d,
        )

        if x_t.shape != (condition.batch_size, 50, 32) or time.shape != (condition.batch_size,):
            raise ValueError("PI0.5 fake-score query must be actions [B,50,32] and time [B]")
        before = cache_fingerprint(condition.past_key_values)
        if before != condition.fingerprint:
            raise RuntimeError("shared PI0.5 prefix cache changed before fake-score query")
        # PI0.5 keeps its action/time projections in FP32; the Gemma expert runs at the prefix
        # cache precision (checkpoint-native BF16) even when its masters were promoted to FP32.
        with torch.autocast(device_type=x_t.device.type, enabled=False):
            time_embedding = create_sinusoidal_pos_embedding(
                time.float(),
                self.action_in_proj.out_features,
                min_period=self.config.min_period,
                max_period=self.config.max_period,
                device=time.device,
            ).float()
            suffix = self.action_in_proj(x_t.float())
            time_embedding = F.silu(
                self.time_mlp_out(F.silu(self.time_mlp_in(time_embedding)))
            )
        suffix_pad = torch.ones(x_t.shape[:2], dtype=torch.bool, device=x_t.device)
        suffix_att = torch.zeros_like(suffix_pad)
        suffix_att[:, 0] = True
        suffix_length = suffix.shape[1]
        prefix_mask = condition.prefix_pad_masks[:, None, :].expand(-1, suffix_length, -1)
        suffix_mask = make_att_2d_masks(suffix_pad, suffix_att)
        attention = prepare_attention_masks_4d(torch.cat((prefix_mask, suffix_mask), dim=2))
        offsets = condition.prefix_pad_masks.sum(dim=-1)[:, None]
        positions = offsets + torch.cumsum(suffix_pad, dim=1) - 1
        expert_dtype = next(self.gemma_expert.parameters()).dtype
        compute_dtype = _cache_dtype(condition.past_key_values) or expert_dtype
        use_autocast = expert_dtype != compute_dtype and compute_dtype in {torch.bfloat16, torch.float16}
        self.gemma_expert.model.config._attn_implementation = "eager"
        with torch.autocast(device_type=x_t.device.type, dtype=compute_dtype, enabled=use_autocast):
            output = self.gemma_expert.model.forward(
                inputs_embeds=suffix.to(expert_dtype),
                attention_mask=attention,
                position_ids=positions,
                past_key_values=clone_past_key_values(condition.past_key_values),
                use_cache=False,
                adarms_cond=time_embedding,
            ).last_hidden_state
        with torch.autocast(device_type=x_t.device.type, enabled=False):
            velocity = self.action_out_proj(output[:, -50:].float())
        if cache_fingerprint(condition.past_key_values) != before:
            raise RuntimeError("PI0.5 fake-score suffix mutated the shared prefix cache")
        return velocity


__all__ = ["PI05CloneFakeScore"]
