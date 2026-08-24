"""Frozen PI0.5 raw rectified-flow backend for LeRobot 0.6.1."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .compatibility import (
    validate_pi05_instance,
    verify_checkpoint_projection_loaded,
    verify_installed_lerobot,
)


def _dtype(value: str | torch.dtype) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    choices = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    if value not in choices:
        raise ValueError(f"unsupported PI0.5 dtype {value!r}")
    return choices[value]


def _cache_tensors(cache: Any) -> list[Tensor]:
    """Discover DynamicCache tensors without depending on one storage layout."""

    found: list[Tensor] = []
    seen: set[int] = set()

    def visit(value: Any) -> None:
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        if isinstance(value, Tensor):
            found.append(value)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)
        elif isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif hasattr(value, "__dict__"):
            for child in vars(value).values():
                visit(child)

    visit(cache)
    return found


def cache_fingerprint(cache: Any) -> tuple[tuple[int, tuple[int, ...], str, int], ...]:
    """Cheap mutation fingerprint: storage identity, shape, dtype, tensor version."""

    return tuple(
        (tensor.data_ptr(), tuple(tensor.shape), str(tensor.dtype), int(tensor._version))
        for tensor in _cache_tensors(cache)
    )


@dataclass(frozen=True)
class PI05ConditionCache:
    """Observation-specific prefix state; never serialized into a dataset."""

    prefix_pad_masks: Tensor
    past_key_values: Any
    batch_size: int
    prefix_length: int
    model_id: str
    model_revision: str
    processor_revision: str
    dtype: str
    device: str
    coordinate_spec: dict[str, Any]
    fingerprint: tuple[tuple[int, tuple[int, ...], str, int], ...]


#: Substring identifying PI0.5's zero-filled placeholder camera features.
EMPTY_CAMERA_MARKER = "empty_camera"


class LeRobotPI05Teacher:
    """Frozen teacher exposing dynamically evaluated raw PI0.5 velocity."""

    chunk_size = 50
    internal_action_dim = 32

    def __init__(
        self,
        policy: Any,
        preprocessor: Any,
        postprocessor: Any,
        *,
        model_id: str,
        model_revision: str,
        processor_revision: str,
        device: str | torch.device,
        dtype: torch.dtype,
        minimum_score_time: float,
    ) -> None:
        if not 0 < minimum_score_time < 1:
            raise ValueError("minimum_score_time must be explicit and in (0,1)")
        validate_pi05_instance(policy)
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.model_id = model_id
        self.model_revision = model_revision
        self.processor_revision = processor_revision
        self.device = torch.device(device)
        self.dtype = dtype
        self.minimum_score_time = float(minimum_score_time)
        self.dropped_camera_features: tuple[str, ...] = ()
        self.policy.requires_grad_(False)
        self.policy.eval()
        if int(policy.config.chunk_size) != self.chunk_size or int(policy.config.max_action_dim) != self.internal_action_dim:
            raise ValueError("loaded PI0.5 checkpoint does not implement the required [50,32] flow")

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        revision: str,
        processor_revision: str,
        device: str | torch.device = "cuda:0",
        dtype: str | torch.dtype = "bfloat16",
        minimum_score_time: float = 1e-3,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        expected_source_hashes: dict[str, str] | None = None,
    ) -> "LeRobotPI05Teacher":
        verify_installed_lerobot(expected_source_hashes=expected_source_hashes)
        from huggingface_hub import snapshot_download
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05 import PI05Policy

        snapshot = snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        processor_snapshot = (
            snapshot
            if processor_revision == revision
            else snapshot_download(
                repo_id=model_id,
                revision=processor_revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        )
        config = PreTrainedConfig.from_pretrained(snapshot)
        config.device = str(device)
        config.compile_model = False
        config.gradient_checkpointing = False
        policy = PI05Policy.from_pretrained(snapshot, config=config, strict=True).to(device)
        verify_checkpoint_projection_loaded(policy, snapshot)
        target_dtype = _dtype(dtype)
        configured_dtype = _dtype(config.dtype)
        if target_dtype != configured_dtype:
            raise ValueError(
                f"requested PI0.5 dtype {target_dtype} does not match checkpoint config dtype "
                f"{configured_dtype}; preserve the checkpoint's native mixed-precision layout"
            )
        # Do not cast the whole policy. LeRobot intentionally keeps its action
        # projections in float32 while the PaliGemma/expert backbone uses the
        # configured BF16 precision.
        policy = policy.eval()
        preprocessor, postprocessor = make_pre_post_processors(
            config,
            processor_snapshot,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
            postprocessor_overrides={"device_processor": {"device": str(device)}},
        )
        return cls(
            policy,
            preprocessor,
            postprocessor,
            model_id=model_id,
            model_revision=revision,
            processor_revision=processor_revision,
            device=device,
            dtype=target_dtype,
            minimum_score_time=minimum_score_time,
        )

    def preprocess_observation(self, canonical_batch: dict[str, Any]) -> dict[str, Any]:
        """Use the checkpoint's official image/state/instruction processor."""

        return self.preprocessor(dict(canonical_batch))

    def drop_empty_camera_features(self) -> tuple[str, ...]:
        """Remove PI0.5's all-zero placeholder cameras from the conditioning prefix.

        ``lerobot/pi05_libero_finetuned`` declares ``observation.images.empty_camera_0`` as a visual
        input feature that LIBERO never supplies, so ``_preprocess_images`` synthesises an all ``-1``
        image with an all-zero pad mask on every forward. SigLIP still encodes that image and its
        tokens still occupy the KV cache, yet attention discards them, which makes the declaration
        pure waste: roughly one third of the prefix sequence and one of three vision-tower forwards.

        Removing it is numerically neutral. ``embed_prefix`` expands the zero image mask across the
        image's tokens, prefix positions come from ``cumsum(prefix_pad_masks)`` and the suffix offset
        from ``sum(prefix_pad_masks)``, so no surviving token changes position and no surviving token
        ever attended to the placeholder. Only the floating-point reduction order over a shorter key
        sequence can differ.

        Returns the removed feature names. Raises when the loaded revision declares no placeholder
        camera, so a configuration that asks for this optimisation can never become a silent no-op.
        """

        from lerobot.configs.types import FeatureType

        features = self.policy.config.input_features
        removed = tuple(
            name
            for name, feature in features.items()
            if feature.type is FeatureType.VISUAL and EMPTY_CAMERA_MARKER in name
        )
        if not removed:
            raise RuntimeError(
                f"{self.model_id}@{self.model_revision} declares no {EMPTY_CAMERA_MARKER!r} visual "
                "feature; remove cdm.drop_empty_cameras rather than leaving a dead optimisation enabled"
            )
        surviving = [
            name
            for name, feature in features.items()
            if feature.type is FeatureType.VISUAL and name not in removed
        ]
        if not surviving:
            raise RuntimeError("dropping the placeholder cameras would leave PI0.5 with no image input")
        for name in removed:
            del features[name]
        self.dropped_camera_features = removed
        return removed

    @torch.no_grad()
    def encode_condition(
        self, processed_batch: dict[str, Any], *, language_free: bool = False
    ) -> PI05ConditionCache:
        """Encode the frozen prefix; ``language_free`` drops the instruction from attention.

        ``language_free=True`` zeroes the language attention mask, which excludes every instruction
        token from the prefix exactly the way padding is excluded: masked tokens never contribute
        keys or values, and because ``embed_prefix`` places language after the images and positions
        come from ``cumsum`` of the pad masks, no image or state token moves. The result is the
        checkpoint conditioned on vision and state only -- the unconditional branch of
        language classifier-free guidance. The checkpoint was never trained with zero-length
        instructions, so treat this branch as an experiment, not a calibrated marginal.
        """

        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        for name in self.dropped_camera_features:
            if name in processed_batch:
                raise RuntimeError(
                    f"{name} was dropped from the PI0.5 prefix but is present in the batch; "
                    "the placeholder camera carries real observations for this dataset"
                )
        images, image_masks = self.policy._preprocess_images(processed_batch)
        tokens = processed_batch[OBS_LANGUAGE_TOKENS]
        masks = processed_batch[OBS_LANGUAGE_ATTENTION_MASK]
        if language_free:
            masks = torch.zeros_like(masks)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.policy.model.embed_prefix(
            images, image_masks, tokens, masks
        )
        prefix_attention = prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks, prefix_att_masks))
        position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        self.policy.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, past = self.policy.model.paligemma_with_expert.forward(
            attention_mask=prefix_attention,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        fingerprint = cache_fingerprint(past)
        if not fingerprint:
            raise RuntimeError("PI0.5 prefix forward returned an empty KV cache")
        return PI05ConditionCache(
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=past,
            batch_size=int(prefix_pad_masks.shape[0]),
            prefix_length=int(prefix_pad_masks.shape[1]),
            model_id=self.model_id,
            model_revision=self.model_revision,
            processor_revision=self.processor_revision,
            dtype=str(self.dtype),
            device=str(self.device),
            coordinate_spec={
                "flow": "x_t=(1-t)*action+t*noise",
                "valid_action_dimensions": 7,
                "internal_action_dimensions": 32,
                "chunk_size": 50,
            },
            fingerprint=fingerprint,
        )

    def _validate_query(self, condition: PI05ConditionCache, x_t: Tensor, t: Tensor) -> Tensor:
        if condition.model_revision != self.model_revision or condition.processor_revision != self.processor_revision:
            raise ValueError("condition cache revision does not belong to this teacher")
        if x_t.shape != (condition.batch_size, self.chunk_size, self.internal_action_dim):
            raise ValueError(f"PI0.5 x_t must be [B,50,32], got {tuple(x_t.shape)}")
        if x_t.dtype != torch.float32:
            raise ValueError("PI0.5 flow coordinates must be float32; the backbone manages its own BF16 activations")
        if t.ndim == 0:
            t = t.expand(condition.batch_size)
        if t.shape != (condition.batch_size,):
            raise ValueError("PI0.5 timestep must be scalar or [B]")
        if x_t.device != self.device or t.device != self.device:
            raise ValueError("PI0.5 query tensors must already be on the configured teacher device")
        return t.to(torch.float32)

    @torch.no_grad()
    def velocity(self, condition: PI05ConditionCache, x_t: Tensor, t: Tensor) -> Tensor:
        """Evaluate the checkpoint's one-step vector field, never action-only sampling."""

        t = self._validate_query(condition, x_t, t)
        before = cache_fingerprint(condition.past_key_values)
        if before != condition.fingerprint:
            raise RuntimeError("PI0.5 prefix cache was mutated before velocity evaluation")
        value = self.policy.model.denoise_step(
            prefix_pad_masks=condition.prefix_pad_masks,
            past_key_values=condition.past_key_values,
            x_t=x_t,
            timestep=t,
        ).detach()
        after = cache_fingerprint(condition.past_key_values)
        if after != before:
            raise RuntimeError("PI0.5 suffix evaluation mutated the retained prefix KV cache")
        if value.shape != x_t.shape:
            raise RuntimeError(f"PI0.5 raw velocity changed shape: {tuple(value.shape)} vs {tuple(x_t.shape)}")
        return value

    def score(self, condition: PI05ConditionCache, x_t: Tensor, t: Tensor) -> Tensor:
        """Convert rectified-flow velocity using an explicit minimum score time."""

        t = self._validate_query(condition, x_t, t)
        safe_t = t.clamp_min(self.minimum_score_time)
        velocity = self.velocity(condition, x_t, t)
        weight = safe_t[:, None, None]
        return (-(x_t + (1.0 - weight) * velocity) / weight).detach()

    @torch.no_grad()
    def sample(
        self,
        condition: PI05ConditionCache,
        noise: Tensor,
        num_steps: int,
        time_grid: Tensor | None = None,
        step_callback: Callable[[], None] | None = None,
    ) -> Tensor:
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        if time_grid is None:
            time_grid = torch.linspace(1.0, 0.0, num_steps + 1, device=noise.device, dtype=torch.float32)
        if time_grid.shape != (num_steps + 1,) or not torch.all(time_grid[:-1] > time_grid[1:]):
            raise ValueError("time_grid must contain num_steps+1 strictly descending values")
        value = noise
        for current, target in zip(time_grid[:-1], time_grid[1:], strict=True):
            times = current.expand(condition.batch_size)
            value = value + (target - current).to(value.dtype) * self.velocity(condition, value, times)
            if step_callback is not None:
                step_callback()
        return value

    def postprocess_action(self, normalized_32d: Tensor) -> Tensor:
        return self.postprocessor(normalized_32d[..., :7])


__all__ = ["LeRobotPI05Teacher", "PI05ConditionCache", "cache_fingerprint"]
