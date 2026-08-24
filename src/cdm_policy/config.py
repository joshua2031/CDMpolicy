"""Configuration loading for executable CDMpolicy runs.

YAML files are intentionally plain and fully resolved: every section is a
whitelist, unknown or removed fields fail before any model or dataset is loaded,
and Hub assets are pinned to immutable revisions.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import yaml

from cdm_policy.libero_protocol import (
    LIBERO_SUITE_MAX_EPISODE_STEPS,
    validate_suite_max_episode_steps,
)

LEROBOT_VERSION = "0.6.1"
IMMUTABLE_REVISION = re.compile(r"^[0-9a-f]{40}$")
PROJECT_ROOT = Path(__file__).resolve().parents[2]

STUDENT_FINE_TUNING_MODES = ("expert_only", "head_only", "lora")
EVALUATION_POLICY_METHODS = ("pi05", "smolvla", "cdm")
CHECKPOINT_WEIGHTS = ("ema", "raw")

# Fields from other distillation codebases that must never silently change the
# CDM objective; each maps to the reason it is rejected.
_REMOVED_CDM_FIELDS = {
    "data_weight": "CDM has no SFT/data loss",
    "gan_weight": "CDM for VLA has no GAN; the objective is L_DM + L_CDM only",
    "discriminator": "CDM for VLA has no discriminator",
    "guidance_classifier_weight": "CDM for VLA has no classifier guidance",
    "guidance_scale": "the CA term is disabled (guidance alpha=0); no unconditional PI0.5 forward exists",
    "cfg": "the CA term is disabled (guidance alpha=0); no unconditional PI0.5 forward exists",
    "ca_weight": "the CA term is disabled (guidance alpha=0); no unconditional PI0.5 forward exists",
    "student_rollout_replay": "conditioning uses expert observations only; training is synchronous",
    "discrete_outer_steps": "use cdm.schedule (training anchors) and cdm.inference.num_steps (evaluation)",
    "student_time_shift_gamma": "use cdm.schedule.time_shift_gamma",
    "student_training_mode": "CDM always uses dynamic-schedule Euler backward simulation",
    "vsd_normalization": "CDM uses the target-shifted DM kernel with cdm.losses.normalizer_floor",
    "vsd_time": "use cdm.time_sampling",
    "fake_score_time": "use cdm.time_sampling",
    "gan_time": "CDM for VLA has no GAN",
}


class ConfigError(ValueError):
    """Raised before any model or dataset is loaded when a run is ambiguous."""


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if not isinstance(mapping, dict):
        raise ConfigError(f"{context} must be a mapping")
    if key not in mapping:
        raise ConfigError(f"missing required configuration field: {context}.{key}")
    return mapping[key]


def _revision(value: Any, field: str) -> str:
    value = str(value)
    if not IMMUTABLE_REVISION.fullmatch(value):
        raise ConfigError(f"{field} must be an immutable 40-character Hub commit, got {value!r}")
    return value


def _reject_unknown(mapping: dict[str, Any], allowed: set[str], context: str) -> None:
    if not isinstance(mapping, dict):
        raise ConfigError(f"{context} must be a mapping")
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigError(f"unknown or deprecated configuration fields in {context}: {unknown}")


def _libero_task_subset(benchmark: Any, context: str) -> None:
    if not isinstance(benchmark, list) or not benchmark:
        raise ConfigError(f"{context} must be a nonempty suite/task list")
    seen: set[str] = set()
    for value in benchmark:
        suite = str(value.get("suite"))
        task_ids = [int(task) for task in value.get("task_ids", [])]
        if suite not in LIBERO_SUITE_MAX_EPISODE_STEPS or suite in seen:
            raise ConfigError(f"{context} contains an unknown or repeated suite: {suite}")
        if not task_ids or len(task_ids) != len(set(task_ids)) or not set(task_ids) <= set(range(10)):
            raise ConfigError(f"{context} task_ids must be unique values in [0,9]")
        seen.add(suite)


def _suite_steps(value: Any, context: str) -> dict[str, int]:
    try:
        return validate_suite_max_episode_steps(value, context=context)
    except (TypeError, ValueError) as error:
        raise ConfigError(str(error)) from error


def _open_unit_interval(section: dict[str, Any], context: str) -> None:
    minimum = float(_require(section, "minimum_time", context))
    maximum = float(_require(section, "maximum_time", context))
    if not 0.0 < minimum < maximum < 1.0:
        raise ConfigError(f"{context} must satisfy 0 < minimum_time < maximum_time < 1")


def _is_ablation(config: dict[str, Any]) -> bool:
    return "ablation" in str(config.get("classification", "")).lower()


def _validate_cdm(config: dict[str, Any]) -> None:
    cdm = _require(config, "cdm", "config")
    if not isinstance(cdm, dict):
        raise ConfigError("cdm must be a mapping")
    for field, reason in _REMOVED_CDM_FIELDS.items():
        if field in cdm:
            raise ConfigError(f"cdm.{field} is not a CDM field: {reason}")
    _reject_unknown(
        cdm,
        {
            "student_fine_tuning", "fake_score_variant", "fake_score_master_dtype",
            "fake_updates_per_generator", "generator_learning_rate", "fake_score_learning_rate",
            "teacher_device", "teacher_dtype", "fake_score_device", "schedule", "time_sampling",
            "losses", "ema", "inference", "resource_estimate", "condition_cache", "drop_empty_cameras",
            "on_policy", "initialize_student_from",
        },
        "cdm",
    )
    ablation = _is_ablation(config)

    mode = str(_require(cdm, "student_fine_tuning", "cdm"))
    if mode not in STUDENT_FINE_TUNING_MODES:
        raise ConfigError(
            f"cdm.student_fine_tuning must be one of {STUDENT_FINE_TUNING_MODES}; the SmolVLA VLM prefix "
            "is cached without gradient, so 'full' fine-tuning is not available"
        )
    if mode != "expert_only" and not ablation:
        raise ConfigError("cdm.student_fine_tuning other than expert_only must be classified as an ablation")
    if str(_require(cdm, "fake_score_variant", "cdm")) != "pi05_clone":
        raise ConfigError("cdm.fake_score_variant must be pi05_clone (PI0.5 suffix sharing the frozen prefix)")
    if str(cdm.get("fake_score_master_dtype", "float32")) not in {"float32", "bfloat16"}:
        raise ConfigError("cdm.fake_score_master_dtype must be float32 or bfloat16")
    if int(_require(cdm, "fake_updates_per_generator", "cdm")) < 1:
        raise ConfigError("cdm.fake_updates_per_generator must be a positive integer")
    for name in ("generator_learning_rate", "fake_score_learning_rate"):
        if float(_require(cdm, name, "cdm")) <= 0:
            raise ConfigError(f"cdm.{name} must be positive")
    teacher_device = str(_require(cdm, "teacher_device", "cdm"))
    if str(cdm.get("fake_score_device", teacher_device)) != teacher_device:
        raise ConfigError("cdm.fake_score_device must equal cdm.teacher_device: the clone shares the prefix cache")
    if str(cdm.get("teacher_dtype", "bfloat16")) not in {"bfloat16", "float32"}:
        raise ConfigError("cdm.teacher_dtype must be bfloat16 or float32")

    if "drop_empty_cameras" in cdm and not isinstance(cdm["drop_empty_cameras"], bool):
        raise ConfigError("cdm.drop_empty_cameras must be a boolean")

    on_policy = cdm.get("on_policy", {})
    if not isinstance(on_policy, dict):
        raise ConfigError("cdm.on_policy must be a mapping")
    _reject_unknown(on_policy, {"enabled", "stores", "fraction", "batch_seed"}, "cdm.on_policy")
    if "enabled" in on_policy and not isinstance(on_policy["enabled"], bool):
        raise ConfigError("cdm.on_policy.enabled must be a boolean")
    if bool(on_policy.get("enabled", False)):
        stores = on_policy.get("stores")
        if not isinstance(stores, list) or not stores or not all(isinstance(s, str) and s for s in stores):
            raise ConfigError("cdm.on_policy.stores must be a non-empty list of shard paths")
        fraction = float(on_policy.get("fraction", 0.5))
        if not 0.0 < fraction < 1.0:
            raise ConfigError(
                "cdm.on_policy.fraction must be in (0, 1): 0 disables the mechanism and 1 removes "
                "the expert anchor that keeps on-distribution behaviour from drifting"
            )
        if int(on_policy.get("batch_seed", 0)) < 0:
            raise ConfigError("cdm.on_policy.batch_seed must be nonnegative")

    initialize = cdm.get("initialize_student_from", {})
    if not isinstance(initialize, dict):
        raise ConfigError("cdm.initialize_student_from must be a mapping")
    _reject_unknown(initialize, {"checkpoint", "weights"}, "cdm.initialize_student_from")
    if initialize:
        if not str(initialize.get("checkpoint", "")):
            raise ConfigError("cdm.initialize_student_from.checkpoint must name an inference checkpoint")
        if str(initialize.get("weights", "ema")) not in {"ema", "raw"}:
            raise ConfigError("cdm.initialize_student_from.weights must be ema or raw")

    cache = cdm.get("condition_cache", {})
    if not isinstance(cache, dict):
        raise ConfigError("cdm.condition_cache must be a mapping")
    _reject_unknown(cache, {"enabled", "maximum_entries"}, "cdm.condition_cache")
    if "enabled" in cache and not isinstance(cache["enabled"], bool):
        raise ConfigError("cdm.condition_cache.enabled must be a boolean")
    if bool(cache.get("enabled", False)):
        entries = int(cache.get("maximum_entries", 8))
        if entries < 1:
            raise ConfigError("cdm.condition_cache.maximum_entries must be a positive integer")
        accumulation = int(config.get("training", {}).get("gradient_accumulation", 1))
        if entries < accumulation:
            raise ConfigError(
                "cdm.condition_cache.maximum_entries must cover training.gradient_accumulation "
                f"({accumulation}); a smaller budget silently recomputes prefixes"
            )

    schedule = _require(cdm, "schedule", "cdm")
    _reject_unknown(
        schedule,
        {"kind", "max_steps", "inner_minimum_time", "inner_maximum_time", "time_shift_gamma"},
        "cdm.schedule",
    )
    kind = str(_require(schedule, "kind", "cdm.schedule"))
    if kind not in {"dynamic", "fixed"}:
        raise ConfigError("cdm.schedule.kind must be dynamic or fixed")
    if kind == "fixed" and not ablation:
        raise ConfigError("cdm.schedule.kind fixed must be classified as an ablation of the dynamic schedule")
    if int(_require(schedule, "max_steps", "cdm.schedule")) < 1:
        raise ConfigError("cdm.schedule.max_steps (N_max) must be a positive integer")
    inner_minimum = float(_require(schedule, "inner_minimum_time", "cdm.schedule"))
    inner_maximum = float(_require(schedule, "inner_maximum_time", "cdm.schedule"))
    if not 0.0 < inner_minimum < inner_maximum < 1.0:
        raise ConfigError("cdm.schedule inner anchors require 0 < inner_minimum_time < inner_maximum_time < 1")
    if float(schedule.get("time_shift_gamma", 1.0)) < 1.0:
        raise ConfigError("cdm.schedule.time_shift_gamma must be at least 1")

    time_sampling = _require(cdm, "time_sampling", "cdm")
    _reject_unknown(time_sampling, {"minimum_time", "maximum_time"}, "cdm.time_sampling")
    _open_unit_interval(time_sampling, "cdm.time_sampling")

    losses = _require(cdm, "losses", "cdm")
    _reject_unknown(losses, {"dm_weight", "cdm_weight", "normalizer_floor", "normalizer_epsilon"}, "cdm.losses")
    dm_weight = float(_require(losses, "dm_weight", "cdm.losses"))
    cdm_weight = float(_require(losses, "cdm_weight", "cdm.losses"))
    if dm_weight < 0 or cdm_weight < 0:
        raise ConfigError("cdm.losses weights must be nonnegative")
    if dm_weight == 0 and cdm_weight == 0:
        raise ConfigError("cdm.losses.dm_weight and cdm_weight cannot both be zero")
    if (dm_weight == 0 or cdm_weight == 0) and not ablation:
        raise ConfigError("disabling the DM or CDM term must be classified as an ablation")
    if float(_require(losses, "normalizer_floor", "cdm.losses")) <= 0:
        raise ConfigError("cdm.losses.normalizer_floor must be positive")
    if float(_require(losses, "normalizer_epsilon", "cdm.losses")) <= 0:
        raise ConfigError("cdm.losses.normalizer_epsilon must be positive")

    ema = _require(cdm, "ema", "cdm")
    _reject_unknown(ema, {"enabled", "decay"}, "cdm.ema")
    if not isinstance(_require(ema, "enabled", "cdm.ema"), bool):
        raise ConfigError("cdm.ema.enabled must be a boolean")
    if not 0.0 <= float(_require(ema, "decay", "cdm.ema")) < 1.0:
        raise ConfigError("cdm.ema.decay must be in [0, 1)")

    inference = _require(cdm, "inference", "cdm")
    _reject_unknown(inference, {"num_steps"}, "cdm.inference")
    if int(_require(inference, "num_steps", "cdm.inference")) < 1:
        raise ConfigError("cdm.inference.num_steps must be a positive integer")
    if "resource_estimate" in cdm and not isinstance(cdm["resource_estimate"], dict):
        raise ConfigError("cdm.resource_estimate must be a mapping")


def _validate_evaluation_policy(config: dict[str, Any]) -> None:
    policy = _require(config, "policy", "config")
    policy_method = str(_require(policy, "method", "policy"))
    if policy_method not in EVALUATION_POLICY_METHODS:
        raise ConfigError(f"unknown evaluation policy method: {policy_method}")
    if policy_method == "pi05":
        _reject_unknown(policy, {"method", "device", "num_steps", "guidance_scale", "classification"}, "policy")
        if "guidance_scale" in policy:
            scale = float(policy["guidance_scale"])
            if not scale > 0:
                raise ConfigError("policy.guidance_scale must be positive")
            if scale != 1.0 and "guidance" not in str(policy.get("classification", "")).lower():
                raise ConfigError(
                    "guided PI0.5 evaluation must be classified as a guidance experiment"
                )
    elif policy_method == "smolvla":
        _reject_unknown(policy, {"method", "device", "sampler_mode", "num_steps", "classification"}, "policy")
        mode = str(_require(policy, "sampler_mode", "policy"))
        if mode not in {"official", "override"}:
            raise ConfigError("SmolVLA sampler_mode must be official or override")
        if mode == "official" and "num_steps" in policy:
            raise ConfigError("official SmolVLA evaluation forbids step overrides")
        if mode == "override" and "ablation" not in str(policy.get("classification", "")).lower():
            raise ConfigError("SmolVLA override mode must be classified as an ablation")
    else:
        _reject_unknown(
            policy,
            {"method", "device", "checkpoint", "checkpoint_sha256", "num_steps", "weights"},
            "policy",
        )
        _require(policy, "checkpoint", "policy")
        _require(policy, "checkpoint_sha256", "policy")
        if str(policy.get("weights", "ema")) not in CHECKPOINT_WEIGHTS:
            raise ConfigError("policy.weights must be ema or raw")
    if "num_steps" in policy and int(policy["num_steps"]) < 1:
        raise ConfigError("policy.num_steps must be a positive integer")


def validate_config(config: dict[str, Any], *, expected_method: str | None = None) -> None:
    """Fail closed on asset identity, the shared LIBERO tensor contract, and the CDM objective."""

    method = str(_require(config, "method", "config"))
    root_fields = {
        "data_build_expert": {"method", "backend", "models", "dataset", "horizons", "output"},
        "pi05_flow_parity": {
            "method", "classification", "backend", "models", "dataset", "horizons", "parity", "output"
        },
        "cdm": {
            "method", "classification", "backend", "models", "dataset", "horizons", "training",
            "cdm", "preflight", "output"
        },
        "evaluate_libero": {
            "method", "classification", "backend", "models", "dataset", "horizons", "policy",
            "evaluation", "output"
        },
        "evaluate_libero_plus": {
            "method", "classification", "backend", "models", "dataset", "horizons", "policy",
            "evaluation", "output"
        },
    }
    if method not in root_fields:
        raise ConfigError(f"unknown production method: {method!r}")
    _reject_unknown(config, root_fields[method] | {"_config_path"}, "config")
    if expected_method is not None and method != expected_method:
        raise ConfigError(f"command expects method={expected_method!r}, config declares {method!r}")
    backend = _require(config, "backend", "config")
    _reject_unknown(backend, {"lerobot_version", "expected_source_hashes", "local_files_only"}, "backend")
    if _require(backend, "lerobot_version", "backend") != LEROBOT_VERSION:
        raise ConfigError(f"backend.lerobot_version must be exactly {LEROBOT_VERSION}")
    hashes = backend.get("expected_source_hashes")
    if hashes is not None and not isinstance(hashes, dict):
        raise ConfigError("backend.expected_source_hashes must be null or a module-name mapping")

    models = _require(config, "models", "config")
    _reject_unknown(models, {"student", "teacher"}, "models")
    for name in ("student", "teacher"):
        asset = _require(models, name, "models")
        identifier = str(_require(asset, "id", f"models.{name}"))
        if not identifier.strip():
            raise ConfigError(f"models.{name}.id must be nonempty")
        if identifier.startswith("/"):
            # Local checkpoint directory: pinning comes from an explicit content hash of
            # model.safetensors instead of an immutable Hub revision.
            _reject_unknown(asset, {"id", "sha256"}, f"models.{name}")
            sha = str(_require(asset, "sha256", f"models.{name}"))
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ConfigError(
                    f"models.{name}.sha256 must be the 64-hex sha256 of model.safetensors"
                )
        else:
            _reject_unknown(asset, {"id", "revision", "processor_revision"}, f"models.{name}")
            _revision(_require(asset, "revision", f"models.{name}"), f"models.{name}.revision")
            _revision(
                _require(asset, "processor_revision", f"models.{name}"),
                f"models.{name}.processor_revision",
            )

    dataset = _require(config, "dataset", "config")
    _reject_unknown(
        dataset,
        {
            "id", "revision", "cache", "manifest", "validation_fraction", "test_fraction",
            "split_seed", "download_videos", "video_backend",
        },
        "dataset",
    )
    if _require(dataset, "id", "dataset") != "lerobot/libero":
        raise ConfigError("the canonical expert dataset must be lerobot/libero")
    _revision(_require(dataset, "revision", "dataset"), "dataset.revision")
    fractions = [float(dataset.get("validation_fraction", 0.1)), float(dataset.get("test_fraction", 0.1))]
    if min(fractions) <= 0 or sum(fractions) >= 1:
        raise ConfigError("validation/test fractions must be positive and sum to less than one")

    horizons = _require(config, "horizons", "config")
    _reject_unknown(horizons, {"prediction", "execution"}, "horizons")
    if int(_require(horizons, "prediction", "horizons")) != 50:
        raise ConfigError("LIBERO prediction horizon is fixed at 50")
    execution = int(_require(horizons, "execution", "horizons"))
    if not 1 <= execution <= 50:
        raise ConfigError("horizons.execution must be in [1, 50]")

    training = config.get("training")
    if training is not None:
        _reject_unknown(
            training,
            {
                "seed", "device", "batch_size", "num_workers", "mixed_precision",
                "gradient_accumulation", "gradient_clip_norm", "learning_rate", "weight_decay",
                "betas", "epsilon", "warmup_steps", "lr_schedule", "minimum_lr_scale", "max_steps",
                "validation_interval", "validation_batches", "checkpoint_interval",
                "inference_checkpoint_interval", "diagnostics_interval",
            },
            "training",
        )
        if int(training.get("batch_size", 0)) < 1 or int(training.get("max_steps", 0)) < 1:
            raise ConfigError("training.batch_size and training.max_steps must be positive")
        if training.get("mixed_precision", "bf16") not in {"no", "fp16", "bf16"}:
            raise ConfigError("training.mixed_precision must be no, fp16, or bf16")
        if int(training.get("gradient_accumulation", 0)) < 1:
            raise ConfigError("training.gradient_accumulation must be positive")
        if training.get("lr_schedule", "cosine") not in {"cosine", "constant"}:
            raise ConfigError("training.lr_schedule must be cosine or constant")
        if int(training.get("inference_checkpoint_interval", 1)) < 1:
            raise ConfigError("training.inference_checkpoint_interval must be positive when set")
        if int(training.get("diagnostics_interval", 1)) < 1:
            raise ConfigError("training.diagnostics_interval must be positive")
    _reject_unknown(_require(config, "output", "config"), {"directory"}, "output")
    if "preflight" in config:
        _reject_unknown(config["preflight"], {"minimum_total_memory_gib"}, "preflight")

    if "capabilities" in json.dumps(config):
        raise ConfigError("capability declarations were removed; configure concrete assets instead")

    if method == "pi05_flow_parity":
        parity = _require(config, "parity", "config")
        _reject_unknown(parity, {"device", "dtype", "num_steps", "noise_seed", "minimum_score_time"}, "parity")
        if int(parity.get("num_steps", 10)) < 1:
            raise ConfigError("parity.num_steps must be positive")

    if method == "cdm":
        _validate_cdm(config)

    if method in {"evaluate_libero", "evaluate_libero_plus"}:
        _validate_evaluation_policy(config)

    if method == "evaluate_libero":
        evaluation = _require(config, "evaluation", "config")
        if "save_rollouts" in evaluation:
            raise ConfigError("evaluation.save_rollouts was removed: CDMpolicy stores no replan records")
        _reject_unknown(
            evaluation,
            {"fps", "benchmark", "reset_seeds", "suite_max_episode_steps", "synchronize_cuda"},
            "evaluation",
        )
        _libero_task_subset(
            _require(evaluation, "benchmark", "evaluation"), "evaluation.benchmark"
        )
        reset_seeds = [int(value) for value in _require(evaluation, "reset_seeds", "evaluation")]
        if not reset_seeds or len(reset_seeds) != len(set(reset_seeds)) or min(reset_seeds) < 0:
            raise ConfigError("LIBERO reset_seeds must be unique nonnegative integers")
        _suite_steps(
            _require(evaluation, "suite_max_episode_steps", "evaluation"),
            "evaluation.suite_max_episode_steps",
        )
        if int(evaluation.get("fps", 0)) < 1:
            raise ConfigError("LIBERO evaluation.fps must be positive")

    if method == "evaluate_libero_plus":
        evaluation = _require(config, "evaluation", "config")
        _reject_unknown(
            evaluation,
            {
                "fps", "suites", "task_ids", "reset_seeds", "suite_max_episode_steps",
                "expected_total_tasks", "synchronize_cuda", "control_mode", "hard_reset",
                "sample_per_category", "sample_seed",
                "batch_size", "save_videos", "video_camera", "devices",
                "task_map", "parallel_worker",
            },
            "evaluation",
        )
        suites = [str(value) for value in _require(evaluation, "suites", "evaluation")]
        expected_suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
        if not suites or len(suites) != len(set(suites)) or any(
            suite not in expected_suites for suite in suites
        ):
            raise ConfigError(
                "LIBERO-Plus evaluation.suites must be a unique nonempty subset of the four suites"
            )
        if int(_require(evaluation, "expected_total_tasks", "evaluation")) != 10_030:
            raise ConfigError("the full four-suite LIBERO-Plus contract contains exactly 10,030 tasks")
        task_ids = evaluation.get("task_ids")
        sample_per_category = evaluation.get("sample_per_category")
        if task_ids is not None and sample_per_category is not None:
            raise ConfigError(
                "LIBERO-Plus task_ids and sample_per_category are mutually exclusive"
            )
        if task_ids is not None:
            normalized_ids = [int(value) for value in task_ids]
            if (
                not normalized_ids
                or len(normalized_ids) != len(set(normalized_ids))
                or min(normalized_ids) < 0
            ):
                raise ConfigError("LIBERO-Plus task_ids must be unique nonnegative integers")
        if sample_per_category is not None and int(sample_per_category) < 1:
            raise ConfigError("LIBERO-Plus sample_per_category must be positive")
        if int(evaluation.get("sample_seed", 0)) < 0:
            raise ConfigError("LIBERO-Plus sample_seed must be nonnegative")
        if int(evaluation.get("batch_size", 1)) < 1:
            raise ConfigError("LIBERO-Plus batch_size must be positive")
        devices = [str(value) for value in evaluation.get("devices", [])]
        # Repeats are allowed on purpose. LIBERO-Plus is bound by MuJoCo, not by the policy: a
        # measured worker holds ~2.6 GiB and leaves its GPU at 0% utilisation while pinning 1.4
        # cores, so on a 20-core box with 24 GiB cards the throughput ceiling is CPU count, not
        # device count. Listing a device more than once places that many replicas on it.
        if not all(str(value).strip() for value in devices):
            raise ConfigError("LIBERO-Plus devices must be non-empty strings")
        if evaluation.get("save_videos") not in {None, True, False}:
            raise ConfigError("LIBERO-Plus save_videos must be null or boolean")
        task_map = evaluation.get("task_map")
        if task_map is not None and not isinstance(task_map, dict):
            raise ConfigError("LIBERO-Plus task_map must be a suite-to-task-list mapping")
        if not str(evaluation.get("video_camera", "image")).strip():
            raise ConfigError("LIBERO-Plus video_camera must be nonempty")
        reset_seeds = [int(value) for value in _require(evaluation, "reset_seeds", "evaluation")]
        if not reset_seeds or len(reset_seeds) != len(set(reset_seeds)) or min(reset_seeds) < 0:
            raise ConfigError("LIBERO-Plus reset_seeds must be unique nonnegative integers")
        _suite_steps(
            _require(evaluation, "suite_max_episode_steps", "evaluation"),
            "evaluation.suite_max_episode_steps",
        )
        if int(evaluation.get("fps", 0)) < 1:
            raise ConfigError("LIBERO-Plus evaluation.fps must be positive")
        if evaluation.get("control_mode", "relative") not in {"relative", "absolute"}:
            raise ConfigError("LIBERO-Plus control_mode must be relative or absolute")


def load_config(path: str | Path, *, expected_method: str | None = None) -> dict[str, Any]:
    path = Path(path)
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigError(f"configuration root must be a mapping: {path}")
    config = copy.deepcopy(value)
    config["_config_path"] = str(path.resolve())
    validate_config(config, expected_method=expected_method)
    return config


def save_resolved_config(config: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return target


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


__all__ = [
    "CHECKPOINT_WEIGHTS",
    "ConfigError",
    "EVALUATION_POLICY_METHODS",
    "IMMUTABLE_REVISION",
    "LEROBOT_VERSION",
    "PROJECT_ROOT",
    "STUDENT_FINE_TUNING_MODES",
    "load_config",
    "project_path",
    "save_resolved_config",
    "validate_config",
]
