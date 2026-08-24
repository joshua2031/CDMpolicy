"""Construct real assets and the CDM model graph for the training command."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from cdm_policy.backends.action_coordinates import ActionCoordinateBridge
from cdm_policy.backends.lerobot.pi05_teacher import LeRobotPI05Teacher
from cdm_policy.backends.lerobot.smolvla_student import LeRobotSmolVLAStudent
from cdm_policy.config import project_path
from cdm_policy.data.libero import LeRobotLiberoChunks
from cdm_policy.methods.cdm import CDMProgram, PI05CloneFakeScore
from cdm_policy.training.engine import TrainingProgram


@dataclass(frozen=True)
class TrainingBundle:
    program: TrainingProgram
    train_dataset: Dataset
    validation_dataset: Dataset
    train_batch_sampler: Any | None = None


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cache(config: dict[str, Any]) -> Path:
    return project_path(config["dataset"]["cache"])


def _default_device(config: dict[str, Any]) -> str:
    training = config.get("training") or {}
    return str(training.get("device", "cuda:0"))


def build_student(config: dict[str, Any], *, device: str | None = None) -> LeRobotSmolVLAStudent:
    asset = config["models"]["student"]
    identifier = str(asset["id"])
    if identifier.startswith("/"):
        # Local checkpoint directory: verify the declared content hash before loading so a
        # wrong or corrupted file fails closed exactly like a Hub revision mismatch would.
        expected = str(asset["sha256"])
        actual = file_sha256(Path(identifier) / "model.safetensors")
        if actual != expected:
            raise RuntimeError(
                f"models.student.sha256 mismatch for {identifier}: expected {expected}, "
                f"got {actual}"
            )
        revision = processor_revision = "local"
    else:
        revision = asset["revision"]
        processor_revision = asset["processor_revision"]
    return LeRobotSmolVLAStudent.from_pretrained(
        identifier,
        revision=revision,
        processor_revision=processor_revision,
        device=device or _default_device(config),
        cache_dir=_cache(config) / "hub",
        local_files_only=bool(config["backend"].get("local_files_only", False)),
        expected_source_hashes=config["backend"].get("expected_source_hashes"),
    )


def build_teacher(config: dict[str, Any], *, device: str | None = None) -> LeRobotPI05Teacher:
    asset = config["models"]["teacher"]
    cdm = config.get("cdm") or {}
    teacher = LeRobotPI05Teacher.from_pretrained(
        asset["id"],
        revision=asset["revision"],
        processor_revision=asset["processor_revision"],
        device=device or cdm.get("teacher_device", _default_device(config)),
        dtype=cdm.get("teacher_dtype", "bfloat16"),
        minimum_score_time=1.0e-3,
        cache_dir=_cache(config) / "hub",
        local_files_only=bool(config["backend"].get("local_files_only", False)),
        expected_source_hashes=config["backend"].get("expected_source_hashes"),
    )
    # Training-only: evaluation configs carry no cdm section, so the published PI0.5 baseline keeps
    # the checkpoint's declared inputs exactly as shipped.
    if bool(cdm.get("drop_empty_cameras", False)):
        teacher.drop_empty_camera_features()
    return teacher


def build_expert_datasets(config: dict[str, Any]) -> tuple[LeRobotLiberoChunks, LeRobotLiberoChunks]:
    arguments = {
        "manifest_path": project_path(config["dataset"]["manifest"]),
        "root": _cache(config) / "datasets" / "lerobot--libero",
        "download_videos": bool(config["dataset"].get("download_videos", True)),
        "video_backend": config["dataset"].get("video_backend"),
    }
    return LeRobotLiberoChunks(split="train", **arguments), LeRobotLiberoChunks(
        split="validation", **arguments
    )


def build_fake_score(config: dict[str, Any], *, teacher: LeRobotPI05Teacher) -> PI05CloneFakeScore:
    cdm = config["cdm"]
    if cdm.get("fake_score_variant", "pi05_clone") != "pi05_clone":
        raise ValueError("CDM supports only the pi05_clone fake score")
    fake_device = cdm.get("fake_score_device", cdm["teacher_device"])
    if torch.device(fake_device) != torch.device(teacher.device):
        raise RuntimeError(
            "PI0.5 fake-score suffix shares the immutable teacher prefix cache and must use "
            f"the teacher device ({teacher.device}); got fake_score_device={fake_device}"
        )
    clone = PI05CloneFakeScore(teacher).to(teacher.device)
    clone.verify_initialization()
    return clone


def build_training_bundle(config: dict[str, Any]) -> TrainingBundle:
    method = config["method"]
    if method != "cdm":
        raise ValueError(f"unknown training method: {method!r}; this repository trains only cdm")
    train, validation = build_expert_datasets(config)
    student = build_student(config)
    teacher = build_teacher(config)
    bridge = ActionCoordinateBridge.from_processors(
        student.preprocessor,
        teacher.preprocessor,
        student_config=student.policy.config,
        teacher_config=teacher.policy.config,
    )
    on_policy = dict(config["cdm"].get("on_policy", {}))
    rollout_store = None
    if bool(on_policy.get("enabled", False)):
        from cdm_policy.data.rollout_observations import RolloutObservationStore

        # Shard paths are taken as given (absolute, or relative to the working directory the
        # trainer runs from); the store validates every shard's schema eagerly, so a bad path or a
        # malformed collection fails here rather than mid-run.
        rollout_store = RolloutObservationStore(list(on_policy["stores"]))
    program = CDMProgram(
        student=student,
        teacher=teacher,
        bridge=bridge,
        config=config["cdm"],
        fake_score=build_fake_score(config, teacher=teacher),
        rollout_store=rollout_store,
    )
    return TrainingBundle(program, train, validation)


__all__ = [
    "TrainingBundle",
    "build_expert_datasets",
    "build_fake_score",
    "build_student",
    "build_teacher",
    "build_training_bundle",
    "file_sha256",
]
