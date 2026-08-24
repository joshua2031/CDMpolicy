"""Complete-episode, paired-seed LIBERO evaluation with synchronous 50-step plans executed 10 steps at a time."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from cdm_policy.config import project_path, save_resolved_config
from cdm_policy.backends.lerobot.compatibility import verify_installed_lerobot
from cdm_policy.data.libero import load_episode_manifest
from cdm_policy.libero_protocol import init_state_index_for_trial, set_fixed_init_state_index

from .policy import InferencePolicy, PI05InferencePolicy, load_inference_policy


_SUITE_OFFSETS = {"libero_spatial": 0, "libero_object": 10, "libero_goal": 20, "libero_10": 30}


def _canonical_task_identity(
    manifest: dict[str, Any], suite: str, local_task_id: int, instruction: str
) -> tuple[int, str]:
    """Resolve a suite-local environment task to the dataset's global task ID."""

    normalized = " ".join(instruction.split())
    matches = [
        int(index)
        for index, value in manifest["tasks"].items()
        if " ".join(str(value["instruction"]).split()) == normalized
    ]
    expected = _SUITE_OFFSETS.get(suite, -10_000) + local_task_id
    if expected in matches:
        canonical = expected
    elif len(matches) == 1:
        canonical = matches[0]
    else:
        raise RuntimeError(
            f"cannot uniquely map LIBERO environment task {suite}:{local_task_id} ({instruction!r}) "
            f"to the immutable dataset manifest; matches={matches}"
        )
    return canonical, str(manifest["tasks"][str(canonical)]["canonical_task_uid"])


def _canonical_observation(raw: dict[str, Any], env_processor: Any) -> dict[str, Any]:
    from lerobot.envs.utils import preprocess_observation

    return env_processor(preprocess_observation(raw))


def _success(info: Any) -> bool:
    if isinstance(info, dict):
        if "is_success" in info:
            return bool(np.asarray(info["is_success"]).reshape(-1)[0])
        final = info.get("final_info")
        if final is not None:
            value = np.asarray(final, dtype=object).reshape(-1)[0]
            return bool(value.get("is_success", False)) if isinstance(value, dict) else False
    return False


def _sync(device: torch.device, enabled: bool) -> None:
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)


def run_episode(
    env: Any,
    env_processor: Any,
    policy: InferencePolicy | PI05InferencePolicy,
    *,
    instruction: str,
    reset_seed: int,
    init_state_index: int | None = None,
    task_index: int,
    execution_horizon: int,
    max_steps: int,
    synchronize_cuda: bool,
    progress_description: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one synchronous episode: plan a 50-step chunk, execute ``execution_horizon`` steps, replan."""

    from lerobot.envs.utils import NEW_ROLLOUT_OPTION

    policy.reset()
    resolved_init_state = set_fixed_init_state_index(
        env,
        reset_seed if init_state_index is None else init_state_index,
    )
    raw, info = env.reset(seed=[reset_seed], options={NEW_ROLLOUT_OPTION: True})
    observation = _canonical_observation(raw, env_processor)
    actions: list[torch.Tensor] = []
    model_latencies: list[float] = []
    environment_latencies: list[float] = []
    successful = _success(info)
    terminated_value = truncated_value = False
    replans = 0
    step_progress = tqdm(
        total=max_steps,
        desc=progress_description or "LIBERO episode",
        unit="env-step",
        leave=False,
        dynamic_ncols=True,
        disable=progress_description is None,
    )
    while len(actions) < max_steps and not (terminated_value or truncated_value):
        model_batch = dict(observation)
        model_batch["task"] = [instruction]
        seed = 100_000_007 * task_index + 10_007 * reset_seed + replans
        _sync(policy.device, synchronize_cuda)
        started = time.perf_counter()
        plan_progress = tqdm(
            total=policy.inference_work_units,
            desc=f"{progress_description or 'LIBERO episode'} plan {replans + 1}",
            unit="NFE",
            leave=False,
            dynamic_ncols=True,
            disable=progress_description is None,
        )
        try:
            plan = policy.plan(
                model_batch,
                noise_seed=seed,
                step_callback=lambda bar=plan_progress: bar.update(1),
            )[0].detach().cpu()
        finally:
            plan_progress.close()
        _sync(policy.device, synchronize_cuda)
        model_latencies.append(time.perf_counter() - started)
        if plan.shape != (50, 7):
            raise RuntimeError(f"policy plan must be canonical [50,7], got {tuple(plan.shape)}")
        for action in plan[:execution_horizon]:
            if len(actions) >= max_steps:
                truncated_value = True
                break
            environment_started = time.perf_counter()
            raw, _, terminated, truncated, info = env.step(action.numpy()[None])
            environment_latencies.append(time.perf_counter() - environment_started)
            actions.append(action.float())
            step_progress.update(1)
            observation = _canonical_observation(raw, env_processor)
            terminated_value = bool(np.asarray(terminated).reshape(-1)[0])
            truncated_value = bool(np.asarray(truncated).reshape(-1)[0])
            if len(actions) >= max_steps and not terminated_value:
                truncated_value = True
            successful = successful or _success(info)
            if terminated_value or truncated_value:
                break
        replans += 1
        step_progress.set_postfix(replans=replans, success=successful, refresh=True)
    step_progress.close()
    if len(actions) >= max_steps and not terminated_value:
        truncated_value = True
    action_path = torch.stack(actions)
    delta_norm = (
        torch.linalg.vector_norm(action_path[1:] - action_path[:-1], dim=-1)
        if len(actions) > 1
        else torch.zeros(1)
    )
    payload = {"init_state_index": resolved_init_state}
    metrics = {
        "success": successful,
        "terminated": terminated_value,
        "truncated": truncated_value,
        "steps": len(actions),
        "replans": replans,
        "model_latency_s": model_latencies,
        "environment_latency_s": environment_latencies,
        "mean_model_latency_s": float(np.mean(model_latencies)),
        "p95_model_latency_s": float(np.quantile(model_latencies, 0.95)),
        "mean_environment_latency_s": float(np.mean(environment_latencies)),
        "mean_action_l2": float(torch.linalg.vector_norm(action_path, dim=-1).mean()),
        "mean_action_delta_l2": float(delta_norm.mean()),
    }
    return metrics, payload


def _stack_observations(observations: list[dict[str, Any]]) -> dict[str, Any]:
    keys = set(observations[0])
    if any(set(observation) != keys for observation in observations):
        raise RuntimeError("batched LIBERO observations have different canonical keys")
    batch: dict[str, Any] = {}
    for key in sorted(keys):
        # Policy preprocessing consumes only canonical observation fields plus
        # the task strings attached below. Transition bookkeeping fields such
        # as info/action/reward are per-environment and must not be merged.
        if not key.startswith("observation."):
            continue
        values = [observation[key] for observation in observations]
        first = values[0]
        if first is None and all(value is None for value in values):
            batch[key] = None
        elif isinstance(first, torch.Tensor):
            batch[key] = torch.cat([torch.as_tensor(value) for value in values], dim=0)
        elif isinstance(first, np.ndarray):
            batch[key] = np.concatenate([np.asarray(value) for value in values], axis=0)
        elif isinstance(first, list):
            batch[key] = [item for value in values for item in value]
        else:
            raise TypeError(f"cannot batch canonical observation {key!r} of type {type(first)}")
    return batch


def _video_frame(raw: dict[str, Any], camera: str) -> np.ndarray:
    pixels = raw.get("pixels")
    if not isinstance(pixels, dict) or camera not in pixels:
        raise RuntimeError(
            f"LIBERO video camera {camera!r} is absent; available={sorted(pixels or {})}"
        )
    frame = np.asarray(pixels[camera])
    if frame.ndim == 4 and frame.shape[0] == 1:
        frame = frame[0]
    if frame.ndim != 3 or frame.shape[-1] != 3:
        raise RuntimeError(f"LIBERO video frame must be HWC RGB, got {frame.shape}")
    frame = np.ascontiguousarray(frame[::-1, ::-1])
    return frame.astype(np.uint8, copy=False)


def _open_video(path: Path | None, *, fps: int) -> Any | None:
    if path is None:
        return None
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(path, fps=fps, codec="libx264", quality=8)


def run_episode_batch(
    episode_specs: list[dict[str, Any]],
    env_processor: Any,
    policy: InferencePolicy | PI05InferencePolicy,
    *,
    execution_horizon: int,
    max_steps: int,
    synchronize_cuda: bool,
    progress_description: str | None = None,
    video_fps: int,
    video_camera: str = "image",
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Run independent episodes with only policy inference batched together."""

    from lerobot.envs.utils import NEW_ROLLOUT_OPTION

    if not episode_specs:
        return []
    policy.reset()
    states: list[dict[str, Any]] = []
    writers: list[Any | None] = []
    progress = tqdm(
        total=max_steps * len(episode_specs),
        desc=progress_description or "LIBERO episode batch",
        unit="env-step",
        leave=False,
        dynamic_ncols=True,
        disable=progress_description is None,
    )
    try:
        for spec in episode_specs:
            env = spec["env"]
            resolved_init_state = set_fixed_init_state_index(
                env,
                int(spec.get("init_state_index", spec["reset_seed"])),
            )
            raw, info = env.reset(
                seed=[int(spec["reset_seed"])], options={NEW_ROLLOUT_OPTION: True}
            )
            video_path = Path(spec["video_path"]) if spec.get("video_path") else None
            writer = _open_video(video_path, fps=video_fps)
            writers.append(writer)
            if writer is not None:
                writer.append_data(_video_frame(raw, video_camera))
            states.append(
                {
                    "spec": spec,
                    "observation": _canonical_observation(raw, env_processor),
                    "actions": [],
                    "model_latencies": [],
                    "environment_latencies": [],
                    "successful": _success(info),
                    "terminated": False,
                    "truncated": False,
                    "replans": 0,
                    "video_path": str(video_path) if video_path is not None else None,
                    "video_writer": writer,
                    "init_state_index": resolved_init_state,
                }
            )

        while True:
            active = [
                state
                for state in states
                if len(state["actions"]) < max_steps
                and not (state["terminated"] or state["truncated"])
            ]
            if not active:
                break
            model_batch = _stack_observations([state["observation"] for state in active])
            model_batch["task"] = [str(state["spec"]["instruction"]) for state in active]
            seeds = [
                100_000_007 * int(state["spec"]["task_index"])
                + 10_007 * int(state["spec"]["reset_seed"])
                + int(state["replans"])
                for state in active
            ]
            _sync(policy.device, synchronize_cuda)
            started = time.perf_counter()
            plan_progress = tqdm(
                total=policy.inference_work_units,
                desc=f"{progress_description or 'LIBERO batch'} plan",
                unit="NFE",
                leave=False,
                dynamic_ncols=True,
                disable=progress_description is None,
            )
            try:
                plans = policy.plan(
                    model_batch,
                    noise_seed=seeds,
                    step_callback=lambda bar=plan_progress: bar.update(1),
                ).detach().cpu()
            finally:
                plan_progress.close()
            _sync(policy.device, synchronize_cuda)
            elapsed = time.perf_counter() - started
            if plans.shape != (len(active), 50, 7):
                raise RuntimeError(
                    f"batched policy plans must be [{len(active)},50,7], got {tuple(plans.shape)}"
                )
            for state, plan in zip(active, plans, strict=True):
                state["model_latencies"].append(elapsed)
                for action in plan[:execution_horizon]:
                    if len(state["actions"]) >= max_steps:
                        state["truncated"] = True
                        break
                    environment_started = time.perf_counter()
                    raw, _, terminated, truncated, info = state["spec"]["env"].step(
                        action.numpy()[None]
                    )
                    state["environment_latencies"].append(
                        time.perf_counter() - environment_started
                    )
                    state["actions"].append(action.float())
                    progress.update(1)
                    if state["video_writer"] is not None:
                        state["video_writer"].append_data(_video_frame(raw, video_camera))
                    state["observation"] = _canonical_observation(raw, env_processor)
                    state["terminated"] = bool(np.asarray(terminated).reshape(-1)[0])
                    state["truncated"] = bool(np.asarray(truncated).reshape(-1)[0])
                    if len(state["actions"]) >= max_steps and not state["terminated"]:
                        state["truncated"] = True
                    state["successful"] = state["successful"] or _success(info)
                    if state["terminated"] or state["truncated"]:
                        break
                state["replans"] += 1
            progress.set_postfix(
                active=len(active),
                completed=sum(
                    bool(state["terminated"] or state["truncated"]) for state in states
                ),
                refresh=True,
            )
    finally:
        progress.close()
        for writer in writers:
            if writer is not None:
                writer.close()

    results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for state in states:
        if len(state["actions"]) >= max_steps and not state["terminated"]:
            state["truncated"] = True
        action_path = (
            torch.stack(state["actions"])
            if state["actions"]
            else torch.empty(0, 7, dtype=torch.float32)
        )
        delta_norm = (
            torch.linalg.vector_norm(action_path[1:] - action_path[:-1], dim=-1)
            if len(action_path) > 1
            else torch.zeros(1)
        )
        model_latencies = state["model_latencies"]
        environment_latencies = state["environment_latencies"]
        metrics = {
            "success": bool(state["successful"]),
            "terminated": bool(state["terminated"]),
            "truncated": bool(state["truncated"]),
            "steps": len(state["actions"]),
            "replans": int(state["replans"]),
            "model_latency_s": model_latencies,
            "environment_latency_s": environment_latencies,
            "mean_model_latency_s": float(np.mean(model_latencies)),
            "p95_model_latency_s": float(np.quantile(model_latencies, 0.95)),
            "mean_environment_latency_s": float(np.mean(environment_latencies)),
            "mean_action_l2": float(
                torch.linalg.vector_norm(action_path, dim=-1).mean()
            ),
            "mean_action_delta_l2": float(delta_norm.mean()),
        }
        results.append(
            (
                metrics,
                {
                    "video_path": state["video_path"],
                    "init_state_index": int(state["init_state_index"]),
                },
            )
        )
    return results


def wilson_interval(successes: int, count: int, z: float = 1.959963984540054) -> list[float]:
    if count < 1:
        return [float("nan"), float("nan")]
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    margin = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        raise ValueError("evaluation contains no complete episodes")
    groups: dict[str, list[dict[str, Any]]] = {}
    for episode in episodes:
        groups.setdefault(f"{episode['suite']}:{episode['task_id']}", []).append(episode)
    per_task = {}
    for key, values in sorted(groups.items()):
        successes = sum(bool(value["success"]) for value in values)
        per_task[key] = {
            "successes": successes,
            "episodes": len(values),
            "success_rate": successes / len(values),
            "wilson_95": wilson_interval(successes, len(values)),
        }
    total_success = sum(value["successes"] for value in per_task.values())
    return {
        "episodes": len(episodes),
        "micro_success_rate": total_success / len(episodes),
        "micro_wilson_95": wilson_interval(total_success, len(episodes)),
        "macro_task_success_rate": float(np.mean([value["success_rate"] for value in per_task.values()])),
        "per_task": per_task,
        "mean_model_latency_s": float(np.mean([value["mean_model_latency_s"] for value in episodes])),
        "p95_replan_latency_s": float(
            np.quantile([latency for value in episodes for latency in value["model_latency_s"]], 0.95)
        ),
        "mean_environment_latency_s": float(
            np.mean([value["mean_environment_latency_s"] for value in episodes])
        ),
        "mean_action_l2": float(np.mean([value["mean_action_l2"] for value in episodes])),
        "mean_action_delta_l2": float(
            np.mean([value["mean_action_delta_l2"] for value in episodes])
        ),
    }


def evaluate_libero(config: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    print("Starting LIBERO evaluation", flush=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    initialization = tqdm(
        total=3,
        desc="initialize LIBERO evaluation",
        unit="stage",
        dynamic_ncols=True,
    )
    initialization.set_postfix_str("loading policy and processors", refresh=True)
    policy, identity = load_inference_policy(config)
    initialization.update(1)
    initialization.set_postfix_str("loading dataset manifest", refresh=True)
    save_resolved_config(config, output / "resolved_config.yaml")
    evaluation = config["evaluation"]
    manifest = load_episode_manifest(project_path(config["dataset"]["manifest"]))
    initialization.update(1)
    initialization.set_postfix_str("importing LIBERO environment", refresh=True)
    from lerobot.envs.configs import LiberoEnv

    initialization.update(1)
    initialization.close()

    episodes: list[dict[str, Any]] = []
    total_episodes = sum(
        len(suite_spec["task_ids"]) * len(evaluation["reset_seeds"])
        for suite_spec in evaluation["benchmark"]
    )
    episode_progress = tqdm(
        total=total_episodes,
        desc="evaluate LIBERO",
        unit="episode",
        dynamic_ncols=True,
    )
    for suite_spec in evaluation["benchmark"]:
        suite = suite_spec["suite"]
        task_ids = [int(value) for value in suite_spec["task_ids"]]
        episode_progress.set_postfix_str(f"creating environments for {suite}", refresh=True)
        env_config = LiberoEnv(
            task=suite,
            task_ids=task_ids,
            fps=int(evaluation.get("fps", 10)),
            observation_height=256,
            observation_width=256,
            episode_length=int(evaluation["suite_max_episode_steps"][suite]),
        )
        env_processor, _ = env_config.get_env_processors()
        environments = env_config.create_envs(n_envs=1, use_async_envs=False)
        try:
            for task_id in task_ids:
                env = environments[suite][task_id]
                instruction = str(env.call("task_description")[0])
                dataset_task_index, task_uid = _canonical_task_identity(
                    manifest, suite, task_id, instruction
                )
                for reset_seed in evaluation["reset_seeds"]:
                    init_state_index = init_state_index_for_trial(int(reset_seed))
                    metrics, payload = run_episode(
                        env,
                        env_processor,
                        policy,
                        instruction=instruction,
                        reset_seed=int(reset_seed),
                        init_state_index=init_state_index,
                        task_index=dataset_task_index,
                        execution_horizon=int(config["horizons"]["execution"]),
                        max_steps=int(evaluation["suite_max_episode_steps"][suite]),
                        synchronize_cuda=bool(evaluation.get("synchronize_cuda", True)),
                        progress_description=f"{suite}:{task_id} seed={int(reset_seed)}",
                    )
                    row = {
                        "suite": suite,
                        "task_id": task_id,
                        "dataset_task_index": dataset_task_index,
                        "canonical_task_uid": task_uid,
                        "instruction": instruction,
                        "reset_seed": int(reset_seed),
                        "init_state_index": int(payload["init_state_index"]),
                        **metrics,
                    }
                    episodes.append(row)
                    episode_progress.update(1)
                    episode_progress.set_postfix(
                        suite=suite,
                        task=task_id,
                        seed=int(reset_seed),
                        success=bool(metrics["success"]),
                        refresh=True,
                    )
        finally:
            for group in environments.values():
                for env in group.values():
                    env.close()
    episode_progress.close()
    report = {
        "data": "real complete-episode LIBERO",
        "policy": identity,
        "paired_keys": ["suite", "task_id", "reset_seed"],
        "benchmark": evaluation["benchmark"],
        "reset_seeds": evaluation["reset_seeds"],
        "episodes": episodes,
        "summary": summarize(episodes),
        "provenance": {
            "lerobot": verify_installed_lerobot(
                expected_source_hashes=config["backend"].get("expected_source_hashes")
            ),
            "models": config["models"],
            "dataset": config["dataset"],
        },
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


__all__ = [
    "evaluate_libero",
    "run_episode",
    "run_episode_batch",
    "summarize",
    "wilson_interval",
]
