"""Command-line entry points; every training verb constructs real assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cdm_policy.config import CHECKPOINT_WEIGHTS, EVALUATION_POLICY_METHODS, load_config, project_path

LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
_TRAIN_METHODS = {"cdm": "cdm"}


def _output(args: argparse.Namespace, config: dict) -> Path:
    return Path(args.output).resolve() if args.output else project_path(config["output"]["directory"])


def _data_build(args: argparse.Namespace) -> int:
    from cdm_policy.data.libero import build_episode_manifest

    config = load_config(args.config, expected_method="data_build_expert")
    output = _output(args, config)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite expert output: {output}")
    manifest = build_episode_manifest(
        repo_id=config["dataset"]["id"],
        revision=config["dataset"]["revision"],
        root=project_path(config["dataset"]["cache"]) / "datasets" / "lerobot--libero",
        output=output / "episode_manifest.json",
        validation_fraction=float(config["dataset"]["validation_fraction"]),
        test_fraction=float(config["dataset"]["test_fraction"]),
        seed=int(config["dataset"]["split_seed"]),
        expected_source_hashes=config["backend"].get("expected_source_hashes"),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def _teacher_parity(args: argparse.Namespace) -> int:
    from cdm_policy.integration.pi05_flow_parity import run

    report = run(args.config, _output(args, load_config(args.config)), sample_index=args.sample_index)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["cache_unchanged"] else 1


def _train(args: argparse.Namespace) -> int:
    from cdm_policy.training.builders import build_training_bundle
    from cdm_policy.training.engine import run_training
    from cdm_policy.training.preflight import preflight

    expected = _TRAIN_METHODS[args.train_method]
    config = load_config(args.config, expected_method=expected)
    preflight(config)
    bundle = build_training_bundle(config)
    report = run_training(
        bundle.program,
        bundle.train_dataset,
        bundle.validation_dataset,
        config=config,
        output_dir=_output(args, config),
        resume=args.resume,
        train_batch_sampler=bundle.train_batch_sampler,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _apply_policy_overrides(args: argparse.Namespace, config: dict) -> None:
    """Apply shared ``policy`` overrides and reject combinations the loaders would refuse anyway."""

    policy = config["policy"]
    if getattr(args, "policy_method", None) is not None:
        policy["method"] = args.policy_method
    if args.checkpoint is not None:
        policy["checkpoint"] = args.checkpoint
    if args.checkpoint_sha256 is not None:
        policy["checkpoint_sha256"] = args.checkpoint_sha256
    if getattr(args, "device", None) is not None:
        policy["device"] = args.device
    method = str(policy["method"])
    if args.num_steps is not None:
        if args.num_steps < 1:
            raise ValueError("--num-steps must be positive")
        if method == "smolvla" and str(policy.get("sampler_mode", "official")) == "official":
            raise ValueError("official SmolVLA evaluation forbids step overrides; use an override ablation config")
        policy["num_steps"] = int(args.num_steps)
    if args.weights is not None:
        if method != "cdm":
            raise ValueError("--weights selects EMA or raw CDM student deltas and applies only to policy.method cdm")
        policy["weights"] = str(args.weights)
    if getattr(args, "guidance_scale", None) is not None:
        if method != "pi05":
            raise ValueError("--guidance-scale applies only to policy.method pi05")
        if args.guidance_scale <= 0:
            raise ValueError("--guidance-scale must be positive")
        policy["guidance_scale"] = float(args.guidance_scale)
    if method != "cdm" and "weights" in policy:
        raise ValueError("policy.weights applies only to policy.method cdm")


def _evaluate(args: argparse.Namespace) -> int:
    from cdm_policy.evaluation.libero import evaluate_libero

    config = load_config(args.config, expected_method="evaluate_libero")
    _apply_policy_overrides(args, config)
    evaluation = config["evaluation"]
    sampled = False
    if args.suite:
        requested_suites = set(args.suite)
        available_suites = {str(value["suite"]) for value in evaluation["benchmark"]}
        missing_suites = requested_suites.difference(available_suites)
        if missing_suites:
            raise ValueError(f"evaluation suites are not configured: {sorted(missing_suites)}")
        evaluation["benchmark"] = [
            value
            for value in evaluation["benchmark"]
            if str(value["suite"]) in requested_suites
        ]
        sampled = True
    if args.task_ids is not None:
        task_ids = [int(value) for value in args.task_ids]
        if not task_ids or len(task_ids) != len(set(task_ids)) or not all(
            0 <= value <= 9 for value in task_ids
        ):
            raise ValueError("LIBERO --task-ids must be unique integers in [0,9]")
        for suite_spec in evaluation["benchmark"]:
            suite_spec["task_ids"] = task_ids
        sampled = True
    if args.reset_seeds is not None:
        reset_seeds = [int(value) for value in args.reset_seeds]
        if not reset_seeds or len(reset_seeds) != len(set(reset_seeds)) or min(reset_seeds) < 0:
            raise ValueError("--reset-seeds must be unique nonnegative integers")
        evaluation["reset_seeds"] = reset_seeds
        sampled = True
    if args.max_episode_steps is not None:
        if args.max_episode_steps < 1:
            raise ValueError("--max-episode-steps must be positive")
        evaluation["suite_max_episode_steps"] = {
            suite: int(args.max_episode_steps)
            for suite in evaluation["suite_max_episode_steps"]
        }
        sampled = True
    if sampled:
        config["classification"] = f"{config['classification']}; CLI-scoped sampled evaluation"
    report = evaluate_libero(config, _output(args, config))
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


def _evaluate_libero_plus(args: argparse.Namespace) -> int:
    from cdm_policy.evaluation.libero_plus import evaluate_libero_plus

    config = load_config(args.config, expected_method="evaluate_libero_plus")
    if args.device is not None and args.devices is not None:
        raise ValueError("--device and --devices are mutually exclusive")
    _apply_policy_overrides(args, config)
    if args.devices is not None:
        devices = [str(value) for value in args.devices]
        if not devices or len(devices) != len(set(devices)):
            raise ValueError("--devices must contain unique device names")
        config["evaluation"]["devices"] = devices
        config["policy"]["device"] = devices[0]
    evaluation = config["evaluation"]
    if args.suite:
        evaluation["suites"] = list(args.suite)
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("--batch-size must be positive")
        evaluation["batch_size"] = int(args.batch_size)
    if args.save_videos is not None:
        evaluation["save_videos"] = bool(args.save_videos)
    if args.task_ids is not None:
        if args.sample_per_category is not None:
            raise ValueError("--task-ids and --sample-per-category are mutually exclusive")
        ids = [int(value) for value in args.task_ids]
        if not ids or len(ids) != len(set(ids)) or min(ids) < 0:
            raise ValueError("--task-ids must be unique nonnegative integers")
        evaluation["task_ids"] = ids
        evaluation["sample_per_category"] = None
    if args.sample_per_category is not None:
        if args.sample_per_category < 1:
            raise ValueError("--sample-per-category must be positive")
        if args.sample_seed < 0:
            raise ValueError("--sample-seed must be nonnegative")
        evaluation["task_ids"] = None
        evaluation["sample_per_category"] = int(args.sample_per_category)
        evaluation["sample_seed"] = int(args.sample_seed)
        config["classification"] = (
            f"{config['classification']}; deterministic category-balanced sampled evaluation"
        )
    elif args.sample_seed != 0:
        raise ValueError("--sample-seed requires --sample-per-category")
    if args.reset_seeds is not None:
        seeds = [int(value) for value in args.reset_seeds]
        if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
            raise ValueError("--reset-seeds must be unique nonnegative integers")
        evaluation["reset_seeds"] = seeds
    if args.max_episode_steps is not None:
        if args.max_episode_steps < 1:
            raise ValueError("--max-episode-steps must be positive")
        evaluation["suite_max_episode_steps"] = {
            suite: int(args.max_episode_steps)
            for suite in evaluation["suite_max_episode_steps"]
        }
    report = evaluate_libero_plus(config, _output(args, config), resume=bool(args.resume))
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


def _compare(args: argparse.Namespace) -> int:
    from cdm_policy.evaluation.compare import compare

    report = compare(args.config, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _add_policy_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint")
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--device", help="inference device override, for example cuda:2")
    parser.add_argument(
        "--num-steps",
        type=int,
        help="Euler step count override for cdm/pi05 policies (the CDM student is trained for any count)",
    )
    parser.add_argument(
        "--weights",
        choices=CHECKPOINT_WEIGHTS,
        help="evaluate the EMA or raw trained delta of a cdm checkpoint (default: config policy.weights)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cdm-policy")
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("data", help="real expert data operations")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    build = data_commands.add_parser("build-expert")
    build.add_argument("--config", default="configs/data/libero.yaml")
    build.add_argument("--output")
    build.set_defaults(handler=_data_build)

    teacher = commands.add_parser("teacher", help="frozen PI0.5 validation")
    teacher_commands = teacher.add_subparsers(dest="teacher_command", required=True)
    parity = teacher_commands.add_parser("validate-pi05-flow")
    parity.add_argument("--config", default="configs/teacher/pi05_flow_parity.yaml")
    parity.add_argument("--output")
    parity.add_argument("--sample-index", type=int, default=0)
    parity.set_defaults(handler=_teacher_parity)

    train = commands.add_parser("train", help="real DataLoader/model training")
    train_commands = train.add_subparsers(dest="train_method", required=True)
    for command, expected in _TRAIN_METHODS.items():
        sub = train_commands.add_parser(command)
        sub.add_argument("--config", default=f"configs/methods/{expected}.yaml")
        sub.add_argument("--output")
        sub.add_argument("--resume")
        sub.set_defaults(handler=_train)

    evaluate = commands.add_parser("evaluate", help="complete-episode LIBERO evaluation")
    evaluate_commands = evaluate.add_subparsers(dest="evaluate_command", required=True)
    libero = evaluate_commands.add_parser("libero")
    libero.add_argument("--config", default="configs/evaluation/cdm.yaml")
    libero.add_argument("--output")
    libero.add_argument("--policy-method", choices=EVALUATION_POLICY_METHODS)
    _add_policy_arguments(libero)
    libero.add_argument(
        "--suite",
        action="append",
        choices=LIBERO_SUITES,
        help="restrict evaluation to one or more suites; repeat this flag for multiple suites",
    )
    libero.add_argument("--task-ids", type=int, nargs="+", help="suite-local LIBERO task IDs to evaluate (0-9)")
    libero.add_argument("--reset-seeds", type=int, nargs="+", help="episode reset seeds to evaluate")
    libero.add_argument(
        "--guidance-scale",
        type=float,
        help="language-CFG scale for the frozen PI0.5 teacher; requires a guidance-classified config",
    )
    libero.add_argument(
        "--max-episode-steps",
        type=int,
        help="optional shortened horizon for a smoke test; reportable runs use the fixed suite horizons",
    )
    libero.set_defaults(handler=_evaluate)

    libero_plus = evaluate_commands.add_parser(
        "libero-plus", help="resumable evaluation over the 10,030-task robustness benchmark"
    )
    libero_plus.add_argument("--config", default="configs/evaluation/libero_plus_cdm.yaml")
    libero_plus.add_argument("--output")
    _add_policy_arguments(libero_plus)
    libero_plus.add_argument(
        "--devices",
        nargs="+",
        help="run independent serial task shards concurrently, one process per GPU",
    )
    libero_plus.add_argument(
        "--suite",
        action="extend",
        nargs="+",
        choices=LIBERO_SUITES,
        help="fully evaluate one or more selected suites; accepts one flag or repeated flags",
    )
    libero_plus.add_argument("--task-ids", type=int, nargs="+")
    libero_plus.add_argument(
        "--sample-per-category",
        type=int,
        help="deterministically sample this many tasks from each of the seven categories",
    )
    libero_plus.add_argument(
        "--sample-seed",
        type=int,
        default=0,
        help="nonnegative seed for --sample-per-category (default: 0)",
    )
    libero_plus.add_argument(
        "--batch-size",
        type=int,
        help="episodes per policy call (default: 1; prefer --devices for acceleration)",
    )
    libero_plus.add_argument(
        "--save-videos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="save agent-view MP4s; defaults on for category-sampled runs",
    )
    libero_plus.add_argument("--reset-seeds", type=int, nargs="+")
    libero_plus.add_argument("--max-episode-steps", type=int)
    libero_plus.add_argument("--resume", action="store_true", help="continue a matching output directory")
    libero_plus.set_defaults(handler=_evaluate_libero_plus)

    comparison = evaluate_commands.add_parser("compare")
    comparison.add_argument("--config", default="configs/experiments/main.yaml")
    comparison.add_argument("--output", required=True)
    comparison.set_defaults(handler=_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
