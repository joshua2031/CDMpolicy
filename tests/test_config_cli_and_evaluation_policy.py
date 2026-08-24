from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from torch import nn

from cdm_policy.cli import build_parser
from cdm_policy.config import ConfigError, load_config
from cdm_policy.evaluation.policy import InferencePolicy, _seeded_noise, select_checkpoint_delta
from cdm_policy.libero_protocol import LIBERO_SUITE_MAX_EPISODE_STEPS

from _toys import ToyStudent, cdm_section, toy_program

ROOT = Path(__file__).resolve().parents[1]


def test_default_cdm_config_is_expert_only_pi05_clone_dynamic_schedule_with_dm_and_cdm_only() -> None:
    config = load_config(ROOT / "configs/methods/cdm.yaml", expected_method="cdm")
    cdm = config["cdm"]
    assert cdm["student_fine_tuning"] == "expert_only"
    assert cdm["fake_score_variant"] == "pi05_clone"
    assert cdm["fake_score_master_dtype"] == "float32"
    assert cdm["fake_updates_per_generator"] == 2
    assert cdm["generator_learning_rate"] == pytest.approx(1.0e-5)
    assert cdm["fake_score_learning_rate"] == pytest.approx(5.0e-6)
    assert cdm["teacher_device"] == cdm["fake_score_device"] == "cuda:1"
    assert cdm["schedule"] == {
        "kind": "dynamic", "max_steps": 10, "inner_minimum_time": 0.25, "inner_maximum_time": 0.95, "time_shift_gamma": 1.0,
    }
    assert cdm["time_sampling"] == {"minimum_time": 0.02, "maximum_time": 0.98}
    assert cdm["losses"] == {"dm_weight": 1.0, "cdm_weight": 1.0, "normalizer_floor": 0.1, "normalizer_epsilon": 1.0e-8}
    assert cdm["ema"] == {"enabled": True, "decay": 0.999}
    assert cdm["inference"] == {"num_steps": 4}
    assert {"guidance_scale", "gan_weight", "discriminator", "data_weight", "student_rollout_replay"}.isdisjoint(cdm)
    training = config["training"]
    assert training["betas"] == [0.9, 0.999]
    assert training["lr_schedule"] == "constant" and training["warmup_steps"] == 100
    assert training["batch_size"] * training["gradient_accumulation"] == 32
    assert config["horizons"] == {"prediction": 50, "execution": 10}


def _write(tmp_path: Path, name: str, config: dict) -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_configs_fail_closed_on_unknown_removed_and_invalid_cdm_fields(tmp_path: Path) -> None:
    base = yaml.safe_load((ROOT / "configs/methods/cdm.yaml").read_text(encoding="utf-8"))
    cases = {
        "mystery": lambda c: c["cdm"].__setitem__("mystery_switch", 1),
        "gan": lambda c: c["cdm"].__setitem__("gan_weight", 0.003),
        "guidance": lambda c: c["cdm"].__setitem__("guidance_scale", 7.0),
        "data": lambda c: c["cdm"].__setitem__("data_weight", 1.0),
        "replay": lambda c: c["cdm"].__setitem__("student_rollout_replay", {"enabled": True}),
        "fixed": lambda c: c["cdm"]["schedule"].__setitem__("kind", "fixed"),
        "time_min": lambda c: c["cdm"]["time_sampling"].__setitem__("minimum_time", 0.0),
        "fake_device": lambda c: c["cdm"].__setitem__("fake_score_device", "cuda:0"),
        "head_only": lambda c: c["cdm"].__setitem__("student_fine_tuning", "head_only"),
        "full": lambda c: c["cdm"].__setitem__("student_fine_tuning", "full"),
        "zero_weights": lambda c: c["cdm"]["losses"].update({"dm_weight": 0.0, "cdm_weight": 0.0}),
        "no_cdm": lambda c: c["cdm"]["losses"].__setitem__("cdm_weight", 0.0),
        "floor": lambda c: c["cdm"]["losses"].__setitem__("normalizer_floor", 0.0),
        "ttur": lambda c: c["cdm"].__setitem__("fake_updates_per_generator", 0),
        "lr_schedule": lambda c: c["training"].__setitem__("lr_schedule", "linear"),
        "old_dmd2_field": lambda c: c["cdm"].__setitem__("discrete_outer_steps", 4),
        "legacy_training_key": lambda c: c["training"].__setitem__("data_weight", 1.0),
    }
    for name, mutate in cases.items():
        broken = copy.deepcopy(base)
        mutate(broken)
        with pytest.raises(ConfigError):
            load_config(_write(tmp_path, f"{name}.yaml", broken), expected_method="cdm")
    labeled = copy.deepcopy(base)
    labeled["classification"] = "fixed-schedule ablation of CDM"
    labeled["cdm"]["schedule"]["kind"] = "fixed"
    labeled["cdm"]["losses"]["cdm_weight"] = 0.0
    load_config(_write(tmp_path, "labeled.yaml", labeled), expected_method="cdm")
    evaluation = yaml.safe_load((ROOT / "configs/evaluation/cdm.yaml").read_text(encoding="utf-8"))
    evaluation["evaluation"]["save_rollouts"] = True
    with pytest.raises(ConfigError, match="save_rollouts"):
        load_config(_write(tmp_path, "rollouts.yaml", evaluation))
    evaluation = yaml.safe_load((ROOT / "configs/evaluation/cdm.yaml").read_text(encoding="utf-8"))
    evaluation["policy"]["weights"] = "average"
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "weights.yaml", evaluation))
    evaluation = yaml.safe_load((ROOT / "configs/evaluation/smolvla_official10.yaml").read_text(encoding="utf-8"))
    evaluation["policy"]["num_steps"] = 4
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "official_steps.yaml", evaluation))


def test_cli_tree_has_only_the_cdm_train_verb_and_evaluation_overrides() -> None:
    parser = build_parser()
    train = parser.parse_args(["train", "cdm", "--output", "runs/x", "--resume", "ckpt.pt"])
    assert train.config == "configs/methods/cdm.yaml" and train.resume == "ckpt.pt"
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "dmd2-flow"])
    with pytest.raises(SystemExit):
        parser.parse_args(["rollout", "collect-student"])
    evaluate = parser.parse_args(
        [
            "evaluate", "libero", "--checkpoint", "inference_checkpoints/step-00000500.pt",
            "--checkpoint-sha256", "auto", "--device", "cuda:2", "--num-steps", "1", "--weights", "raw",
            "--suite", "libero_spatial", "--task-ids", "0", "5", "--reset-seeds", "0", "--max-episode-steps", "60",
        ]
    )
    assert evaluate.num_steps == 1 and evaluate.weights == "raw" and evaluate.suite == ["libero_spatial"]
    assert evaluate.task_ids == [0, 5] and evaluate.reset_seeds == [0] and evaluate.max_episode_steps == 60
    plus = parser.parse_args(
        ["evaluate", "libero-plus", "--num-steps", "4", "--devices", "cuda:2", "cuda:3", "--suite", "libero_goal", "--resume"]
    )
    assert plus.num_steps == 4 and plus.devices == ["cuda:2", "cuda:3"] and plus.resume and plus.suite == ["libero_goal"]
    compare = parser.parse_args(["evaluate", "compare", "--output", "out"])
    assert compare.config == "configs/experiments/main.yaml"
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate", "libero", "--outer-steps", "4"])
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate", "libero", "--weights", "average"])


def test_cli_policy_overrides_are_method_aware() -> None:
    from cdm_policy.cli import _apply_policy_overrides

    def namespace(**values):
        defaults = {"policy_method": None, "checkpoint": None, "checkpoint_sha256": None, "device": None,
                    "num_steps": None, "weights": None}
        return SimpleNamespace(**{**defaults, **values})

    config = load_config(ROOT / "configs/evaluation/cdm.yaml")
    _apply_policy_overrides(namespace(num_steps=1, weights="raw", checkpoint="x.pt", checkpoint_sha256="auto"), config)
    assert config["policy"]["num_steps"] == 1 and config["policy"]["weights"] == "raw"
    official = load_config(ROOT / "configs/evaluation/smolvla_official10.yaml")
    with pytest.raises(ValueError, match="official SmolVLA"):
        _apply_policy_overrides(namespace(num_steps=4), official)
    with pytest.raises(ValueError, match="weights"):
        _apply_policy_overrides(namespace(weights="raw"), official)
    pi05 = load_config(ROOT / "configs/evaluation/pi05_official.yaml")
    _apply_policy_overrides(namespace(num_steps=5), pi05)
    assert pi05["policy"]["num_steps"] == 5


def test_all_evaluation_configs_use_the_fixed_suite_horizons() -> None:
    paths = sorted((ROOT / "configs/evaluation").glob("*.yaml"))
    assert paths
    for path in paths:
        config = load_config(path)
        assert config["evaluation"]["suite_max_episode_steps"] == LIBERO_SUITE_MAX_EPISODE_STEPS
        assert "save_rollouts" not in config["evaluation"]


def test_libero_plus_config_and_cli_are_wired() -> None:
    config = load_config(ROOT / "configs/evaluation/libero_plus_cdm.yaml", expected_method="evaluate_libero_plus")
    assert config["evaluation"]["expected_total_tasks"] == 10_030
    assert config["policy"] == {
        "method": "cdm", "device": "cuda:0",
        "checkpoint": "artifacts/training/cdm/inference_checkpoints/final.pt", "checkpoint_sha256": "auto", "weights": "ema",
    }
    expected_baselines = {
        "libero_plus_smolvla_official10.yaml": {"method": "smolvla", "sampler_mode": "official"},
        "libero_plus_smolvla_4step_ablation.yaml": {"method": "smolvla", "sampler_mode": "override", "num_steps": 4},
        "libero_plus_smolvla_1step_ablation.yaml": {"method": "smolvla", "sampler_mode": "override", "num_steps": 1},
        "libero_plus_pi05_official.yaml": {"method": "pi05", "num_steps": 10},
    }
    for filename, expected_policy in expected_baselines.items():
        baseline = load_config(ROOT / "configs/evaluation" / filename, expected_method="evaluate_libero_plus")
        assert baseline["evaluation"] == config["evaluation"]
        for key, value in expected_policy.items():
            assert baseline["policy"][key] == value
    args = build_parser().parse_args(
        ["evaluate", "libero-plus", "--checkpoint", "student.pt", "--output", "results", "--suite", "libero_spatial",
         "--task-ids", "0", "3", "--resume"]
    )
    assert args.task_ids == [0, 3] and args.resume


def _inference_payload(program, *, global_step: int = 7) -> dict:
    from cdm_policy.training.engine import _inference_checkpoint_payload

    config = {
        "method": "cdm",
        "models": {"student": {"id": "toy/smolvla"}, "teacher": {"id": "toy/pi05"}},
        "dataset": {"revision": "c" * 40},
        "cdm": cdm_section(),
    }
    return _inference_checkpoint_payload(program, config=config, provenance={}, global_step=global_step, epoch=0)


def test_cdm_policy_loader_replays_fine_tuning_selects_ema_or_raw_and_honors_step_overrides(
    monkeypatch, tmp_path: Path
) -> None:
    import cdm_policy.evaluation.policy as policy_module

    program, student, _ = toy_program()
    with torch.no_grad():
        for parameter in student.parameters():
            if parameter.requires_grad:
                parameter.add_(0.5)
    program.after_optimizer_step("generator", optimizer_update_count=1)
    payload = _inference_payload(program)
    checkpoint = tmp_path / "inference.pt"
    torch.save(payload, checkpoint)
    raw_delta = payload["program"]
    ema_delta = payload["auxiliary"]["student_ema"]
    assert any(not torch.equal(raw_delta[key], ema_delta[key]) for key in raw_delta)

    monkeypatch.setattr(policy_module, "build_student", lambda config, device: ToyStudent())
    base = {
        "models": payload["config"]["models"],
        "dataset": {"revision": "c" * 40},
        "policy": {"method": "cdm", "device": "cpu", "checkpoint": str(checkpoint), "checkpoint_sha256": "auto"},
    }
    loaded_ema, identity = policy_module.load_inference_policy(copy.deepcopy(base))
    assert identity["weights"] == "ema" and identity["sampling_grid"]["num_steps"] == 4
    assert identity["sampling_grid"]["source"] == "checkpoint cdm.inference.num_steps"
    assert identity["student_fine_tuning"] == "expert_only"
    assert len(identity["checkpoint_sha256"]) == 64
    state = loaded_ema.student.state_dict()
    for key, value in ema_delta.items():
        assert torch.equal(state[key.removeprefix("student.")], value)
    assert all(p.dtype == torch.float32 for p in loaded_ema.student.parameters() if p.requires_grad)

    raw_config = copy.deepcopy(base)
    raw_config["policy"].update(weights="raw", num_steps=1)
    loaded_raw, identity = policy_module.load_inference_policy(raw_config)
    assert identity["weights"] == "raw" and identity["sampling_grid"]["num_steps"] == 1
    assert identity["sampling_grid"]["source"] == "evaluation override"
    state = loaded_raw.student.state_dict()
    for key, value in raw_delta.items():
        assert torch.equal(state[key.removeprefix("student.")], value)
    assert loaded_raw.inference_work_units == 1


def test_cdm_policy_loader_rejects_missing_ema_and_mismatched_delta_contract(monkeypatch, tmp_path: Path) -> None:
    import cdm_policy.evaluation.policy as policy_module

    program, _, _ = toy_program(ema={"enabled": False, "decay": 0.0})
    payload = _inference_payload(program)
    assert payload["auxiliary"] == {}
    with pytest.raises(ValueError, match="EMA"):
        select_checkpoint_delta(payload, weights="ema")
    checkpoint = tmp_path / "no_ema.pt"
    torch.save(payload, checkpoint)
    monkeypatch.setattr(policy_module, "build_student", lambda config, device: ToyStudent())
    base = {
        "models": payload["config"]["models"],
        "dataset": {"revision": "c" * 40},
        "policy": {"method": "cdm", "device": "cpu", "checkpoint": str(checkpoint), "checkpoint_sha256": "auto"},
    }
    with pytest.raises(ValueError, match="EMA"):
        policy_module.load_inference_policy(copy.deepcopy(base))
    raw = copy.deepcopy(base)
    raw["policy"]["weights"] = "raw"
    policy_module.load_inference_policy(raw)
    wrong_sha = copy.deepcopy(raw)
    wrong_sha["policy"]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="SHA-256"):
        policy_module.load_inference_policy(wrong_sha)
    mismatched = copy.deepcopy(payload)
    mismatched["config"]["cdm"]["student_fine_tuning"] = "head_only"
    broken = tmp_path / "mismatched.pt"
    torch.save(mismatched, broken)
    raw["policy"]["checkpoint"] = str(broken)
    raw["policy"]["checkpoint_sha256"] = "auto"
    with pytest.raises(ValueError, match="fine-tuning contract"):
        policy_module.load_inference_policy(raw)


def test_training_checkpoint_delta_selection_maps_ema_slots_back_to_student_keys() -> None:
    program, student, _ = toy_program()
    program.after_optimizer_step("generator", optimizer_update_count=1)
    state = program.state_dict()
    names = program.trainable_parameter_names()
    assert any(name.startswith("fake_score.") for name in names)
    payload = {"format": "cdmpolicy.training/v1", "program": state, "trainable_parameter_names": names}
    raw = select_checkpoint_delta(payload, weights="raw")
    ema = select_checkpoint_delta(payload, weights="ema")
    assert set(raw) == set(ema) == {f"student.{k}" for k in program.ema.keys}
    for key, value in ema.items():
        assert torch.equal(value, program.ema.tensors()[key.removeprefix("student.")])
    with pytest.raises(ValueError):
        select_checkpoint_delta({"format": "other", "program": {}}, weights="raw")


def test_cdm_inference_policy_runs_plain_euler_on_the_shifted_uniform_grid() -> None:
    student = ToyStudent()
    policy = InferencePolicy(student, method="cdm", num_steps=4, time_shift_gamma=1.0).eval()
    batch = {"observation.state": torch.zeros(2, 8), "task": ["a", "b"]}
    ticks: list[int] = []
    plan = policy.plan(batch, noise_seed=[3, 4], step_callback=lambda: ticks.append(1))
    assert plan.shape == (2, 50, 7) and len(ticks) == 4
    assert [round(float(t[0]), 4) for t in student.velocity_calls] == [1.0, 0.75, 0.5, 0.25]
    noise = _seeded_noise([3, 4], batch_size=2, device=torch.device("cpu"), shape=(50, 32))
    value = noise
    with torch.no_grad():
        for current, target in zip([1.0, 0.75, 0.5, 0.25], [0.75, 0.5, 0.25, 0.0], strict=True):
            time = torch.full((2,), current)
            value = value + (target - current) * student.flow.velocity(value, time)
    assert torch.allclose(plan, value[..., :7], atol=1e-5)
    student.velocity_calls.clear()
    one_step = InferencePolicy(student, method="cdm", num_steps=1, time_shift_gamma=1.0)
    one_step.plan(batch, noise_seed=[3, 4])
    assert [float(t[0]) for t in student.velocity_calls] == [1.0]
    assert one_step.inference_work_units == 1


def test_pi05_evaluation_does_not_construct_smolvla_and_returns_canonical(monkeypatch) -> None:
    import cdm_policy.evaluation.policy as policy_module

    class Teacher:
        device = torch.device("cpu")
        model_id = "pi05"
        model_revision = "a" * 40
        processor_revision = "b" * 40
        policy = SimpleNamespace(config=SimpleNamespace(num_inference_steps=10))

        def preprocess_observation(self, batch):
            return batch

        def encode_condition(self, batch):
            return SimpleNamespace(batch_size=1)

        def sample(self, condition, noise, num_steps, step_callback=None):
            assert num_steps == 10
            for _ in range(num_steps):
                if step_callback is not None:
                    step_callback()
            return noise

        def postprocess_action(self, value):
            return value[..., :7]

    monkeypatch.setattr(policy_module, "build_teacher", lambda config, device: Teacher())
    monkeypatch.setattr(
        policy_module,
        "build_student",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("SmolVLA was constructed")),
    )
    policy, identity = policy_module.load_inference_policy(
        {"policy": {"method": "pi05", "device": "cpu", "num_steps": 10}}
    )
    completed_work = []
    plan = policy.plan(
        {"observation.state": torch.zeros(1, 8)},
        noise_seed=7,
        step_callback=lambda: completed_work.append(1),
    )
    assert plan.shape == (1, 50, 7)
    assert len(completed_work) == 10
    assert identity["num_steps"] == 10


def test_smolvla_official_mode_uses_checkpoint_10_steps_with_fixed_noise_parity(monkeypatch) -> None:
    import cdm_policy.evaluation.policy as policy_module

    action_out_proj = nn.Identity()

    class OfficialPolicy:
        config = SimpleNamespace(num_steps=10)

        def predict_action_chunk(self, batch, *, noise):
            for _ in range(self.config.num_steps):
                action_out_proj(noise)
            return noise + 2.0

        def reset(self):
            pass

    class Student:
        device = torch.device("cpu")
        model_id = "smolvla"
        model_revision = "c" * 40
        processor_revision = "d" * 40
        policy = OfficialPolicy()
        flow = SimpleNamespace(action_out_proj=action_out_proj)

        def preprocess_observation(self, batch):
            return batch

        def postprocessor(self, value):
            return value[..., :7]

    student = Student()
    monkeypatch.setattr(policy_module, "build_student", lambda config, device: student)
    policy, identity = policy_module.load_inference_policy(
        {"policy": {"method": "smolvla", "device": "cpu", "sampler_mode": "official"}}
    )
    seed = 13
    completed_work = []
    actual = policy.plan(
        {"observation.state": torch.zeros(1, 8)},
        noise_seed=seed,
        step_callback=lambda: completed_work.append(1),
    )
    expected_noise = torch.randn(1, 50, 32, generator=torch.Generator(device="cpu").manual_seed(seed))
    expected = student.postprocessor(student.policy.predict_action_chunk({}, noise=expected_noise))
    assert identity["num_steps"] == 10
    assert len(completed_work) == 10
    assert torch.equal(actual, expected)


def test_batched_noise_preserves_each_episode_rng_stream() -> None:
    device = torch.device("cpu")
    seeds = [13, 29, 41]
    batched = _seeded_noise(seeds, batch_size=len(seeds), device=device, shape=(5, 7))
    for index, seed in enumerate(seeds):
        serial = _seeded_noise(seed, batch_size=1, device=device, shape=(5, 7))[0]
        torch.testing.assert_close(batched[index], serial, rtol=0, atol=0)


def test_config_local_student_checkpoint_contract():
    """A local checkpoint directory pins by content hash instead of Hub revision."""

    import copy

    import pytest

    from cdm_policy.config import ConfigError, load_config, validate_config

    base = load_config("configs/methods/cdm_low_variance.yaml")

    ok = copy.deepcopy(base)
    ok["models"]["student"] = {"id": "/workspace/w1_smolvla_warm", "sha256": "ab" * 32}
    validate_config(ok)

    missing = copy.deepcopy(base)
    missing["models"]["student"] = {"id": "/workspace/w1_smolvla_warm"}
    with pytest.raises(ConfigError, match="sha256"):
        validate_config(missing)

    malformed = copy.deepcopy(base)
    malformed["models"]["student"] = {"id": "/workspace/w1_smolvla_warm", "sha256": "not-hex"}
    with pytest.raises(ConfigError, match="sha256"):
        validate_config(malformed)

    mixed = copy.deepcopy(base)
    mixed["models"]["student"] = {
        "id": "/workspace/w1_smolvla_warm",
        "sha256": "ab" * 32,
        "revision": "deadbeef",
    }
    with pytest.raises(ConfigError, match="unknown"):
        validate_config(mixed)

    hub_unchanged = copy.deepcopy(base)
    hub_unchanged["models"]["student"]["sha256"] = "ab" * 32
    with pytest.raises(ConfigError, match="unknown"):
        validate_config(hub_unchanged)
