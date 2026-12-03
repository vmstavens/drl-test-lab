"""Sweep gates, comparable task contracts, reset targets and restart semantics."""

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jp
import numpy as np
import pytest

from envs.playground_baseline import upstream_clip_keyword
from envs.playground_sweep import ModelTargets, SweepTask, load_task, wrap_training
from learning.sweeps import runner
from learning.sweeps.evaluation import passes


def spec():
    return json.loads(
        Path("configs/research/playground_difficulty_sweep.json").read_text()
    )


def test_plan_pilots_before_each_task_five_seeds():
    jobs = list(runner.plan(spec()))
    hand = spec()["tasks"][-1]["model_overrides"]["qualification"]
    assert hand["rollout_physics_rmse"] == 0.25
    assert hand["rollout_observation_rmse"] == 0.25
    assert len(jobs) == 72
    assert len({j["id"] for j in jobs}) == 72
    for offset in range(0, 72, 12):
        group = jobs[offset : offset + 12]
        assert [j["stage"] for j in group[:2]] == ["pilot", "pilot"]
        assert all(j["stage"] == "main" for j in group[2:])
        assert {j["seed"] for j in group[2:]} == set(range(5))


def test_disjoint_seeds_and_fail_closed_targets():
    config = spec()
    config["evaluation"]["test_seed_start"] = 2000001
    with pytest.raises(ValueError, match="disjoint"):
        runner.validate_spec(config)
    assert not passes({"mean_return": float("nan")}, {"min": {"mean_return": 0}})
    assert not passes({}, {"min": {"mean_return": 0}})
    assert passes({"velocity_rmse": 0.2}, {"max": {"velocity_rmse": 0.25}})


def fake_campaign(tmp_path, monkeypatch, *, gate=True, fail=False):
    config = spec()
    config.update(tasks=config["tasks"][:1], seeds=[0], output_root="runs")
    monkeypatch.setattr(
        runner,
        "provenance",
        lambda s, p: dict(fingerprint=json.dumps(s, sort_keys=True), source_sha256={}),
    )
    calls = []

    def launch(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--output") + 1])
        if fail:
            return SimpleNamespace(returncode=1)
        summary = dict(
            gate_passed=gate,
            target_reached=gate,
            heldout_passed=gate,
            time_to_target_seconds=10 if gate else None,
            elapsed_seconds=12,
            simulator_transitions=100,
            imagined_transitions=0,
            model_fit_transitions=0,
            stop_reason="target_reached" if gate else "model_qualification_deadline",
            heldout={},
        )
        (output / "summary.json").write_text(json.dumps(summary))
        return SimpleNamespace(returncode=0)

    return config, calls, launch


def test_failed_pilot_does_not_launch_main(tmp_path, monkeypatch):
    config, calls, launch = fake_campaign(tmp_path, monkeypatch, gate=False)
    with pytest.raises(RuntimeError, match="Pilot gate failed"):
        runner.execute(config, tmp_path, run_process=launch)
    assert len(calls) == 1
    with pytest.raises(RuntimeError, match="Pilot gate failed"):
        runner.execute(config, tmp_path, run_process=launch)
    assert len(calls) == 1
    assert (
        json.loads((tmp_path / "runs/status.json").read_text())["status"]
        == "pilot_gate_failed"
    )


def test_resume_skips_complete_and_rejects_changed_recipe(tmp_path, monkeypatch):
    config, calls, launch = fake_campaign(tmp_path, monkeypatch)
    runner.execute(config, tmp_path, run_process=launch)
    assert len(calls) == 4
    runner.execute(config, tmp_path, run_process=launch)
    assert len(calls) == 4
    comparison = json.loads((tmp_path / "runs/comparison.json").read_text())
    assert comparison["pairs"][0]["speedup"] == 1
    config["tasks"][0]["seconds"] += 1
    with pytest.raises(ValueError, match="changed"):
        runner.execute(config, tmp_path, run_process=launch)


def test_failed_worker_preserved_and_requires_explicit_retry(tmp_path, monkeypatch):
    config, calls, launch = fake_campaign(tmp_path, monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="Worker exited"):
        runner.execute(config, tmp_path, run_process=launch)
    with pytest.raises(RuntimeError, match="retry-failed"):
        runner.execute(config, tmp_path, run_process=launch)
    assert len(calls) == 1
    folder = tmp_path / "runs/CartpoleBalance/pilot/ppo/seed_100"
    assert (folder / "attempt_0001/console.log").exists()
    with pytest.raises(RuntimeError, match="Worker exited"):
        runner.execute(config, tmp_path, retry_failed=True, run_process=launch)
    assert (folder / "attempt_0002/console.log").exists()


def test_cartpole_reset_preserves_terminal_target_and_resets_state():
    env, _ = load_task(
        "CartpoleBalance", impl="jax", assets="data/assets/mujoco_menagerie"
    )
    task = SweepTask(env, impl="jax", assets="data/assets/mujoco_menagerie")
    wrapped = wrap_training(ModelTargets(env, task), episode_length=1)
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    reset = jax.jit(wrapped.reset)(keys)
    following = jax.jit(wrapped.step)(reset, jp.ones((2, 1)))
    np.testing.assert_allclose(following.data.qpos, reset.data.qpos)
    np.testing.assert_allclose(following.obs["state"], reset.obs["state"])
    assert np.all(following.done == 1)
    assert np.all(following.info["truncation"] == 1)
    assert np.all(following.info["sm_terminal"] == 0)
    assert np.all(following.info["episode_done"] == 1)
    np.testing.assert_allclose(
        following.info["episode_metrics"]["sum_reward"], following.reward
    )
    assert not np.allclose(following.info["sm_after"], reset.info["sm_after"])
    again = jax.jit(wrapped.step)(following, jp.zeros((2, 1)))
    np.testing.assert_allclose(again.info["sm_before"], reset.info["sm_before"])
    assert np.all(again.info["sm_executed"] == 0)


@pytest.mark.parametrize("name", runner.TASKS)
def test_native_task_model_observation_contract_traces(name):
    if name.startswith(("Go1", "Leap")):
        robot = "unitree_go1" if name.startswith("Go1") else "leap_hand"
        if not Path(f"data/assets/mujoco_menagerie/{robot}/assets").is_dir():
            pytest.skip("Optional pinned robot assets unavailable")
    with upstream_clip_keyword():
        env, _ = load_task(name, impl="jax", assets="data/assets/mujoco_menagerie")
        task = SweepTask(env, impl="jax", assets="data/assets/mujoco_menagerie")
        wrapped = wrap_training(ModelTargets(env, task), 2)
        state = jax.eval_shape(
            wrapped.reset, jax.random.split(jax.random.PRNGKey(0), 2)
        )
        next_state = jax.eval_shape(wrapped.step, state, jp.zeros((2, env.action_size)))
        assert next_state.info["sm_after"].shape == (2, len(task.scale))
        obs = jax.eval_shape(
            task.observation, next_state.info["sm_after"], jax.random.PRNGKey(1)
        )
        assert jax.tree.map(lambda x: x.shape, obs) == jax.tree.map(
            lambda x: x.shape, state.obs
        )
        projected = jax.eval_shape(
            jax.vmap(task.transition),
            next_state.info["sm_after"],
            state.info["sm_before"],
            jp.zeros((2, env.action_size)),
            jp.ones((2, 3)),
        )
        assert projected.shape == next_state.info["sm_after"].shape


def test_clean_aliases_and_executed_action_memory():
    name = "Go1JoystickFlatTerrain"
    if not Path("data/assets/mujoco_menagerie/unitree_go1/assets").is_dir():
        pytest.skip("Optional Go1 assets unavailable")
    env, _ = load_task(name, impl="jax", assets="data/assets/mujoco_menagerie")
    task = SweepTask(env, impl="jax", assets="data/assets/mujoco_menagerie")
    before = jp.arange(len(task.scale), dtype=jp.float32)
    after = task.transition(
        jp.ones_like(before), before, jp.ones(12) * 0.2, jp.zeros(3)
    )
    np.testing.assert_array_equal(after[33:45], before[-12:])
    np.testing.assert_allclose(after[-12:], 0.2)
    np.testing.assert_array_equal(after[63:87], after[9:33])
    np.testing.assert_array_equal(after[45:48], [0.5, 0, 0])
    changed = copy.deepcopy(spec())
    changed["tasks"][0]["target"] = {"min": {"not_a_metric": 1}}
    with pytest.raises(ValueError, match="target metric"):
        runner.validate_spec(changed)


def unattended_config(config, seconds=86400):
    config["campaign"] = dict(
        mode="unattended",
        wall_time_seconds=seconds,
        worker_grace_seconds=600,
        minimum_remaining_seconds=1,
    )
    return config


def test_unattended_order_and_learning_budgets():
    config = json.loads(
        Path("configs/research/playground_difficulty_unattended.json").read_text()
    )
    jobs = list(runner.plan(config))
    assert config["campaign"]["wall_time_seconds"] == 86400
    assert len(jobs) == 72
    assert all(j["stage"] == "pilot" for j in jobs[:12])
    for seed in range(5):
        group = jobs[12 + seed * 12 : 24 + seed * 12]
        assert {j["seed"] for j in group} == {seed}
        assert {j["task"] for j in group} == set(runner.TASKS)
    assert [t["transitions"] for t in config["tasks"]] == [
        120000000,
        120000000,
        120000000,
        400000000,
        200000000,
        1000000000,
    ]
    assert config["model"]["qualification_deadline"] == 5000


def test_unattended_stable_target_misses_still_receive_five_seed_jobs(
    tmp_path, monkeypatch
):
    config, calls, launch = fake_campaign(tmp_path, monkeypatch, gate=False)
    unattended_config(config)
    config["seeds"] = [0, 1, 2, 3, 4]

    def stable_miss(command, **kwargs):
        result = launch(command, **kwargs)
        path = Path(command[command.index("--output") + 1]) / "summary.json"
        summary = json.loads(path.read_text())
        summary.update(stable=True, stop_reason="transition_budget")
        path.write_text(json.dumps(summary))
        return result

    runner.execute(config, tmp_path, run_process=stable_miss)
    assert len(calls) == 12
    report = json.loads((tmp_path / "runs/comparison.json").read_text())
    assert all(p["speedup"] is None for p in report["pairs"])
    assert (
        json.loads((tmp_path / "runs/status.json").read_text())["status"]
        == "complete_with_issues"
    )


def test_unattended_failed_model_only_skips_its_own_cell(tmp_path, monkeypatch):
    config, calls, launch = fake_campaign(tmp_path, monkeypatch)
    unattended_config(config)
    config["tasks"] = spec()["tasks"][:2]

    def model_failure(command, **kwargs):
        result = launch(command, **kwargs)
        out = Path(command[command.index("--output") + 1])
        if "CartpoleBalance/pilot/supermimic" in str(out):
            path = out / "summary.json"
            summary = json.loads(path.read_text())
            summary.update(
                stable=False,
                gate_passed=False,
                stop_reason="model_qualification_deadline",
            )
            path.write_text(json.dumps(summary))
        return result

    runner.execute(config, tmp_path, run_process=model_failure)
    assert len(calls) == 7
    skipped = tmp_path / "runs/CartpoleBalance/main/supermimic/seed_0/job.json"
    assert json.loads(skipped.read_text())["status"] == "skipped"
    runner.execute(config, tmp_path, run_process=model_failure)
    assert len(calls) == 7


def test_unattended_worker_failure_continues_independent_method(tmp_path, monkeypatch):
    config, calls, launch = fake_campaign(tmp_path, monkeypatch)
    unattended_config(config)

    def fail_ppo(command, **kwargs):
        if command[command.index("--method") + 1] == "ppo":
            return SimpleNamespace(returncode=1)
        return launch(command, **kwargs)

    runner.execute(config, tmp_path, run_process=fail_ppo)
    assert len(calls) == 2  # SuperMimic pilot and main both ran.
    assert (
        json.loads(
            (tmp_path / "runs/CartpoleBalance/pilot/ppo/seed_100/job.json").read_text()
        )["status"]
        == "failed"
    )


def test_unattended_session_deadline_preserves_and_restarts_interrupted_job(
    tmp_path, monkeypatch
):
    config, calls, launch = fake_campaign(tmp_path, monkeypatch)
    unattended_config(config, seconds=60)

    def timeout(command, **kwargs):
        assert 0 < kwargs["timeout"] <= 60
        output = Path(command[command.index("--output") + 1])
        # A partial artifact must not enter the comparison after timeout.
        (output / "summary.json").write_text('{"gate_passed": true}')
        raise runner.subprocess.TimeoutExpired(command, kwargs["timeout"])

    runner.execute(config, tmp_path, run_process=timeout)
    assert (
        json.loads((tmp_path / "runs/status.json").read_text())["status"]
        == "session_budget_exhausted"
    )
    folder = tmp_path / "runs/CartpoleBalance/pilot/ppo/seed_100"
    assert json.loads((folder / "job.json").read_text())["status"] == "interrupted"
    runner.execute(config, tmp_path, run_process=launch)
    assert len(calls) == 4
    assert (folder / "attempt_0001/console.log").exists()
    assert (folder / "attempt_0002/summary.json").exists()


@pytest.mark.parametrize("index", range(6))
def test_native_ppo_schedule_cannot_inflate_budget(index):
    from learning.sweeps.schedule import evaluation_due, training_schedule
    from learning.sweeps.training import recipe

    config = json.loads(
        Path("configs/research/playground_difficulty_unattended.json").read_text()
    )
    task = config["tasks"][index]
    ppo, model = recipe(config, task)
    schedule = training_schedule(ppo, model, task)
    # Evaluate Brax's actual epoch-rounding formula, not just our plan fields.
    batch = ppo["batch_size"] * ppo["unroll_length"] * ppo["num_minibatches"]
    epochs = max(ppo["num_evals"] - 1, 1)
    resets = max(ppo["num_resets_per_eval"], 1)
    updates = math.ceil(ppo["num_timesteps"] / (epochs * batch * resets))
    actual = epochs * batch * resets * updates
    assert actual == schedule["effective_transitions"] <= task["transitions"]
    assert task["transitions"] - actual < schedule["common_batch_transitions"]
    assert updates == resets == 1
    evaluations = []
    for stride in (batch, model["num_envs"] * model["collect_steps"]):
        last = -1
        points = []
        for step in range(0, actual + 1, stride):
            if evaluation_due(step, last, schedule):
                points.append(step)
                last = step
        assert points[-1] == actual
        assert not evaluation_due(actual, actual, schedule)
        evaluations.append(points)
    assert evaluations[0] == evaluations[1]
    if index < 3:
        assert actual == 119930880  # Previously 589,824,000 despite a 120M cap.
        assert schedule["evaluation_interval"] == 1966080


def test_too_small_budget_rejected():
    from learning.sweeps.training import recipe

    config = spec()
    config["tasks"][0]["transitions"] = 1
    with pytest.raises(ValueError, match="common training batch"):
        recipe(config, config["tasks"][0])


def test_diagnostic_campaign_continues_pilots_but_requires_paired_success(
    tmp_path, monkeypatch
):
    config, calls, launch = fake_campaign(tmp_path, monkeypatch)
    unattended_config(config)
    config["campaign"]["require_paired_pilot_success"] = True
    config["tasks"] = spec()["tasks"][:2]

    def target_miss(command, **kwargs):
        result = launch(command, **kwargs)
        out = Path(command[command.index("--output") + 1])
        if "CartpoleBalance/pilot/supermimic" in str(out):
            path = out / "summary.json"
            summary = json.loads(path.read_text())
            summary.update(
                stable=True, gate_passed=False, stop_reason="transition_budget"
            )
            path.write_text(json.dumps(summary))
        return result

    runner.execute(config, tmp_path, run_process=target_miss)
    assert len(calls) == 6  # All four pilots, then only Swingup's two main jobs.
    for method in config["methods"]:
        path = tmp_path / f"runs/CartpoleBalance/main/{method}/seed_0/job.json"
        assert (
            json.loads(path.read_text())["reason"]
            == "paired_pilot_target_not_confirmed"
        )
    runner.execute(config, tmp_path, run_process=target_miss)
    assert len(calls) == 6


def test_diagnostic_success_does_not_become_speedup_claim(tmp_path, monkeypatch):
    config, calls, launch = fake_campaign(tmp_path, monkeypatch)

    def diagnostic(command, **kwargs):
        result = launch(command, **kwargs)
        path = Path(command[command.index("--output") + 1]) / "summary.json"
        summary = json.loads(path.read_text())
        summary["diagnostics_enabled"] = (
            command[command.index("--method") + 1] == "supermimic"
        )
        path.write_text(json.dumps(summary))
        return result

    runner.execute(config, tmp_path, run_process=diagnostic)
    report = json.loads((tmp_path / "runs/comparison.json").read_text())
    assert report["pairs"][0]["speedup"] is None
    assert "Diagnostic" in report["pairs"][0]["reason"]


@pytest.mark.parametrize("method", ["ppo", "supermimic"])
def test_native_cartpole_training_stops_at_common_budget(tmp_path, method):
    from learning.sweeps.training import train

    config = spec()
    task = config["tasks"][0]
    task.update(transitions=95, evaluation_interval=32, horizon=4, seconds=600)
    task["target"] = {"min": {"normalized_return": 2.0}}
    task["ppo_overrides"] = dict(
        num_envs=4,
        batch_size=2,
        unroll_length=2,
        num_minibatches=2,
        num_updates_per_batch=1,
        network_factory=dict(
            policy_hidden_layer_sizes=[8],
            value_hidden_layer_sizes=[8],
            policy_obs_key="state",
            value_obs_key="state",
        ),
    )
    config["evaluation"]["episodes"] = 2
    config["model"].update(
        num_envs=4,
        collect_steps=4,
        model_widths=[8],
        window_steps=2,
        horizon_steps=2,
        replay_sequences=8,
        insert_sequences=2,
        model_updates=1,
        model_batch_size=2,
        imagination_batch_size=2,
        critic_epochs=1,
        critic_minibatches=1,
        warmup_iterations=1,
        qualification_interval=1,
        qualification_passes=1,
        minimum_actor_updates=1,
        diagnostics=dict(enabled=True, samples=1, epsilon=0.01),
        qualification=dict(
            rollout_state_rmse=100,
            rollout_reward_rmse=100,
            rollout_terminal_bce=100,
            rollout_state_abs_max=100,
        ),
    )
    result = train(config, task, method, 0, tmp_path, impl="jax")
    assert result["simulator_transitions"] == 80
    assert result["stop_reason"] == "transition_budget"
    points = sorted(
        int(p.stem.split("_")[1]) for p in tmp_path.glob("validation_*.json")
    )
    assert points == [0, 32, 64, 80]
    assert result["evaluation_simulator_transitions"] == 5 * 2 * 4
    assert not result["gate_passed"]
    if method == "supermimic":
        assert result["actor_updates"] > 0
        assert result["diagnostic_simulator_transitions"] == 12
        rows = [
            json.loads(line)
            for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
        ]
        diagnostics = [r for r in rows if "diagnostics/nonfinite_values" in r]
        assert len(diagnostics) == 3
        assert all(r["diagnostics/nonfinite_values"] == 0 for r in diagnostics)


def test_diagnostic_config_is_focused_and_gated():
    config = json.loads(
        Path("configs/research/playground_cartpole_diagnostic.json").read_text()
    )
    runner.validate_spec(config)
    assert [t["name"] for t in config["tasks"]] == [
        "CartpoleBalance",
        "CartpoleSwingup",
    ]
    assert config["campaign"]["require_paired_pilot_success"]
    assert len(list(runner.plan(config))) == 24
    config["model"]["diagnostics"]["samples"] = config["model"]["num_envs"]
    with pytest.raises(ValueError, match="diagnostics"):
        runner.validate_spec(config)


def test_probes_detect_wrong_derivative_and_opposing_bootstrap():
    from flax import struct

    from learning.sweeps.diagnostics import make_diagnostics

    @struct.dataclass
    class State:
        obs: dict
        info: dict
        reward: object

    def physical(state, action):
        following = state.obs["state"] + action
        return state.replace(obs={"state": following}, reward=following[0] ** 2)

    def predict(model, starts, action):
        following = starts + model * action
        return following, following[:, 0] ** 2, jp.full(len(starts), -20.0)

    def imagine(actor, model, normalizer, starts, key):
        following, reward, _ = predict(model, starts, jp.full_like(starts, actor))
        return following, (
            starts[None],
            reward[None],
            jp.zeros((1, len(starts))),
            {"state": starts[None]},
        )

    learner = SimpleNamespace(
        task=SimpleNamespace(
            name="CartpoleBalance",
            action_size=1,
            env=SimpleNamespace(step=physical),
            encode=lambda state: state.obs["state"],
        ),
        network=SimpleNamespace(
            policy_network=SimpleNamespace(
                apply=lambda norm, actor, obs: jp.full_like(obs["state"], actor)
            ),
            parametric_action_distribution=SimpleNamespace(mode=lambda action: action),
            value_network=SimpleNamespace(
                apply=lambda norm, critic, obs: critic * obs["state"][:, 0]
            ),
        ),
        predict=predict,
        imagine=imagine,
        scale=jp.ones(1),
        gamma=0.9,
        options=dict(horizon_steps=1),
        imagined_observation=lambda state, norm, key: {"state": state},
    )
    real = State(obs={"state": jp.zeros((2, 1))}, info={}, reward=jp.zeros(2))
    params = SimpleNamespace(policy=jp.array(0.2), value=jp.array(-2.0))
    probe = make_diagnostics(learner, 0.01)
    exact = probe(jp.array(1.0), params, None, real, jax.random.key(0))
    wrong = probe(jp.array(-1.0), params, None, real, jax.random.key(0))
    assert float(exact["action_state_derivative_rmse"]) < 2e-6
    assert float(wrong["action_state_derivative_cosine"]) < -0.999
    assert float(wrong["action_state_derivative_rmse"]) > 1.99
    assert float(exact["finite_difference_sensitivity"]) < 2e-6
    np.testing.assert_allclose(exact["reward_actor_grad_norm"], 0.4, rtol=1e-5)
    np.testing.assert_allclose(exact["bootstrap_actor_grad_norm"], 1.8, rtol=1e-5)
    assert float(exact["reward_bootstrap_gradient_cosine"]) < -0.999
    np.testing.assert_array_equal(real.obs["state"], 0)
