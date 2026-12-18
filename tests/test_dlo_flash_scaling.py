import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.traverse_util import flatten_dict

from learning.sweeps.dlo_distributional_critic import ResidualTwinQ
from learning.sweeps.dlo_scaling_critic import ScaledResidualTwinQ
from tools import run_dlo_flash_scaling as sweep


def test_scaled_critic_preserves_original_at_256_and_increases_capacity():
    inputs = (jnp.ones((4, 51)), jnp.ones((4, 14)), jnp.ones((4, 6)))
    key = jax.random.PRNGKey(6)
    original = ResidualTwinQ("categorical", -15, 100)
    matching = ScaledResidualTwinQ("categorical", -15, 100, 256)
    large = ScaledResidualTwinQ("categorical", -15, 100, 512)
    params = original.init(key, *inputs)
    match = matching.init(key, *inputs)
    bigger = large.init(key, *inputs)
    assert flatten_dict(params).keys() == flatten_dict(match).keys()
    for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(match), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(
        original.apply(params, *inputs), matching.apply(match, *inputs)
    )
    assert sum(x.size for x in jax.tree.leaves(bigger)) > 3 * sum(
        x.size for x in jax.tree.leaves(params)
    )
    assert jnp.isfinite(large.apply(bigger, *inputs)).all()
    assert large.apply(bigger, *inputs, return_logits=True).shape == (4, 2, 101)


def test_design_combines_scaling_and_keeps_budget_and_rate_explicit():
    plan = sweep.design()
    assert len(plan["arms"]) == 12
    first, second = plan["arms"][:6], plan["arms"][6:]
    assert [a["name"] for a in second] == [a["name"] for a in reversed(first)]
    assert {a["seed"] for a in first} == {6}
    for arm in first:
        assert arm["transition_cap"] == 100_003_840
        assert arm["critic_head"] == "categorical"
        assert arm["execution"] == "fused_dp"
        assert arm["warmup_updates"] == 512_000 // arm["num_envs"]
    pairs = {a["name"]: a for a in first}
    assert (
        pairs["parallel_matched_rate"]["updates_per_transition"]
        == pairs["baseline"]["updates_per_transition"]
    )
    assert pairs["scaling_text_rate"]["updates_per_transition"] == 2 / 1024
    assert pairs["scaling_table_rate"]["updates_per_transition"] == 1 / 1024
    assert pairs["scaling_table_rate"]["critic_width"] == 512
    assert len(sweep.design(smoke=True)["arms"]) == 6
    with pytest.raises(ValueError):
        sweep.design(smoke=True, confirmation=True)


def test_real_commands_apply_matching_settings_and_shared_reference(
    tmp_path, monkeypatch
):
    replay = tmp_path / "reference.npz"
    monkeypatch.setattr(
        sweep,
        "verified_reference",
        lambda _: (
            tmp_path / "dp.pkl",
            replay,
            {
                "checkpoint_sha256": "dp",
                "replay_sha256": "replay",
                "collection": {"batch_size": 16},
            },
        ),
    )
    monkeypatch.setattr(
        sweep, "native_python", lambda root, _: root / ".venv/bin/python"
    )
    plan = sweep.build_comparison(tmp_path, tmp_path, tmp_path / "out", smoke=True)
    for arm in plan["arms"]:
        command = arm["command"]
        assert f"sweep.drlr2.num_envs={arm['num_envs']}" in command
        assert f"sweep.drlr2.batch_size={arm['batch_size']}" in command
        assert f"sweep.drlr2.gradient_steps={arm['gradient_steps']}" in command
        assert f"+sweep.drlr2.dlo_scaling_critic_width={arm['critic_width']}" in command
        assert (
            f"sweep.drlr2.actor_hidden_sizes=[{arm['actor_width']},{arm['actor_width']}]"
            in command
        )
        assert "+sweep.drlr2.dlo_research_q_head=categorical" in command
        assert "runtime.training_execution=fused_dp" in command
        assert "sweep.drlr2.evaluation_gate.episodes=512" in command
        assert "sweep.bootstrap_reference.batch_size=16" in command
    assert not (tmp_path / "out").exists()


def test_smoke_proof_requires_every_arm_and_same_input_hashes(tmp_path):
    plan = {
        "profile": {
            "arms": [{"name": str(i)} for i in range(6)],
            "seeds": [6, 7],
            "smoke_transition_cap": 1_012_736,
        }
    }
    keys = (
        "checkpoint_sha256",
        "bootstrap_replay_sha256",
        "critic_patch_sha256",
        "critic_sha256",
        "scaling_patch_sha256",
        "scaling_critic_sha256",
        "profile_sha256",
    )
    plan.update({key: key for key in keys})
    previous = {**plan, "smoke": True}
    (tmp_path / "sweep_plan.json").write_text(json.dumps(previous))
    results = [
        {
            "name": str(i),
            "outcome": "smoke_passed",
            "seed": 6,
            "trained_transitions": 1_012_736,
        }
        for i in range(6)
    ]
    (tmp_path / "sweep_results.json").write_text(json.dumps(results))
    sweep.require_smoke(plan, tmp_path)
    results[-1]["outcome"] = "execution_error"
    (tmp_path / "sweep_results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError):
        sweep.require_smoke(plan, tmp_path)
    results[-1]["outcome"] = "smoke_passed"
    results[-1]["trained_transitions"] -= 1
    (tmp_path / "sweep_results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError):
        sweep.require_smoke(plan, tmp_path)
    previous["checkpoint_sha256"] = "different"
    (tmp_path / "sweep_plan.json").write_text(json.dumps(previous))
    with pytest.raises(ValueError):
        sweep.require_smoke(plan, tmp_path)


def test_sweep_stops_after_first_worker_failure(tmp_path, monkeypatch):
    arms = [
        {
            "name": name,
            "seed": 6,
            "directory": str(tmp_path / "out" / name),
            "command": ["test"],
        }
        for name in ("first", "second")
    ]
    plan = {
        "arms": arms,
        "profile": {"sample_interval_seconds": 1, "promotion_threshold": 0.95},
        "smoke": True,
    }
    monkeypatch.setattr(sweep, "require_idle_gpu", lambda: None)
    monkeypatch.setattr(sweep, "prepare_trainer", lambda *args: None)
    calls = []

    def failed_worker(command, cwd, env, directory, **kwargs):
        calls.append(directory)
        (directory / "terminal.log").write_text("failed\n")
        for name in ("kernel_before.json", "kernel_after.json"):
            (directory / name).write_text('{"events": []}')
        (directory / "diagnostics_state.json").write_text('{"monitor_errors": []}')
        return -9

    monkeypatch.setattr(sweep, "run_monitored", failed_worker)
    monkeypatch.setattr(
        sweep, "summarize", lambda *a, **k: {"outcome": "execution_error"}
    )
    assert sweep.run_sweep(plan, tmp_path, tmp_path / "out") == 1
    assert len(calls) == 1
    assert (
        json.loads((tmp_path / "out/sweep_results.json").read_text())[0]["outcome"]
        == "execution_error"
    )
    assert not (tmp_path / "out/second").exists()


def test_smoke_expected_update_count_includes_single_warmup_update(
    tmp_path, monkeypatch
):
    arm = sweep.design(smoke=True)["arms"][-1]
    steps = arm["transition_cap"] // arm["num_envs"]
    expected = (
        arm["warmup_vector_steps"]
        + (steps - arm["warmup_vector_steps"]) * arm["gradient_steps"]
    )
    result = {
        "outcome": "missed_gate_at_cap",
        "trained_transitions": arm["transition_cap"],
        "gradient_updates": expected,
        "wall_seconds_to_gate": None,
    }
    monkeypatch.setattr(sweep, "collect_result", lambda *a, **k: dict(result))
    assert (
        sweep.summarize(arm, tmp_path, 0, 1, 0.95, smoke=True)["outcome"]
        == "smoke_passed"
    )
    result["gradient_updates"] -= 1
    assert (
        sweep.summarize(arm, tmp_path, 0, 1, 0.95, smoke=True)["outcome"]
        == "invalid_summary"
    )


def test_dry_preview_does_not_need_artifacts_or_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert sweep.main([]) == 0
    assert len(json.loads(capsys.readouterr().out)["arms"]) == 12
    assert list(tmp_path.iterdir()) == []
