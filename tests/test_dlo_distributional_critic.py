import hashlib
import json

import jax
import jax.numpy as jp
import numpy as np
import pytest

from learning.sweeps.dlo_distributional_critic import (
    ResidualTwinQ,
    critic_loss,
    project_bellman,
)
from tools import run_dlo_critic_sweep


def test_dlo_critic_heads_share_backbone_and_initial_q_mean():
    inputs = (jp.zeros((2, 4)), jp.ones((2, 3)), jp.zeros((2, 2)))
    key = jax.random.PRNGKey(42)
    scalar = ResidualTwinQ("scalar", -15, 100)
    categorical = ResidualTwinQ("categorical", -15, 100)
    params = [model.init(key, *inputs)["params"] for model in (scalar, categorical)]
    for name in params[0]:
        if not name.endswith("_head"):
            for leaf in params[0][name]:
                np.testing.assert_array_equal(
                    params[0][name][leaf], params[1][name][leaf]
                )
    expected = scalar.apply({"params": params[0]}, *inputs)
    actual = categorical.apply({"params": params[1]}, *inputs)
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    logits = categorical.apply({"params": params[1]}, *inputs, return_logits=True)
    assert logits.shape == (2, 2, 101)


def test_dlo_distributional_backup_respects_discount_entropy_and_lower_twin():
    support = jp.array([-1.0, 0.0, 1.0])
    low = jp.array([0.0, -jp.inf, -jp.inf])
    high = jp.array([-jp.inf, -jp.inf, 0.0])
    logits = jp.broadcast_to(jp.stack((high, low)), (2, 2, 3))
    rewards = jp.array([1.0, 0.0])
    discounts = jp.array([0.0, 1.0])
    bonus = jp.array([0.5, 0.5])
    target = project_bellman(logits, rewards, discounts, bonus, support)
    np.testing.assert_allclose(target, [[0, 0, 1], [0.5, 0.5, 0]])

    def fn(q):
        return critic_loss(q, logits, rewards, discounts, bonus, -1.0, 1.0)[0]

    loss, grad = jax.jit(jax.value_and_grad(fn))(jp.zeros((2, 2, 3)))
    assert np.isfinite(loss) and np.isfinite(grad).all()


def test_nominal_dlo_comparison_uses_fixed_replay_and_four_paired_arms(
    tmp_path, monkeypatch
):
    trainer = tmp_path / "trainer"
    python = trainer / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    reference = tmp_path / "reference"
    dp = reference / "dp_force_scale"
    checkpoint = dp / "models/final_model.pkl"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"dp")
    (dp / "training_metrics.json").write_text("{}")
    replay = reference / "bootstrap/reference.npz"
    replay.parent.mkdir()
    replay.write_bytes(b"replay")
    reference_hashes = {
        "checkpoint_sha256": hashlib.sha256(b"dp").hexdigest(),
        "replay_sha256": hashlib.sha256(b"replay").hexdigest(),
    }
    replay.with_suffix(".json").write_text(
        json.dumps({**reference_hashes, "collection": {"batch_size": 64}})
    )
    monkeypatch.setattr(run_dlo_critic_sweep.subprocess, "run", lambda *a, **k: None)
    output = tmp_path / "runs"
    plan = run_dlo_critic_sweep.build_comparison(trainer, reference, output)
    arms = plan["arms"]
    assert [(a["seed"], a["critic_head"]) for a in arms] == [
        (6, "scalar"),
        (6, "categorical"),
        (7, "categorical"),
        (7, "scalar"),
    ]
    assert plan["evaluation_interval_transitions"] == 5_000_000
    assert not plan["smoke"]
    for arm in arms:
        command = arm["command"]
        assert arm["num_envs"] == 256
        assert arm["warmup_transitions"] == 512_000
        assert arm["transition_cap"] == 100_000_000
        assert arm["vector_steps"] * arm["num_envs"] == arm["transition_cap"]
        assert "sweep.drlr2.budget.value=100000000" in command
        assert "sweep.drlr2.batch_size=512" in command
        assert "sweep.drlr2.gradient_steps=2" in command
        assert "sweep.drlr2.evaluation_gate.minimum_transitions=5000000" in command
        assert "sweep.drlr2.evaluation_gate.interval_transitions=5000000" in command
        assert "sweep.drlr2.evaluation_gate.episodes=512" in command
        assert "sweep.drlr2.evaluation_gate.success_threshold=0.95" in command
        assert "+reference_refresh.enabled=false" in command

    smoke = run_dlo_critic_sweep.build_comparison(
        trainer, reference, output, smoke=True
    )
    assert smoke["smoke"]
    assert smoke["evaluation_interval_transitions"] == 1_012_480
    assert [(a["seed"], a["critic_head"]) for a in smoke["arms"]] == [
        (6, "scalar"),
        (6, "categorical"),
    ]
    for arm in smoke["arms"]:
        assert arm["warmup_transitions"] == 512_000
        assert arm["transition_cap"] == 1_012_480
        assert "sweep.drlr2.budget.value=1012480" in arm["command"]
        assert (
            "sweep.drlr2.evaluation_gate.minimum_transitions=1012480" in arm["command"]
        )

    with pytest.raises(ValueError, match="original pilot DP and replay"):
        run_dlo_critic_sweep.build_comparison(
            trainer, reference, output, confirmation=True
        )
    profile = json.loads(run_dlo_critic_sweep.PROFILE.read_text())
    profile["confirmation_reference"] = reference_hashes
    test_profile = tmp_path / "profile.json"
    test_profile.write_text(json.dumps(profile))
    monkeypatch.setattr(run_dlo_critic_sweep, "PROFILE", test_profile)
    confirmation = run_dlo_critic_sweep.build_comparison(
        trainer, reference, output, confirmation=True
    )
    confirm_arms = confirmation["arms"]
    assert confirmation["confirmation"]
    assert [a["seed"] for a in confirm_arms] == [
        s for s in range(8, 28) for _ in range(2)
    ]
    assert [a["critic_head"] for a in confirm_arms] == [
        "scalar",
        "categorical",
        "categorical",
        "scalar",
    ] * 10

    def comparable(command):
        return [
            arg for arg in command if not arg.startswith(("seed=", "hydra.run.dir="))
        ]

    pilot_commands = {a["critic_head"]: comparable(a["command"]) for a in arms}
    for arm in confirm_arms:
        assert comparable(arm["command"]) == pilot_commands[arm["critic_head"]]
    assert not output.exists()


def test_smoke_result_requires_post_warmup_updates(tmp_path):
    arm = {"seed": 6, "transition_cap": 1_012_480, "warmup_vector_steps": 2_000}
    summary = tmp_path / "jobs/drlr2_rma_sparse_dr000_seed6/summary.json"
    summary.parent.mkdir(parents=True)
    payload = {
        "trained_transitions": arm["transition_cap"],
        "gradient_updates": arm["warmup_vector_steps"],
        "steady_state_transitions_per_second": 3_000,
        "evaluation_gate": {
            "accepted": False,
            "best": None,
            "history": [
                {
                    "transition_step": arm["transition_cap"],
                    "phase": "progress",
                    "success_rate": 0.1,
                }
            ],
        },
    }
    summary.write_text(json.dumps(payload))
    result = run_dlo_critic_sweep.collect_result(arm, tmp_path, 0, 60, 0.95, smoke=True)
    assert result["outcome"] == "invalid_summary"

    payload["gradient_updates"] += 2 * 1_955
    summary.write_text(json.dumps(payload))
    result = run_dlo_critic_sweep.collect_result(arm, tmp_path, 0, 60, 0.95, smoke=True)
    assert result["outcome"] == "smoke_passed"
    assert result["trained_transitions"] == arm["transition_cap"]
    assert "wall_seconds_to_gate" not in result
