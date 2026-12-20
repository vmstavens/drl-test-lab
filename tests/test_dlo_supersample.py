"""DLO SuperSample feature, insertion, and paired-plan regressions."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from brax.training.replay_buffers import UniformSamplingQueue
from mujoco_playground._src.mjx_env import State
from mujoco_playground._src.wrapper import wrap_for_brax_training

from learning.publication.io import digest, read_json, write_json
from learning.reinforcement.dlo_replay_admission import (
    PreResetObservation,
    insert_masked,
    pre_reset_observation,
)
from learning.reinforcement.supersample import admission_probability
from learning.sweeps.dlo_supersample import reference_identity
from tools import run_dlo_critic_sweep, run_dlo_supersample


def test_expert_rank_favors_high_density_and_excludes_invalid_scores():
    likelihood_weights = admission_probability(
        jnp.array([1.0, 2.0, 3.0]),
        jnp.array([0.0, 1.5, 4.0, jnp.nan, jnp.inf]),
        expert_similarity=True,
    )
    np.testing.assert_array_equal(likelihood_weights, [1.0, 0.75, 0.25, 0.0, 0.0])


def test_masked_insertion_matches_native_fifo_for_wrap_and_empty_selection():
    queue = UniformSamplingQueue(5, jnp.asarray(0.0), sample_batch_size=3)
    state = expected = queue.init(jax.random.PRNGKey(1))
    insert = jax.jit(lambda s, rows, selected: insert_masked(queue, s, rows, selected))
    for selected in ([1, 0, 1, 1], [1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1]):
        rows = jnp.arange(4, dtype=jnp.float32) + state.insert_position
        mask = jnp.asarray(selected, dtype=bool)
        state = insert(state, rows, mask)
        if any(selected):
            expected = queue.insert_internal(expected, rows[mask])
        jax.tree.map(np.testing.assert_array_equal, state, expected)


def test_scorer_sees_successor_before_native_full_reset():
    class ToyEnvironment:
        def reset(self, rng):
            obs = jnp.zeros(2)
            zero = jnp.asarray(0.0)
            return State(obs, obs, zero, zero, {"signal": zero}, {})

        def step(self, state, action):
            return state.replace(
                obs=action,
                done=(action[0] > 4).astype(jnp.float32),
                metrics={"signal": action[1]},
            )

    wrapped = wrap_for_brax_training(
        PreResetObservation(ToyEnvironment(), 2), episode_length=2, full_reset=True
    )
    state = wrapped.reset(jax.random.split(jax.random.PRNGKey(3), 2))
    step = jax.jit(wrapped.step)
    following = step(state, jnp.asarray([[5.0, 7.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(following.obs, [[0.0, 0.0], [3.0, 4.0]])
    np.testing.assert_array_equal(
        pre_reset_observation(following), [[5.0, 7.0], [3.0, 4.0]]
    )
    np.testing.assert_array_equal(
        following.info["episode_metrics"]["signal"], [0.0, 4.0]
    )

    following = step(following, jnp.asarray([[1.0, 2.0], [2.0, 3.0]]))
    np.testing.assert_array_equal(following.done, [0.0, 1.0])
    np.testing.assert_array_equal(following.obs, [[1.0, 2.0], [0.0, 0.0]])
    np.testing.assert_array_equal(
        pre_reset_observation(following), [[1.0, 2.0], [2.0, 3.0]]
    )


def test_supersample_pairs_keep_dlo_training_contract_matched(tmp_path, monkeypatch):
    trainer = tmp_path / "native"
    python = trainer / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(run_dlo_critic_sweep.subprocess, "run", lambda *a, **k: None)
    reference = tmp_path / "reference"
    checkpoint = reference / "dp_force_scale/models/final_model.pkl"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"dp")
    (checkpoint.parent.parent / "training_metrics.json").write_text("{}")
    replay = reference / "bootstrap/reference.npz"
    replay.parent.mkdir()
    replay.write_bytes(b"reference")
    sidecar = {
        "experiment_contract": {
            "observation": {
                "name": "target_align_state51_robot_base_force",
                "dimension": 51,
            },
            "action": {"id": "entry_delta_v1", "low": [-1] * 6, "high": [1] * 6},
        },
        "checkpoint_sha256": digest(checkpoint),
        "replay_sha256": digest(replay),
        "factor_contract": "force_workcell_v4",
        "reset_partition": "train",
        "collection": {"batch_size": 64},
    }
    write_json(replay.with_suffix(".json"), sidecar)
    flow = tmp_path / "flow.npz"
    metadata = {
        "version": 1,
        "reference": reference_identity(sidecar),
        "settings": read_json(run_dlo_supersample.PROFILE)["flow"],
        "fit_wall_seconds": 1,
    }
    np.savez(flow, metadata=np.asarray(json.dumps(metadata)))
    output = tmp_path / "jobs"
    plan = run_dlo_supersample.build_comparison(trainer, reference, flow, output)
    assert [
        (a["seed"], a["mode"], a["admitted_per_vector_step"]) for a in plan["arms"]
    ] == [
        (6, "fifo", 256),
        (6, "expert_similarity", 128),
        (7, "expert_similarity", 128),
        (7, "fifo", 256),
    ]
    fifo, filtered = plan["arms"][:2]
    assert plan["critic_sha256"] == digest(run_dlo_critic_sweep.CRITIC)
    assert plan["critic_patch_sha256"] == digest(run_dlo_critic_sweep.PATCH)
    for arm in plan["arms"]:
        assert arm["critic_head"] == "categorical"
        assert "+sweep.drlr2.dlo_research_q_head=categorical" in arm["command"]
    assert set(filtered["command"]) - set(fifo["command"]) == {
        f"hydra.run.dir={json.dumps(filtered['directory'])}",
        f"+sweep.drlr2.dlo_flow.path={json.dumps(str(flow))}",
        f"+sweep.drlr2.dlo_flow.sha256={digest(flow)}",
        "+sweep.drlr2.dlo_flow.count=128",
    }
    assert "sweep.dr_levels=[]" in fifo["command"]
    assert "sweep.drlr2.budget.value=100000000" in fifo["command"]
    assert "sweep.drlr2.evaluation_gate.episodes=512" in fifo["command"]
    assert "sweep.drlr2.evaluation_gate.success_threshold=0.95" in fifo["command"]
    smoke = run_dlo_supersample.build_comparison(
        trainer, reference, flow, output, smoke=True
    )
    assert [a["transition_cap"] for a in smoke["arms"]] == [1_012_480, 1_012_480]
    for smoke_flag, paired in ((False, plan), (True, smoke)):
        retry = run_dlo_supersample.build_comparison(
            trainer,
            reference,
            flow,
            output,
            smoke=smoke_flag,
            arm_mode="expert_similarity",
        )
        assert retry["selected_arm"] == "expert_similarity"
        assert retry["arms"] == [
            a for a in paired["arms"] if a["mode"] == "expert_similarity"
        ]
    rate_matched = run_dlo_supersample.build_comparison(
        trainer, reference, flow, output, rate_matched=True
    )
    assert rate_matched["random_patch_sha256"] == digest(
        run_dlo_supersample.RANDOM_PATCH
    )
    assert [(a["seed"], a["mode"]) for a in rate_matched["arms"]] == [
        (50, "fifo"),
        (50, "expert_similarity"),
        (50, "random_half"),
        (51, "expert_similarity"),
        (51, "random_half"),
        (51, "fifo"),
        (52, "random_half"),
        (52, "fifo"),
        (52, "expert_similarity"),
    ]
    for arm in rate_matched["arms"]:
        assert arm["rate_matched"]
        if arm["mode"] == "random_half":
            assert arm["admitted_per_vector_step"] == 128
            assert "+sweep.drlr2.dlo_random_admission_count=128" in arm["command"]
            assert not any("dlo_flow.path" in arg for arg in arm["command"])
    assert not output.exists()


@pytest.mark.parametrize(
    "mode, target", [("fifo", 256), ("expert_similarity", 128), ("random_half", 128)]
)
def test_smoke_checks_the_actual_post_warmup_admissions(tmp_path, mode, target):
    arm = {
        "seed": 6,
        "mode": mode,
        "transition_cap": 768,
        "warmup_transitions": 512,
        "warmup_vector_steps": 2,
        "num_envs": 256,
        "admitted_per_vector_step": target,
    }
    summary = tmp_path / "jobs/drlr2_rma_sparse_dr000_seed6/summary.json"
    payload = {
        "trained_transitions": 768,
        "gradient_updates": 4,
        "steady_state_transitions_per_second": 3_000,
        "evaluation_gate": {
            "accepted": False,
            "history": [
                {"phase": "progress", "transition_step": 768, "success_rate": 0}
            ],
        },
        "replay_admission": {
            "considered": 256,
            "admitted": target,
            "successful_considered": 0,
            "successful_admitted": 0,
        },
    }
    write_json(summary, payload)
    result = run_dlo_supersample.collect_admission_result(
        arm, tmp_path, 0, 60, 0.95, smoke=True
    )
    assert result["outcome"] == "smoke_passed"
    assert result["replay_admission"]["admission_shortfall"] == 0

    payload["replay_admission"]["admitted"] -= 1
    write_json(summary, payload)
    result = run_dlo_supersample.collect_admission_result(
        arm, tmp_path, 0, 60, 0.95, smoke=True
    )
    assert result["outcome"] == "invalid_summary"

    result = run_dlo_supersample.collect_admission_result(
        {**arm, "rate_matched": True}, tmp_path, 0, 60, 0.95, smoke=False
    )
    assert result["outcome"] == "invalid_summary"
