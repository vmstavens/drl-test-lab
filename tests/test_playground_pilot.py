import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from envs.playground_baseline import upstream_clip_keyword
from envs.playground_supermimic import PlaygroundReorientTask
from learning.baselines import continuation
from learning.baselines.validation import plateau_status, selection_score

ASSETS = Path(__file__).resolve().parents[1] / "data/assets/mujoco_menagerie"


@pytest.mark.skipif(
    not (ASSETS / "leap_hand/assets").is_dir(), reason="LEAP assets absent"
)
def test_aligned_task_matches_upstream_physics_observation_reward_and_goal():
    task = PlaygroundReorientTask(
        config_overrides={
            "impl": "jax",
            "menagerie_path": str(ASSETS),
            "episode_length": 3,
        }
    )
    key = jax.random.PRNGKey(19)
    state = jax.jit(task.reset)(key)
    native = jax.jit(task.upstream.reset)(key)
    adapted_step = jax.jit(task.step)
    native_step = jax.jit(task.upstream.step)
    for index in range(3):
        action = jp.linspace(-1, 1, 16) * (-1) ** index
        before = task.model_state(state)
        state = adapted_step(state, action)
        with upstream_clip_keyword():
            native = native_step(native, action)
        np.testing.assert_allclose(state.data.qpos, native.data.qpos, atol=1e-6)
        np.testing.assert_allclose(state.obs, native.obs["state"], atol=1e-6)
        np.testing.assert_allclose(state.reward, native.reward, atol=1e-6)
        np.testing.assert_allclose(state.data.mocap_quat, native.data.mocap_quat)
        np.testing.assert_allclose(
            state.info["executed_action"],
            (state.data.ctrl - before[45:61]) / 0.5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            task.model_action(before, action), state.info["executed_action"], atol=1e-6
        )
        model_state = task.model_state(state)
        assert model_state.shape == (228,)
        np.testing.assert_array_equal(
            task.model_observation(model_state, None, None), state.obs
        )
        np.testing.assert_array_equal(
            task.model_value_observation(model_state, None, None),
            native.obs["privileged_state"],
        )
        predicted = task.model_transition(model_state, before, action)
        np.testing.assert_allclose(predicted[45:61], state.data.ctrl)
        np.testing.assert_array_equal(predicted[141:157], native.obs["state"][41:57])
    assert bool(state.done)
    assert bool(state.info["terminated"]) == bool(native.done)


def test_plateau_requires_full_window_and_is_not_success():
    history = [
        dict(simulator_transitions=0, mean_success_events=0.0),
        dict(simulator_transitions=90, mean_success_events=0.0),
    ]
    assert not plateau_status(history, window_transitions=100, min_improvement=0.1)[
        "available"
    ]
    history.append(dict(simulator_transitions=100, mean_success_events=0.0))
    status = plateau_status(history, window_transitions=100, min_improvement=0.1)
    assert status["plateau"] and not status["solved_claim"]
    history.append(dict(simulator_transitions=110, mean_success_events=1.0))
    assert not plateau_status(history, window_transitions=100, min_improvement=0.1)[
        "plateau"
    ]


def test_selection_prefers_sustained_success_over_shaped_return():
    strong = dict(
        five_success_rate=0.5, mean_success_events=6, drop_rate=0.1, mean_return=10
    )
    weak = dict(
        five_success_rate=0.1, mean_success_events=2, drop_rate=0, mean_return=500
    )
    assert selection_score(strong) > selection_score(weak)


def test_continuation_preserves_lineage_and_rejects_changed_recipe(
    tmp_path, monkeypatch
):
    ppo = dict(num_timesteps=100, num_evals=2, learning_rate=0.0003)
    reference = dict(
        checkpoint_format="native_brax_ppo",
        packages={},
        environment_config={"timing": 0.05},
        ppo=ppo,
        continuation={"transitions_before_run": 100, "elapsed_seconds_before_run": 5},
    )
    (tmp_path / "reference_config.json").write_text(json.dumps(reference))
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps(dict(simulator_transitions=150, elapsed_seconds=10)) + "\n"
    )
    checkpoint = tmp_path / "checkpoints/000000000050"
    checkpoint.mkdir(parents=True)
    (checkpoint / "weights").write_bytes(b"test")
    monkeypatch.setattr(continuation.checkpoint, "load", lambda p: ("native", str(p)))
    config = dict(
        continuation={"run": str(tmp_path), "step": None},
        ppo={**ppo, "num_timesteps": 1000},
    )
    parameters, lineage = continuation.prepare_continuation(config, {"timing": 0.05})
    assert parameters[0] == "native"
    assert lineage["transitions_before_run"] == 150
    assert lineage["elapsed_seconds_before_run"] == 15
    assert not lineage["optimizer_restored"]
    config["ppo"]["learning_rate"] = 0.01
    with pytest.raises(ValueError, match="settings differ"):
        continuation.prepare_continuation(config, {"timing": 0.05})


def test_aligned_actor_and_critic_receive_exact_upstream_feature_widths():
    from types import SimpleNamespace

    from learning.supermimic.trainer import Trainer

    task = PlaygroundReorientTask.__new__(PlaygroundReorientTask)
    trainer = Trainer.__new__(Trainer)
    trainer.visual = False
    trainer.spec = {"append_previous_action": False}
    trainer.obs_scale = jp.ones(57)
    trainer.task = SimpleNamespace(
        base=task,
        model_observation=lambda state, goal, context: state[:, 100:157],
    )
    state = jp.arange(228.0)[None]
    goal, context = jp.zeros((1, 1)), jp.zeros((1, 1))
    previous = jp.ones((1, 16))
    np.testing.assert_array_equal(
        trainer.features(state, goal, context, previous), state[:, 100:157]
    )
    np.testing.assert_array_equal(
        trainer.value_features(state, goal, context, previous), state[:, 100:228]
    )


def test_aligned_quaternion_projection_has_finite_zero_input_gradient():
    task = PlaygroundReorientTask.__new__(PlaygroundReorientTask)
    state = jp.zeros(228)
    projected = task.model_project(state)
    np.testing.assert_array_equal(projected[19:23], [1, 0, 0, 0])
    np.testing.assert_array_equal(projected[61:65], [1, 0, 0, 0])
    assert np.isfinite(jax.jacrev(task.model_project)(state)).all()


def test_validation_reuses_trace_and_reads_current_parameters():
    from flax import struct

    from learning.baselines.validation import make_policy_evaluator

    @struct.dataclass
    class Data:
        position: jax.Array

        def where(self, mask, other):
            return Data(jp.where(mask, other.position, self.position))

    @struct.dataclass
    class State:
        data: Data
        obs: jax.Array
        reward: jax.Array
        done: jax.Array
        metrics: dict

    class Environment:
        dt = 0.05

        def reset(self, key):
            return State(
                Data(jp.zeros(3)),
                jp.zeros(1),
                jp.array(0.0),
                jp.array(False),
                {"reward/success": jp.array(0.0)},
            )

        def step(self, state, action):
            return state.replace(
                reward=action,
                done=jp.array(True),
                metrics={"reward/success": (action > 0).astype(jp.float32)},
            )

        def get_cube_position(self, data):
            return data.position

    traces = []

    def make_policy(params):
        traces.append(True)
        return lambda obs, key: (params, {})

    evaluate = make_policy_evaluator(Environment(), make_policy, episodes=2, horizon=3)
    first, _ = evaluate(jp.array(1.0), seed_start=2_000_000)
    second, rows = evaluate(jp.array(2.0), seed_start=2_000_000)
    assert len(traces) == 1
    assert first["mean_return"] == 1.0
    assert second["mean_return"] == 2.0
    assert second["mean_success_events"] == 1.0
    assert all(row["steps"] == 1 for row in rows)
