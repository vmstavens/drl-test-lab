"""Check DLO imagination contracts without modifying the training gate."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from learning.supermimic.dlo import (
    DloDynamics,
    DloSuperMimic,
    imagined_value,
    targets,
    window_indices,
)
from tools.run_dlo_supermimic import paired_results


def test_rolling_replay_windows_preserve_heldout_lanes_after_wrap():
    lanes, offset, holdout = 8, 3, 2
    key = jax.random.key(42)
    for validation in (False, True):
        indices = np.asarray(
            window_indices(key, 99, offset, lanes, holdout, 20, 4, validation)
        )
        assert indices.min() >= 0 and indices.max() < 99
        np.testing.assert_array_equal(np.diff(indices, axis=0), lanes)
        assert np.all(((offset + indices) % lanes >= lanes - holdout) == validation)


def test_reset_successors_never_train_model_dynamics_or_join_episodes():
    batch = SimpleNamespace(
        discount=jnp.asarray([[1, 0, 0], [0, 1, 1], [1, 1, 1]]),
        reward=jnp.asarray(
            [[-0.01, 99.99, -0.01], [-0.01, -0.01, -0.01], [-0.01, -0.01, -0.01]]
        ),
        extras={"truncation": jnp.asarray([[0, 0, 1], [0, 0, 0], [0, 0, 0]])},
    )
    event, state, outcome = targets(batch)
    np.testing.assert_array_equal(event, [[0, 1, 2], [2, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(state, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(outcome, [[1, 1, 0], [1, 0, 0], [0, 0, 0]])


def test_learned_step_preserves_factors_and_sets_executed_history():
    model = DloDynamics(3)
    observation = jnp.arange(12.0).reshape(2, 6)
    action = jnp.asarray([[0.1, -0.2], [-0.3, 0.4]])
    params = model.init(jax.random.key(0), observation, action)
    following, logits = model.apply(params, observation, action)
    np.testing.assert_array_equal(following[:, 3:5], action)
    np.testing.assert_array_equal(following[:, 5:], observation[:, 5:])
    assert logits.shape == (2, 3)


def test_actor_gradient_backpropagates_through_multiple_model_steps():
    class LinearDynamics:
        def apply(self, params, observation, action):
            return jnp.concatenate(
                (observation[:, :1] + action, action), axis=-1
            ), jnp.broadcast_to(jnp.asarray([100.0, -100.0, -100.0]), (len(action), 3))

    def objective(weight):
        return imagined_value(
            LinearDynamics(),
            None,
            jnp.asarray([[1.0, 0.0]]),
            lambda obs: obs[:, :1] * weight,
            lambda obs: obs[:, 0],
            jnp.zeros(1),
            jnp.ones(1),
            4,
            0.99,
        )[0]

    weight = 0.2
    np.testing.assert_allclose(
        jax.grad(objective)(weight), 0.99**4 * 4 * (1 + weight) ** 3, rtol=2e-6
    )


def test_time_comparison_requires_qualified_imagination_and_two_acceptances():
    rows = [
        {
            "seed": 76,
            "mode": "native",
            "outcome": "passed_gate",
            "wall_seconds_to_gate": 100,
        },
        {"seed": 76, "mode": "q_only", "outcome": "missed_gate_at_cap"},
        {
            "seed": 76,
            "mode": "imagined",
            "outcome": "passed_gate",
            "wall_seconds_to_gate": 50,
        },
    ]
    assert all(
        value["comparison_seconds_saved"] is None for value in paired_results(rows)
    )
    rows[2]["qualified_imagination_used"] = True
    native, q_only = paired_results(rows)
    assert (
        native["comparison_seconds_saved"]
        == native["comparison_reduction_percent"]
        == 50
    )
    assert q_only["comparison_seconds_saved"] is None


def test_sensitivity_probe_uses_deployed_action_and_excludes_terminal_lanes():
    @struct.dataclass
    class Physics:
        obs: object
        done: object

    class Environment:
        def step(self, physics, action):
            return physics.replace(
                obs=physics.obs + action, done=jnp.asarray([0, 0, 1])
            )

    class Dynamics:
        def apply(self, params, observation, action):
            following = jnp.concatenate((observation[:, :1] + action, action), axis=-1)
            return following, None

    trainer = SimpleNamespace(
        action_size=1, _policy_mode=lambda *args: (jnp.zeros((3, 1)), None)
    )
    research = DloSuperMimic.__new__(DloSuperMimic)
    research.trainer = trainer
    research.environment = Environment()
    research.observe = lambda physics, action: jnp.concatenate(
        (physics.obs, action), axis=-1
    )
    research.model = Dynamics()
    research.options = {"holdout_lanes": 2}
    research.width = 1
    research.lanes = 3
    state = SimpleNamespace(
        env_state=Physics(jnp.zeros((3, 1)), jnp.zeros(3)),
        normalizer_state=SimpleNamespace(mean=jnp.zeros(1), std=jnp.ones(1)),
        policy_params=None,
        last_executed_action=jnp.zeros((3, 1)),
        episode_length=jnp.asarray([0, 1, 2]),
        dlo_supermimic_state=SimpleNamespace(model=None),
    )
    cosine, count = research._probe(state, jax.random.key(12))
    assert int(count) == 1
    np.testing.assert_allclose(float(cosine), 1.0, rtol=1e-6)
