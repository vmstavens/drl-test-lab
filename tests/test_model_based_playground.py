"""Pure world-model training must never fall back to simulator PPO updates."""

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jp
import numpy as np
import pytest
from brax.training.acme import running_statistics
from brax.training.agents.ppo import losses, networks
from brax.training.types import Transition
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from learning.baselines.supermimic import SuperMimic
from learning.supermimic.playground import ModelBasedLearner, validate_config


def configuration():
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
    ):
        config = OmegaConf.to_container(
            compose(config_name="train_supermimic_playground"), resolve=True
        )
    config["augmentation"].update(
        model_widths=[8, 8],
        replay_sequences=16,
        insert_sequences=4,
        window_steps=2,
        model_updates=1,
        model_batch_size=4,
        imagination_batch_size=4,
        horizon_steps=2,
    )
    config["model_based"].update(critic_epochs=1, critic_minibatches=2)
    return config


def test_pure_preset_and_imagined_updates_without_ppo(monkeypatch):
    config = configuration()
    validate_config(config)
    assert config["runtime"]["dry_run"]
    assert config["model_based"]["max_elapsed_seconds"] == 1800
    task = SimpleNamespace(
        action_size=16,
        model_spec={"version": 2, "state_scale": [1.0] * 228},
        model_transition=lambda predicted, state, action, goal_velocity: predicted,
        model_project=lambda state: state,
        noisy_observation=lambda state, key: {
            "state": state[:, 100:157],
            "privileged_state": state[:, 100:228],
        },
    )
    network = networks.make_ppo_networks(
        {"state": (57,), "privileged_state": (128,)},
        16,
        policy_hidden_layer_sizes=(8,),
        value_hidden_layer_sizes=(8,),
        policy_obs_key="state",
        value_obs_key="privileged_state",
        preprocess_observations_fn=running_statistics.normalize,
    )
    learner = ModelBasedLearner(config, task, network)
    params = losses.PPONetworkParams(
        network.policy_network.init(jax.random.key(1)),
        network.value_network.init(jax.random.key(2)),
    )
    state = learner.initialize(jax.random.key(3), params.policy)
    normalizer = running_statistics.init_state(
        {"state": jp.zeros(57), "privileged_state": jp.zeros(128)}
    )
    critic_opt = learner.critic_optimizer.init(params.value)
    encoded = jp.ones((4, 4, 228)) * 0.01
    data = Transition(
        observation={},
        next_observation={},
        action=jp.zeros((4, 4, 16)),
        reward=jp.ones((4, 4)),
        discount=jp.ones((4, 4)),
        extras={
            "state_extras": {
                "sm_before": encoded,
                "sm_after": encoded,
                "sm_terminal": jp.zeros((4, 4)),
                "sm_executed": jp.zeros((4, 4, 16)),
            }
        },
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Pure model-based training called PPO/hybrid update")

    monkeypatch.setattr(losses, "compute_ppo_loss", forbidden)
    monkeypatch.setattr(SuperMimic, "update", forbidden)
    state, fitting = jax.jit(learner.fit)(state, data, jax.random.key(4))
    assert int(state.fitted) == 8
    model_before = state.model
    updated_state, updated, _, metrics = jax.jit(learner.improve)(
        state, params, critic_opt, normalizer, jax.random.key(5)
    )
    assert int(updated_state.imagined) == 8
    assert float(metrics["actor_grad_norm"]) > 0
    for before, after in zip(
        jax.tree.leaves(model_before), jax.tree.leaves(updated_state.model), strict=True
    ):
        np.testing.assert_array_equal(before, after)
    for before, after in (
        (params.policy, updated.policy),
        (params.value, updated.value),
    ):
        assert any(
            not np.array_equal(a, b)
            for a, b in zip(
                jax.tree.leaves(before), jax.tree.leaves(after), strict=True
            )
        )
    assert all(
        np.isfinite(np.asarray(x)).all()
        for x in jax.tree.leaves((updated, fitting, metrics))
    )


def test_native_tuple_shapes_initialize_compilable_normalizer():
    from learning.supermimic.playground import observation_normalizer

    stats = observation_normalizer({"state": (57,), "privileged_state": 128})
    assert stats.mean["state"].shape == (57,)
    assert stats.mean["privileged_state"].shape == (128,)
    assert all(hasattr(x, "shape") for x in jax.tree.leaves(stats))
    output = jax.jit(running_statistics.normalize)(
        {"state": jp.zeros((4, 57)), "privileged_state": jp.zeros((4, 128))}, stats
    )
    assert output["state"].shape == (4, 57)


def test_old_model_contract_is_rejected():
    with pytest.raises(ValueError, match="version 2"):
        ModelBasedLearner(
            configuration(), SimpleNamespace(model_spec={"version": 1}), None
        )


def test_full_horizon_check_detects_late_drift_on_excluded_lanes():
    learner = ModelBasedLearner.__new__(ModelBasedLearner)
    learner.options = dict(horizon_steps=16, holdout_fraction=0.25)
    learner.scale = jp.ones(228)

    def drift(model, state, action, goal_velocity):
        del model, action, goal_velocity
        following = (
            state.at[:, 0].add(1).at[:, 1].add((state[:, 0] >= 4).astype(jp.float32))
        )
        return following, jp.zeros(len(state)), jp.full(len(state), -20.0)

    learner.predict = drift
    before = jp.zeros((8, 16, 228)).at[:, :, 0].set(jp.arange(16))
    after = before.at[:, :, 0].add(1)
    data = Transition(
        observation={},
        next_observation={},
        action=jp.zeros((8, 16, 16)),
        reward=jp.zeros((8, 16)),
        discount=jp.ones((8, 16)),
        extras={
            "state_extras": dict(
                sm_before=before, sm_after=after, sm_terminal=jp.zeros((8, 16))
            )
        },
    )
    evaluate = jax.jit(learner.validate_rollout)
    result = evaluate({}, data)
    assert float(result["rollout_step_4_physics_rmse"]) == 0
    assert float(result["rollout_step_16_physics_rmse"]) > 1
    # Labels on fitting lanes cannot affect held-out rollout qualification.
    changed = data._replace(
        extras={
            "state_extras": {
                **data.extras["state_extras"],
                "sm_after": after.at[:6].set(10000),
            }
        }
    )
    repeated = evaluate({}, changed)
    for key in result:
        np.testing.assert_array_equal(result[key], repeated[key])
