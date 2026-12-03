"""Contracts for adding model gradients without replacing baseline PPO."""

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jp
import numpy as np
import pytest
from brax.training.acme import running_statistics
from brax.training.agents.ppo import losses, networks
from brax.training.agents.ppo import train as upstream
from brax.training.types import Transition
from hydra import compose, initialize_config_dir

from learning.baselines.supermimic import SuperMimic, validate_options
from learning.baselines.vendor import brax_ppo_train


def config():
    from omegaconf import OmegaConf

    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
    ):
        return OmegaConf.to_container(
            compose(config_name="train_playground_ppo_supermimic"), resolve=True
        )


def test_preset_retains_ppo_baseline_and_rejects_mixed_holdout_lanes():
    c = config()
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
    ):
        baseline = compose(config_name="train_playground_ppo_pilot")
    assert c["ppo"] == dict(baseline.ppo)
    assert c["runtime"]["dry_run"]
    validate_options(c)
    c["ppo"]["num_envs"] //= 2
    with pytest.raises(ValueError, match="one unroll"):
        validate_options(c)


def test_brax_ppo_minibatch_and_sgd_are_unmodified():
    def functions(module):
        return {
            n.name: ast.dump(n, include_attributes=False)
            for n in ast.walk(ast.parse(inspect.getsource(module)))
            if isinstance(n, ast.FunctionDef)
        }

    original, extended = functions(upstream), functions(brax_ppo_train)
    for name in ("minibatch_step", "sgd_step", "_maybe_wrap_env", "_remove_pixels"):
        assert original[name] == extended[name]


def fixture():
    c = config()
    c["augmentation"].update(
        model_widths=[8, 8],
        replay_sequences=8,
        insert_sequences=2,
        window_steps=2,
        model_updates=1,
        model_batch_size=2,
        imagination_batch_size=2,
        horizon_steps=2,
        warmup_transitions=1,
    )
    # Identity projection isolates optimizer and masking contracts from physics.
    task = SimpleNamespace(
        action_size=16,
        model_spec={"state_scale": [1.0] * 228},
        model_transition=lambda predicted, state, command: predicted,
        model_project=lambda state: state,
    )
    extension = SuperMimic(c, task)
    network = networks.make_ppo_networks(
        {"state": (57,), "privileged_state": (128,)},
        16,
        policy_hidden_layer_sizes=(8,),
        value_hidden_layer_sizes=(8,),
        policy_obs_key="state",
        value_obs_key="privileged_state",
    )
    params = losses.PPONetworkParams(
        network.policy_network.init(jax.random.key(1)),
        network.value_network.init(jax.random.key(2)),
    )
    state = extension.initialize(jax.random.key(3), params.policy)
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
    return extension, network, params, state, data


def test_model_holdout_is_disjoint_and_window_stops_at_reset():
    extension, _, _, _, data = fixture()
    extras = data.extras["state_extras"]
    lanes = jp.broadcast_to(jp.arange(4)[:, None, None], (4, 4, 228)).astype(jp.float32)
    data = data._replace(extras={"state_extras": {**extras, "sm_before": lanes}})
    training = extension.windows(data, jax.random.key(4), 100)
    heldout = extension.windows(data, jax.random.key(5), 100, holdout=True)
    assert np.max(training["state"]) < np.min(heldout["state"])
    state = extension.initialize(jax.random.key(3), {})
    batch = extension.windows(data, jax.random.key(6), 2)
    batch["done"] = batch["done"].at[:, 0].set(1)
    before = extension.model_loss(state.model, batch)[0]
    batch["next_state"] = batch["next_state"].at[:, 1].set(1e4)
    batch["reward"] = batch["reward"].at[:, 1].set(1e4)
    after = extension.model_loss(state.model, batch)[0]
    np.testing.assert_allclose(before, after)


def test_auxiliary_update_warmup_counters_finite_gradients_and_frozen_critic():
    extension, network, params, state, data = fixture()
    normalizer = running_statistics.init_state(
        {"state": jp.zeros(57), "privileged_state": jp.zeros(128)}
    )
    update = jax.jit(
        lambda state, params, step: extension.update(
            state, params, normalizer, data, jax.random.key(7), network, step
        )
    )
    warm, state, metrics = update(state, params, jp.array(0))
    for a, b in zip(jax.tree.leaves(warm), jax.tree.leaves(params), strict=True):
        np.testing.assert_array_equal(a, b)
    assert int(state.fitted) == 4 and int(state.imagined) == 0
    updated, state, metrics = update(state, params, jp.array(16))
    assert int(state.imagined) == 4 and int(state.fitted) == 8
    assert float(metrics["supermimic/actor_grad_norm"]) > 0
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(metrics))
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(
            jax.tree.leaves(updated.policy), jax.tree.leaves(params.policy), strict=True
        )
    )
    for a, b in zip(
        jax.tree.leaves(updated.value), jax.tree.leaves(params.value), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_disabled_extension_matches_upstream_training_numerically():
    from brax import envs

    from learning.baselines.brax_compat import brax_device_placement

    class TinyBatchedEnvironment:
        action_size = 1

        def reset(self, keys):
            n = keys.shape[0]
            return envs.State(
                pipeline_state=None,
                obs={"state": jp.ones((n, 2))},
                reward=jp.zeros(n),
                done=jp.zeros(n),
                metrics={"reward": jp.zeros(n)},
                info={
                    "steps": jp.zeros(n),
                    "truncation": jp.zeros(n),
                    "episode_done": jp.zeros(n),
                    "episode_metrics": {"reward": jp.zeros(n)},
                },
            )

        def step(self, state, action):
            reward = -jp.sum(action**2, axis=-1)
            return state.replace(
                obs={"state": state.obs["state"] + action},
                reward=reward,
                metrics={"reward": reward},
                info={
                    **state.info,
                    "steps": state.info["steps"] + 1,
                    "episode_metrics": {"reward": reward},
                },
            )

    outputs = []
    for module in (upstream, brax_ppo_train):
        with brax_device_placement(module):
            _, params, _ = module.train(
                environment=TinyBatchedEnvironment(),
                wrap_env=False,
                num_timesteps=8,
                num_envs=2,
                num_eval_envs=2,
                episode_length=2,
                num_evals=2,
                unroll_length=2,
                batch_size=2,
                num_minibatches=1,
                num_updates_per_batch=1,
                normalize_observations=True,
                seed=7,
                max_devices_per_host=1,
            )
        outputs.append(params)
    for expected, actual in zip(
        jax.tree.leaves(outputs[0]), jax.tree.leaves(outputs[1]), strict=True
    ):
        np.testing.assert_array_equal(expected, actual)


def test_imagined_observation_bounds_zero_variance_channels():
    extension, _, _, _, _ = fixture()
    normalizer = running_statistics.init_state(
        {"state": jp.zeros(57), "privileged_state": jp.zeros(128)}
    )
    normalizer = normalizer.replace(std=jax.tree.map(jp.zeros_like, normalizer.std))
    obs = extension.imagined_observation(jp.ones((2, 228)) * 1e6, normalizer)
    for x in obs.values():
        np.testing.assert_array_equal(x, jp.zeros_like(x))


@pytest.mark.skipif(
    not (
        Path(__file__).resolve().parents[1]
        / "data/assets/mujoco_menagerie/leap_hand/assets"
    ).is_dir(),
    reason="LEAP assets absent",
)
@pytest.mark.parametrize("clean", [False, True])
def test_model_data_wrapper_preserves_upstream_physics_and_observations(clean):
    from envs.playground_baseline import (
        load_reference_environment,
        upstream_clip_keyword,
    )
    from envs.playground_model_data import ModelDataWrapper
    from envs.playground_model_v2 import CleanModelDataWrapper

    native, _ = load_reference_environment(
        dict(
            name="LeapCubeReorient",
            impl="jax",
            menagerie_path="data/assets/mujoco_menagerie",
        )
    )
    wrapped = (CleanModelDataWrapper if clean else ModelDataWrapper)(native)
    key = jax.random.PRNGKey(17)
    original = jax.jit(native.reset)(key)
    state = jax.jit(wrapped.reset)(key)
    before = wrapped.encode(state)
    action = jp.linspace(-1, 1, 16)
    with upstream_clip_keyword():
        expected = jax.jit(native.step)(original, action)
        actual = jax.jit(wrapped.step)(state, action)
    for name in ("state", "privileged_state"):
        np.testing.assert_array_equal(actual.obs[name], expected.obs[name])
    np.testing.assert_allclose(actual.data.qpos, expected.data.qpos, atol=1e-6)
    np.testing.assert_array_equal(actual.reward, expected.reward)
    np.testing.assert_array_equal(actual.done, expected.done)
    np.testing.assert_array_equal(actual.info["sm_before"], before)
    np.testing.assert_array_equal(actual.info["sm_after"], wrapped.encode(expected))
    np.testing.assert_allclose(
        actual.info["sm_executed"], (expected.data.ctrl - original.data.ctrl) / 0.5
    )


def test_restore_model_auxiliary_optimizers_and_counters_with_fresh_replay(tmp_path):
    continuation_config = config()
    continuation_config["continuation"]["run"] = str(tmp_path)
    validate_options(continuation_config)
    extension, _, params, state, _ = fixture()
    state = state.replace(imagined=jp.array(17), fitted=jp.array(29))
    extension.save(tmp_path / "checkpoints", 16, state)
    reference = dict(
        augmentation=extension.options,
        augmentation_model_spec=extension.task.model_spec,
    )
    (tmp_path / "reference_config.json").write_text(json.dumps(reference))
    lineage = dict(
        source_run=str(tmp_path), checkpoint=str(tmp_path / "checkpoints/000000000016")
    )
    extension.prepare_restore(lineage)
    restored = extension.initialize(jax.random.key(987), params.policy)
    for a, b in zip(
        jax.tree.leaves(extension.snapshot(state)),
        jax.tree.leaves(extension.snapshot(restored)),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    assert int(restored.size) == 0
    assert lineage["world_model_restored"] and not lineage["replay_restored"]
    reference["augmentation_model_spec"] = {"incompatible": True}
    (tmp_path / "reference_config.json").write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="world-model contract"):
        extension.prepare_restore(lineage)
    reference["augmentation"] = None
    (tmp_path / "reference_config.json").write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="augmentation settings"):
        extension.prepare_restore(lineage)


def test_warp_cleanup_synchronizes_before_releasing_graphs(monkeypatch):
    from mujoco.mjx.third_party.warp._src.jax import ffi

    from learning.baselines import brax_compat

    calls = []
    monkeypatch.setattr(
        brax_compat.jax, "effects_barrier", lambda: calls.append("sync")
    )
    monkeypatch.setattr(
        ffi, "clear_jax_callable_graph_cache", lambda: calls.append("clear")
    )
    brax_compat.release_warp_graphs()
    assert calls == ["sync", "clear"]
