"""Contract checks for the factorial critic experiment."""

import copy

import jax
import jax.numpy as jp
import numpy as np
import pytest

from learning.reinforcement.critic_ablation import MlpHeads, categorical_target
from learning.reinforcement.drlr2 import Trainer, TwinQ
from learning.reinforcement.task import Task
from tests.test_research_learning import small_config


def test_categorical_projection_uses_lower_mean_and_handles_terminal_and_entropy():
    support = jp.array([-1.0, 0.0, 1.0])
    logits = jp.array(
        [
            [[0.0, 0.0, 20.0], [20.0, 0.0, 0.0]],
            [[0.0, 0.0, 20.0], [20.0, 0.0, 0.0]],
            [[0.0, 0.0, 20.0], [20.0, 0.0, 0.0]],
        ]
    )
    result = categorical_target(
        logits,
        jp.array([0.0, 0.5, 0.0]),
        jp.array([1.0, 0.0, 1.0]),
        jp.array([0.0, 99.0, -0.5]),
        support,
        -1.0,
        1.0,
    )
    np.testing.assert_allclose(result[0], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(result[1], [0, 0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(result[2], [0.5, 0.5, 0], atol=1e-6)
    np.testing.assert_allclose(np.sum(result, axis=-1), 1.0, atol=1e-6)


def test_categorical_mlp_retains_the_scalar_baseline_hidden_layers():
    observation = jp.zeros((2, 4))
    action = jp.zeros((2, 2))
    key = jax.random.PRNGKey(42)
    scalar = TwinQ((8, 6), True).init(key, observation, action)["params"]
    categorical = MlpHeads((8, 6), True, 7).init(
        key, jp.concatenate((observation, action), axis=-1), False
    )["params"]
    for critic in range(2):
        for layer in range(2):
            for kind in ("dense", "norm"):
                name = f"q{critic}_{kind}{layer}"
                for left, right in zip(
                    jax.tree.leaves(scalar[name]),
                    jax.tree.leaves(categorical[name]),
                    strict=True,
                ):
                    np.testing.assert_array_equal(left, right)


def test_residual_categorical_arm_matches_recorded_flash_critic():
    def reference(raw, past, previous, factors, key):
        return jp.full((len(raw), 2), 0.6)

    base = small_config()
    base["rl"].update(critic_bins=7, critic_residual_width=8, critic_residual_blocks=1)
    recorded = copy.deepcopy(base)
    recorded["rl"]["flash_critic"] = {"width": 8, "blocks": 1, "bins": 7}
    ablation = copy.deepcopy(base)
    ablation["rl"].update(critic_backbone="residual", critic_value="categorical")
    tasks = [Task(config, domain_level=0.5) for config in (recorded, ablation)]
    try:
        trainers = [
            Trainer(config, task, reference, center=np.zeros(4), scale=np.ones(4))
            for config, task in zip((recorded, ablation), tasks, strict=True)
        ]
        states = [trainer._step(trainer.initialize())[0] for trainer in trainers]
        results = []
        for trainer, state in zip(trainers, states, strict=True):
            replay = jax.tree.map(lambda array: array[:2], state.replay)
            results.append(trainer.train_chunk(state, replay, 1))
        for left, right in zip(
            jax.tree.leaves(results[0]), jax.tree.leaves(results[1]), strict=True
        ):
            np.testing.assert_allclose(left, right, atol=1e-5)
    finally:
        for task in tasks:
            task.close()


@pytest.mark.parametrize(
    "backbone,value", [("mlp", "scalar"), ("residual", "categorical")]
)
def test_recorded_critic_and_ablation_cannot_be_enabled_together(backbone, value):
    config = small_config()
    config["rl"].update(
        flash_critic={"width": 8, "blocks": 1, "bins": 7},
        critic_backbone=backbone,
        critic_value=value,
    )
    task = Task(config, domain_level=0.5)
    try:
        with pytest.raises(ValueError, match="either flash_critic"):
            Trainer(config, task, None, center=np.zeros(4), scale=np.ones(4))
    finally:
        task.close()


@pytest.mark.parametrize(
    "backbone,value",
    [
        ("mlp", "scalar"),
        ("mlp", "categorical"),
        ("residual", "scalar"),
        ("residual", "categorical"),
    ],
)
def test_critic_arms_train_and_restore_deterministically(backbone, value, tmp_path):
    from learning.reinforcement.crash_recovery import load_recovery, save_recovery

    config = small_config()
    config["rl"].update(
        critic_backbone=backbone,
        critic_value=value,
        critic_bins=7,
        critic_residual_width=8,
        critic_residual_blocks=1,
    )
    task = Task(config, domain_level=0.5)
    try:

        def reference(raw, past, previous, factors, key):
            return jp.full((len(raw), 2), 0.6)

        trainer = Trainer(config, task, reference, center=np.zeros(4), scale=np.ones(4))
        state, _ = trainer._step(trainer.initialize())
        replay = jax.tree.map(lambda array: array[:2], state.replay)
        warmup_actor = state.policy_params
        state, _ = trainer.train_chunk(state, replay, 1)
        for before, after in zip(
            jax.tree.leaves(warmup_actor),
            jax.tree.leaves(state.policy_params),
            strict=True,
        ):
            np.testing.assert_array_equal(before, after)
        original = state.policy_params
        path = tmp_path / "recovery.zip"
        save_recovery(path, state, {"next_evaluation": 20}, config)
        incompatible = copy.deepcopy(config)
        incompatible["rl"]["critic_value"] = (
            "scalar" if value == "categorical" else "categorical"
        )
        with pytest.raises(ValueError, match="configuration differs"):
            load_recovery(path, trainer.initialize(), incompatible)
        expected, metrics = trainer.train_chunk(state, replay, 1)
        restored, _ = load_recovery(path, trainer.initialize(), config)
        actual, _ = trainer.train_chunk(restored, replay, 1)
        trainer.rl["training_execution"] = "split"
        split, _ = trainer.train_chunk(state, replay, 1)
        assert int(expected.updates) > int(state.updates)
        assert np.isfinite(np.asarray(metrics["critic_loss"]))
        for left, right in zip(
            jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
        ):
            np.testing.assert_allclose(left, right, atol=1e-6)
        for left, right in zip(
            jax.tree.leaves(expected), jax.tree.leaves(split), strict=True
        ):
            np.testing.assert_allclose(left, right, atol=1e-5)
        assert any(
            not np.array_equal(a, b)
            for a, b in zip(
                jax.tree.leaves(original),
                jax.tree.leaves(expected.policy_params),
                strict=True,
            )
        )
    finally:
        task.close()
