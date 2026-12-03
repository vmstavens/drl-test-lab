"""Geometry, noise, critic targets and rejection gates for the clean surrogate."""

from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest

from envs.playground_model_v2 import CleanReorientModel
from learning.supermimic.playground import (
    critic_regression_loss,
    qualification_passes,
    stability_violations,
)


@pytest.fixture(scope="module")
def task():
    if not Path("data/assets/mujoco_menagerie/leap_hand/assets").is_dir():
        pytest.skip("LEAP assets absent")
    return CleanReorientModel(config_overrides={"impl": "jax"})


def sensor(model, data, name):
    entry = model.sensor(name)
    start, size = int(entry.adr[0]), int(entry.dim[0])
    return data.sensordata[start : start + size]


def test_geometry_and_clean_observation_match_mujoco(task):
    model = task.upstream.mj_model
    data = mujoco.MjData(model)
    rng = np.random.default_rng(4)
    for _ in range(3):
        data.qpos[:16] = rng.uniform(np.asarray(task._lowers), np.asarray(task._uppers))
        data.qpos[16:19] = [0.1, 0.02, 0.05]
        quat = rng.normal(size=4)
        data.qpos[19:23] = quat / np.linalg.norm(quat)
        data.qvel[:] = rng.normal(size=22) * 0.1
        data.mocap_quat[0] = [1, 0, 0, 0]
        mujoco.mj_forward(model, data)
        palm, fingertips = task.geometry(jp.asarray(data.qpos))
        np.testing.assert_allclose(
            palm, sensor(model, data, "palm_position"), atol=1e-6
        )
        np.testing.assert_allclose(
            fingertips,
            np.concatenate(
                [
                    sensor(model, data, name + "_position")
                    for name in ("th_tip", "if_tip", "mf_tip", "rf_tip")
                ]
            ),
            atol=1e-6,
        )
        state = (
            jp.zeros(228).at[:23].set(data.qpos).at[23:45].set(data.qvel).at[61].set(1)
        )
        following = task.model_transition(state, state, jp.zeros(16))
        np.testing.assert_allclose(
            following[100:116] - following[45:61], following[116:132], atol=1e-7
        )
        np.testing.assert_allclose(
            following[132:135],
            sensor(model, data, "palm_position") - sensor(model, data, "cube_position"),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            following[210:213], sensor(model, data, "cube_linvel"), atol=1e-6
        )
        np.testing.assert_allclose(
            following[213:216], sensor(model, data, "cube_angvel"), atol=1e-6
        )
        np.testing.assert_array_equal(following[216:], 0)


def test_noise_is_external_and_preserves_sensor_identities(task):
    state = jp.zeros(228).at[19].set(1).at[61].set(1)
    state = task.model_transition(state, state, jp.zeros(16))
    states = jp.broadcast_to(state, (8192, 228))
    obs = jax.jit(task.noisy_observation)(states, jax.random.PRNGKey(6))
    np.testing.assert_allclose(
        obs["state"][:, :16] - states[:, 45:61], obs["state"][:, 16:32], atol=1e-7
    )
    np.testing.assert_array_equal(obs["privileged_state"][:, :57], obs["state"])
    np.testing.assert_array_equal(obs["privileged_state"][:, 57:], states[:, 157:])
    noise = np.asarray(obs["state"][:, :16] - states[:, 100:116])
    assert abs(noise.mean()) < 0.001
    assert abs(noise.var() - 0.05**2 / 3) < 0.00005
    rows = obs["state"][:, 35:41].reshape(-1, 2, 3)
    np.testing.assert_allclose(jp.sum(rows**2, axis=-1), 1, atol=2e-6)
    np.testing.assert_allclose(jp.sum(rows[:, 0] * rows[:, 1], axis=-1), 0, atol=2e-6)
    assert task.model_spec["version"] == 2


def test_unweighted_critic_targets_and_full_horizon_gates():
    targets = jp.array([1.0, 10.0])
    assert float(critic_regression_loss(jp.zeros(2), targets)) == 50.5
    np.testing.assert_array_equal(
        jax.grad(lambda t: critic_regression_loss(jp.zeros(2), t))(targets), 0
    )
    limits = dict(
        physics_rmse=0.25,
        observation_rmse=0.25,
        reward_rmse=2.0,
        terminal_bce=0.2,
        state_abs_max=100.0,
    )
    metrics = {"rollout_" + k: v / 2 for k, v in limits.items()}
    assert qualification_passes(metrics, limits)
    metrics["rollout_physics_rmse"] = 0.3
    assert not qualification_passes(metrics, limits)
    assert stability_violations(dict(value_abs_max=1e8), dict(value_abs_max=10027.5))
    assert stability_violations(
        dict(value_abs_max=float("nan")), dict(value_abs_max=10027.5)
    )
    assert not stability_violations(
        dict(value_abs_max=10.0), dict(value_abs_max=10027.5)
    )
