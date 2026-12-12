"""Bernstein rest shape and the actual episode spring references must agree."""

import jax
import jax.numpy as jp
import numpy as np
import pytest
from mujoco import mjx

from envs.grasped_end_dlo.dlo import (
    apply_bernstein_pre_curvature,
    bernstein_curvature,
    cable_ball_joint_qpos_adrs,
    cable_segment_lengths,
)
from envs.grasped_end_dlo.insert.config import default_config
from envs.grasped_end_dlo.insert.model import build_model
from envs.grasped_end_dlo.insert.task import GraspedEndDloInsert


def test_basis_and_rest_rotations_match_source_convention():
    coordinates = jp.array([0.0, 0.5, 1.0])
    curve = bernstein_curvature(jp.array([2.0, 4.0, -1.0, 3.0]), coordinates)
    np.testing.assert_allclose(curve, [[0, 0], [2.25, 0.75], [0, 0]])
    native = build_model()
    model = mjx.put_model(native, impl="jax")
    addresses = cable_ball_joint_qpos_adrs(native)
    lengths = cable_segment_lengths(native)
    original = jp.asarray(native.qpos0)
    coefficients = jp.array([2.0, 4.0, -1.0, 3.0])
    updated, qpos = jax.jit(apply_bernstein_pre_curvature)(
        model,
        original,
        coefficients,
        cable_joint_qpos_adrs=addresses,
        segment_lengths=lengths,
    )
    indices = addresses[:, None] + jp.arange(4)
    quats = np.asarray(qpos[indices])
    np.testing.assert_allclose(updated.qpos_spring[indices], quats, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(quats, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(quats[:, 2], 0, atol=1e-7)
    assert not np.allclose(quats, np.asarray(original[indices]))
    _, straight = apply_bernstein_pre_curvature(
        model,
        original,
        jp.zeros(4),
        cable_joint_qpos_adrs=addresses,
        segment_lengths=lengths,
    )
    np.testing.assert_allclose(
        straight[indices], np.tile([1, 0, 0, 0], (len(addresses), 1))
    )


def test_default_reset_samples_coefficients_and_keeps_per_episode_rest_model():
    config = default_config()
    assert config.initial_curvature_randomization
    assert config.curvature_mode == "bernstein_v1"
    config.impl = "jax"
    env = GraspedEndDloInsert(config)
    state = env.reset(jax.random.PRNGKey(23))
    repeated = env.reset(jax.random.PRNGKey(23))
    coefficients = np.asarray(state.info["curvature_bernstein_coefficients"])
    assert coefficients.shape == (4,)
    assert np.all(np.abs(coefficients) <= config.curvature_bernstein_limit_per_m)
    np.testing.assert_array_equal(
        coefficients, repeated.info["curvature_bernstein_coefficients"]
    )
    indices = env._cable_joint_qpos_adrs[:, None] + jp.arange(4)
    np.testing.assert_allclose(
        state.data.qpos[indices],
        state.info["mjx_model"].qpos_spring[indices],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("curvature_mode", "invalid"),
        ("curvature_bernstein_limit_per_m", 0.0),
        ("curvature_bernstein_limit_per_m", float("nan")),
        ("curvature_update_ref", False),
    ],
)
def test_invalid_bernstein_config_rejected(field, value):
    config = default_config()
    config.impl = "jax"
    config[field] = value
    with pytest.raises(ValueError):
        GraspedEndDloInsert(config)
