"""Contracts for the reusable, task-independent curriculum distribution."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs.curriculum_sampling import ShiftingGaussian


@pytest.mark.parametrize(
    "overrides",
    [
        {"lower": 2.0},
        {"std": 0.0},
        {"std": -1.0},
        {"std": float("nan")},
        {"upper": float("inf")},
        {"start_mean": -0.01},
        {"end_mean": 1.01},
        {"minimum_probability": -0.01},
        {"minimum_probability": 1.01},
        {"minimum_probability": float("nan")},
    ],
)
def test_invalid_curriculum_parameters_are_rejected(overrides):
    params = dict(lower=0.0, upper=1.0, start_mean=1.0, end_mean=0.0, std=0.1)
    with pytest.raises(ValueError):
        ShiftingGaussian(**(params | overrides))


def test_mean_moves_in_both_directions_and_clamps_progress():
    reverse = ShiftingGaussian(0.0, 10.0, 10.0, 0.0, 1.0)
    forward = ShiftingGaussian(0.0, 10.0, 0.0, 10.0, 1.0)
    progress = jnp.array([-1.0, 0.0, 0.25, 1.0, 2.0])
    np.testing.assert_allclose(reverse.mean(progress), [10, 10, 7.5, 0, 0])
    np.testing.assert_allclose(forward.mean(progress), [0, 0, 2.5, 10, 10])


def test_bounded_distribution_moves_without_boundary_point_masses():
    sampler = ShiftingGaussian(0.0, 1.0, 1.0, 0.0, 0.1)
    samples = [
        np.asarray(sampler.sample(jax.random.key(i), p, shape=(20000,)))
        for i, p in enumerate((0.0, 0.5, 1.0))
    ]
    for values in samples:
        assert np.all((0 <= values) & (values <= 1))
        assert np.count_nonzero((values == 0) | (values == 1)) < 10
    assert 0.91 < samples[0].mean() < 0.93
    assert 0.49 < samples[1].mean() < 0.51
    assert 0.07 < samples[2].mean() < 0.09


def test_jit_vmap_keys_and_shapes():
    sampler = ShiftingGaussian(0.0, 1.0, 0.8, 0.2, 0.12)
    keys = jax.random.split(jax.random.key(42), 4)
    progress = jnp.linspace(0, 1, 4)
    sample = jax.jit(jax.vmap(lambda key, p: sampler.sample(key, p, shape=(3,))))
    actual = sample(keys, progress)
    np.testing.assert_array_equal(actual, sample(keys, progress))
    assert actual.shape == (4, 3)
    assert np.all((actual >= 0) & (actual <= 1))
    assert not np.array_equal(actual[0], actual[1])


def test_optional_exact_minimum_mixture():
    sampler = ShiftingGaussian(0.0, 1.0, 0.8, 0.2, 0.1, minimum_probability=0.05)
    samples = np.asarray(
        jax.jit(lambda k: sampler.sample(k, 0.5, shape=(20000,)))(jax.random.key(12))
    )
    assert 0.04 < np.mean(samples == 0) < 0.06
    assert 0.46 < samples.mean() < 0.49
    assert np.all((samples >= 0) & (samples <= 1))
    always = ShiftingGaussian(0, 1, 0.5, 0.5, 0.1, minimum_probability=1.0)
    np.testing.assert_array_equal(always.sample(jax.random.key(3), 0.5, shape=(8,)), 0)
