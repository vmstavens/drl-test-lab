"""Check DLO replay ordering and checkpoint compatibility across wraparound."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from brax.training.replay_buffers import UniformSamplingQueue
from flax import serialization

from learning.reinforcement.dlo_circular_replay import CircularUniformQueue


def test_circular_replay_matches_native_rows_and_rng_across_wrap_and_recovery():
    capacity = 11
    native = UniformSamplingQueue(capacity, {"observation": jnp.zeros(2)}, 5)
    circular = CircularUniformQueue(native)
    key = jax.random.PRNGKey(42)
    original, candidate = native.init(key), circular.init(key)
    append_native = jax.jit(native.insert_internal)
    append_candidate = jax.jit(circular.insert_internal)
    draw_native = jax.jit(native.sample_internal)
    draw_candidate = jax.jit(circular.sample_internal)

    offset = 0
    for count in (3, 5, 6, 1, 0, 11, 4):
        value = jnp.arange(2 * count, dtype=jnp.float32).reshape(count, 2) + offset
        offset += 2 * count
        transitions = {"observation": value}
        original = append_native(original, transitions)
        candidate = append_candidate(candidate, transitions)
        positions = (int(candidate.oldest) + np.arange(int(candidate.size))) % capacity
        np.testing.assert_array_equal(
            np.asarray(candidate.data)[positions],
            original.data[: original.insert_position],
        )
        payload = serialization.to_bytes(candidate)
        candidate = serialization.from_bytes(circular.init(key), payload)
        for _ in range(2):
            original, expected = draw_native(original)
            candidate, actual = draw_candidate(candidate)
            jax.tree.map(np.testing.assert_array_equal, actual, expected)
            np.testing.assert_array_equal(candidate.key, original.key)


def test_replay_checkpoints_require_the_same_layout():
    queue = UniformSamplingQueue(11, jnp.float32(0), 5)
    circular = CircularUniformQueue(queue)
    key = jax.random.PRNGKey(42)
    legacy, candidate = queue.init(key), circular.init(key)
    with pytest.raises(ValueError):
        serialization.from_bytes(candidate, serialization.to_bytes(legacy))
    with pytest.raises(ValueError):
        serialization.from_bytes(legacy, serialization.to_bytes(candidate))
