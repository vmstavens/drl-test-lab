"""Circular storage for the native DLO research trainer's uniform online replay."""

import jax
import jax.numpy as jnp
from brax.training.replay_buffers import UniformSamplingQueue
from flax import struct


@struct.dataclass
class CircularState:
    data: jax.Array
    oldest: jax.Array
    size: jax.Array
    key: jax.Array


def insert(state, rows):
    capacity = len(state.data)
    if len(rows) > capacity:
        raise ValueError("An insertion cannot exceed the circular replay capacity")
    positions = (state.oldest + state.size + jnp.arange(len(rows))) % capacity
    evicted = jnp.maximum(0, state.size + len(rows) - capacity)
    return state.replace(
        data=state.data.at[positions].set(
            rows, unique_indices=True, mode="promise_in_bounds"
        ),
        oldest=(state.oldest + evicted) % capacity,
        size=jnp.minimum(capacity, state.size + len(rows)),
    )


def sample(state, batch_size):
    key, sample_key = jax.random.split(state.key)
    logical = jax.random.randint(sample_key, (batch_size,), 0, state.size)
    positions = (state.oldest + logical) % len(state.data)
    return state.replace(key=key), jnp.take(state.data, positions, axis=0)


class CircularUniformQueue:
    """Use Brax transition packing and uniform draws in chronological order."""

    def __init__(self, queue):
        if type(queue) is not UniformSamplingQueue:
            raise TypeError("Circular storage requires Brax uniform one-step replay")
        self.queue = queue

    def init(self, key):
        base = self.queue.init(key)
        return CircularState(base.data, base.sample_position, base.insert_position, key)

    def insert_internal(self, state, transition):
        return insert(state, self.queue._flatten_fn(transition))

    def sample_internal(self, state):
        state, rows = sample(state, self.queue._sample_batch_size)
        return state, self.queue._unflatten_fn(rows)
