"""Keep DLO scorer observations and masked insertion aligned with native replay."""

import jax
import jax.numpy as jnp
from mujoco_playground._src.wrapper import Wrapper

_PRESERVED_INFO = "AutoResetWrapper_preserve_info"
_PRE_RESET_OBSERVATION = "supersample_pre_reset_observation"


class PreResetObservation(Wrapper):
    """Record the physical successor before the outer auto-reset replaces obs."""

    def __init__(self, environment, observable_dim):
        super().__init__(environment)
        self.observable_dim = observable_dim

    def reset(self, rng):
        return self._record(self.env.reset(rng))

    def step(self, state, action):
        return self._record(self.env.step(state, action))

    def _record(self, state):
        preserved = state.info.get(_PRESERVED_INFO, {})
        return state.replace(
            info={
                **state.info,
                _PRESERVED_INFO: {
                    **preserved,
                    _PRE_RESET_OBSERVATION: state.obs[..., : self.observable_dim],
                },
            }
        )


def pre_reset_observation(state):
    return state.info[_PRESERVED_INFO][_PRE_RESET_OBSERVATION]


def insert_masked(queue, state, transition, mask):
    """Insert the selected rows in order with Brax FIFO eviction semantics."""
    data = state.data
    capacity = len(data)
    offsets = jnp.cumsum(mask, dtype=state.insert_position.dtype)
    count = offsets[-1]
    roll = jnp.minimum(0, capacity - state.insert_position - count)
    data = jax.lax.cond(roll < 0, lambda: jnp.roll(data, roll, axis=0), lambda: data)
    start = state.insert_position + roll
    indices = jnp.where(mask, start + offsets - 1, capacity)
    data = data.at[indices].set(queue._flatten_fn(transition), mode="drop")
    return state.replace(
        data=data,
        insert_position=start + count,
        sample_position=jnp.maximum(0, state.sample_position + roll),
    )
