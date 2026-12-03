"""Brax 0.14's device-placement call adapted to the locked JAX 0.10 API.

Uses the public-API replacement documented at
https://docs.jax.dev/en/latest/migrate_pmap.html#drop-in-replacements-for-device-put-sharded-and-device-put-replicated
No PPO equations, optimizers or checkpoint layouts are changed.
"""

from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec


def device_put_replicated(value, devices):
    sharding = NamedSharding(
        Mesh(np.array(devices), ("replica",)), PartitionSpec("replica")
    )
    return jax.tree.map(
        lambda leaf: jax.device_put(jnp.stack([leaf] * len(devices)), sharding), value
    )


class _JaxPlacementAdapter:
    device_put_replicated = staticmethod(device_put_replicated)

    def __getattr__(self, name):
        return getattr(jax, name)


@contextmanager
def brax_device_placement(module):
    # Restrict the adapter to the official trainer's module binding. Never add
    # deprecated functions to global jax or modify installed source files.
    original = module.jax
    module.jax = _JaxPlacementAdapter()
    try:
        yield
    finally:
        module.jax = original


def release_warp_graphs():
    """Release address-keyed CUDA graphs at a synchronized host epoch boundary.

    Call only from the host, never from a JAX debug callback. The pinned MJX
    integration owns its own Warp FFI registry, separate from warp.jax.
    """
    from mujoco.mjx.third_party.warp._src.jax import ffi

    jax.effects_barrier()
    ffi.clear_jax_callable_graph_cache()
