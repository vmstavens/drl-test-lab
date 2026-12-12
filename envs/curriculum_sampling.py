"""Task-independent distributions for environment domain curricula."""

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class ShiftingGaussian:
    """A bounded Gaussian with a linearly moving underlying mean.

    All parameters use the sampled physical quantity's units. Progress is
    clipped to [0, 1]; sampling uses an explicitly supplied JAX random key.
    Bounds and mean endpoints are fixed for the lifetime of the instance.
    """

    lower: float
    upper: float
    start_mean: float
    end_mean: float
    std: float
    minimum_probability: float = 0.0

    def __post_init__(self):
        values = (
            self.lower,
            self.upper,
            self.start_mean,
            self.end_mean,
            self.std,
            self.minimum_probability,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Gaussian curriculum parameters must be finite")
        if self.lower >= self.upper:
            raise ValueError("lower must be less than upper")
        if self.std <= 0:
            raise ValueError("std must be positive")
        if not 0 <= self.minimum_probability <= 1:
            raise ValueError("minimum_probability must be between 0 and 1")
        if not all(self.lower <= mean <= self.upper for mean in values[2:4]):
            raise ValueError("mean endpoints must lie within the bounds")

    def mean(self, progress):
        """Return the untruncated Gaussian mean at the given progress."""
        fraction = jnp.clip(jnp.asarray(progress), 0.0, 1.0)
        return self.start_mean + fraction * (self.end_mean - self.start_mean)

    def sample(self, key, progress, *, shape=()):
        """Sample the truncated distribution; shape must be static under JIT."""
        mean = self.mean(progress)
        lower = (self.lower - mean) / self.std
        upper = (self.upper - mean) / self.std
        if self.minimum_probability:
            normal_key, atom_key = jax.random.split(key)
        else:
            normal_key = key
        normal = jax.random.truncated_normal(normal_key, lower, upper, shape=shape)
        sample = jnp.clip(mean + self.std * normal, self.lower, self.upper)
        if self.minimum_probability:
            at_minimum = jax.random.bernoulli(
                atom_key, self.minimum_probability, shape=shape
            )
            sample = jnp.where(at_minimum, self.lower, sample)
        return sample
