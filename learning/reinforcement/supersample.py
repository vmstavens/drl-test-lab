"""Affine coupling flow and likelihood ranks for SuperSample replay admission."""

import math

import flax.linen as nn
import jax
import jax.numpy as jp


def transition_features(transition, observable_dim, *, array=jp):
    obs = transition["observation"][..., :observable_dim]
    following = transition["next_observation"][..., :observable_dim]
    return array.concatenate((obs, transition["action"], following - obs), axis=-1)


def state_action_features(transition, observable_dim, *, array=jp):
    obs = transition["observation"][..., :observable_dim]
    return array.concatenate((obs, transition["action"]), axis=-1)


class TransitionFlow(nn.Module):
    layers: int
    hidden_width: int

    @nn.compact
    def __call__(self, x):
        """Return negative log density in standardized feature coordinates."""
        width = x.shape[-1]
        dimensions = jp.arange(width)
        log_det = jp.zeros(x.shape[:-1], dtype=x.dtype)
        for layer in range(self.layers):
            fixed = (dimensions + layer) % 2 == 0
            features = jp.where(fixed, x, 0.0)
            features = nn.silu(nn.Dense(self.hidden_width)(features))
            features = nn.silu(nn.Dense(self.hidden_width)(features))
            shift, scale = jp.split(
                nn.Dense(2 * width, kernel_init=nn.initializers.zeros_init())(features),
                2,
                axis=-1,
            )
            log_scale = jp.where(fixed, 0.0, 2 * jp.tanh(scale))
            x = jp.where(fixed, x, (x - shift) * jp.exp(-log_scale))
            log_det -= jp.sum(log_scale, axis=-1)
        return 0.5 * (jp.sum(x**2, axis=-1) + width * math.log(2 * math.pi)) - log_det


def admission_probability(sorted_surprise, surprise, *, expert_similarity=False):
    """A smoothed likelihood rank against held-out successful reference data."""
    rank = jp.searchsorted(sorted_surprise, surprise, side="left")
    if expert_similarity:
        rank = len(sorted_surprise) - rank
    probability = (rank + 1) / (len(sorted_surprise) + 1)
    return jp.where(jp.isfinite(surprise), probability, 0.0)


def weighted_admission_mask(key, weights, count):
    """Draw up to count positive-weight transitions without replacement."""
    scores = jp.log(weights) + jax.random.gumbel(key, weights.shape)
    _, indices = jax.lax.top_k(scores, count)
    return jp.zeros(weights.shape, dtype=bool).at[indices].set(weights[indices] > 0)
