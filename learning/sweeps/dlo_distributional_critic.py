"""Matched residual Q heads for the native nominal DLO experiment."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


def zero_mean_logits(support):
    """Find a smooth prior whose expected initial value is zero."""
    low, high = -128 / np.ptp(support), 128 / np.ptp(support)
    for _ in range(32):
        middle = (low + high) / 2
        logits = middle * support
        weights = np.exp(logits - logits.max())
        if np.dot(weights, support) > 0:
            high = middle
        else:
            low = middle
    logits = (low + high) / 2 * support
    return logits - logits.max()


class ResidualTwinQ(nn.Module):
    head: str
    minimum: float
    maximum: float

    @nn.compact
    def __call__(self, observable, factors, actions, *, return_logits=False):
        inputs = jnp.concatenate((observable, factors, actions), axis=-1)
        values = []
        width = 256
        bins = 101 if self.head == "categorical" else 1
        if self.head == "categorical":
            prior = zero_mean_logits(np.linspace(self.minimum, self.maximum, bins))

            def bias_init(_key, _shape, dtype):
                return jnp.asarray(prior, dtype=dtype)

        else:
            bias_init = nn.initializers.zeros_init()
        for index in range(2):
            root = f"critic_{index}"
            x = nn.Dense(width, name=f"{root}_input")(inputs)
            for block in range(2):
                name = f"{root}_block_{block}"
                hidden = nn.LayerNorm(name=f"{name}_norm")(x)
                hidden = nn.elu(nn.Dense(4 * width, name=f"{name}_expand")(hidden))
                x = x + nn.Dense(width, name=f"{name}_project")(hidden)
            x = nn.LayerNorm(name=f"{root}_output_norm")(x)
            values.append(
                nn.Dense(
                    bins,
                    kernel_init=nn.initializers.zeros_init(),
                    bias_init=bias_init,
                    name=f"{root}_head",
                )(x)
            )
        outputs = jnp.stack(values, axis=-2)
        if self.head == "scalar":
            return outputs[..., 0]
        if return_logits:
            return outputs
        return expected_value(outputs, jnp.linspace(self.minimum, self.maximum, bins))


def expected_value(logits, support):
    return jnp.sum(jax.nn.softmax(logits, axis=-1) * support, axis=-1)


def project_bellman(logits, reward, discount, entropy_bonus, support):
    """Transport the lower-mean target critic's distribution to the fixed grid."""
    probabilities = jax.nn.softmax(logits, axis=-1)
    lower_q = jnp.argmin(jnp.sum(probabilities * support, axis=-1), axis=-1)
    rows = jnp.arange(len(reward))
    weights = probabilities[rows, lower_q]
    atoms = reward[:, None] + discount[:, None] * (support + entropy_bonus[:, None])
    last = len(support) - 1
    positions = jnp.clip(
        (atoms - support[0]) * last / (support[-1] - support[0]), 0, last
    )
    left = jnp.floor(positions).astype(jnp.int32)
    right = jnp.minimum(left + 1, last)
    fraction = positions - left
    projected = (
        jnp.zeros_like(weights).at[rows[:, None], left].add(weights * (1 - fraction))
    )
    return projected.at[rows[:, None], right].add(weights * fraction)


def critic_loss(current, following, reward, discount, entropy_bonus, minimum, maximum):
    """Use head-specific losses and return diagnostics in return units."""
    if current.ndim == 3:
        support = jnp.linspace(minimum, maximum, current.shape[-1])
        target = jax.lax.stop_gradient(
            project_bellman(following, reward, discount, entropy_bonus, support)
        )
        loss = -jnp.mean(
            jnp.sum(target[:, None, :] * jax.nn.log_softmax(current, axis=-1), axis=-1)
        )
        target_value = jnp.sum(target * support, axis=-1)
        predictions = expected_value(current, support)
    else:
        predictions = current
        target_value = jax.lax.stop_gradient(
            jnp.clip(
                reward + discount * (jnp.min(following, axis=-1) + entropy_bonus),
                minimum,
                maximum,
            )
        )
        loss = 0.5 * jnp.mean((predictions - target_value[:, None]) ** 2)
    return loss, (
        jnp.mean(predictions[:, 0]),
        jnp.mean(predictions[:, 1]),
        jnp.min(target_value),
        jnp.mean(target_value),
        jnp.max(target_value),
        jnp.mean(predictions < 0),
        jnp.sqrt(jnp.mean((predictions - target_value[:, None]) ** 2)),
    )
