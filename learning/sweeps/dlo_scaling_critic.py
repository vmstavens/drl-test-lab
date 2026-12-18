"""Configurable residual categorical critic for nominal DLO scaling studies."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


def zero_mean_logits(support):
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


def expected_value(logits, support):
    return jnp.sum(jax.nn.softmax(logits, axis=-1) * support, axis=-1)


class ScaledResidualTwinQ(nn.Module):
    head: str
    minimum: float
    maximum: float
    width: int

    @nn.compact
    def __call__(self, observable, factors, actions, *, return_logits=False):
        inputs = jnp.concatenate((observable, factors, actions), axis=-1)
        values = []
        width = self.width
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
