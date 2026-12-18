"""Opt-in factorial study of the DRLR critic backbone and value head.

The residual backbone follows the previously tested FlashSAC-style critic;
its categorical projection uses fixed, task-configured return support.
"""

import flax.linen as nn
import jax
import jax.numpy as jp
import optax


class MlpHeads(nn.Module):
    hidden_sizes: tuple
    layer_norm: bool
    outputs: int

    @nn.compact
    def __call__(self, features, training):
        del training
        values = []
        for critic in range(2):
            x = features
            for i, width in enumerate(self.hidden_sizes):
                x = nn.Dense(width, name=f"q{critic}_dense{i}")(x)
                if self.layer_norm:
                    x = nn.LayerNorm(name=f"q{critic}_norm{i}")(x)
                x = nn.elu(x)
            values.append(nn.Dense(self.outputs, name=f"q{critic}_out")(x))
        return jp.stack(values, axis=1)


class ResidualHead(nn.Module):
    width: int
    blocks: int
    outputs: int

    @nn.compact
    def __call__(self, features, training):
        def linear(x, width):
            return nn.Dense(
                width, use_bias=False, kernel_init=nn.initializers.orthogonal()
            )(x)

        def normalize(x):
            return nn.BatchNorm(momentum=0.99)(x, use_running_average=not training)

        x = linear(normalize(features), self.width)
        for _ in range(self.blocks):
            hidden = nn.relu(normalize(linear(x, 4 * self.width)))
            x = x + nn.relu(normalize(linear(hidden, self.width)))
        return linear(nn.RMSNorm()(x), self.outputs)


TwinResidual = nn.vmap(
    ResidualHead,
    variable_axes={"params": 0, "batch_stats": 0},
    split_rngs={"params": True},
    in_axes=None,
    out_axes=1,
    axis_size=2,
)


def project_parameters(params):
    def project(leaf):
        if isinstance(leaf, dict):
            scale = leaf["scale"]
            bias = leaf.get("bias", 0.0)
            norm = jp.sum(scale**2 + bias**2, axis=-1, keepdims=True)
            factor = jp.sqrt(scale.shape[-1]) * jax.lax.rsqrt(norm + 1e-8)
            return {name: value * factor for name, value in leaf.items()}
        return leaf * jax.lax.rsqrt(jp.sum(leaf**2, axis=-2, keepdims=True) + 1e-8)

    return jax.tree.map(
        project, params, is_leaf=lambda x: isinstance(x, dict) and "scale" in x
    )


def categorical_target(logits, reward, discount, entropy, support, low, high):
    """Project the lower-expected-value critic's soft Bellman distribution."""
    probabilities = jax.nn.softmax(logits, axis=-1)
    lower = jp.argmin(jp.sum(probabilities * support, axis=-1), axis=-1)
    rows = jp.arange(reward.shape[0])
    weights = probabilities[rows, lower]
    atoms = reward[:, None] + discount[:, None] * (support - entropy[:, None])
    atoms = jp.clip(atoms, low, high)
    last = len(support) - 1
    positions = jp.clip(
        (atoms - support[0]) * last / (support[-1] - support[0]), 0, last
    )
    left = jp.floor(positions).astype(jp.int32)
    right = jp.minimum(left + 1, last)
    fraction = positions - left
    target = (
        jp.zeros_like(weights).at[rows[:, None], left].add(weights * (1 - fraction))
    )
    return target.at[rows[:, None], right].add(weights * fraction)


class ExperimentalCritic:
    def __init__(self, rl):
        self.residual = rl["critic_backbone"] == "residual"
        self.categorical = rl["critic_value"] == "categorical"
        bins = rl["critic_bins"]
        self.low, self.high = rl["bellman_target_min"], rl["bellman_target_max"]
        if bins < 2 or self.low >= self.high:
            raise ValueError(
                "Categorical critic requires at least two bins and ordered support"
            )
        outputs = bins if self.categorical else 1
        self.support = jp.linspace(self.low, self.high, bins)
        self.discount, self.polyak = rl["discount_factor"], rl["polyak"]
        if self.residual:
            self.network = TwinResidual(
                rl["critic_residual_width"], rl["critic_residual_blocks"], outputs
            )
        else:
            self.network = MlpHeads(
                tuple(rl["critic_hidden_sizes"]), rl["critic_layer_norm"], outputs
            )

    def init(self, key, observation, action):
        variables = self.network.init(
            key, jp.concatenate((observation, action), -1), False
        )
        if self.residual:
            variables = {**variables, "params": project_parameters(variables["params"])}
        return variables

    def values(self, output):
        if self.categorical:
            return jp.sum(jax.nn.softmax(output, axis=-1) * self.support, axis=-1)
        return output[..., 0]

    def apply(self, variables, observation, action):
        return self.values(
            self.network.apply(
                variables, jp.concatenate((observation, action), -1), False
            )
        )

    def update(self, state, batch, next_action, entropy, optimizer):
        current = jp.concatenate((batch["observation"], batch["action"]), axis=-1)
        following = jp.concatenate((batch["next_observation"], next_action), axis=-1)
        paired = jp.concatenate((current, following), axis=0)
        size = len(current)

        def forward(variables):
            if self.residual:
                output, stats = self.network.apply(
                    variables, paired, True, mutable=["batch_stats"]
                )
                return output, stats
            return self.network.apply(variables, paired, True), {}

        target_output, target_stats = forward(state.target_q_params)
        following_output = target_output[size:]
        if self.categorical:
            target = categorical_target(
                following_output,
                batch["reward"],
                self.discount * batch["discount"],
                entropy,
                self.support,
                self.low,
                self.high,
            )
            target_value = jp.sum(target * self.support, axis=-1)
            boundary_fraction = jp.mean(target[:, 0] + target[:, -1])
        else:
            target = jp.clip(
                batch["reward"]
                + self.discount
                * batch["discount"]
                * (jp.min(self.values(following_output), axis=-1) - entropy),
                self.low,
                self.high,
            )
            target_value = target
            boundary_fraction = jp.mean((target <= self.low) | (target >= self.high))
        target = jax.lax.stop_gradient(target)
        target_value = jax.lax.stop_gradient(target_value)

        def loss(params):
            output, stats = forward({**state.q_params, "params": params})
            prediction = self.values(output[:size])
            if self.categorical:
                loss_value = -jp.mean(
                    jp.sum(
                        target[:, None, :] * jax.nn.log_softmax(output[:size], axis=-1),
                        axis=-1,
                    )
                )
            else:
                loss_value = 0.5 * jp.mean((prediction - target[:, None]) ** 2)
            return loss_value, (prediction, stats)

        old = state.q_params["params"]
        (loss_value, (prediction, stats)), gradient = jax.value_and_grad(
            loss, has_aux=True
        )(old)
        changes, optimizer_state = optimizer.update(
            gradient, state.critic_optimizer, old
        )
        params = optax.apply_updates(old, changes)
        if self.residual:
            params = project_parameters(params)
        online = {"params": params, **stats}
        target_critic = {
            "params": optax.incremental_update(
                params, state.target_q_params["params"], self.polyak
            ),
            **target_stats,
        }
        return (
            online,
            target_critic,
            optimizer_state,
            loss_value,
            prediction,
            target_value,
            boundary_fraction,
        )
