"""FlashSAC-style twin categorical critics for the DRLR research arm."""

import flax.linen as nn
import jax
import jax.numpy as jp
import optax


class ResidualCategoricalQ(nn.Module):
    width: int
    blocks: int
    bins: int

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
        return linear(nn.RMSNorm()(x), self.bins)


TwinCategoricalQ = nn.vmap(
    ResidualCategoricalQ,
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


def categorical_target(logits, reward, discount, entropy, support):
    """Project the lower-mean target critic's Bellman distribution to the grid."""
    probabilities = jax.nn.softmax(logits, axis=-1)
    lower_q = jp.argmin(jp.sum(probabilities * support, axis=-1), axis=-1)
    rows = jp.arange(len(reward))
    weights = probabilities[rows, lower_q]
    atoms = reward[:, None] + discount[:, None] * (support - entropy[:, None])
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


class FlashSACCritic:
    """Learn on joint current/next batches and score actions with running stats."""

    def __init__(self, width, blocks, bins, *, minimum, maximum, discount, polyak):
        self.network = TwinCategoricalQ(width, blocks, bins)
        self.support = jp.linspace(minimum, maximum, bins)
        self.discount = discount
        self.polyak = polyak

    def init(self, key, observation, action):
        variables = self.network.init(
            key, jp.concatenate((observation, action), -1), False
        )
        return {**variables, "params": project_parameters(variables["params"])}

    def apply(self, variables, observation, action):
        features = jp.concatenate((observation, action), axis=-1)
        logits = self.network.apply(variables, features, False)
        return self.expected_value(logits)

    def expected_value(self, logits):
        return jp.sum(jax.nn.softmax(logits, axis=-1) * self.support, axis=-1)

    def update(
        self, state, batch, next_action, entropy, optimizer, *, report_boundary=False
    ):
        current = jp.concatenate((batch["observation"], batch["action"]), axis=-1)
        following = jp.concatenate((batch["next_observation"], next_action), axis=-1)
        paired = jp.concatenate((current, following), axis=0)
        size = len(current)
        target_logits, target_stats = self.network.apply(
            state.target_q_params, paired, True, mutable=["batch_stats"]
        )
        target = jax.lax.stop_gradient(
            categorical_target(
                target_logits[size:],
                batch["reward"],
                self.discount * batch["discount"],
                entropy,
                self.support,
            )
        )

        def loss(params):
            logits, stats = self.network.apply(
                {"params": params, "batch_stats": state.q_params["batch_stats"]},
                paired,
                True,
                mutable=["batch_stats"],
            )
            current_logits = logits[:size]
            cross_entropy = -jp.sum(
                target[:, None, :] * jax.nn.log_softmax(current_logits, axis=-1),
                axis=-1,
            )
            return jp.mean(cross_entropy), (self.expected_value(current_logits), stats)

        previous = state.q_params["params"]
        (critic_loss, (prediction, stats)), gradient = jax.value_and_grad(
            loss, has_aux=True
        )(previous)
        updates, opt_state = optimizer.update(
            gradient, state.critic_optimizer, previous
        )
        parameters = project_parameters(optax.apply_updates(previous, updates))
        online = {"params": parameters, **stats}
        target_critic = {
            "params": optax.incremental_update(
                parameters, state.target_q_params["params"], self.polyak
            ),
            **target_stats,
        }
        target_value = jp.sum(target * self.support, axis=-1)
        result = online, target_critic, opt_state, critic_loss, prediction, target_value
        if report_boundary:
            return (*result, jp.mean(target[:, 0] + target[:, -1]))
        return result
