"""Short differentiable rollouts for the nominal DLO research trial."""

import time

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from flax import struct

from learning.supermimic.networks import MLP
from learning.supermimic.objectives import survival_return


class DloDynamics(nn.Module):
    observation_dim: int

    @nn.compact
    def __call__(self, observation, action):
        factor_start = self.observation_dim + action.shape[-1]
        features = MLP((128,), 128)(
            jnp.concatenate(
                (
                    observation[..., :factor_start],
                    jnp.tanh(observation[..., factor_start:]),
                    action,
                ),
                axis=-1,
            )
        )
        features = nn.elu(features)
        delta = nn.Dense(self.observation_dim, kernel_init=nn.initializers.zeros)(
            features
        )
        logits = nn.Dense(3, kernel_init=nn.initializers.zeros)(features)
        following = jnp.concatenate(
            (
                observation[..., : self.observation_dim] + jnp.tanh(delta),
                action,
                observation[..., factor_start:],
            ),
            axis=-1,
        )
        return following, logits


def window_indices(key, size, offset, lanes, holdout_lanes, count, horizon, holdout):
    """Gather consecutive steps from fixed lanes after a rolling FIFO wraps."""
    time_key, lane_key = jax.random.split(key)
    cut = lanes - holdout_lanes
    low, high = (cut, lanes) if holdout else (0, cut)
    lane = jax.random.randint(lane_key, (count,), low, high)
    first = jax.random.randint(time_key, (count,), 0, size // lanes - horizon)
    first = first * lanes + (lane - offset) % lanes
    return first[None, :] + lanes * jnp.arange(horizon)[:, None]


def targets(batch):
    """Fit dynamics only on real successors, and ignore limits in outcome fitting."""
    continuing = batch.discount > 0
    valid = jnp.concatenate(
        (jnp.ones_like(continuing[:1]), jnp.cumprod(continuing[:-1], axis=0)), axis=0
    ).astype(bool)
    success = (batch.reward > 0) & ~continuing
    event = jnp.where(continuing, 0, jnp.where(success, 1, 2))
    return event, valid & continuing, valid & (batch.extras["truncation"] == 0)


def weighted_mean(values, mask):
    return jnp.sum(jnp.where(mask, values, 0.0)) / jnp.maximum(jnp.sum(mask), 1)


def observation_coordinates(observation, center, scale, action_dim):
    width = center.size
    return jnp.concatenate(
        (
            (observation[..., :width] - center) / scale,
            observation[..., width : width + action_dim],
            observation[..., width + action_dim :],
        ),
        axis=-1,
    )


def restore_observation(observation, center, scale):
    return jnp.concatenate(
        (
            observation[..., : center.size] * scale + center,
            observation[..., center.size :],
        ),
        axis=-1,
    )


def model_metrics(model, params, batch, center, scale):
    action_dim = batch.action.shape[-1]
    initial = observation_coordinates(batch.observation[0], center, scale, action_dim)
    expected = (batch.next_observation[..., : center.size] - center) / scale
    event, state_mask, event_mask = targets(batch)

    def step(observation, action):
        following, logits = model.apply(params, observation, action)
        return following, (following[..., : center.size], logits)

    _, (following, logits) = jax.lax.scan(step, initial, batch.action)
    state_mask &= jnp.all(jnp.isfinite(expected), axis=-1)
    expected = jnp.where(state_mask[..., None], expected, following)
    residual = following - expected
    persistence = initial[..., : center.size] - expected
    events = jax.nn.one_hot(event, 3)
    probabilities = jax.nn.softmax(logits, axis=-1)
    count = jnp.sum(jnp.where(event_mask[..., None], events, 0), axis=(0, 1))
    prior = count / jnp.maximum(jnp.sum(count), 1)
    brier = weighted_mean(jnp.sum((probabilities - events) ** 2, axis=-1), event_mask)
    prior_brier = weighted_mean(jnp.sum((prior - events) ** 2, axis=-1), event_mask)
    loss = weighted_mean(jnp.mean(residual**2, axis=-1), state_mask)
    weights = jnp.where(event == 0, 1.0, 32.0)
    ce = optax.softmax_cross_entropy_with_integer_labels(
        logits + jnp.log(jnp.asarray([1.0, 32.0, 32.0])), event
    )
    loss += weighted_mean(weights * ce, event_mask)
    return loss, {
        "State RMSE": jnp.sqrt(
            weighted_mean(jnp.mean(residual**2, axis=-1), state_mask)
        ),
        "Persistence state RMSE": jnp.sqrt(
            weighted_mean(jnp.mean(persistence**2, axis=-1), state_mask)
        ),
        "Force RMSE": jnp.sqrt(
            weighted_mean(jnp.mean(residual[..., -3:] ** 2, axis=-1), state_mask)
        ),
        "Persistence force RMSE": jnp.sqrt(
            weighted_mean(jnp.mean(persistence[..., -3:] ** 2, axis=-1), state_mask)
        ),
        "Outcome Brier score": brier,
        "Prior Brier score": prior_brier,
        "Success events": count[1],
        "Failure events": count[2],
    }


def imagined_value(
    model, params, observation, policy, value, center, scale, horizon, gamma
):
    """Differentiate the policy through dynamics, observed reward support and Q."""

    def step(obs, _):
        raw = restore_observation(obs, center, scale)
        action = policy(raw)
        following, logits = model.apply(params, obs, action)
        probabilities = jax.nn.softmax(logits, axis=-1)
        success, failure = probabilities[..., 1], probabilities[..., 2]
        return following, (-0.01 + 100.0 * success, success + failure)

    initial = observation_coordinates(
        observation, center, scale, policy(observation).shape[-1]
    )
    following, (rewards, terminals) = jax.lax.scan(step, initial, (), length=horizon)
    return survival_return(
        rewards, terminals, value(restore_observation(following, center, scale)), gamma
    )


@struct.dataclass
class ResearchState:
    model: object
    optimizer: object
    blocks: int = 0
    qualified_blocks: int = 0
    actor_updates: int = 0
    probe_transitions: int = 0


class DloSuperMimic:
    """Alternate model fits and analytic actor blocks on the native learner."""

    def __init__(self, trainer, environment, observe, options):
        self.trainer = trainer
        self.environment = environment
        self.observe = observe
        self.options = options
        self.imagined = options["mode"] == "imagined"
        self.lanes = trainer.num_envs
        self.width = trainer.rma_spec.observation_dim
        self.model = DloDynamics(self.width)
        self.optimizer = optax.adam(3e-4)
        self.fit = jax.jit(self._fit)
        self.validate = jax.jit(self._validate)
        self.refine = jax.jit(self._refine)
        self.probe = jax.jit(self._probe)

    def initialize(self):
        if not self.imagined:
            return ResearchState(None, None)
        model = self.model.init(
            jax.random.key(int(self.trainer.config["seed"]) + 4631),
            jnp.zeros((1, self.trainer.obs_size)),
            jnp.zeros((1, self.trainer.action_size)),
        )
        return ResearchState(model, self.optimizer.init(model))

    def _batch(self, state, key, *, holdout, count, horizon):
        replay = state.replay_state
        offset = state.vector_step * self.lanes - replay.insert_position
        indices = window_indices(
            key,
            replay.insert_position,
            offset,
            self.lanes,
            self.options["holdout_lanes"],
            count,
            horizon,
            holdout,
        )
        return jax.vmap(self.trainer.replay._unflatten_fn)(replay.data[indices])

    def _coordinates(self, state):
        norm = state.normalizer_state
        return norm.mean[: self.width], jnp.maximum(norm.std[: self.width], 0.001)

    def _fit(self, state, key):
        center, scale = self._coordinates(state)

        def update(carry, subkey):
            model, optimizer = carry
            batch = self._batch(
                state,
                subkey,
                holdout=False,
                count=self.options["batch_size"],
                horizon=self.options["horizon"],
            )

            def loss(params):
                return model_metrics(self.model, params, batch, center, scale)[0]

            grad = jax.grad(loss)(model)
            changes, optimizer = self.optimizer.update(grad, optimizer, model)
            return (optax.apply_updates(model, changes), optimizer), None

        research = state.dlo_supermimic_state
        (model, optimizer), _ = jax.lax.scan(
            update,
            (research.model, research.optimizer),
            jax.random.split(key, self.options["fit_updates"]),
        )
        return research.replace(model=model, optimizer=optimizer)

    def _validate(self, state, key):
        batch = self._batch(
            state,
            key,
            holdout=True,
            count=self.options["validation_windows"],
            horizon=self.options["horizon"],
        )
        return model_metrics(
            self.model,
            state.dlo_supermimic_state.model,
            batch,
            *self._coordinates(state),
        )[1]

    def _probe(self, state, key):
        center, scale = self._coordinates(state)
        previous = jnp.where(
            state.episode_length[:, None] > 0, state.last_executed_action, 0
        )
        initial = self.observe(state.env_state, previous)
        action, _ = self.trainer._policy_mode(
            state.normalizer_state, state.policy_params, initial
        )
        action = jnp.clip(action, -0.95, 0.95)
        direction = jax.random.rademacher(key, action.shape).astype(action.dtype)
        delta = 0.05 * direction
        plus = self.environment.step(state.env_state, action + delta)
        minus = self.environment.step(state.env_state, action - delta)
        target = (plus.obs[..., : self.width] - minus.obs[..., : self.width]) / (
            0.1 * scale
        )
        normalized = observation_coordinates(
            initial, center, scale, self.trainer.action_size
        )

        def predict(command):
            following, _ = self.model.apply(
                state.dlo_supermimic_state.model, normalized, command
            )
            return following[..., : self.width]

        _, analytic = jax.jvp(predict, (action,), (direction,))
        valid = (plus.done == 0) & (minus.done == 0)
        valid &= jnp.arange(self.lanes) >= self.lanes - self.options["holdout_lanes"]
        target = jnp.where(valid[:, None], target, 0)
        analytic = jnp.where(valid[:, None], analytic, 0)
        norm = jnp.linalg.norm(target) * jnp.linalg.norm(analytic)
        return jnp.sum(target * analytic) / jnp.maximum(norm, 1e-8), jnp.sum(valid)

    def _refine(self, state, key):
        trainer = self.trainer
        research = state.dlo_supermimic_state
        center, scale = self._coordinates(state)

        def update(carry, subkey):
            params, optimizer = carry
            batch = self._batch(
                state,
                subkey,
                holdout=False,
                count=self.options["batch_size"],
                horizon=1,
            )
            observation = batch.observation[0]

            def loss(policy_params):
                def policy(obs):
                    return trainer._policy_mode(
                        state.normalizer_state, policy_params, obs
                    )[0]

                def value(obs):
                    q = trainer.networks.q_network.apply(
                        state.normalizer_state, state.q_params, obs, policy(obs)
                    )
                    # The two-head minimum avoids the reduction's tie-count
                    # division in the CUDA backward pass with survival weights.
                    return jnp.minimum(q[..., 0], q[..., 1])

                result = (
                    imagined_value(
                        self.model,
                        research.model,
                        observation,
                        policy,
                        value,
                        center,
                        scale,
                        self.options["horizon"],
                        float(trainer.rl["discount_factor"]),
                    )
                    if self.imagined
                    else value(observation)
                )
                return -jnp.mean(result)

            value, grad = jax.value_and_grad(loss)(params)
            grad = trainer._maybe_freeze_policy_scale_gradients(grad)
            changes, optimizer = trainer.policy_optimizer.update(
                grad, optimizer, params
            )
            return (optax.apply_updates(params, changes), optimizer), value

        count = self.options["actor_updates"]
        (params, optimizer), values = jax.lax.scan(
            update,
            (state.policy_params, state.policy_opt_state),
            jax.random.split(key, count),
        )
        finite = jnp.all(jnp.isfinite(values)) & jnp.all(
            jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(params)])
        )
        return (
            state.replace(policy_params=params, policy_opt_state=optimizer),
            jnp.mean(values),
            finite,
        )

    def run_block(self, state, transitions):
        interval = self.options["interval_transitions"]
        research = state.dlo_supermimic_state
        if transitions < self.options["start_transitions"] + research.blocks * interval:
            return state, {}

        started = time.perf_counter()
        fit_key, holdout_key, probe_key, actor_key = jax.random.split(
            jax.random.fold_in(
                jax.random.key(int(self.trainer.config["seed"]) + 3013), research.blocks
            ),
            4,
        )
        research = research.replace(blocks=research.blocks + 1)
        state = state.replace(dlo_supermimic_state=research)
        metrics = {}
        qualified = True
        if self.imagined:
            research = self.fit(state, fit_key)
            state = state.replace(dlo_supermimic_state=research)
            jax.block_until_ready(research.model)
            fit_finished = time.perf_counter()
            metrics = {
                name: float(value)
                for name, value in self.validate(state, holdout_key).items()
            }
            metrics["Fit seconds"] = fit_finished - started
            metrics["Holdout seconds"] = time.perf_counter() - fit_finished
            qualified = (
                metrics["State RMSE"] < metrics["Persistence state RMSE"]
                and metrics["Force RMSE"] < metrics["Persistence force RMSE"]
                and metrics["Outcome Brier score"] < metrics["Prior Brier score"]
                and metrics["Success events"] >= self.options["minimum_events"]
            )
            if qualified or self.options["exercise"]:
                probe_started = time.perf_counter()
                agreement, valid = self.probe(state, probe_key)
                metrics["Action sensitivity cosine"] = float(agreement)
                metrics["Valid sensitivity lanes"] = int(valid)
                metrics["Simulator probe seconds"] = time.perf_counter() - probe_started
                research = research.replace(
                    probe_transitions=research.probe_transitions + 2 * self.lanes
                )
                qualified = qualified and int(valid) >= 8 and float(agreement) >= 0.2
        if qualified or self.options["exercise"]:
            refine_started = time.perf_counter()
            state, loss, finite = self.refine(state, actor_key)
            metrics["Actor objective"] = float(loss)
            if not bool(finite):
                raise ValueError("Nonfinite DLO SuperMimic policy refinement")
            metrics["Actor refinement seconds"] = time.perf_counter() - refine_started
            research = research.replace(
                qualified_blocks=research.qualified_blocks + int(qualified),
                actor_updates=research.actor_updates + self.options["actor_updates"],
            )
        metrics["Qualified"] = float(qualified)
        metrics["Block seconds"] = time.perf_counter() - started
        return state.replace(dlo_supermimic_state=research), {
            f"DLO SuperMimic / {name}": value for name, value in metrics.items()
        }

    def summary(self, state):
        research = state.dlo_supermimic_state
        return {
            "mode": self.options["mode"],
            "blocks": int(research.blocks),
            "qualified_blocks": int(research.qualified_blocks),
            "actor_updates": int(research.actor_updates),
            "imagined_actor_steps": int(research.actor_updates)
            * self.options["horizon"]
            * self.options["batch_size"]
            if self.imagined
            else 0,
            "probe_transitions": int(research.probe_transitions),
        }
