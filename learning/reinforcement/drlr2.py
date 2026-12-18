"""One compiled DRLR/SAC path with executed history and a frozen reference.

The core owns no task-specific frames or legacy checkpoint conversions. A
reference is a pure callable over Task's explicit observable/controller state.
"""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import flax.linen as nn
import flax.serialization
import flax.struct
import jax
import jax.numpy as jp
import numpy as np
import optax

from learning.reinforcement.diagnostics import UPDATE_KEYS
from learning.reinforcement.flashsac_critic import FlashSACCritic
from learning.reinforcement.policy_rollouts import make_policy_rollout_runner
from learning.reinforcement.supersample import weighted_admission_mask


class Actor(nn.Module):
    observable_dim: int
    action_dim: int
    hidden_sizes: tuple
    encoder_sizes: tuple
    latent_dim: int
    initial_std: float
    minimum_std: float
    maximum_std: float

    def setup(self):
        self.encoder = [
            nn.Dense(width, name=f"encoder_{i}")
            for i, width in enumerate((*self.encoder_sizes, self.latent_dim))
        ]
        self.layers = [
            nn.Dense(
                width,
                kernel_init=jax.nn.initializers.lecun_uniform(),
                name=f"actor_{i}",
            )
            for i, width in enumerate(self.hidden_sizes)
        ]
        self.mean = nn.Dense(
            self.action_dim,
            kernel_init=jax.nn.initializers.lecun_uniform(),
            name="mean",
        )
        fraction = (self.initial_std - self.minimum_std) / (
            self.maximum_std - self.minimum_std
        )
        self.scale = nn.Dense(
            self.action_dim,
            kernel_init=nn.initializers.zeros_init(),
            bias_init=nn.initializers.constant(np.log(fraction / (1 - fraction))),
            name="scale",
        )

    def encode(self, factors):
        x = factors
        for layer in self.encoder[:-1]:
            x = nn.elu(layer(x))
        return self.encoder[-1](x)

    def __call__(self, observation, latent=None):
        latent = (
            self.encode(observation[..., self.observable_dim :])
            if latent is None
            else latent
        )
        x = jp.concatenate((observation[..., : self.observable_dim], latent), axis=-1)
        for layer in self.layers:
            x = nn.elu(layer(x))
        mean = self.mean(x)
        std = self.minimum_std + (self.maximum_std - self.minimum_std) * jax.nn.sigmoid(
            self.scale(x)
        )
        return mean, std


class TwinQ(nn.Module):
    hidden_sizes: tuple
    layer_norm: bool

    @nn.compact
    def __call__(self, observation, action):
        inputs = jp.concatenate((observation, action), axis=-1)
        values = []
        for critic in range(2):
            x = inputs
            for i, width in enumerate(self.hidden_sizes):
                x = nn.Dense(width, name=f"q{critic}_dense{i}")(x)
                if self.layer_norm:
                    x = nn.LayerNorm(name=f"q{critic}_norm{i}")(x)
                x = nn.elu(x)
            values.append(nn.Dense(1, name=f"q{critic}_out")(x)[..., 0])
        return jp.stack(values, axis=-1)


def sample_action(actor, params, observation, key):
    mean, std = actor.apply(params, observation)
    noise = jax.random.normal(key, mean.shape)
    pre = mean + std * noise
    action = jp.tanh(pre)
    log_prob = -0.5 * noise**2 - jp.log(std) - 0.5 * np.log(2 * np.pi)
    correction = 2 * (np.log(2) - pre - jax.nn.softplus(-2 * pre))
    return action, jp.sum(log_prob - correction, axis=-1)


def prefer_reference(learner_q, reference_q):
    """The learner must strictly beat the reference on both target critics."""
    return jp.any(learner_q <= reference_q, axis=-1, keepdims=True)


@flax.struct.dataclass
class TrainState:
    policy_params: object
    q_params: object
    target_q_params: object
    actor_optimizer: object
    critic_optimizer: object
    log_alpha: object
    alpha_optimizer: object
    environment: object
    previous_action: object
    replay: object
    replay_position: object
    replay_size: object
    rng: object
    vector_steps: object
    updates: object
    admission_counts: object = None


def empty_replay(capacity, width, action_size):
    return dict(
        observation=jp.zeros((capacity, width)),
        action=jp.zeros((capacity, action_size)),
        reward=jp.zeros(capacity),
        discount=jp.zeros(capacity),
        next_observation=jp.zeros((capacity, width)),
    )


def summarize_metrics(metrics):
    # Episode events retain chronological vector-step/environment order. Update
    # metrics are sums until this boundary, avoiding warmup update-count bias.
    result = {
        name: value if name == "_episode_events" else jp.mean(value, axis=0)
        for name, value in metrics.items()
    }
    for name in ("completed", "successes", "_updates"):
        result[name] = jp.sum(metrics[name])
    for name in UPDATE_KEYS:
        result[name] = jp.sum(metrics[name]) / jp.maximum(result["_updates"], 1)
    return result


def empty_update_metrics():
    return {name: jp.array(0.0) for name in (*UPDATE_KEYS, "_updates")}


class Trainer:
    def __init__(
        self,
        config,
        task,
        reference,
        *,
        center,
        scale,
        replay_admission=None,
        replay_admission_count=None,
        profile_optimizer=False,
        target_reference=None,
    ):
        self.config, self.task, self.reference = config, task, reference
        self.rl = config["rl"]
        self.replay_admission = replay_admission
        self.replay_admission_count = replay_admission_count
        self.optimizer_scope = jax.named_scope if profile_optimizer else nullcontext
        self.target_reference = (
            reference if target_reference is None else target_reference
        )
        self.center, self.scale = (
            jp.asarray(center),
            jp.maximum(jp.asarray(scale), 0.001),
        )
        self.o, self.a, self.f = (
            task.observation_size,
            task.action_size,
            self.rl["privileged_dim"],
        )
        self.width = self.o + self.a + self.f
        if self.f != len(task.contract.privileged_layout):
            raise ValueError("Privileged factor layout differs from the learner")
        self.warmup_batch_size = self.rl.get("warmup_batch_size", self.rl["batch_size"])
        self.warmup_gradient_steps = self.rl.get("warmup_gradient_steps", 1)
        if (
            self.rl["batch_size"] < 2
            or type(self.warmup_batch_size) is not int
            or self.warmup_batch_size < 2
            or self.rl["gradient_steps"] < 1
            or type(self.warmup_gradient_steps) is not int
            or self.warmup_gradient_steps < 1
            or self.rl["memory_size"] < self.rl["num_envs"]
        ):
            raise ValueError("Batch, updates and replay capacity must support training")
        if self.rl["warmup_vector_steps"] < 0:
            raise ValueError("Warmup cannot be negative")
        if replay_admission is not None and not self.rl["warmup_vector_steps"]:
            raise ValueError(
                "Selective replay requires an unfiltered warmup to seed replay"
            )
        num_envs = self.rl["num_envs"]
        if replay_admission_count is not None and (
            replay_admission is None
            or type(replay_admission_count) is not int
            or not 1 <= replay_admission_count <= num_envs
        ):
            raise ValueError(
                "A fixed replay admission count needs a scorer and valid count"
            )
        self.update_reference_num_envs = self.rl.get(
            "update_reference_num_envs", num_envs
        )
        if (
            type(self.update_reference_num_envs) is not int
            or self.update_reference_num_envs < 1
        ):
            raise ValueError(
                "The update schedule reference width must be a positive integer"
            )
        self.max_updates_per_step = (
            num_envs * max(self.rl["gradient_steps"], self.warmup_gradient_steps)
            + self.update_reference_num_envs
            - 1
        ) // self.update_reference_num_envs
        gate = self.rl["evaluation_gate"]
        if (
            not 0 < gate["success_threshold"] <= 1
            or gate["episodes"] < 1
            or gate["progress_episodes"] < 1
        ):
            raise ValueError("Evaluation counts and success threshold must be positive")
        promotion = range(gate["seed_start"], gate["seed_start"] + gate["episodes"])
        progress = range(
            gate["progress_seed_start"],
            gate["progress_seed_start"] + gate["progress_episodes"],
        )
        for name in ("bootstrap", "handoff"):
            spec = self.rl[name]
            seeds = range(spec["seed_start"], spec["seed_start"] + spec["episodes"])
            if max(seeds.start, promotion.start) < min(
                seeds.stop, promotion.stop
            ) or max(seeds.start, progress.start) < min(seeds.stop, progress.stop):
                raise ValueError("Training reference seeds overlap evaluation seeds")
        if max(promotion.start, progress.start) < min(promotion.stop, progress.stop):
            raise ValueError("Progress and promotion evaluation seeds overlap")
        if self.rl["previous_action_source"] != "executed":
            raise ValueError("Only executed-action history is supported")
        if self.rl["training_execution"] not in {"fused", "split"}:
            raise ValueError("training_execution must be fused or split")
        if not 0 < self.rl["reference_replay_fraction"] < 1:
            raise ValueError("Successful reference replay fraction must be in (0,1)")
        self.actor = Actor(
            self.o + self.a,
            self.a,
            tuple(self.rl["actor_hidden_sizes"]),
            tuple(self.rl["encoder_hidden_sizes"]),
            self.rl["latent_dim"],
            self.rl["initial_action_std"],
            self.rl["minimum_action_std"],
            self.rl["maximum_action_std"],
        )
        flash_critic = self.rl.get("flash_critic")
        self.use_flash_critic = flash_critic is not None
        backbone = self.rl.get("critic_backbone", "mlp")
        value = self.rl.get("critic_value", "scalar")
        if backbone not in {"mlp", "residual"} or value not in {
            "scalar",
            "categorical",
        }:
            raise ValueError("Unknown experimental critic backbone or value head")
        self.experimental_critic = backbone != "mlp" or value != "scalar"
        if self.use_flash_critic and (
            "critic_backbone" in self.rl or "critic_value" in self.rl
        ):
            raise ValueError("Choose either flash_critic or the critic ablation")
        if self.use_flash_critic:
            if (
                set(flash_critic) != {"width", "blocks", "bins"}
                or any(
                    type(value) is not int or value < 1
                    for value in flash_critic.values()
                )
                or flash_critic["bins"] < 2
                or not np.isfinite(self.rl["bellman_target_min"])
                or not np.isfinite(self.rl["bellman_target_max"])
                or self.rl["bellman_target_min"] >= self.rl["bellman_target_max"]
            ):
                raise ValueError(
                    "FlashSAC critic requires positive sizes and a finite return range"
                )
            self.critic = FlashSACCritic(
                **flash_critic,
                minimum=self.rl["bellman_target_min"],
                maximum=self.rl["bellman_target_max"],
                discount=self.rl["discount_factor"],
                polyak=self.rl["polyak"],
            )
        elif self.experimental_critic:
            from learning.reinforcement.critic_ablation import ExperimentalCritic

            settings = {
                "critic_bins": 101,
                "critic_residual_width": 256,
                "critic_residual_blocks": 2,
                **self.rl,
                "critic_backbone": backbone,
                "critic_value": value,
            }
            if (
                settings["critic_residual_width"] < 1
                or settings["critic_residual_blocks"] < 1
            ):
                raise ValueError(
                    "Residual critic width and block count must be positive"
                )
            self.critic = ExperimentalCritic(settings)
        else:
            self.critic = TwinQ(
                tuple(self.rl["critic_hidden_sizes"]), self.rl["critic_layer_norm"]
            )
        self.actor_optimizer = optax.adam(self.rl["actor_learning_rate"])
        self.critic_optimizer = optax.adam(self.rl["critic_learning_rate"])
        self.alpha_optimizer = optax.adam(self.rl["entropy_learning_rate"])
        self._step = jax.jit(self.environment_step)
        self._update = jax.jit(self.gradient_update, static_argnames=("batch_size",))
        self._chunks = {}
        self._rollouts = {}

    def features(self, observation, previous):
        return jp.concatenate(
            (
                (observation[..., : self.o] - self.center) / self.scale,
                previous,
                observation[..., self.o : self.o + self.f],
            ),
            axis=-1,
        )

    def teacher(self, features, previous_observation, key, *, reference=None):
        raw = features[..., : self.o] * self.scale + self.center
        policy = self.reference if reference is None else reference
        return policy(
            raw,
            previous_observation,
            features[..., self.o : self.o + self.a],
            features[..., self.o + self.a :],
            key,
        )

    def initialize(self, *, parent=None):
        key, pkey, qkey, reset_key = jax.random.split(
            jax.random.PRNGKey(self.config["seed"]), 4
        )
        env = self.task.reset(jax.random.split(reset_key, self.rl["num_envs"]))
        if env.obs.shape[-1] != self.o * 2 + self.f:
            raise ValueError(
                "Task observable/privileged layout differs from configuration"
            )
        dummy = jp.zeros((1, self.width))
        params = self.actor.init(pkey, dummy) if parent is None else parent
        q = self.critic.init(qkey, dummy, jp.zeros((1, self.a)))
        log_alpha = jp.array(
            np.log(self.rl["initial_entropy_temperature"]), dtype=jp.float32
        )
        return TrainState(
            params,
            q,
            q,
            self.actor_optimizer.init(params),
            self.critic_optimizer.init(
                q["params"] if self.use_flash_critic or self.experimental_critic else q
            ),
            log_alpha,
            self.alpha_optimizer.init(log_alpha),
            env,
            jp.zeros((self.rl["num_envs"], self.a)),
            empty_replay(self.rl["memory_size"], self.width, self.a),
            jp.array(0),
            jp.array(0),
            key,
            jp.array(0),
            jp.array(0),
            admission_counts=(
                dict(
                    admitted=jp.int32(0),
                    successful=jp.int32(0),
                    successful_admitted=jp.int32(0),
                )
                if self.replay_admission is not None
                else None
            ),
        )

    def environment_step(self, state):
        key, action_key, teacher_key, reset_key = jax.random.split(state.rng, 4)
        obs = self.features(state.environment.obs, state.previous_action)
        candidate, _ = sample_action(self.actor, state.policy_params, obs, action_key)
        reference = self.teacher(
            obs, state.environment.obs[..., -self.o :], teacher_key
        )
        q_learner = self.critic.apply(state.target_q_params, obs, candidate)
        q_reference = self.critic.apply(state.target_q_params, obs, reference)
        use_reference = prefer_reference(q_learner, q_reference)
        use_reference = use_reference | (
            state.vector_steps < self.rl["warmup_vector_steps"]
        )
        requested = jp.where(use_reference, reference, candidate)
        following = self.task.step(state.environment, requested)
        executed = self.task.executed(following)
        done = following.done.astype(bool)
        next_previous = jp.where(done[:, None], 0.0, executed)
        transition = dict(
            observation=obs,
            action=executed,
            reward=following.reward,
            discount=1.0 - following.done,
            next_observation=self.features(following.obs, next_previous),
        )
        capacity = self.rl["memory_size"]
        admitted = self.rl["num_envs"]
        admission_counts = state.admission_counts
        if self.replay_admission is None:
            indices = (state.replay_position + jp.arange(admitted)) % capacity
            scatter_mode = "promise_in_bounds"
        else:
            filtering = state.vector_steps >= self.rl["warmup_vector_steps"]

            def select():
                weights = self.replay_admission(transition)
                admission_key = jax.random.fold_in(key, 0)
                if self.replay_admission_count is None:
                    return jax.random.bernoulli(admission_key, weights)
                return weighted_admission_mask(
                    admission_key, weights, self.replay_admission_count
                )

            keep = jax.lax.cond(
                filtering,
                select,
                lambda: jp.ones((self.rl["num_envs"],), dtype=bool),
            )
            offsets = jp.cumsum(keep, dtype=jp.int32)
            admitted = offsets[-1]
            indices = jp.where(
                keep, (state.replay_position + offsets - 1) % capacity, capacity
            )
            scatter_mode = "drop"
            successful = done & (following.reward > 0)
            admission_counts = jax.tree.map(
                lambda total, count: total + jp.where(filtering, count, 0),
                admission_counts,
                dict(
                    admitted=admitted,
                    successful=jp.sum(successful, dtype=jp.int32),
                    successful_admitted=jp.sum(successful & keep, dtype=jp.int32),
                ),
            )
        replay = jax.tree.map(
            lambda buffer, data: buffer.at[indices].set(data, mode=scatter_mode),
            state.replay,
            transition,
        )
        fresh = self.task.reset(jax.random.split(reset_key, self.rl["num_envs"]))

        def reset_slot(old, new):
            if (
                hasattr(old, "ndim")
                and old.ndim
                and old.shape[0] == self.rl["num_envs"]
            ):
                return jp.where(
                    done.reshape((len(done),) + (1,) * (old.ndim - 1)), new, old
                )
            return old

        env = jax.tree.map(reset_slot, following, fresh)
        advantages = q_learner - q_reference
        physical_failure = following.info.get(
            "logging_failure", ~jp.all(jp.isfinite(following.obs), axis=-1)
        ).astype(bool)
        metrics = dict(
            completed=jp.sum(done),
            successes=jp.sum(done & (following.reward > 0)),
            teacher_fraction=jp.mean(use_reference.astype(jp.float32)),
            learner_probability=jp.mean((~use_reference).astype(jp.float32)),
            q1_advantage=jp.mean(advantages[:, 0]),
            q2_advantage=jp.mean(advantages[:, 1]),
            conservative_advantage=jp.mean(jp.min(advantages, axis=-1)),
            learner_disagreement=jp.mean(jp.abs(q_learner[:, 0] - q_learner[:, 1])),
            teacher_disagreement=jp.mean(jp.abs(q_reference[:, 0] - q_reference[:, 1])),
            instant_reward_mean=jp.mean(following.reward),
            instant_reward_min=jp.min(following.reward),
            instant_reward_max=jp.max(following.reward),
            teacher_action_mse=jp.mean((candidate - reference) ** 2),
            executed_saturation=jp.mean((jp.abs(executed) >= 0.999).astype(jp.float32)),
            action_actor_mean=jp.mean(candidate, axis=0),
            action_actor_std=jp.std(candidate, axis=0),
            action_executed_mean=jp.mean(executed, axis=0),
            action_physical_mean=jp.mean(following.info["executed_action"], axis=0),
            _episode_events=jp.stack(
                (following.reward, done, use_reference[:, 0], physical_failure), axis=-1
            ),
            **empty_update_metrics(),
        )
        return state.replace(
            environment=env,
            previous_action=next_previous,
            replay=replay,
            replay_position=(state.replay_position + admitted) % capacity,
            replay_size=jp.minimum(state.replay_size + admitted, capacity),
            admission_counts=admission_counts,
            rng=key,
            vector_steps=state.vector_steps + 1,
        ), metrics

    def update_critic(self, state, batch, next_action, entropy):
        if self.use_flash_critic:
            return self.critic.update(
                state,
                batch,
                next_action,
                entropy,
                self.critic_optimizer,
                report_boundary=True,
            )
        if self.experimental_critic:
            return self.critic.update(
                state, batch, next_action, entropy, self.critic_optimizer
            )
        with self.optimizer_scope("DRLR_selected_action_rescore"):
            selected_q = self.critic.apply(
                state.target_q_params, batch["next_observation"], next_action
            )
        value = jp.min(selected_q, axis=-1) - entropy
        target = jp.clip(
            batch["reward"] + self.rl["discount_factor"] * batch["discount"] * value,
            self.rl["bellman_target_min"],
            self.rl["bellman_target_max"],
        )
        target = jax.lax.stop_gradient(target)

        def q_loss(params):
            prediction = self.critic.apply(
                params, batch["observation"], batch["action"]
            )
            error = prediction - target[:, None]
            return 0.5 * jp.mean(error**2), prediction

        (critic_loss, prediction), gradient = jax.value_and_grad(q_loss, has_aux=True)(
            state.q_params
        )
        changes, q_opt = self.critic_optimizer.update(
            gradient, state.critic_optimizer, state.q_params
        )
        q_params = optax.apply_updates(state.q_params, changes)
        target_q = optax.incremental_update(
            q_params, state.target_q_params, self.rl["polyak"]
        )
        boundary = jp.mean(
            (target <= self.rl["bellman_target_min"])
            | (target >= self.rl["bellman_target_max"])
        )
        return q_params, target_q, q_opt, critic_loss, prediction, target, boundary

    def sample_update_batch(self, state, reference_replay, batch_size):
        with self.optimizer_scope("DRLR_replay_sampling"):
            key, online_key, reference_key, target_key, teacher_key, actor_key = (
                jax.random.split(state.rng, 6)
            )
            reference_count = round(batch_size * self.rl["reference_replay_fraction"])
            online_count = batch_size - reference_count
            online_indices = jax.random.randint(
                online_key, (online_count,), 0, state.replay_size
            )
            reference_indices = jax.random.randint(
                reference_key, (reference_count,), 0, len(reference_replay["reward"])
            )
            batch = jax.tree.map(
                lambda online, ref: jp.concatenate(
                    (online[online_indices], ref[reference_indices])
                ),
                state.replay,
                reference_replay,
            )
        return batch, online_count, (key, target_key, teacher_key, actor_key)

    def target_teacher(self, batch, key, vector_steps):
        with self.optimizer_scope("DRLR_target_DP_inference"):
            previous_raw = (
                batch["observation"][..., : self.o] * self.scale + self.center
            )

            def sample(reference):
                return self.teacher(
                    batch["next_observation"], previous_raw, key, reference=reference
                )

            if self.target_reference is self.reference:
                return sample(self.reference)
            return jax.lax.cond(
                vector_steps <= self.rl["warmup_vector_steps"],
                lambda: sample(self.reference),
                lambda: sample(self.target_reference),
            )

    def gradient_update(self, state, reference_replay, *, batch_size=None):
        batch_size = self.rl["batch_size"] if batch_size is None else batch_size
        batch, online_count, (key, target_key, teacher_key, actor_key) = (
            self.sample_update_batch(state, reference_replay, batch_size)
        )
        reference_count = batch_size - online_count
        with self.optimizer_scope("DRLR_target_learner_action"):
            alpha = jp.exp(state.log_alpha)
            candidate, log_prob = sample_action(
                self.actor, state.policy_params, batch["next_observation"], target_key
            )
        teacher = self.target_teacher(batch, teacher_key, state.vector_steps)
        with self.optimizer_scope("DRLR_target_critic_scoring"):
            q_rl = self.critic.apply(
                state.target_q_params, batch["next_observation"], candidate
            )
            q_ref = self.critic.apply(
                state.target_q_params, batch["next_observation"], teacher
            )
            use_reference = prefer_reference(q_rl, q_ref) | (
                state.vector_steps <= self.rl["warmup_vector_steps"]
            )
            next_action = jp.where(use_reference, teacher, candidate)
            entropy = jp.where(use_reference[:, 0], 0.0, alpha * log_prob)
        with self.optimizer_scope("DRLR_critic_update"):
            q_params, target_q, q_opt, critic_loss, prediction, target, boundary = (
                self.update_critic(state, batch, next_action, entropy)
            )
        error = prediction - target[:, None]

        def actor_loss(params):
            action, probability = sample_action(
                self.actor, params, batch["observation"], actor_key
            )
            value = self.critic.apply(q_params, batch["observation"], action)
            return jp.mean(alpha * probability - jp.min(value, axis=-1)), probability

        def update_actor(_):
            (loss, probability), gradient = jax.value_and_grad(
                actor_loss, has_aux=True
            )(state.policy_params)
            changes, optimizer = self.actor_optimizer.update(
                gradient, state.actor_optimizer, state.policy_params
            )
            return (
                optax.apply_updates(state.policy_params, changes),
                optimizer,
                loss,
                probability,
            )

        def frozen_actor(_):
            _, probability = sample_action(
                self.actor, state.policy_params, batch["observation"], actor_key
            )
            return (
                state.policy_params,
                state.actor_optimizer,
                jp.array(0.0),
                probability,
            )

        with self.optimizer_scope("DRLR_actor_update"):
            params, actor_opt, loss, probability = jax.lax.cond(
                state.vector_steps <= self.rl["warmup_vector_steps"],
                frozen_actor,
                update_actor,
                None,
            )
        log_alpha, alpha_opt = state.log_alpha, state.alpha_optimizer
        if not self.rl["freeze_entropy_temperature"]:

            def temperature_loss(value):
                return jp.mean(
                    jp.exp(value) * jax.lax.stop_gradient(-probability + self.a)
                )

            def update_temperature(values):
                value, optimizer_state = values
                gradient = jax.grad(temperature_loss)(value)
                changes, optimizer_state = self.alpha_optimizer.update(
                    gradient, optimizer_state, value
                )
                return optax.apply_updates(value, changes), optimizer_state

            log_alpha, alpha_opt = jax.lax.cond(
                state.vector_steps <= self.rl["warmup_vector_steps"],
                lambda values: values,
                update_temperature,
                (log_alpha, alpha_opt),
            )
        return state.replace(
            policy_params=params,
            q_params=q_params,
            target_q_params=target_q,
            actor_optimizer=actor_opt,
            critic_optimizer=q_opt,
            log_alpha=log_alpha,
            alpha_optimizer=alpha_opt,
            rng=key,
            updates=state.updates + 1,
        ), dict(
            actor_loss=loss,
            critic_loss=critic_loss,
            bellman_target_boundary_fraction=boundary,
            bellman_target_mean=jp.mean(target),
            bellman_target_min=jp.min(target),
            bellman_target_max=jp.max(target),
            q1_mean=jp.mean(prediction[:, 0]),
            q2_mean=jp.mean(prediction[:, 1]),
            td_error_rms=jp.sqrt(jp.mean(error**2)),
            q_below_zero_fraction=jp.mean((prediction < 0).astype(jp.float32)),
            rl_q_mean=jp.mean(jp.min(q_rl, axis=-1)),
            il_q_mean=jp.mean(jp.min(q_ref, axis=-1)),
            sample_reward_sum=jp.sum(batch["reward"]),
            sample_positive_count=jp.sum(batch["reward"] > 0).astype(jp.float32),
            sample_positive_fraction=jp.mean((batch["reward"] > 0).astype(jp.float32)),
            zero_positive_batch_fraction=(~jp.any(batch["reward"] > 0)).astype(
                jp.float32
            ),
            online_reward_sum=jp.sum(batch["reward"][:online_count]),
            online_positive_fraction=jp.sum(batch["reward"][:online_count] > 0)
            / max(online_count, 1),
            online_zero_positive_fraction=(
                (online_count > 0) & ~jp.any(batch["reward"][:online_count] > 0)
            ).astype(jp.float32),
            reference_reward_sum=jp.sum(batch["reward"][online_count:]),
            reference_positive_fraction=jp.sum(batch["reward"][online_count:] > 0)
            / max(reference_count, 1),
            reference_zero_positive_fraction=(
                (reference_count > 0) & ~jp.any(batch["reward"][online_count:] > 0)
            ).astype(jp.float32),
            reference_sample_fraction=jp.asarray(
                reference_count / batch_size, jp.float32
            ),
            _updates=jp.array(1.0),
        )

    def updates_at_step(self, vector_step):
        warmup = self.rl["warmup_vector_steps"]
        after_warmup = vector_step > warmup
        reference_updates = self.warmup_gradient_steps + after_warmup * (
            self.rl["gradient_steps"] - self.warmup_gradient_steps
        )
        reference_width = self.update_reference_num_envs
        width = self.rl["num_envs"]
        if width == reference_width:
            return reference_updates

        # Count newly due updates within each phase, independent of chunk boundaries.
        phase_step = vector_step - after_warmup * warmup
        previous = (phase_step - 1) % reference_width
        rate = width * reference_updates
        due = (previous + 1) * rate // reference_width
        completed = previous * rate // reference_width
        return due - completed

    def train_chunk(self, state, reference, steps):
        if self.rl["training_execution"] == "split":
            metrics = []
            for _ in range(steps):
                state, metric = self._step(state)
                vector_step = int(state.vector_steps)
                count = self.updates_at_step(vector_step)
                batch_size = (
                    self.warmup_batch_size
                    if vector_step <= self.rl["warmup_vector_steps"]
                    else self.rl["batch_size"]
                )
                update_metrics = []
                for _ in range(count):
                    state, losses = self._update(
                        state, reference, batch_size=batch_size
                    )
                    update_metrics.append(losses)
                losses = (
                    jax.tree.map(
                        lambda *values: jp.sum(jp.stack(values), axis=0),
                        *update_metrics,
                    )
                    if update_metrics
                    else empty_update_metrics()
                )
                metrics.append({**metric, **losses})
            stacked = jax.tree.map(lambda *values: jp.stack(values), *metrics)
            return state, summarize_metrics(stacked)
        return self.fused_train_chunk(steps)(state, reference)

    def fused_train_chunk(self, steps):
        if steps not in self._chunks:

            def chunk(state, reference):
                def body(state, _):
                    with self.optimizer_scope("DRLR_rollout"):
                        state, metrics = self.environment_step(state)
                    count = self.updates_at_step(state.vector_steps)

                    def learn(s):
                        if self.warmup_batch_size == self.rl["batch_size"]:
                            return self.gradient_update(s, reference)
                        return jax.lax.cond(
                            s.vector_steps <= self.rl["warmup_vector_steps"],
                            lambda x: self.gradient_update(
                                x, reference, batch_size=self.warmup_batch_size
                            ),
                            lambda x: self.gradient_update(x, reference),
                            s,
                        )

                    def update(carry, i):
                        def skip(s):
                            return s, empty_update_metrics()

                        return jax.lax.cond(
                            i >= count,
                            skip,
                            learn,
                            carry,
                        )

                    state, losses = jax.lax.scan(
                        update, state, jp.arange(self.max_updates_per_step)
                    )
                    return state, {
                        **metrics,
                        **jax.tree.map(lambda value: jp.sum(value, axis=0), losses),
                    }

                state, metrics = jax.lax.scan(body, state, None, length=steps)
                return state, summarize_metrics(metrics)

            self._chunks[steps] = jax.jit(chunk)
        return self._chunks[steps]

    def rollout(self, params, *, episodes, seed_start, capture=False):
        settings = (episodes, capture)
        if settings not in self._rollouts:

            def action(norm, params, obs, previous, valid, key):
                features = self.features(obs, previous)
                mean, _ = self.actor.apply(params, features)
                return jp.tanh(mean)

            self._rollouts[settings] = make_policy_rollout_runner(
                self.task,
                jax.jit(action),
                self.features,
                episodes=episodes,
                batch_size=self.rl["evaluation_gate"]["batch_size"],
                episode_length=self.config["task"]["env"]["episode_length"],
                action_size=self.a,
                capture_successes=capture,
                execution="compiled",
                chunk_steps=self.rl["chunk_steps"],
            )
        summary, paths = self._rollouts[settings](
            SimpleNamespace(normalizer_state=(), policy_params=params),
            seed_start=seed_start,
        )
        return {**summary, "evaluation_policy": "learner_only"}, paths

    def save_actor(self, path, state):
        path = Path(path)
        path.write_bytes(flax.serialization.to_bytes(state.policy_params))
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    contract=self.task.contract.to_dict(),
                    config=self.config,
                    center=np.asarray(self.center).tolist(),
                    scale=np.asarray(self.scale).tolist(),
                ),
                indent=2,
            )
        )


def replay_from_paths(paths):
    if not paths:
        raise ValueError("Successful reference replay cannot be empty")
    result = {
        key: []
        for key in ("observation", "action", "reward", "discount", "next_observation")
    }
    for length, observation, action, following, reward in paths:
        result["observation"].append(observation)
        result["action"].append(action)
        result["reward"].append(reward)
        result["discount"].append(np.r_[np.ones(length - 1), 0.0].astype(np.float32))
        result["next_observation"].append(following)
    return {key: jp.asarray(np.concatenate(values)) for key, values in result.items()}


def train_drlr2(config, output_dir):
    from learning.reinforcement.recursive import train_recursive

    return train_recursive(config, output_dir)
