"""Brax PPO augmented by learned-model differentiable policy improvement.

This is a state-input SuperMIMIC-style extension, not a claim of paper parity.
Real-data PPO stays intact. Model/auxiliary actor optimizers are independent.
"""

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jp
import optax
from flax import serialization, struct

from envs.playground_model_data import ModelDataWrapper
from learning.supermimic.networks import WorldModel
from learning.supermimic.objectives import survival_return


@struct.dataclass
class AugmentationState:
    model: object
    model_opt: object
    actor_opt: object
    replay: object
    cursor: object
    size: object
    imagined: object
    fitted: object


def validate_options(config):
    options = config["augmentation"]
    for name in (
        "replay_sequences",
        "insert_sequences",
        "window_steps",
        "model_updates",
        "model_batch_size",
        "imagination_batch_size",
        "horizon_steps",
        "warmup_transitions",
    ):
        if type(options[name]) is not int or options[name] < 1:
            raise ValueError(f"augmentation.{name} must be a positive integer")
    if options["insert_sequences"] > options["replay_sequences"]:
        raise ValueError("Replay must hold at least one inserted batch")
    if options["window_steps"] > config["ppo"]["unroll_length"]:
        raise ValueError("Model window exceeds PPO unroll")
    if config["ppo"]["num_envs"] < 2:
        raise ValueError("Need separate model training and holdout trajectories")
    if (
        config["ppo"]["num_envs"]
        != config["ppo"]["batch_size"] * config["ppo"]["num_minibatches"]
    ):
        raise ValueError(
            "Model holdout requires one unroll per environment per PPO batch"
        )
    if options["observation_clip_std"] <= 0:
        raise ValueError("Imagined observation clip must be positive")
    if config["ppo"]["action_repeat"] != 1:
        raise ValueError("Model targets require action_repeat=1")
    if config["execution"]["max_devices_per_host"] != 1:
        raise ValueError("SuperMIMIC pilot currently supports one GPU")
    for name in ("model_learning_rate", "actor_learning_rate", "actor_weight"):
        if not 0 < options[name] <= 1:
            raise ValueError(f"augmentation.{name} must be in (0, 1]")
    if not 0 < options["holdout_fraction"] < 0.5:
        raise ValueError("Model holdout fraction must be in (0, 0.5)")


class SuperMimic:
    extra_fields = ModelDataWrapper.extra_fields

    def __init__(self, config, task):
        validate_options(config)
        self.counters = {}
        self.restore_bytes = None
        self.options = config["augmentation"]
        self.task = task
        self.gamma = config["ppo"]["discounting"]
        self.reward_scale = config["ppo"]["reward_scaling"]
        self.scale = jp.asarray(task.model_spec["state_scale"])
        self.state_size = len(self.scale)
        self.action_size = task.action_size
        self.model = WorldModel(self.state_size, tuple(self.options["model_widths"]))
        self.model_optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(self.options["model_learning_rate"]),
        )
        self.actor_optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(self.options["actor_learning_rate"]),
        )

    def initialize(self, key, policy):
        model = self.model.init(
            key,
            jp.zeros((1, self.state_size)),
            jp.zeros((1, self.action_size)),
            jp.zeros((1, 1)),
            jp.zeros((1, 1)),
            method=self.model.initialize,
        )
        shape = (self.options["replay_sequences"], self.options["window_steps"])
        replay = {
            name: jp.zeros((*shape, size))
            for name, size in (
                ("state", self.state_size),
                ("next_state", self.state_size),
                ("action", self.action_size),
                ("executed", self.action_size),
            )
        }
        replay.update(
            {name: jp.zeros(shape) for name in ("reward", "terminal", "done")}
        )
        state = AugmentationState(
            model,
            self.model_optimizer.init(model),
            self.actor_optimizer.init(policy),
            replay,
            jp.array(0),
            jp.array(0),
            jp.array(0, jp.int32),
            jp.array(0, jp.int32),
        )

        if self.restore_bytes is not None:
            saved = serialization.from_bytes(self.snapshot(state), self.restore_bytes)
            state = state.replace(
                model=saved["model"],
                model_opt=saved["model_optimizer"],
                actor_opt=saved["actor_optimizer"],
                imagined=saved["imagined"],
                fitted=saved["fitted"],
            )
        return state

    @staticmethod
    def snapshot(state):
        return dict(
            model=state.model,
            model_optimizer=state.model_opt,
            actor_optimizer=state.actor_opt,
            imagined=state.imagined,
            fitted=state.fitted,
        )

    def prepare_restore(self, lineage):
        if not lineage.get("checkpoint"):
            return
        source = Path(lineage["source_run"])
        reference = json.loads((source / "reference_config.json").read_text())
        if reference.get("augmentation") != self.options:
            raise ValueError("Continuation augmentation settings differ")
        if reference.get("augmentation_model_spec") != self.task.model_spec:
            raise ValueError("Continuation world-model contract differs")
        step = Path(lineage["checkpoint"]).name
        path = source / "world_models" / f"{step}.msgpack"
        self.restore_bytes = path.read_bytes()
        lineage.update(
            world_model_checkpoint=str(path),
            world_model_sha256=hashlib.sha256(self.restore_bytes).hexdigest(),
            world_model_restored=True,
            auxiliary_optimizers_restored=True,
            replay_restored=False,
            augmentation_rewarmup_transitions=self.options["warmup_transitions"],
        )

    def predict(self, params, state, action):
        context = jp.zeros((*state.shape[:-1], 1))
        following = self.model.apply(params, state / self.scale, action, context)
        following = jax.vmap(self.task.model_transition)(
            following * self.scale, state, action
        )
        following = jax.vmap(self.task.model_project)(following)
        reward, logit = self.model.apply(
            params,
            state / self.scale,
            action,
            following / self.scale,
            context,
            context,
            method=self.model.outcomes,
        )
        return following, reward, logit

    def model_loss(self, params, batch):
        def step(carry, transition):
            state, alive = carry
            following, reward, logit = self.predict(params, state, transition["action"])
            error = jp.mean(
                ((following - transition["next_state"]) / self.scale) ** 2, axis=-1
            )
            reward_error = (reward - transition["reward"]) ** 2
            terminal_error = optax.sigmoid_binary_cross_entropy(
                logit, transition["terminal"]
            )
            errors = jp.stack((error, reward_error, terminal_error), axis=-1)
            return (following, alive * (1 - transition["done"])), (
                jp.sum(errors * alive[:, None], axis=0),
                jp.sum(alive),
            )

        _, (sums, weights) = jax.lax.scan(
            step,
            (batch["state"][:, 0], jp.ones(batch["state"].shape[0])),
            jax.tree.map(lambda x: jp.swapaxes(x, 0, 1), batch),
        )
        parts = jp.sum(sums, axis=0) / jp.maximum(jp.sum(weights), 1)
        return jp.sum(parts), parts

    def windows(self, data, key, count, *, holdout=False):
        extras = data.extras["state_extras"]
        batch = dict(
            state=extras["sm_before"],
            next_state=extras["sm_after"],
            action=data.action,
            executed=extras["sm_executed"],
            reward=data.reward,
            terminal=extras["sm_terminal"],
            done=1 - data.discount,
        )
        n, length = data.reward.shape
        split = min(n - 1, max(1, int(n * (1 - self.options["holdout_fraction"]))))
        lane_key, time_key = jax.random.split(key)
        lanes = jax.random.randint(
            lane_key, (count,), split if holdout else 0, n if holdout else split
        )
        start = jax.random.randint(
            time_key, (count,), 0, length - self.options["window_steps"] + 1
        )
        times = start[:, None] + jp.arange(self.options["window_steps"])
        return jax.tree.map(lambda x: x[lanes[:, None], times], batch)

    def imagined_observation(self, state, normalizer):
        observation = {
            "state": state[:, 100:157],
            "privileged_state": state[:, 100:228],
        }
        # Learned noisy observations can stray far outside real-data support,
        # especially in channels whose real variance is zero. Bound ONLY imagined
        # network inputs; real PPO/evaluation and their normalization are unchanged.
        radius = self.options["observation_clip_std"]
        return {
            name: jp.clip(
                value,
                normalizer.mean[name] - radius * normalizer.std[name],
                normalizer.mean[name] + radius * normalizer.std[name],
            )
            for name, value in observation.items()
        }

    def actor_loss(self, actor, model, critic, normalizer, starts, network):
        # Model/critic parameters are frozen, while their input Jacobians remain
        # live so gradients pass through dynamics and the terminal bootstrap.
        def step(state, _):
            obs = self.imagined_observation(state, normalizer)
            logits = network.policy_network.apply(normalizer, actor, obs)
            action = network.parametric_action_distribution.mode(logits)
            following, reward, logit = self.predict(model, state, action)
            return following, (reward * self.reward_scale, jax.nn.sigmoid(logit))

        final, (reward, terminal) = jax.lax.scan(
            step, starts, None, length=self.options["horizon_steps"]
        )
        obs = self.imagined_observation(final, normalizer)
        value = network.value_network.apply(normalizer, critic, obs)
        return -jp.mean(survival_return(reward, terminal, value, self.gamma))

    def update(self, state, params, normalizer, data, key, network, real_steps):
        insert_key, fit_key, holdout_key, actor_key = jax.random.split(key, 4)
        inserted = self.windows(data, insert_key, self.options["insert_sequences"])
        indices = (
            state.cursor + jp.arange(self.options["insert_sequences"])
        ) % self.options["replay_sequences"]
        replay = jax.tree.map(lambda x, y: x.at[indices].set(y), state.replay, inserted)
        size = jp.minimum(state.size + len(indices), self.options["replay_sequences"])

        def fit(carry, fit_key):
            model, optimizer = carry
            indices = jax.random.randint(
                fit_key, (self.options["model_batch_size"],), 0, size
            )
            batch = jax.tree.map(lambda x: x[indices], replay)
            (loss, parts), grad = jax.value_and_grad(self.model_loss, has_aux=True)(
                model, batch
            )
            updates, optimizer = self.model_optimizer.update(grad, optimizer, model)
            return (optax.apply_updates(model, updates), optimizer), (loss, parts)

        (model, model_opt), (losses, parts) = jax.lax.scan(
            fit,
            (state.model, state.model_opt),
            jax.random.split(fit_key, self.options["model_updates"]),
        )
        holdout = self.windows(
            data, holdout_key, self.options["model_batch_size"], holdout=True
        )
        holdout_loss, holdout_parts = self.model_loss(model, holdout)
        indices = jax.random.randint(
            actor_key, (self.options["imagination_batch_size"],), 0, size
        )
        starts = replay["state"][indices, 0]

        def improve(_):
            def objective(actor):
                return (
                    self.actor_loss(
                        actor,
                        jax.lax.stop_gradient(model),
                        jax.lax.stop_gradient(params.value),
                        normalizer,
                        starts,
                        network,
                    )
                    * self.options["actor_weight"]
                )

            loss, gradient = jax.value_and_grad(objective)(params.policy)
            norm = optax.global_norm(gradient)
            # Reject a nonfinite auxiliary update; report it, never poison PPO.
            finite = jp.isfinite(loss) & jp.isfinite(norm)

            def apply(_):
                updates, optimizer = self.actor_optimizer.update(
                    gradient, state.actor_opt, params.policy
                )
                return optax.apply_updates(params.policy, updates), optimizer

            policy, optimizer = jax.lax.cond(
                finite, apply, lambda _: (params.policy, state.actor_opt), None
            )
            return policy, optimizer, loss, norm, (~finite).astype(jp.float32)

        enabled = real_steps >= self.options["warmup_transitions"]
        policy, actor_opt, actor_loss, grad_norm, rejected = jax.lax.cond(
            enabled,
            improve,
            lambda _: (
                params.policy,
                state.actor_opt,
                jp.array(0.0),
                jp.array(0.0),
                jp.array(0.0),
            ),
            None,
        )
        imagined = (
            state.imagined
            + enabled.astype(jp.int32)
            * self.options["imagination_batch_size"]
            * self.options["horizon_steps"]
        )
        fitted = (
            state.fitted
            + self.options["model_updates"]
            * self.options["model_batch_size"]
            * self.options["window_steps"]
        )
        state = state.replace(
            model=model,
            model_opt=model_opt,
            actor_opt=actor_opt,
            replay=replay,
            size=size,
            cursor=(state.cursor + self.options["insert_sequences"])
            % self.options["replay_sequences"],
            imagined=imagined,
            fitted=fitted,
        )
        metrics = dict(
            model_loss=jp.mean(losses),
            model_state_loss=jp.mean(parts[:, 0]),
            model_reward_loss=jp.mean(parts[:, 1]),
            holdout_loss=holdout_loss,
            holdout_state_loss=holdout_parts[0],
            holdout_reward_loss=holdout_parts[1],
            holdout_terminal_loss=holdout_parts[2],
            actor_loss=actor_loss,
            actor_grad_norm=grad_norm,
            rejected_actor_update=rejected,
            imagined_transitions=imagined,
            model_fit_transitions=fitted,
            actor_update_enabled=enabled.astype(jp.float32),
        )
        return (
            params.replace(policy=policy),
            state,
            {f"supermimic/{k}": v for k, v in metrics.items()},
        )

    def save(self, path, step, state):
        # Policy checkpoints remain native Brax; this sidecar records model,
        # optimizers and counters. Replay is transient and intentionally omitted.
        path = Path(path).parent / "world_models"
        path.mkdir(exist_ok=True)
        self.counters = dict(
            imagined_transitions=int(state.imagined),
            model_fit_transitions=int(state.fitted),
        )
        saved = self.snapshot(state)
        (path / f"{step:012d}.msgpack").write_bytes(serialization.to_bytes(saved))
