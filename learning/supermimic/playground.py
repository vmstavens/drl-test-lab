"""Learned-simulator actor–critic: real data fits dynamics, imagined data fits policy.

No PPO loss or hybrid update is called. Reuses the prototype's survival return,
GAE targets, learned dynamics and bounded GPU replay, with Brax network/checkpoint
compatibility and the unmodified upstream training environment/wrappers.
"""

import functools
import importlib.metadata
import json
import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import optax
from brax.training import acting
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, losses, networks
from mujoco_playground import wrapper

from envs.playground_baseline import load_reference_environment, upstream_clip_keyword
from envs.playground_model_v2 import CleanModelDataWrapper as ModelDataWrapper
from envs.playground_model_v2 import CleanReorientModel as PlaygroundReorientTask
from learning.baselines.brax_compat import release_warp_graphs
from learning.baselines.playground_ppo import validate_config as validate_reference
from learning.baselines.supermimic import SuperMimic
from learning.baselines.validation import make_policy_evaluator, selection_score
from learning.supermimic.compilation import CompiledKernel
from learning.supermimic.metrics import MetricsWriter
from learning.supermimic.objectives import lambda_returns, survival_return


def critic_regression_loss(values, targets):
    """Paper Eq. 3: every imagined state contributes, without survival weights."""
    return jp.mean((values - jax.lax.stop_gradient(targets)) ** 2)


def validate_config(config):
    validate_reference(config)
    if config["continuation"]["run"] is not None:
        raise ValueError("The model-based pilot currently requires a fresh start")
    options = config["model_based"]
    for name in (
        "collect_steps",
        "warmup_iterations",
        "minimum_actor_updates",
        "max_iterations",
        "evaluation_interval",
        "log_interval",
        "critic_epochs",
        "critic_minibatches",
        "benchmark_repeats",
    ):
        if type(options[name]) is not int or options[name] < 1:
            raise ValueError(f"model_based.{name} must be a positive integer")
    if options["collect_steps"] < config["augmentation"]["window_steps"]:
        raise ValueError("Collection must contain a model-fitting window")
    if options["collect_steps"] < config["augmentation"]["horizon_steps"]:
        raise ValueError("Collection must cover the full imagination horizon")
    gate = options["qualification"]
    for name, value in gate.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid qualification.{name}")
    for name in (
        "interval",
        "consecutive_passes",
        "max_failures",
        "deadline_iterations",
    ):
        if type(gate[name]) is not int:
            raise ValueError(f"qualification.{name} must be an integer")
    for name, value in options["stability"].items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid stability.{name}")
    if options["max_iterations"] <= options["warmup_iterations"]:
        raise ValueError("Pilot must include imagined policy updates after warmup")
    if (
        not options["max_elapsed_seconds"] > 0
        or not options["critic_learning_rate"] > 0
    ):
        raise ValueError("Time budget and critic learning rate must be positive")
    if not 0 <= options["gae_lambda"] <= 1 or not options["action_noise"] > 0:
        raise ValueError("Invalid GAE lambda or collection action noise")
    samples = (
        config["augmentation"]["imagination_batch_size"]
        * config["augmentation"]["horizon_steps"]
    )
    if samples % options["critic_minibatches"]:
        raise ValueError("Imagined batch must divide into critic minibatches")
    if config["ppo"]["reward_scaling"] != 1.0 or config["ppo"]["discounting"] != 0.99:
        raise ValueError(
            "V2 stability bounds require reward_scaling=1 and discounting=0.99"
        )
    if not config["ppo"]["normalize_observations"]:
        raise ValueError("This pilot uses real-data observation normalization")
    if not config["pilot"]["enabled"]:
        raise ValueError("Model-based pilot requires validation")


class ModelBasedLearner(SuperMimic):
    """Only dynamics utilities are inherited; the hybrid update is never invoked."""

    model_contract_version = 2

    def __init__(self, config, task, network):
        if task.model_spec.get("version") != self.model_contract_version:
            raise ValueError(
                "Pure model-based training requires model contract version "
                f"{self.model_contract_version}"
            )
        super().__init__(config, task)
        self.schedule = config["model_based"]
        self.network = network
        self.actor_optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.clip(0.1),
            optax.adam(self.options["actor_learning_rate"], b1=0.9, b2=0.95),
        )
        self.critic_optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(self.schedule["critic_learning_rate"]),
        )

    def predict(self, params, state, action, goal_velocity=None):
        context = jp.zeros((*state.shape[:-1], 1))
        predicted = (
            self.model.apply(params, state / self.scale, action, context) * self.scale
        )
        if goal_velocity is None:
            goal_velocity = jp.full((*state.shape[:-1], 3), 3.0)
        following = jax.vmap(self.task.model_transition)(
            predicted, state, action, goal_velocity
        )
        reward, logit = self.model.apply(
            params,
            state / self.scale,
            action,
            following / self.scale,
            context,
            context,
            method=self.model.outcomes,
        )
        # Smooth upper bound derived from the native reward; no artificial lower
        # bound. Large negative predictions are caught by the stability checks.
        reward = 100.275 - jax.nn.softplus(100.275 - reward)
        return following, reward, logit

    def model_loss(self, params, batch):
        def step(carry, transition):
            state, alive = carry
            following, reward, logit = self.predict(
                params, state, transition["action"], transition["next_state"][:, 65:68]
            )
            errors = jp.stack(
                (
                    jp.mean(
                        ((following - transition["next_state"]) / self.scale) ** 2,
                        axis=-1,
                    ),
                    (reward - transition["reward"]) ** 2,
                    optax.sigmoid_binary_cross_entropy(logit, transition["terminal"]),
                ),
                axis=-1,
            )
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

    def imagined_observation(self, state, normalizer, key=None):
        if key is None:
            return super().imagined_observation(state, normalizer)
        observation = self.task.noisy_observation(state, key)
        radius = self.options["observation_clip_std"]
        return {
            name: jp.clip(
                value,
                normalizer.mean[name] - radius * normalizer.std[name],
                normalizer.mean[name] + radius * normalizer.std[name],
            )
            for name, value in observation.items()
        }

    def validate_rollout(self, model, data):
        """Logged-action, full-horizon prediction on lanes excluded from replay."""
        extra = data.extras["state_extras"]
        n = len(data.reward)
        split = min(n - 1, max(1, int(n * (1 - self.options["holdout_fraction"]))))
        horizon = self.options["horizon_steps"]
        batch = dict(
            action=data.action[split:, :horizon],
            reward=data.reward[split:, :horizon],
            terminal=extra["sm_terminal"][split:, :horizon],
            done=1 - data.discount[split:, :horizon],
            following=extra["sm_after"][split:, :horizon],
        )

        def step(carry, transition):
            state, alive = carry
            following, reward, logit = self.predict(
                model, state, transition["action"], transition["following"][:, 65:68]
            )
            error = (following - transition["following"]) / self.scale
            errors = jp.stack(
                (
                    jp.mean(error[:, :45] ** 2, axis=-1),
                    jp.mean(error[:, 100:] ** 2, axis=-1),
                    (reward - transition["reward"]) ** 2,
                    optax.sigmoid_binary_cross_entropy(logit, transition["terminal"]),
                ),
                axis=-1,
            )
            return (following, alive * (1 - transition["done"])), (
                jp.sum(errors * alive[:, None], axis=0) / jp.maximum(jp.sum(alive), 1),
                jp.max(jp.abs(following / self.scale)),
            )

        _, (errors, maximum) = jax.lax.scan(
            step,
            (extra["sm_before"][split:, 0], jp.ones(n - split)),
            jax.tree.map(lambda x: jp.swapaxes(x, 0, 1), batch),
        )
        result = dict(
            rollout_physics_rmse=jp.sqrt(jp.mean(errors[:, 0])),
            rollout_observation_rmse=jp.sqrt(jp.mean(errors[:, 1])),
            rollout_reward_rmse=jp.sqrt(jp.mean(errors[:, 2])),
            rollout_terminal_bce=jp.mean(errors[:, 3]),
            rollout_state_abs_max=jp.max(maximum),
        )
        for step_number in sorted({1, min(4, horizon), min(8, horizon), horizon}):
            result[f"rollout_step_{step_number}_physics_rmse"] = jp.sqrt(
                errors[step_number - 1, 0]
            )
            result[f"rollout_step_{step_number}_reward_rmse"] = jp.sqrt(
                errors[step_number - 1, 2]
            )
        return result

    def fit(self, state, data, key):
        insert_key, fit_key, holdout_key = jax.random.split(key, 3)
        inserted = self.windows(data, insert_key, self.options["insert_sequences"])
        indices = (
            state.cursor + jp.arange(self.options["insert_sequences"])
        ) % self.options["replay_sequences"]
        replay = jax.tree.map(lambda x, y: x.at[indices].set(y), state.replay, inserted)
        size = jp.minimum(state.size + len(indices), self.options["replay_sequences"])

        def fit_once(carry, key):
            model, optimizer = carry
            indices = jax.random.randint(
                key, (self.options["model_batch_size"],), 0, size
            )
            batch = jax.tree.map(lambda x: x[indices], replay)
            (loss, parts), grad = jax.value_and_grad(self.model_loss, has_aux=True)(
                model, batch
            )
            updates, optimizer = self.model_optimizer.update(grad, optimizer, model)
            return (optax.apply_updates(model, updates), optimizer), (loss, parts)

        (model, optimizer), (loss, parts) = jax.lax.scan(
            fit_once,
            (state.model, state.model_opt),
            jax.random.split(fit_key, self.options["model_updates"]),
        )
        heldout = self.windows(
            data, holdout_key, self.options["model_batch_size"], holdout=True
        )
        _, holdout_parts = self.model_loss(model, heldout)
        return state.replace(
            model=model,
            model_opt=optimizer,
            replay=replay,
            size=size,
            cursor=(state.cursor + self.options["insert_sequences"])
            % self.options["replay_sequences"],
            fitted=state.fitted
            + self.options["model_updates"]
            * self.options["model_batch_size"]
            * self.options["window_steps"],
        ), dict(
            model_loss=jp.mean(loss),
            model_state_mse=jp.mean(parts[:, 0]),
            holdout_state_mse=holdout_parts[0],
            holdout_reward_mse=holdout_parts[1],
            holdout_terminal_bce=holdout_parts[2],
        )

    def imagine(self, actor, model, normalizer, starts, key=None):
        key = jax.random.PRNGKey(0) if key is None else key

        def step(state, key):
            noise_key, goal_key = jax.random.split(key)
            obs = self.imagined_observation(state, normalizer, noise_key)
            logits = self.network.policy_network.apply(normalizer, actor, obs)
            action = self.network.parametric_action_distribution.mode(logits)
            goal_velocity = jax.random.uniform(
                goal_key, (len(state), 3), minval=1, maxval=5
            )
            following, reward, logit = self.predict(model, state, action, goal_velocity)
            return following, (
                state,
                reward * self.reward_scale,
                jax.nn.sigmoid(logit),
                obs,
            )

        return jax.lax.scan(
            step, starts, jax.random.split(key, self.options["horizon_steps"])
        )

    def improve(self, state, params, critic_opt, normalizer, key):
        start_key, critic_key, noise_key, final_key = jax.random.split(key, 4)
        indices = jax.random.randint(
            start_key, (self.options["imagination_batch_size"],), 0, state.size
        )
        starts = state.replay["state"][indices, 0]
        model = jax.lax.stop_gradient(state.model)
        critic = jax.lax.stop_gradient(params.value)

        def objective(actor):
            final, rollout = self.imagine(actor, model, normalizer, starts, noise_key)
            final_value = self.network.value_network.apply(
                normalizer,
                critic,
                self.imagined_observation(final, normalizer, final_key),
            )
            return -jp.mean(
                survival_return(rollout[1], rollout[2], final_value, self.gamma)
            ), (final, rollout)

        (actor_loss, (final, rollout)), gradient = jax.value_and_grad(
            objective, has_aux=True
        )(params.policy)
        grad_norm = optax.global_norm(gradient)
        updates, actor_opt = self.actor_optimizer.update(
            gradient, state.actor_opt, params.policy
        )
        actor = optax.apply_updates(params.policy, updates)
        states, rewards, terminals, observations = jax.lax.stop_gradient(rollout)
        obs = jax.tree.map(lambda x: x.reshape((-1, x.shape[-1])), observations)
        values = self.network.value_network.apply(normalizer, critic, obs).reshape(
            rewards.shape
        )
        final_value = self.network.value_network.apply(
            normalizer,
            critic,
            self.imagined_observation(
                jax.lax.stop_gradient(final), normalizer, final_key
            ),
        )
        targets = jax.lax.stop_gradient(
            lambda_returns(
                rewards,
                terminals,
                jp.concatenate((values, final_value[None]), axis=0),
                self.gamma,
                self.schedule["gae_lambda"],
            )
        )
        targets = targets.reshape(-1)

        def critic_epoch(carry, key):
            critic, optimizer = carry
            indices = jax.random.permutation(key, len(targets)).reshape(
                (self.schedule["critic_minibatches"], -1)
            )

            def minibatch(carry, index):
                critic, optimizer = carry
                batch_obs = jax.tree.map(lambda x: x[index], obs)

                def loss(critic):
                    value = self.network.value_network.apply(
                        normalizer, critic, batch_obs
                    )
                    return critic_regression_loss(value, targets[index])

                value, gradient = jax.value_and_grad(loss)(critic)
                updates, optimizer = self.critic_optimizer.update(
                    gradient, optimizer, critic
                )
                return (optax.apply_updates(critic, updates), optimizer), value

            return jax.lax.scan(minibatch, (critic, optimizer), indices)

        (critic, critic_opt), critic_losses = jax.lax.scan(
            critic_epoch,
            (params.value, critic_opt),
            jax.random.split(critic_key, self.schedule["critic_epochs"]),
        )
        return (
            state.replace(
                actor_opt=actor_opt,
                imagined=state.imagined
                + self.options["imagination_batch_size"]
                * self.options["horizon_steps"],
            ),
            params.replace(policy=actor, value=critic),
            critic_opt,
            dict(
                actor_loss=actor_loss,
                actor_grad_norm=grad_norm,
                critic_loss=jp.mean(critic_losses),
                reward_return=jp.mean(
                    survival_return(
                        rewards, terminals, jp.zeros_like(final_value), self.gamma
                    )
                ),
                bootstrap_return=jp.mean(
                    self.gamma ** self.options["horizon_steps"]
                    * jp.prod(1 - terminals, axis=0)
                    * final_value
                ),
                value_abs_max=jp.maximum(
                    jp.max(jp.abs(values)), jp.max(jp.abs(final_value))
                ),
                target_abs_max=jp.max(jp.abs(targets)),
                imagined_reward_abs_max=jp.max(jp.abs(rewards)),
                imagined_state_abs_max=jp.maximum(
                    jp.max(jp.abs(states / self.scale)),
                    jp.max(jp.abs(final / self.scale)),
                ),
                updated_value_abs_max=jp.maximum(
                    jp.max(
                        jp.abs(
                            self.network.value_network.apply(normalizer, critic, obs)
                        )
                    ),
                    jp.max(
                        jp.abs(
                            self.network.value_network.apply(
                                normalizer,
                                critic,
                                self.imagined_observation(final, normalizer, final_key),
                            )
                        )
                    ),
                ),
            ),
        )


def observation_normalizer(observation_size):
    """Treat native tuple shapes as shapes, not pytrees of dimension integers."""
    stats = running_statistics.init_state(
        {name: jp.zeros(shape) for name, shape in observation_size.items()}
    )
    return jax.tree.map(jp.asarray, stats)


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    jax.block_until_ready(result)
    return result, time.perf_counter() - start


def finite_metrics(metrics):
    result = {k: float(v) for k, v in metrics.items()}
    if not all(np.isfinite(v) for v in result.values()):
        raise FloatingPointError(f"Nonfinite model-based diagnostics: {result}")
    return result


def qualification_passes(metrics, options):
    return all(
        np.isfinite(metrics[f"rollout_{name}"])
        and metrics[f"rollout_{name}"] <= options[name]
        for name in (
            "physics_rmse",
            "observation_rmse",
            "reward_rmse",
            "terminal_bce",
            "state_abs_max",
        )
    )


def stability_violations(metrics, limits):
    """Reject a candidate update before committing parameters or optimizers."""
    failures = {
        name: str(value) for name, value in metrics.items() if not np.isfinite(value)
    }
    failures.update(
        {
            name: float(metrics[name])
            for name, limit in limits.items()
            if name in metrics and metrics[name] > limit
        }
    )
    return failures


def rollout_benchmark(learner, environment, env_state, model, starts, repeats):
    """Same batch/horizon/actions; compilation and evaluation costs are explicit."""
    horizon = learner.options["horizon_steps"]
    n = starts.shape[0]
    commands = jp.zeros((horizon, n, 16))

    def simulator(state, commands):
        def step(state, action):
            following = environment.step(state, action)
            return following, (following.reward, following.done)

        return jax.lax.scan(step, state, commands)

    def learned(params, state, commands):
        def step(state, action):
            following, reward, logit = learner.predict(params, state, action)
            return following, (reward, jax.nn.sigmoid(logit))

        # Keep reward/termination outputs live: otherwise XLA removes the heads
        # and the benchmark measures less work than an actual imagined rollout.
        return jax.lax.scan(step, state, commands)

    kernels = (CompiledKernel(simulator), CompiledKernel(learned))
    arguments = ((env_state, commands), (model, starts, commands))
    results = {}
    for name, kernel, args in zip(
        ("mujoco_warp", "learned_model"), kernels, arguments, strict=True
    ):
        _, cold = timed(kernel, *args)
        samples = [timed(kernel, *args)[1] for _ in range(repeats)]
        results[name] = dict(
            median_seconds=float(np.median(samples)),
            samples_seconds=samples,
            transitions_per_second=n * horizon / float(np.median(samples)),
            cold_call_seconds=cold,
            compile_seconds=kernel.compile_seconds,
        )
    return dict(
        batch_size=n,
        horizon=horizon,
        repeats=repeats,
        forward_speedup=results["mujoco_warp"]["median_seconds"]
        / results["learned_model"]["median_seconds"],
        simulator_transitions=n * horizon * (repeats + 1),
        includes_model_fitting=False,
        includes_policy_backward=False,
        **results,
    )


def gradient_probe(learner, environment, env_state, model, normalizer, actor):
    """Check a learned action-gradient direction against real short rollouts.

    This is a local contact-sensitive diagnostic, not proof of model accuracy.
    It uses training states, never the held-out policy evaluation namespace.
    """
    starts = ModelDataWrapper.encode(env_state)
    n = starts.shape[0]
    horizon = learner.options["horizon_steps"]
    logits = learner.network.policy_network.apply(normalizer, actor, env_state.obs)
    command = learner.network.parametric_action_distribution.mode(logits)
    commands = jp.broadcast_to(command, (horizon, *command.shape))

    def learned(commands):
        def step(state, command):
            following, reward, logit = learner.predict(model, state, command)
            return following, (reward * learner.reward_scale, jax.nn.sigmoid(logit))

        _, (reward, terminal) = jax.lax.scan(step, starts, commands)
        return jp.mean(survival_return(reward, terminal, jp.zeros(n), learner.gamma))

    def physical(commands):
        def step(carry, command):
            state, alive = carry
            following = environment.step(state, command)
            reward = following.reward * alive
            return (following, alive * (1 - following.done)), reward

        _, rewards = jax.lax.scan(step, (env_state, jp.ones(n)), commands)
        return jp.mean(
            jp.sum(rewards * (learner.gamma ** jp.arange(horizon))[:, None], axis=0)
        )

    value, gradient = jax.jit(jax.value_and_grad(learned))(commands)
    norm = jp.linalg.norm(gradient)
    direction = gradient / jp.maximum(norm, 1e-8)
    epsilon = 0.02
    plus, minus = (
        jp.clip(commands + epsilon * direction, -1, 1),
        jp.clip(commands - epsilon * direction, -1, 1),
    )
    real = jax.jit(physical)
    physical_value = real(commands)
    slope = (real(plus) - real(minus)) / (2 * epsilon)
    predicted_slope = (learned(plus) - learned(minus)) / (2 * epsilon)
    result = finite_metrics(
        dict(
            model_return=value,
            simulator_return=physical_value,
            gradient_norm=norm,
            model_directional_slope=predicted_slope,
            simulator_directional_slope=slope,
        )
    )
    result.update(
        simulator_transitions=n * horizon * 3,
        horizon=horizon,
        direction_improves_simulator=bool(slope > 0),
    )
    return result


def train(config, output_dir):
    validate_config(config)
    expected = "gpu" if config["runtime"]["device"] == "cuda" else "cpu"
    if jax.default_backend() != expected:
        raise RuntimeError(f"Expected {expected}, got {jax.default_backend()}")
    output_dir = Path(output_dir)
    started = time.perf_counter()
    options = config["model_based"]
    native, native_config = load_reference_environment(config["task"])
    evaluation_env, _ = load_reference_environment(config["task"])
    task = PlaygroundReorientTask(
        config_overrides={
            "impl": config["task"]["impl"],
            "menagerie_path": config["task"]["menagerie_path"],
        }
    )
    environment = wrapper.wrap_for_brax_training(
        ModelDataWrapper(native),
        episode_length=config["ppo"]["episode_length"],
        action_repeat=1,
    )
    architecture = dict(config["ppo"]["network_factory"])
    for name in ("policy_hidden_layer_sizes", "value_hidden_layer_sizes"):
        architecture[name] = tuple(architecture[name])
    factory = functools.partial(networks.make_ppo_networks, **architecture)
    network = factory(
        native.observation_size,
        native.action_size,
        preprocess_observations_fn=running_statistics.normalize,
    )
    learner = ModelBasedLearner(config, task, network)
    key = jax.random.PRNGKey(config["seed"])
    key, actor_key, critic_key, model_key, reset_key = jax.random.split(key, 5)
    params = losses.PPONetworkParams(
        network.policy_network.init(actor_key), network.value_network.init(critic_key)
    )
    state = learner.initialize(model_key, params.policy)
    critic_opt = learner.critic_optimizer.init(params.value)
    normalizer = observation_normalizer(native.observation_size)
    n = config["ppo"]["num_envs"]
    env_state = jax.jit(environment.reset)(jax.random.split(reset_key, n))
    make_policy = networks.make_inference_fn(network)
    evaluate = make_policy_evaluator(
        evaluation_env,
        functools.partial(make_policy, deterministic=True),
        episodes=config["pilot"]["episodes"],
        horizon=config["pilot"]["horizon"],
    )

    def collect(env_state, normalizer, actor, key):
        def policy(obs, key):
            logits = network.policy_network.apply(normalizer, actor, obs)
            mean = network.parametric_action_distribution.mode(logits)
            return jp.clip(
                mean + options["action_noise"] * jax.random.normal(key, mean.shape),
                -1,
                1,
            ), {}

        env_state, data = acting.generate_unroll(
            environment,
            env_state,
            policy,
            key,
            options["collect_steps"],
            extra_fields=(*learner.extra_fields, "truncation"),
        )
        normalizer = running_statistics.update(normalizer, data.observation)
        return env_state, jax.tree.map(lambda x: jp.swapaxes(x, 0, 1), data), normalizer

    collect_kernel, fit_kernel, improve_kernel = (
        CompiledKernel(collect),
        CompiledKernel(learner.fit),
        CompiledKernel(learner.improve),
    )
    validation_kernel = CompiledKernel(learner.validate_rollout)
    metadata = dict(
        method="supermimic_model_based",
        checkpoint_format="native_brax_ppo",
        environment_config=native_config.to_dict(),
        ppo=config["ppo"],
        ppo_fields_usage="network/checkpoint compatibility only; PPO updates disabled",
        model_based=options,
        model_options=config["augmentation"],
        model_spec=task.model_spec,
        packages={
            name: importlib.metadata.version(name)
            for name in ("playground", "brax", "jax", "mujoco", "mujoco-mjx")
        },
    )
    (output_dir / "reference_config.json").write_text(json.dumps(metadata, indent=2))
    real = imagined = evaluation_steps = benchmark_steps = 0
    target_streak = 0
    target_time = None
    best = None
    phase_totals = dict(
        collection=0.0,
        model_fit=0.0,
        actor_critic=0.0,
        validation=0.0,
        checkpoint=0.0,
        benchmark=0.0,
    )
    benchmark_done = False
    qualified = False
    qualification_streak = qualification_failures = actor_updates = 0
    guard_failure = None
    stop_reason = "iteration_budget_completed"
    last_evaluated = -1
    setup_seconds = time.perf_counter() - started

    def clear_graphs():
        if config["task"]["impl"] == "warp":
            release_warp_graphs()

    with (
        upstream_clip_keyword(),
        MetricsWriter(output_dir / "tensorboard") as writer,
        (output_dir / "metrics.jsonl").open("x") as log,
    ):

        def record(values):
            row = dict(
                simulator_transitions=real,
                imagined_transitions=imagined,
                model_fit_transitions=int(state.fitted),
                elapsed_seconds=time.perf_counter() - started,
                **values,
            )
            for name, seconds in phase_totals.items():
                row[f"time/{name}_seconds"] = seconds
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            writer.write(row)
            print(json.dumps(row, allow_nan=False), flush=True)

        def validate(iteration):
            nonlocal best, evaluation_steps, target_streak, target_time, last_evaluated
            clear_graphs()
            start = time.perf_counter()
            result, episodes = evaluate(
                (normalizer, params.policy, params.value),
                seed_start=config["pilot"]["validation_seed_start"],
            )
            phase_totals["validation"] += time.perf_counter() - start
            evaluation_steps += config["pilot"]["episodes"] * config["pilot"]["horizon"]
            directory = output_dir / f"validation_{real:012d}"
            directory.mkdir()
            (directory / "summary.json").write_text(json.dumps(result, indent=2))
            (directory / "episodes.json").write_text(json.dumps(episodes))
            start = time.perf_counter()
            ckpt_config = checkpoint.network_config(
                observation_size=native.observation_size,
                action_size=native.action_size,
                normalize_observations=True,
                network_factory=factory,
            )
            checkpoint.save(
                str((output_dir / "checkpoints").resolve()),
                real,
                (normalizer, params.policy, params.value),
                ckpt_config,
            )
            learner.save(output_dir / "checkpoints", real, state)
            if best is None or selection_score(result) > best:
                best = selection_score(result)
                (output_dir / "selected_checkpoint.json").write_text(
                    json.dumps(
                        dict(
                            local_step=real,
                            global_step=real,
                            source_checkpoint=None,
                            validation=result,
                        ),
                        indent=2,
                    )
                )
            phase_totals["checkpoint"] += time.perf_counter() - start
            target = options["target"]
            reached = (
                result["mean_success_events"] >= target["mean_success_events"]
                and result["five_success_rate"] >= target["five_success_rate"]
                and result["drop_rate"] <= target["max_drop_rate"]
            )
            target_streak = target_streak + 1 if reached else 0
            if (
                target_streak >= target["consecutive_evaluations"]
                and target_time is None
            ):
                target_time = time.perf_counter() - started
            record(
                {
                    "iteration": iteration,
                    **{f"validation/{k}": v for k, v in result.items()},
                    "validation/target_streak": target_streak,
                }
            )
            last_evaluated = iteration
            clear_graphs()

        for iteration in range(1, options["max_iterations"] + 1):
            key, collection_key, fit_key, actor_key = jax.random.split(key, 4)
            (env_state, data, normalizer), collection_time = timed(
                collect_kernel, env_state, normalizer, params.policy, collection_key
            )
            real += n * options["collect_steps"]
            phase_totals["collection"] += collection_time
            (state, fit_metrics), fit_time = timed(fit_kernel, state, data, fit_key)
            phase_totals["model_fit"] += fit_time
            metrics = finite_metrics(fit_metrics)
            qualification = options["qualification"]
            if iteration % qualification["interval"] == 0:
                model_metrics, check_time = timed(validation_kernel, state.model, data)
                phase_totals["model_fit"] += check_time
                model_metrics = {k: float(v) for k, v in model_metrics.items()}
                passed = qualification_passes(model_metrics, qualification)
                qualification_streak = qualification_streak + 1 if passed else 0
                qualification_failures = 0 if passed else qualification_failures + 1
                qualified = qualification_streak >= qualification["consecutive_passes"]
                if not all(np.isfinite(v) for v in model_metrics.values()):
                    guard_failure = dict(
                        reason="nonfinite_full_horizon_model",
                        metrics={k: str(v) for k, v in model_metrics.items()},
                    )
                else:
                    metrics.update(model_metrics)
                if (
                    guard_failure is None
                    and actor_updates
                    and qualification_failures >= qualification["max_failures"]
                ):
                    guard_failure = dict(
                        reason="model_qualification_lost", metrics=model_metrics
                    )
            if (
                not actor_updates
                and iteration >= qualification["deadline_iterations"]
                and not qualified
            ):
                guard_failure = dict(reason="model_qualification_deadline")
            if (
                iteration > options["warmup_iterations"]
                and qualified
                and guard_failure is None
            ):
                (
                    (candidate_state, candidate_params, candidate_opt, actor_metrics),
                    actor_time,
                ) = timed(
                    improve_kernel, state, params, critic_opt, normalizer, actor_key
                )
                phase_totals["actor_critic"] += actor_time
                imagined = int(candidate_state.imagined)
                state = state.replace(imagined=candidate_state.imagined)
                actor_metrics = {k: float(v) for k, v in actor_metrics.items()}
                failures = stability_violations(actor_metrics, options["stability"])
                if failures:
                    guard_failure = dict(
                        reason="invalid_imagined_update", violations=failures
                    )
                else:
                    state, params, critic_opt = (
                        candidate_state,
                        candidate_params,
                        candidate_opt,
                    )
                    actor_updates += 1
                    metrics.update(actor_metrics)
            metrics.update(qualified=float(qualified), actor_updates=actor_updates)
            if iteration == options["warmup_iterations"] and not benchmark_done:
                clear_graphs()
                start = time.perf_counter()
                benchmark = rollout_benchmark(
                    learner,
                    environment,
                    env_state,
                    state.model,
                    ModelDataWrapper.encode(env_state),
                    options["benchmark_repeats"],
                )
                phase_totals["benchmark"] += time.perf_counter() - start
                benchmark_steps += benchmark["simulator_transitions"]
                probe_started = time.perf_counter()
                probe = gradient_probe(
                    learner,
                    environment,
                    env_state,
                    state.model,
                    normalizer,
                    params.policy,
                )
                phase_totals["benchmark"] += time.perf_counter() - probe_started
                benchmark_steps += probe["simulator_transitions"]
                (output_dir / "gradient_probe.json").write_text(
                    json.dumps(probe, indent=2)
                )
                (output_dir / "rollout_benchmark.json").write_text(
                    json.dumps(benchmark, indent=2)
                )
                record({"benchmark/forward_speedup": benchmark["forward_speedup"]})
                benchmark_done = True
                clear_graphs()
            if (
                iteration % options["log_interval"] == 0
                or iteration % qualification["interval"] == 0
                or iteration == 1
            ):
                record(
                    {
                        "iteration": iteration,
                        **{f"model_based/{k}": v for k, v in metrics.items()},
                    }
                )
            stop = time.perf_counter() - started >= options["max_elapsed_seconds"]
            if stop:
                stop_reason = "elapsed_time_budget_completed"
            if guard_failure is not None:
                stop = True
                stop_reason = guard_failure["reason"]
                (output_dir / "stability_failure.json").write_text(
                    json.dumps(dict(iteration=iteration, **guard_failure), indent=2)
                )
                record(
                    {
                        "iteration": iteration,
                        "stability/rejected": 1,
                        "model_based/actor_updates": actor_updates,
                    }
                )
            if (
                iteration % options["evaluation_interval"] == 0
                or stop
                or iteration == options["max_iterations"]
            ):
                validate(iteration)
            if stop:
                break
        if last_evaluated != iteration:
            validate(iteration)
        clear_graphs()
        if actor_updates and guard_failure is None:
            probe_started = time.perf_counter()
            probe = gradient_probe(
                learner, environment, env_state, state.model, normalizer, params.policy
            )
            phase_totals["benchmark"] += time.perf_counter() - probe_started
            benchmark_steps += probe["simulator_transitions"]
            (output_dir / "final_gradient_probe.json").write_text(
                json.dumps(probe, indent=2)
            )
            record({f"final_gradient_probe/{k}": v for k, v in probe.items()})
            clear_graphs()
    summary = dict(
        method="supermimic_model_based",
        ppo_updates=0,
        actor_updates=actor_updates,
        model_qualified=qualified,
        stability_checks_passed=guard_failure is None,
        stability_sufficient_updates=actor_updates >= options["minimum_actor_updates"],
        stability_passed=guard_failure is None
        and qualified
        and actor_updates >= options["minimum_actor_updates"],
        simulator_transitions=real,
        imagined_transitions=imagined,
        model_fit_transitions=int(state.fitted),
        evaluation_simulator_transitions=evaluation_steps,
        benchmark_simulator_transitions=benchmark_steps,
        elapsed_seconds=time.perf_counter() - started,
        setup_seconds=setup_seconds,
        phase_seconds=phase_totals,
        stop_reason=stop_reason,
        time_to_target_seconds=target_time,
        target=options["target"],
        target_reached=target_time is not None,
        compilation_seconds={
            name: kernel.compile_seconds
            for name, kernel in (
                ("collection", collect_kernel),
                ("model_fit", fit_kernel),
                ("actor_critic", improve_kernel),
                ("model_validation", validation_kernel),
            )
        },
        convergence_claim=False,
        comparative_speedup_claim=False,
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
