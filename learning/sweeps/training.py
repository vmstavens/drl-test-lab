"""Official PPO versus learned-simulator analytic actor/critic, shared evaluation."""

import functools
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.training import acting
from brax.training.acme import running_statistics
from brax.training.agents.ppo import losses, networks
from brax.training.agents.ppo import train as ppo_train
from flax import serialization
from mujoco_playground.config import (
    dm_control_suite_params,
    locomotion_params,
    manipulation_params,
)

from envs.playground_baseline import upstream_clip_keyword
from envs.playground_sweep import ModelTargets, SweepTask, load_task, wrap_training
from learning.baselines.brax_compat import brax_device_placement, release_warp_graphs
from learning.supermimic.compilation import CompiledKernel
from learning.supermimic.metrics import MetricsWriter
from learning.supermimic.playground import (
    observation_normalizer,
    stability_violations,
    timed,
)
from learning.sweeps.diagnostics import make_diagnostics
from learning.sweeps.evaluation import make_evaluator, passes
from learning.sweeps.learner import SweepLearner
from learning.sweeps.schedule import evaluation_due, training_schedule


def recipe(spec, task):
    name = task["name"]
    module = (
        locomotion_params
        if name.startswith("Go1")
        else manipulation_params
        if name.startswith("Leap")
        else dm_control_suite_params
    )
    ppo = module.brax_ppo_config(name, impl="warp").to_dict()
    ppo.setdefault(
        "network_factory",
        dict(
            policy_hidden_layer_sizes=[32] * 4,
            value_hidden_layer_sizes=[256] * 5,
            policy_obs_key="state",
            value_obs_key="state",
        ),
    )
    ppo.update(task.get("ppo_overrides", {}))
    model = {**spec["model"], **task.get("model_overrides", {})}
    schedule = training_schedule(ppo, model, task)
    ppo.update(
        num_timesteps=schedule["effective_transitions"],
        num_evals=schedule["ppo_callback_count"] + 1,
        # Preserve whether the native recipe requests explicit resets, but do
        # not multiply the number of batches by its old evaluation cadence.
        num_resets_per_eval=int(ppo.get("num_resets_per_eval", 0) > 0),
    )
    return ppo, model


class StopTraining(Exception):
    pass


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Recorder:
    def __init__(self, spec, task, method, output, started, model):
        self.spec, self.task, self.method = spec, task, method
        self.output, self.started, self.model = output, started, model
        self.real = self.imagined = self.fitted = self.actor_updates = 0
        self.diagnostic_transitions = 0
        self.schedule = None
        self.eval_transitions = 0
        self.streak = 0
        self.target_time = None
        self.selected = None
        self.selected_score = None
        self.stop_reason = "transition_budget"
        self.phase = dict(
            collection=0.0,
            model_fit=0.0,
            actor_critic=0.0,
            validation=0.0,
            checkpoint=0.0,
            diagnostics=0.0,
        )
        self.last_evaluated = -1
        self.writer = MetricsWriter(output / "tensorboard")
        self.log = (output / "metrics.jsonl").open("x")

    def record(self, metrics):
        values = dict(
            simulator_transitions=self.real,
            imagined_transitions=self.imagined,
            model_fit_transitions=self.fitted,
            actor_updates=self.actor_updates,
            elapsed_seconds=time.perf_counter() - self.started,
            evaluation_simulator_transitions=self.eval_transitions,
            diagnostic_simulator_transitions=self.diagnostic_transitions,
            **{f"time/{k}_seconds": v for k, v in self.phase.items()},
            **metrics,
        )
        self.log.write(json.dumps(values, allow_nan=False) + "\n")
        self.log.flush()
        self.writer.write(values)
        print(json.dumps(values, allow_nan=False), flush=True)

    def evaluate(self, evaluator, params):
        start = time.perf_counter()
        result, rows = evaluator(
            params, self.spec["evaluation"]["validation_seed_start"]
        )
        self.phase["validation"] += time.perf_counter() - start
        self.eval_transitions += (
            self.spec["evaluation"]["episodes"] * self.task["horizon"]
        )
        write_json(
            self.output / f"validation_{self.real:012d}.json",
            dict(summary=result, episodes=rows),
        )
        reached = passes(result, self.task["target"])
        eligible = self.real > 0 and (
            self.method == "ppo"
            or self.actor_updates >= self.model["minimum_actor_updates"]
        )
        self.streak = self.streak + 1 if reached and eligible else 0
        # Prefer a passing checkpoint, then the primary target metric.
        bounds = self.task["target"]
        score = (
            eligible,
            reached,
            *[result[k] for k in bounds.get("min", {})],
            *[-result[k] for k in bounds.get("max", {})],
            result["mean_return"],
        )
        if self.selected_score is None or score > self.selected_score:
            start = time.perf_counter()
            self.selected = jax.device_get(params)
            self.selected_score = score
            path = self.output / "selected_policy.msgpack"
            temp = path.with_suffix(".tmp")
            temp.write_bytes(serialization.to_bytes(self.selected))
            temp.replace(path)
            write_json(
                self.output / "selected_checkpoint.json",
                dict(step=self.real, validation=result),
            )
            self.phase["checkpoint"] += time.perf_counter() - start
        if (
            self.streak >= self.spec["evaluation"]["consecutive_passes"]
            and self.target_time is None
        ):
            self.target_time = time.perf_counter() - self.started
        self.last_evaluated = self.real
        self.record(
            {
                **{f"validation/{k}": v for k, v in result.items()},
                "validation/target_streak": self.streak,
            }
        )

    def stop(self):
        if self.target_time is not None:
            self.stop_reason = "target_reached"
            return True
        if time.perf_counter() - self.started >= self.task["seconds"]:
            self.stop_reason = "wall_time_budget"
            return True
        return False

    def finish(self, evaluator, stable):
        # Deserialize the selected artifact; final seeds never influence selection.
        selected = serialization.from_bytes(
            self.selected, (self.output / "selected_policy.msgpack").read_bytes()
        )
        start = time.perf_counter()
        metrics, rows = evaluator(selected, self.spec["evaluation"]["test_seed_start"])
        self.phase["validation"] += time.perf_counter() - start
        self.eval_transitions += (
            self.spec["evaluation"]["episodes"] * self.task["horizon"]
        )
        write_json(
            self.output / "heldout_test.json", dict(summary=metrics, episodes=rows)
        )
        test_passed = passes(metrics, self.task["target"])
        self.record({f"test/{k}": v for k, v in metrics.items()})
        summary = dict(
            schema_version=1,
            method=self.method,
            task=self.task["name"],
            simulator_transitions=self.real,
            imagined_transitions=self.imagined,
            model_fit_transitions=self.fitted,
            actor_updates=self.actor_updates,
            ppo_updates_disabled=self.method == "supermimic",
            diagnostics_enabled=self.method == "supermimic"
            and self.model.get("diagnostics", {}).get("enabled", False),
            evaluation_simulator_transitions=self.eval_transitions,
            diagnostic_simulator_transitions=self.diagnostic_transitions,
            schedule=self.schedule,
            elapsed_seconds=time.perf_counter() - self.started,
            phase_seconds=self.phase,
            time_to_target_seconds=self.target_time,
            target_reached=self.target_time is not None,
            heldout_passed=test_passed,
            stable=stable,
            gate_passed=self.target_time is not None and test_passed and stable,
            stop_reason=self.stop_reason,
            heldout=metrics,
            convergence_claim=False,
            speedup_claim=False,
        )
        write_json(self.output / "summary.json", summary)
        self.writer.__exit__()
        self.log.close()
        return summary


def train(spec, task_config, method, seed, output, *, impl="warp", started=None):
    started = time.perf_counter() if started is None else started
    output = Path(output)
    ppo, model = recipe(spec, task_config)
    schedule = training_schedule(ppo, model, task_config)
    env, env_config = load_task(task_config["name"], impl=impl, assets=spec["assets"])
    task = SweepTask(env, assets=spec["assets"], impl=impl)
    architecture = dict(ppo["network_factory"])
    for name in ("policy_hidden_layer_sizes", "value_hidden_layer_sizes"):
        architecture[name] = tuple(architecture[name])
    factory = functools.partial(networks.make_ppo_networks, **architecture)
    network = factory(
        env.observation_size,
        env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
    )
    make_policy = networks.make_inference_fn(network)
    evaluator = make_evaluator(
        task,
        functools.partial(make_policy, deterministic=True),
        spec["evaluation"]["episodes"],
        task_config["horizon"],
    )
    asset_digest = hashlib.sha256()
    for name, content in sorted(env.model_assets.items()):
        asset_digest.update(name.encode())
        asset_digest.update(content)
    write_json(
        output / "contract.json",
        dict(
            model_spec=task.model_spec,
            assets_sha256=asset_digest.hexdigest(),
            environment_config=env_config.to_dict(),
            ppo=ppo,
            model=model,
            schedule=schedule,
            seed=seed,
            method=method,
            packages={
                name: importlib.metadata.version(name)
                for name in ("playground", "brax", "jax", "mujoco", "mujoco-mjx")
            },
            policy_format="flax_native_brax_params_with_contract_v1",
        ),
    )
    recorder = Recorder(spec, task_config, method, output, started, model)
    recorder.schedule = schedule

    def clear():
        if impl == "warp":
            release_warp_graphs()

    with upstream_clip_keyword():
        if method == "ppo":
            options = {k: v for k, v in ppo.items() if k != "network_factory"}
            options.pop("num_eval_envs", None)

            def validate(step, make_policy, params):
                del make_policy
                recorder.real = int(step)
                if recorder.real > schedule["effective_transitions"]:
                    raise RuntimeError("PPO exceeded the resolved transition budget")
                stopping = recorder.stop()
                if evaluation_due(step, recorder.last_evaluated, schedule) or (
                    stopping and step != recorder.last_evaluated
                ):
                    clear()
                    recorder.evaluate(evaluator, params)
                    clear()
                if recorder.stop():
                    raise StopTraining()

            def progress(step, metrics):
                recorder.real = int(step)
                scalars = {
                    f"ppo/{k}": float(v)
                    for k, v in metrics.items()
                    if np.asarray(v).size == 1
                }
                if not all(np.isfinite(v) for v in scalars.values()):
                    raise FloatingPointError("Nonfinite PPO metrics")
                recorder.record(scalars)

            with brax_device_placement(ppo_train):
                try:
                    ppo_train.train(
                        environment=env,
                        wrap_env_fn=wrap_training,
                        network_factory=factory,
                        seed=seed,
                        policy_params_fn=validate,
                        progress_fn=progress,
                        run_evals=False,
                        num_eval_envs=spec["evaluation"]["episodes"],
                        max_devices_per_host=1,
                        **options,
                    )
                except StopTraining:
                    pass
            recorder.phase["ppo_setup_and_training"] = max(
                0.0, time.perf_counter() - started - sum(recorder.phase.values())
            )
            stable = True
        else:
            stable = train_model(
                spec,
                task_config,
                task,
                network,
                ppo,
                model,
                seed,
                recorder,
                evaluator,
                clear,
            )
        clear()
        return recorder.finish(evaluator, stable)


def train_model(
    spec, task_config, task, network, ppo, model, seed, recorder, evaluator, clear
):
    n = model["num_envs"]
    options = dict(
        model,
        enabled=True,
        warmup_transitions=1,
        actor_weight=1.0,
        actor_learning_rate=model["learning_rate"],
        model_learning_rate=model["learning_rate"],
    )
    config = dict(
        augmentation=options,
        execution=dict(max_devices_per_host=1),
        ppo={
            **ppo,
            "num_envs": n,
            "num_minibatches": 1,
            "batch_size": n,
            "unroll_length": model["collect_steps"],
        },
        model_based=dict(model, critic_learning_rate=model["learning_rate"]),
    )
    learner = SweepLearner(config, task, network)
    key = jax.random.PRNGKey(seed)
    key, a, c, m, reset = jax.random.split(key, 5)
    params = losses.PPONetworkParams(
        network.policy_network.init(a), network.value_network.init(c)
    )
    state = learner.initialize(m, params.policy)
    critic_opt = learner.critic_optimizer.init(params.value)
    normalizer = observation_normalizer(task.env.observation_size)
    environment = wrap_training(ModelTargets(task.env, task), task_config["horizon"])
    env_state = jax.jit(environment.reset)(jax.random.split(reset, n))

    def collect(env_state, normalizer, actor, key):
        def policy(obs, key):
            logits = network.policy_network.apply(normalizer, actor, obs)
            action = network.parametric_action_distribution.mode(logits)
            return jp.clip(
                action + model["action_noise"] * jax.random.normal(key, action.shape),
                -1,
                1,
            ), {}

        following, data = acting.generate_unroll(
            environment,
            env_state,
            policy,
            key,
            model["collect_steps"],
            extra_fields=(*learner.extra_fields, "truncation"),
        )
        normalizer = running_statistics.update(normalizer, data.observation)
        return following, jax.tree.map(lambda x: jp.swapaxes(x, 0, 1), data), normalizer

    kernels = {
        name: CompiledKernel(fn)
        for name, fn in dict(
            collection=collect,
            model_fit=learner.fit,
            actor_critic=learner.improve,
            qualification=learner.validate_rollout,
        ).items()
    }
    diagnostics = model.get("diagnostics", {})
    if diagnostics.get("enabled", False):
        kernels["diagnostics"] = CompiledKernel(
            make_diagnostics(learner, diagnostics["epsilon"])
        )
    qualified = False
    streak = failures = iteration = 0
    stable = True
    schedule = recorder.schedule
    recorder.evaluate(evaluator, (normalizer, params.policy, params.value))
    clear()
    while (
        recorder.real + n * model["collect_steps"] <= schedule["effective_transitions"]
    ):
        if recorder.stop():
            break
        iteration += 1
        key, ck, fk, ak = jax.random.split(key, 4)
        (env_state, data, normalizer), seconds = timed(
            kernels["collection"], env_state, normalizer, params.policy, ck
        )
        recorder.phase["collection"] += seconds
        recorder.real += n * model["collect_steps"]
        (state, metrics), seconds = timed(kernels["model_fit"], state, data, fk)
        recorder.phase["model_fit"] += seconds
        recorder.fitted = (
            iteration
            * model["model_updates"]
            * model["model_batch_size"]
            * model["window_steps"]
        )
        metrics = {k: float(v) for k, v in metrics.items()}
        if not all(np.isfinite(v) for v in metrics.values()):
            stable = False
            recorder.stop_reason = "nonfinite_model_fit"
            break
        if iteration % model["qualification_interval"] == 0:
            quality, seconds = timed(kernels["qualification"], state.model, data)
            recorder.phase["model_fit"] += seconds
            quality = {k: float(v) for k, v in quality.items()}
            passed = passes(quality, {"max": model["qualification"]})
            streak = streak + 1 if passed else 0
            failures = 0 if passed else failures + 1
            qualified = streak >= model["qualification_passes"]
            if all(np.isfinite(v) for v in quality.values()):
                metrics.update(quality)
            else:
                stable = False
                recorder.stop_reason = "nonfinite_model_rollout"
            if (
                recorder.actor_updates
                and failures >= model["qualification_max_failures"]
            ):
                stable = False
                recorder.stop_reason = "model_qualification_lost"
        if (
            not recorder.actor_updates
            and iteration >= model["qualification_deadline"]
            and not qualified
        ):
            stable = False
            recorder.stop_reason = "model_qualification_deadline"
        if stable and qualified and iteration > model["warmup_iterations"]:
            (candidate, candidate_params, candidate_opt, update_metrics), seconds = (
                timed(
                    kernels["actor_critic"], state, params, critic_opt, normalizer, ak
                )
            )
            recorder.phase["actor_critic"] += seconds
            recorder.imagined = int(candidate.imagined)
            state = state.replace(imagined=candidate.imagined)
            update_metrics = {k: float(v) for k, v in update_metrics.items()}
            violations = stability_violations(update_metrics, model["stability"])
            if violations:
                write_json(recorder.output / "stability_failure.json", violations)
                stable = False
                recorder.stop_reason = "invalid_imagined_update"
            else:
                state, params, critic_opt = candidate, candidate_params, candidate_opt
                recorder.actor_updates += 1
                metrics.update(update_metrics)
        if iteration % 10 == 0 or iteration == 1 or not stable:
            recorder.record(
                {
                    "iteration": iteration,
                    "model/qualified": int(qualified),
                    **{f"model/{k}": v for k, v in metrics.items()},
                }
            )
        if (
            evaluation_due(recorder.real, recorder.last_evaluated, schedule)
            or not stable
            or recorder.stop()
        ):
            if diagnostics.get("enabled", False):
                count = diagnostics["samples"]
                probe_state = env_state.replace(
                    info={
                        k: v for k, v in env_state.info.items() if k != "sweep_initial"
                    }
                )
                probe_state = jax.tree.map(
                    lambda x, count=count: x[-count:], probe_state
                )
                # A separate key does not change the training RNG stream.
                probe_key = jax.random.fold_in(jax.random.PRNGKey(seed), iteration)
                clear()
                diagnostic_metrics, seconds = timed(
                    kernels["diagnostics"],
                    state.model,
                    params,
                    normalizer,
                    probe_state,
                    probe_key,
                )
                recorder.phase["diagnostics"] += seconds
                recorder.diagnostic_transitions += 4 * count
                diagnostic_metrics = {
                    k: float(v) for k, v in diagnostic_metrics.items()
                }
                recorder.record(
                    {
                        "diagnostics/nonfinite_values": sum(
                            not np.isfinite(v) for v in diagnostic_metrics.values()
                        ),
                        **{
                            f"diagnostics/{k}": v
                            for k, v in diagnostic_metrics.items()
                            if np.isfinite(v)
                        },
                    }
                )
            clear()
            recorder.evaluate(evaluator, (normalizer, params.policy, params.value))
            clear()
        if not stable or recorder.stop():
            break
    if recorder.last_evaluated != recorder.real:
        clear()
        recorder.evaluate(evaluator, (normalizer, params.policy, params.value))
    write_json(
        recorder.output / "compilation.json",
        {name: k.compile_seconds for name, k in kernels.items()},
    )
    (recorder.output / "world_model.msgpack").write_bytes(
        serialization.to_bytes(state.model)
    )
    return (
        stable
        and qualified
        and recorder.actor_updates >= model["minimum_actor_updates"]
    )
