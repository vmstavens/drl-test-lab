"""Official Brax PPO and Playground wrapper, with local provenance and logging."""

import functools
import hashlib
import importlib.metadata
import inspect
import json
import math
import threading
import time
from pathlib import Path

import jax
import numpy as np
from brax.training.agents.ppo import networks
from brax.training.agents.ppo import train as ppo_train
from mujoco_playground import wrapper

from envs.playground_baseline import load_reference_environment, upstream_clip_keyword
from learning.baselines.brax_compat import brax_device_placement, release_warp_graphs
from learning.baselines.continuation import prepare_continuation
from learning.baselines.validation import (
    make_policy_evaluator,
    plateau_status,
    selection_score,
)
from learning.supermimic.metrics import MetricsWriter


def validate_config(config):
    if config.get("augmentation", {}).get("enabled", False):
        from learning.baselines.supermimic import validate_options

        validate_options(config)
    if config["task"]["name"] != "LeapCubeReorient":
        raise ValueError("Expected the unmodified LeapCubeReorient benchmark")
    if config["task"]["impl"] not in {"jax", "warp"}:
        raise ValueError("task.impl must be jax or warp")
    if config["runtime"]["device"] not in {"cpu", "cuda"}:
        raise ValueError("runtime.device must be cpu or cuda")
    if config["runtime"]["device"] == "cpu" and config["task"]["impl"] == "warp":
        if not config["runtime"]["dry_run"]:
            raise ValueError("Use task.impl=jax for CPU execution")
    pilot = config.get("pilot", {"enabled": False})
    if pilot["enabled"]:
        for key in ("episodes", "horizon", "evaluation_interval", "plateau_window"):
            if type(pilot[key]) is not int or pilot[key] < 1:
                raise ValueError(f"pilot.{key} must be a positive integer")
        if pilot["validation_seed_start"] < 1_000_000:
            raise ValueError("Validation must use the held-out seed namespace")
        if config["seed"] >= 1_000_000:
            raise ValueError("Training seeds must not overlap held-out seeds")
    ppo = config["ppo"]
    for name in (
        "num_timesteps",
        "num_envs",
        "episode_length",
        "action_repeat",
        "unroll_length",
        "num_minibatches",
        "num_updates_per_batch",
        "batch_size",
    ):
        if type(ppo[name]) is not int or ppo[name] < 1:
            raise ValueError(f"ppo.{name} must be a positive integer")
    if ppo["num_evals"] < 2:
        raise ValueError("Use at least two evaluations, including the initial policy")
    if (ppo["batch_size"] * ppo["num_minibatches"]) % ppo["num_envs"]:
        raise ValueError(
            "batch_size * num_minibatches must divide into full env batches"
        )


def scalar_metrics(metrics):
    result = {}
    for key, value in metrics.items():
        array = np.asarray(value)
        if array.size == 1:
            number = float(array.reshape(()))
            if math.isfinite(number):
                result[key] = number
    return result


def train(config, output_dir):
    validate_config(config)
    backend = "gpu" if config["runtime"]["device"] == "cuda" else "cpu"
    # Brax chooses its own local devices, so reject accidental CPU/GPU fallback.
    if jax.default_backend() != backend:
        raise RuntimeError(
            f"Expected {backend}, got {jax.default_backend()}. "
            "Set JAX_PLATFORMS to select the requested backend."
        )
    started = time.monotonic()
    environment, env_config = load_reference_environment(config["task"])
    eval_environment, _ = load_reference_environment(config["task"])
    training_module = ppo_train
    augmentation = None
    training_kwargs = {}
    if config.get("augmentation", {}).get("enabled", False):
        from envs.playground_model_data import ModelDataWrapper
        from envs.playground_supermimic import PlaygroundReorientTask
        from learning.baselines.supermimic import SuperMimic
        from learning.baselines.vendor import brax_ppo_train

        if importlib.metadata.version("brax") != "0.14.2":
            raise ValueError("Augmentation requires the pinned Brax 0.14.2")
        task = PlaygroundReorientTask(
            config_overrides={
                "impl": config["task"]["impl"],
                "menagerie_path": config["task"]["menagerie_path"],
            }
        )
        augmentation = SuperMimic(config, task)
        environment = ModelDataWrapper(environment)
        training_module = brax_ppo_train
        training_kwargs["augmentation"] = augmentation
    options = dict(config["ppo"])
    architecture = dict(options.pop("network_factory"))
    for key in ("policy_hidden_layer_sizes", "value_hidden_layer_sizes"):
        architecture[key] = tuple(architecture[key])
    factory = functools.partial(networks.make_ppo_networks, **architecture)
    restored, lineage = prepare_continuation(config, env_config.to_dict())
    if augmentation is not None:
        augmentation.prepare_restore(lineage)
    offset = lineage["transitions_before_run"]
    options["num_timesteps"] -= offset
    pilot = config.get("pilot", {"enabled": False})
    if pilot["enabled"]:
        options["num_evals"] = max(
            2, math.ceil(options["num_timesteps"] / pilot["evaluation_interval"]) + 1
        )
    history = []
    best_score = None
    evaluate_actor = None
    metadata = {
        "environment": config["task"]["name"],
        "augmentation": config.get("augmentation"),
        "warp_graph_cleanup": "before_and_after_validation" if augmentation else None,
        "augmentation_model_spec": augmentation.task.model_spec
        if augmentation
        else None,
        "continuation": lineage,
        "environment_config": env_config.to_dict(),
        "ppo": config["ppo"],
        "effective_ppo_budget": options["num_timesteps"],
        "pilot": pilot,
        "execution": config["execution"],
        "seed": config["seed"],
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("playground", "brax", "jax", "mujoco", "mujoco-mjx")
        },
        "source_sha256": {
            str(Path(inspect.getfile(module)).name): hashlib.sha256(
                Path(inspect.getfile(module)).read_bytes()
            ).hexdigest()
            for module in (type(environment), training_module, wrapper)
        },
        "environment_api_adapter": "clip_a_max_to_max_same_equation",
        "device_placement_adapter": "Brax_0.14_JAX_0.10_public_API",
        "checkpoint_format": "native_brax_ppo",
        "project_policy_manifest_compatible": False,
        "action_history": "unmodified_upstream_requested_actions",
        "evaluation": "upstream_Brax_evaluator_not_project_success_gate",
    }
    (output_dir / "reference_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    lock = threading.Lock()
    last_step = offset
    with (
        (output_dir / "metrics.jsonl").open("x") as stream,
        MetricsWriter(output_dir / "tensorboard") as writer,
        brax_device_placement(training_module),
        upstream_clip_keyword(),
    ):

        def progress(step, metrics):
            nonlocal last_step
            if augmentation is not None:
                for name, value in metrics.items():
                    if (
                        "supermimic/" in name
                        and not np.isfinite(np.asarray(value)).all()
                    ):
                        raise FloatingPointError(
                            f"Nonfinite augmentation metric: {name}"
                        )
            with lock:
                last_step = max(last_step, offset + int(step))
                record = {
                    **scalar_metrics(metrics),
                    "simulator_transitions": offset + int(step),
                    "run_simulator_transitions": int(step),
                    "total_elapsed_seconds": lineage["elapsed_seconds_before_run"]
                    + time.monotonic()
                    - started,
                    "elapsed_seconds": time.monotonic() - started,
                }
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                writer.write(record)
                print(json.dumps(record, allow_nan=False), flush=True)

        def validate_actor(step, make_policy, params):
            nonlocal best_score, evaluate_actor
            if augmentation is not None and config["task"]["impl"] == "warp":
                release_warp_graphs()
            if not pilot["enabled"]:
                return
            if evaluate_actor is None:
                evaluate_actor = make_policy_evaluator(
                    eval_environment,
                    functools.partial(make_policy, deterministic=True),
                    episodes=pilot["episodes"],
                    horizon=pilot["horizon"],
                )
            summary, episodes = evaluate_actor(
                params, seed_start=pilot["validation_seed_start"]
            )
            if augmentation is not None and config["task"]["impl"] == "warp":
                release_warp_graphs()
            record = dict(simulator_transitions=offset + int(step), **summary)
            history.append(record)
            status = plateau_status(
                history,
                window_transitions=pilot["plateau_window"],
                min_improvement=pilot["min_event_improvement"],
            )
            directory = output_dir / f"validation_{offset + int(step):012d}"
            directory.mkdir()
            (directory / "episodes.json").write_text(json.dumps(episodes, indent=2))
            (directory / "summary.json").write_text(json.dumps(record, indent=2))
            (output_dir / "plateau.json").write_text(json.dumps(status, indent=2))
            score = selection_score(summary)
            if (int(step) > 0 or restored is not None) and (
                best_score is None or score > best_score
            ):
                best_score = score
                # Step zero is the source checkpoint (or the untrained policy).
                selection = dict(
                    global_step=offset + int(step),
                    local_step=int(step),
                    validation=summary,
                    source_checkpoint=lineage.get("checkpoint")
                    if int(step) == 0
                    else None,
                )
                (output_dir / "selected_checkpoint.json").write_text(
                    json.dumps(selection, indent=2)
                )
            progress(
                step,
                {
                    **{f"validation/{k}": v for k, v in summary.items()},
                    "validation/plateau": int(status["plateau"]),
                },
            )

        _, _, metrics = training_module.train(
            environment=environment,
            eval_env=eval_environment,
            wrap_env_fn=wrapper.wrap_for_brax_training,
            network_factory=factory,
            seed=config["seed"],
            restore_params=restored,
            policy_params_fn=validate_actor,
            progress_fn=progress,
            save_checkpoint_path=str((output_dir / "checkpoints").resolve()),
            **options,
            **config["execution"],
            **training_kwargs,
        )
        jax.effects_barrier()
    summary = {
        "method": "brax_ppo_supermimic" if augmentation else "official_brax_ppo",
        "environment": config["task"]["name"],
        "requested_timesteps": config["ppo"]["num_timesteps"],
        "continuation": lineage,
        "total_elapsed_seconds": lineage["elapsed_seconds_before_run"]
        + time.monotonic()
        - started,
        "simulator_transitions": last_step,
        "elapsed_seconds": time.monotonic() - started,
        "final_metrics": scalar_metrics(metrics),
        "stop_reason": "training_budget_completed",
        "convergence_claim": False,
        **(augmentation.counters if augmentation else {}),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
