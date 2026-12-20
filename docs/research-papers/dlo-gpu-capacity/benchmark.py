"""Probe native DLO execution from an archived stage without continuing training."""

import argparse
import hashlib
import json
import os
import resource
import time
from functools import partial
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def report_phase(name, device=None):
    event = {
        "phase": name,
        "unix_time_ns": time.time_ns(),
        "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if device is not None:
        event["jax_allocator"] = device.memory_stats() or {}
    print(json.dumps(event), flush=True)


def evaluate(environment, config, actor, repeats, panel, widths):
    import jax
    from learning.evaluation.timestep_study import load_frozen_actor
    from learning.reinforcement.compiled_drlr import _make_evaluation_runner

    gate = config["rl"]["evaluation_gate"]
    trainer, state = load_frozen_actor(config, actor)
    if panel == "progress":
        episodes = gate["progress_episodes"]
        seed = gate["progress_seed_start"]
        default_widths = (gate["progress_batch_size"], episodes)
    else:
        episodes = gate["episodes"]
        seed = gate["seed_start"]
        default_widths = (gate["batch_size"], 2 * gate["batch_size"])
    widths = widths or default_widths
    if len(set(widths)) != 2 or not all(0 < width <= episodes for width in widths):
        raise ValueError("Choose two distinct widths within the evaluation panel")

    def report(event):
        if event["event"] == "steps_completed" and event["steps"] % 4096 == 0:
            print(panel, event["steps"], event["episodes"], flush=True)

    rows = []
    for width in widths:
        runner = _make_evaluation_runner(
            trainer,
            environment,
            episodes=episodes,
            batch_size=width,
            record_episode_outcomes=True,
            terminal_progress=False,
            progress_callback=report,
        )
        for trial in range(1 + repeats):
            summary = runner(state, seed_start=seed)
            rows.append(
                {
                    "width": width,
                    "trial": trial,
                    "cold": trial == 0,
                    **summary,
                    "allocator": jax.devices()[0].memory_stats() or {},
                }
            )
            print(width, trial, summary["wall_seconds"], flush=True)
    reference = rows[0]
    return {
        "panel": panel,
        "seed_start": seed,
        "success_threshold": gate["success_threshold"],
        "trials": rows,
        "success_flags_match": all(
            row["episode_successes"] == reference["episode_successes"] for row in rows
        ),
        "episode_lengths_match": all(
            row["episode_lengths"] == reference["episode_lengths"] for row in rows
        ),
    }


def train(
    environment,
    config,
    snapshot,
    initial_step,
    steps,
    repeats,
    replay_storage,
    profile_compilation=False,
):
    import jax
    import jax.numpy as jnp
    from learning.reinforcement.compiled_drlr import (
        _CompiledDrlrTrainer,
        _load_training_state,
    )

    device = jax.devices()[0]
    if profile_compilation:
        report_phase("state_setup_begin", device)
    trainer = _CompiledDrlrTrainer(config, environment)
    state = trainer.initialize(recovery_template=True)
    state = _load_training_state(snapshot, state)
    if replay_storage == "circular":
        from replay_queue_probe import CircularUniformQueue, full_snapshot_fixture

        trainer.replay = CircularUniformQueue(trainer.replay)
        state = state.replace(replay_state=full_snapshot_fixture(state.replay_state))
    state = jax.device_put(state.replace(vector_step=jnp.asarray(initial_step)))
    jax.block_until_ready(state)
    if profile_compilation:
        if not trainer.fused_train_chunk:
            raise ValueError("Compilation profiling requires fused training")
        report_phase("lowering_begin", device)
        chunk = trainer._get_chunk(
            steps,
            update=True,
            force_reference=trainer.hil_serl.enabled and trainer.hil_serl.active,
        )
        lowered = chunk.lower(state)
        report_phase("compilation_begin", device)
        before_compile = time.perf_counter()
        execute = lowered.compile()
        compile_seconds = time.perf_counter() - before_compile
        report_phase("compilation_end", device)
        compiled_buffers = execute.memory_analysis()
        compilation = {
            "wall_seconds": compile_seconds,
            "buffer_bytes": {
                name: getattr(compiled_buffers, f"{name}_size_in_bytes", None)
                for name in ("argument", "output", "temp", "alias", "generated_code")
            },
        }
    else:
        execute = partial(trainer.train_chunk, steps=steps)
    rows = []
    for trial in range(1 + repeats):
        if profile_compilation:
            report_phase(f"execution_{trial}_begin", device)
        started = time.perf_counter()
        following, metrics = jax.block_until_ready(execute(state))
        wall_seconds = time.perf_counter() - started
        if profile_compilation:
            report_phase(f"execution_{trial}_end", device)
        updates = int(following.gradient_updates - state.gradient_updates)
        if (
            updates != steps * config["rl"]["gradient_steps"]
            or int(following.vector_step - state.vector_step) != steps
        ):
            raise RuntimeError("The timed chunk did not execute its planned updates")
        finite = jnp.isfinite(metrics.critic_loss) & jnp.isfinite(metrics.actor_loss)
        if not bool(finite):
            raise FloatingPointError("The timed chunk produced a nonfinite loss")
        rows.append(
            {
                "trial": trial,
                "cold": trial == 0,
                "wall_seconds": wall_seconds,
                "updates": updates,
                "critic_loss": float(metrics.critic_loss),
                "actor_loss": float(metrics.actor_loss),
                "replay_rng": jax.random.key_data(following.replay_state.key).tolist(),
                "allocator": device.memory_stats() or {},
            }
        )
        print(trial, wall_seconds, updates, flush=True)
        del following, metrics
    result = {"trials": rows}
    if profile_compilation:
        result["compilation"] = compilation
    return result


def run(args):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.profile_compilation:
        report_phase("environment_setup_begin")
    from learning.warp_runtime import configure_warp_memory_pool

    config = json.loads(args.stage_config.read_text())
    configure_warp_memory_pool(config["runtime"])

    from learning.reinforcement.brax_runner import NormalizedActionEnvironment
    from learning.reinforcement.compiled_drlr import _drlr_observation_environment
    from mujoco_playground._src.wrapper import wrap_for_brax_training

    from learning.evaluation.rollouts import create_environment

    base = create_environment(
        config["task"],
        device="cuda",
        domain_randomization_config=config["domain_randomization"],
    )
    environment = wrap_for_brax_training(
        NormalizedActionEnvironment(
            _drlr_observation_environment(base, config),
            config["action"]["low"],
            config["action"]["high"],
        ),
        episode_length=config["task"]["env"]["episode_length"],
        action_repeat=1,
        full_reset=True,
    )
    if args.actor:
        result = evaluate(
            environment, config, args.actor, args.repeats, args.panel, args.widths
        )
    else:
        config["rl"]["batch_size"] = args.batch_size
        config["rl"]["gradient_steps"] = args.updates
        result = train(
            environment,
            config,
            args.snapshot,
            args.initial_step,
            args.steps,
            args.repeats,
            args.replay_storage,
            args.profile_compilation,
        )
    payload = {
        "settings": {key: str(value) for key, value in vars(args).items()},
        "stage_config_sha256": digest(args.stage_config),
        "snapshot_sha256": digest(args.actor or args.snapshot),
        **result,
    }
    with args.output.open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--actor", type=Path)
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--initial-step", type=int)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile-compilation", action="store_true")
    parser.add_argument(
        "--replay-storage", choices=("rolling", "circular"), default="rolling"
    )
    parser.add_argument(
        "--panel", choices=("progress", "promotion"), default="progress"
    )
    parser.add_argument("--widths", nargs=2, type=int)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.snapshot and (args.initial_step is None or args.initial_step < 0):
        parser.error("--snapshot requires its nonnegative --initial-step")
    if args.replay_storage != "rolling" and not args.snapshot:
        parser.error("--replay-storage=circular requires --snapshot")
    if args.profile_compilation and not args.snapshot:
        parser.error("--profile-compilation requires --snapshot")
    if min(args.steps, args.batch_size, args.updates) < 1 or args.repeats < 0:
        parser.error(
            "Use positive steps, batch size and updates and nonnegative repeats"
        )
    if args.run:
        run(args)
    else:
        print("DRY RUN", vars(args))


if __name__ == "__main__":
    main()
