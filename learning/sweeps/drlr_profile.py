"""Time fused DRLR and inspect its execution."""

import time

import jax
from skrl.utils.tensorboard import SummaryWriter

from learning.publication.io import write_json
from learning.reinforcement.diagnostics import write_evaluation, write_scalars


def time_phase(advance, state, steps, *inputs):
    @jax.jit
    def run(state, *inputs):
        return jax.lax.scan(
            lambda carry, _: advance(carry, *inputs), state, None, length=steps
        )

    jax.block_until_ready(run(state, *inputs))
    started = time.perf_counter()
    jax.block_until_ready(run(state, *inputs))
    return time.perf_counter() - started


def capture_optimizer_trace(chunk, state, replay, directory):
    log_dir = directory / "training"
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    with jax.profiler.trace(
        log_dir, create_perfetto_trace=True, profiler_options=options
    ):
        with jax.profiler.TraceAnnotation("DRLR warmed fused chunk"):
            jax.block_until_ready(chunk(state, replay))
    (trace,) = (log_dir / "plugins" / "profile").glob("*/perfetto_trace.json.gz")
    hlo = directory / "optimizer_hlo.txt"
    hlo.write_text(chunk.as_text(), encoding="utf-8")
    return {
        "perfetto_trace": str(trace.relative_to(directory)),
        "optimized_hlo": hlo.name,
    }


def profile_training(trainer, state, replay, directory, settings, *, reduced=None):
    rl = trainer.rl
    width = rl["num_envs"]
    steps = rl["chunk_steps"]
    stride = width * steps
    start = settings["profile_start_transitions"]
    end = rl["budget"]["value"]
    probe_transitions = settings["profile_probe_transitions"]
    if (
        rl["training_execution"] != "fused"
        or not rl["warmup_vector_steps"] * width < start < end
        or any(value % stride for value in (start, end, probe_transitions))
        or probe_transitions < stride
    ):
        raise ValueError("FIFO profiling needs aligned fused chunks after warmup")
    if reduced is not None and (
        end - start != stride
        or settings["profile_precision_repeats"] < 2
        or settings["profile_precision_batches"] < 1
    ):
        raise ValueError(
            "Compare precisely one chunk with repeats and diagnostic batches"
        )

    jax.block_until_ready((state, replay))
    started = time.perf_counter()
    chunk = trainer.fused_train_chunk(steps).lower(state, replay).compile()
    compile_seconds = time.perf_counter() - started

    def run_chunks(state, count):
        for _ in range(count):
            state, _ = jax.block_until_ready(chunk(state, replay))
        return state

    started = time.perf_counter()
    state = run_chunks(state, start // stride)
    conditioning_seconds = time.perf_counter() - started
    initial_updates = int(state.updates)
    trace_state = state if settings.get("profile_optimizer") else None
    if reduced is None:
        started = time.perf_counter()
        state = run_chunks(state, (end - start) // stride)
        elapsed = time.perf_counter() - started
    else:
        from learning.sweeps.drlr_precision import benchmark_target_precision

        state, precision = benchmark_target_precision(
            trainer, reduced, chunk, state, replay, settings
        )
        elapsed = precision["median_chunk_seconds"]["fp32"]
    updates = int(state.updates) - initial_updates
    device = state.rng.device
    memory = device.memory_stats() or {}

    probe_scalars = {}
    if reduced is not None:
        details = {"target_precision": precision}
        probe_scalars = {
            "Target DP precision / FP32 chunk seconds": elapsed,
            "Target DP precision / BF16 chunk seconds": precision[
                "median_chunk_seconds"
            ]["bf16"],
            "Target DP precision / FP32 over BF16 speedup": precision["fp32_over_bf16"],
            "Target DP precision / Critic choice flip fraction": precision[
                "critic_choice_flip_fraction"
            ],
        }
        if precision["action_rmse"] is not None:
            probe_scalars["Target DP precision / Normalized action RMSE"] = precision[
                "action_rmse"
            ]
    elif trace_state is not None:
        trace = capture_optimizer_trace(chunk, trace_state, replay, directory)
        details = {"optimizer_trace": trace}
    else:
        probe_steps = probe_transitions // width
        probe_updates = probe_steps * int(
            trainer.updates_at_step(int(state.vector_steps))
        )
        rollout_seconds = time_phase(trainer.environment_step, state, probe_steps)
        optimizer_seconds = time_phase(
            trainer.gradient_update, state, probe_updates, replay
        )
        details = {
            "rollout_probe_vector_steps": probe_steps,
            "rollout_probe_seconds": rollout_seconds,
            "optimizer_probe_updates": probe_updates,
            "optimizer_probe_seconds": optimizer_seconds,
        }
        probe_scalars = {
            "Profile / Rollout milliseconds per vector step": 1000
            * rollout_seconds
            / probe_steps,
            "Profile / Optimizer milliseconds per update": 1000
            * optimizer_seconds
            / probe_updates,
        }
    started = time.perf_counter()
    endpoint, _ = trainer.rollout(
        state.policy_params,
        episodes=settings["evaluation_episodes"],
        seed_start=settings["endpoint_seed_start"],
    )
    evaluation_seconds = time.perf_counter() - started
    measured = end - start
    summary = {
        "seed": trainer.config["seed"],
        "num_envs": width,
        "batch_size": rl["batch_size"],
        "memory_size": rl["memory_size"],
        "device": device.device_kind,
        "warmup_transitions": rl["warmup_vector_steps"] * width,
        "measurement_start_transitions": start,
        "measured_transitions": measured,
        "measured_gradient_updates": updates,
        "training_gradient_updates": int(state.updates),
        "compile_seconds": compile_seconds,
        "conditioning_seconds": conditioning_seconds,
        "measured_seconds": elapsed,
        "transitions_per_second": measured / elapsed,
        "peak_device_bytes_in_use": memory.get("peak_bytes_in_use"),
        "replay_payload_bytes": sum(array.nbytes for array in state.replay.values()),
        "reference_payload_bytes": sum(array.nbytes for array in replay.values()),
        **details,
        "endpoint_evaluation_seconds": evaluation_seconds,
        "endpoint": endpoint,
    }
    writer = SummaryWriter(str(directory / "training"))
    try:
        write_scalars(
            writer,
            {
                "Profile / Transitions per second": summary["transitions_per_second"],
                **probe_scalars,
                **(
                    {
                        "Profile / Peak live device MiB": memory["peak_bytes_in_use"]
                        / 2**20
                    }
                    if "peak_bytes_in_use" in memory
                    else {}
                ),
            },
            end,
        )
        write_evaluation(writer, endpoint, end, prefix="Profile evaluation")
    finally:
        writer.close()
    write_json(directory / "profile.json", summary)
