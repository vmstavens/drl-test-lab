"""Compare target DP precision from one warmed FIFO learner state."""

import time
from statistics import median

import jax
import numpy as np

from learning.reinforcement.drlr2 import prefer_reference, sample_action


def compare_target_actions(trainer, reduced, state, replay, batches):
    @jax.jit
    def measure(state, replay):
        def compare(key):
            batch, _, (_, learner_key, dp_key, _) = trainer.sample_update_batch(
                state.replace(rng=key), replay, trainer.rl["batch_size"]
            )
            following = batch["next_observation"]
            learner_action, _ = sample_action(
                trainer.actor, state.policy_params, following, learner_key
            )
            learner_q = trainer.critic.apply(
                state.target_q_params, following, learner_action
            )
            full_action = trainer.target_teacher(batch, dp_key, state.vector_steps)
            reduced_action = reduced.target_teacher(batch, dp_key, state.vector_steps)
            choices = tuple(
                prefer_reference(
                    learner_q,
                    trainer.critic.apply(state.target_q_params, following, action),
                )
                for action in (full_action, reduced_action)
            )
            return full_action, reduced_action, *choices

        return jax.lax.map(compare, jax.random.split(state.rng, batches))

    full, mixed, full_choice, mixed_choice = jax.device_get(measure(state, replay))
    finite = np.isfinite(full) & np.isfinite(mixed)
    error = np.abs(full[finite] - mixed[finite])
    return {
        "compared_transitions": int(full_choice.size),
        "action_rmse": float(np.sqrt(np.mean(error**2))) if error.size else None,
        "action_absolute_error_p95": float(np.percentile(error, 95))
        if error.size
        else None,
        "action_absolute_error_max": float(np.max(error)) if error.size else None,
        "nonfinite_action_values": int(np.count_nonzero(~finite)),
        "critic_choice_flip_fraction": float(np.mean(full_choice != mixed_choice)),
    }


def benchmark_target_precision(trainer, reduced, fp32_chunk, state, replay, settings):
    started = time.perf_counter()
    mixed_chunk = (
        reduced.fused_train_chunk(trainer.rl["chunk_steps"])
        .lower(state, replay)
        .compile()
    )
    mixed_compile_seconds = time.perf_counter() - started
    chunks = {"fp32": fp32_chunk, "bf16": mixed_chunk}
    for chunk in chunks.values():
        jax.block_until_ready(chunk(state, replay))

    times = {name: [] for name in chunks}
    outcomes = {}
    orders = []
    for repeat in range(settings["profile_precision_repeats"]):
        order = tuple(chunks) if repeat % 2 == 0 else tuple(reversed(chunks))
        orders.append(order)
        for name in order:
            started = time.perf_counter()
            outcomes[name] = jax.block_until_ready(chunks[name](state, replay))
            times[name].append(time.perf_counter() - started)

    for name, (_, metrics) in outcomes.items():
        if not all(np.isfinite(np.asarray(value)).all() for value in metrics.values()):
            raise FloatingPointError(f"Nonfinite training metric in {name} chunk")
    medians = {name: median(samples) for name, samples in times.items()}
    return outcomes["fp32"][0], {
        "chunk_seconds": times,
        "trial_order": orders,
        "median_chunk_seconds": medians,
        "fp32_over_bf16": medians["fp32"] / medians["bf16"],
        "bf16_compile_seconds": mixed_compile_seconds,
        **compare_target_actions(
            trainer, reduced, state, replay, settings["profile_precision_batches"]
        ),
    }
