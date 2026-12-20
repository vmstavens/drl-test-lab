"""Measure rolling and circular storage for the same uniform FIFO draws."""

import argparse
import json
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from brax.training.replay_buffers import UniformSamplingQueue
from brax.training.types import Transition

# The native trainer process has a separate learning package.
sys.path.append(str(Path(__file__).resolve().parents[3] / "learning/reinforcement"))
from dlo_circular_replay import CircularState, CircularUniformQueue, insert, sample

CAPACITY = 1_000_000
ROW_WIDTH = 157
INSERT_BATCH = 256
ONLINE_DRAW_BATCH = 358
VECTOR_STEPS = 16
REPEATS = 3


def full_snapshot_fixture(state):
    capacity = len(state.data)
    if int(state.sample_position) != 0 or int(state.insert_position) != capacity:
        raise ValueError("The chronological replay fixture must be full")
    return CircularState(state.data, jnp.int32(0), jnp.int32(capacity), state.key)


def match_draws():
    capacity = 997
    observation = jnp.zeros(71, dtype=jnp.float32)
    action = jnp.zeros(6, dtype=jnp.float32)
    scalar = jnp.float32(0)
    transition = Transition(
        observation=observation,
        action=action,
        reward=scalar,
        discount=scalar,
        next_observation=observation,
        extras={"teacher_action": action, "truncation": scalar},
    )
    queue = UniformSamplingQueue(capacity, transition, ONLINE_DRAW_BATCH)
    original = queue.init(jax.random.PRNGKey(523))
    original_insert = jax.jit(queue.insert_internal)
    original_sample = jax.jit(queue.sample_internal)
    adapter = CircularUniformQueue(queue)
    circular = adapter.init(original.key)
    circular_insert = jax.jit(adapter.insert_internal)
    circular_sample = jax.jit(adapter.sample_internal)
    produced = 0
    updates = 0
    fixture_tested = False
    insert_sizes = [256, 256, 17, 256, 1, 256, 17, 256] * 8
    for incoming in insert_sizes:
        rows = (produced + jnp.arange(incoming))[:, None] + jnp.arange(ROW_WIDTH) / 256
        batch = queue._unflatten_fn(rows)
        original = original_insert(original, batch)
        circular = circular_insert(circular, batch)
        produced += incoming
        np.testing.assert_equal(int(queue.size(original)), int(circular.size))
        canonical = np.asarray(original.data)[: int(circular.size)]
        positions = (int(circular.oldest) + np.arange(len(canonical))) % capacity
        np.testing.assert_array_equal(np.asarray(circular.data)[positions], canonical)
        if not fixture_tested and len(canonical) == capacity:
            restored, actual = circular_sample(full_snapshot_fixture(original))
            expected_state, expected = original_sample(original)
            jax.tree.map(np.testing.assert_array_equal, actual, expected)
            np.testing.assert_array_equal(restored.key, expected_state.key)
            fixture_tested = True
        for _ in range(2):
            original, expected = original_sample(original)
            circular, actual = circular_sample(circular)
            jax.tree.map(np.testing.assert_array_equal, actual, expected)
            np.testing.assert_array_equal(circular.key, original.key)
            updates += 1
    return {
        "insertions": len(insert_sizes),
        "sample_draw_calls": updates,
        "total_rows_drawn": updates * ONLINE_DRAW_BATCH,
        "full_snapshot_fixture_matches": fixture_tested,
    }


def benchmark(use_circular):
    key = jax.random.PRNGKey(523)
    rows = jnp.broadcast_to(
        jnp.arange(CAPACITY, dtype=jnp.float32)[:, None], (CAPACITY, ROW_WIDTH)
    )
    if use_circular:
        initial = CircularState(rows, jnp.int32(0), jnp.int32(CAPACITY), key)
        insert_rows = insert
        sample_rows = partial(sample, batch_size=ONLINE_DRAW_BATCH)
    else:
        queue = UniformSamplingQueue(CAPACITY, jnp.zeros(ROW_WIDTH), ONLINE_DRAW_BATCH)
        initial = queue.init(key).replace(
            data=rows, insert_position=jnp.int32(CAPACITY)
        )
        insert_rows = queue.insert_internal
        sample_rows = queue.sample_internal

    @partial(jax.jit, donate_argnums=(0,))
    def steps(state):
        def step(index, carry):
            state, checksum = carry
            offset = index * INSERT_BATCH
            sequence = jnp.arange(INSERT_BATCH, dtype=jnp.float32) + offset
            rows = jnp.broadcast_to(sequence[:, None], (INSERT_BATCH, ROW_WIDTH))
            state = insert_rows(state, rows)
            state, first = sample_rows(state)
            state, second = sample_rows(state)
            return state, checksum + jnp.sum(first) + jnp.sum(second)

        return jax.lax.fori_loop(0, VECTOR_STEPS, step, (state, jnp.float32(0)))

    state = jax.block_until_ready(initial)
    state, _ = jax.block_until_ready(steps(state))
    timings, checksums = [], []
    for _ in range(REPEATS):
        start = time.perf_counter()
        state, check = jax.block_until_ready(steps(state))
        timings.append(time.perf_counter() - start)
        checksums.append(float(check))
    return {
        "seconds": timings,
        "median_seconds": statistics.median(timings),
        "checksums": checksums,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute the probe")
    args = parser.parse_args()
    result = {
        "capacity": CAPACITY,
        "row_width": ROW_WIDTH,
        "insert_batch": INSERT_BATCH,
        "online_draw_batch": ONLINE_DRAW_BATCH,
        "vector_steps": VECTOR_STEPS,
        "repeats": REPEATS,
    }
    if args.run:
        result["device"] = str(jax.devices()[0])
        result["logical_parity"] = match_draws()
        control = benchmark(use_circular=False)
        circular = benchmark(use_circular=True)
        np.testing.assert_equal(control["checksums"], circular["checksums"])
        result.update(control=control, circular=circular)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
