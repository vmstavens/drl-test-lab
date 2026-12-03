"""Shared fixed-horizon real-simulator validation and disjoint final testing."""

import jax
import jax.numpy as jp
import numpy as np


def passes(metrics, target):
    return all(
        np.isfinite(metrics.get(name, float("nan")))
        and (metrics[name] >= value if relation == "min" else metrics[name] <= value)
        for relation, bounds in target.items()
        for name, value in bounds.items()
    )


def make_evaluator(task, make_policy, episodes, horizon):
    env = task.env

    @jax.jit
    def run(params, seeds):
        keys = jax.vmap(jax.random.PRNGKey)(seeds)
        state = jax.vmap(env.reset)(keys)
        zeros = jp.zeros(episodes)

        def step(carry, _):
            state, alive, returns, lengths, events, turns, error, keys = carry
            splits = jax.vmap(jax.random.split)(keys)
            keys, actions_key = splits[:, 0], splits[:, 1]
            actions, _ = jax.vmap(make_policy(params))(state.obs, actions_key)
            following = jax.vmap(env.step)(state, actions)
            signals = jax.vmap(task.signals)(following)
            returns += jp.where(alive, following.reward, 0)
            lengths += alive
            events += jp.where(alive, signals["success_events"], 0)
            turns += jp.where(alive, signals["turns"], 0)
            error += jp.where(alive, signals["velocity_squared_error"], 0)
            data = jax.vmap(lambda old, new, mask: old.where(mask, new))(
                state.data, following.data, alive
            )
            state = jax.tree.map(
                lambda old, new: jp.where(
                    alive.reshape((episodes,) + (1,) * (new.ndim - 1)), new, old
                ),
                state.replace(data=None),
                following.replace(data=None),
            ).replace(data=data)
            alive &= ~following.done.astype(bool)
            return (state, alive, returns, lengths, events, turns, error, keys), None

        final, _ = jax.lax.scan(
            step,
            (state, jp.ones(episodes, bool), zeros, zeros, zeros, zeros, zeros, keys),
            None,
            length=horizon,
        )
        return final[1:7]

    def evaluate(params, seed_start):
        alive, returns, lengths, events, turns, error = jax.device_get(
            run(params, jp.arange(seed_start, seed_start + episodes))
        )
        arrays = (returns, lengths, events, turns, error)
        if not all(np.isfinite(x).all() for x in arrays):
            raise FloatingPointError("Nonfinite real-simulator evaluation")
        summary = dict(
            mean_return=float(returns.mean()),
            normalized_return=float(returns.mean() / horizon),
            survival_rate=float(alive.mean()),
            drop_rate=float(1 - alive.mean()),
            mean_success_events=float(events.mean()),
            five_success_rate=float((events >= 5).mean()),
            mean_turns=float(turns.mean()),
            velocity_rmse=float(np.sqrt(error.sum() / max(lengths.sum(), 1))),
        )
        rows = [
            dict(
                seed=seed_start + i,
                total_return=float(returns[i]),
                steps=int(lengths[i]),
                survived=bool(alive[i]),
                success_events=float(events[i]),
                turns=float(turns[i]),
                velocity_squared_error=float(error[i]),
            )
            for i in range(episodes)
        ]
        return summary, rows

    return evaluate
