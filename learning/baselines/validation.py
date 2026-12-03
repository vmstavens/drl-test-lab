"""Fresh-seed evaluation and descriptive plateau detection for LEAP comparisons."""

import jax
import jax.numpy as jp
import numpy as np

from envs.playground_baseline import upstream_clip_keyword


def evaluate_policy(environment, policy, *, seed_start, episodes, horizon):
    """Count events until first physical termination; never auto-reset episodes."""
    evaluate = make_policy_evaluator(
        environment, lambda _: policy, episodes=episodes, horizon=horizon
    )
    return evaluate(None, seed_start=seed_start)


def make_policy_evaluator(environment, make_policy, *, episodes, horizon):
    """Compile once; pass changing parameters as inputs, not captured constants."""

    @jax.jit
    def run(params, seeds):
        policy = make_policy(params)
        keys = jax.vmap(jax.random.PRNGKey)(seeds)
        state = jax.vmap(environment.reset)(keys)
        alive = jp.ones(episodes, dtype=bool)
        zeros = jp.zeros(episodes)

        def body(carry, _):
            state, alive, returns, successes, lengths, drops, keys = carry
            split = jax.vmap(jax.random.split)(keys)
            keys, action_keys = split[:, 0], split[:, 1]
            actions, _ = jax.vmap(policy)(state.obs, action_keys)
            following = jax.vmap(environment.step)(state, actions)
            returns += jp.where(alive, following.reward, 0)
            successes += jp.where(alive, following.metrics["reward/success"], 0)
            lengths += alive.astype(jp.float32)
            dropped = (
                jax.vmap(environment.get_cube_position)(following.data)[:, 2] < -0.05
            )
            drops += (alive & dropped).astype(jp.float32)
            # Freeze terminated lanes, including their observations/history.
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
            return (state, alive, returns, successes, lengths, drops, keys), None

        result, _ = jax.lax.scan(
            body, (state, alive, zeros, zeros, zeros, zeros, keys), None, length=horizon
        )
        return result[1:6]

    def evaluate(params, *, seed_start):
        seeds = jp.arange(seed_start, seed_start + episodes)
        with upstream_clip_keyword():
            alive, returns, successes, lengths, drops = jax.device_get(
                run(params, seeds)
            )
        if not np.isfinite(returns).all():
            raise FloatingPointError("Nonfinite fresh-evaluation returns")
        rows = [
            dict(
                seed=int(seed),
                total_return=float(r),
                success_events=int(s),
                steps=int(length),
                dropped=bool(drop),
                survived=bool(survived),
            )
            for seed, r, s, length, drop, survived in zip(
                np.asarray(seeds),
                returns,
                successes,
                lengths,
                drops,
                alive,
                strict=True,
            )
        ]
        summary = dict(
            mean_return=float(returns.mean()),
            mean_success_events=float(successes.mean()),
            any_success_rate=float((successes > 0).mean()),
            five_success_rate=float((successes >= 5).mean()),
            drop_rate=float((drops > 0).mean()),
            survival_rate=float(alive.mean()),
            mean_duration_seconds=float(lengths.mean() * environment.dt),
            episodes=episodes,
        )
        return summary, rows

    return evaluate


def plateau_status(history, *, window_transitions, min_improvement):
    """Flag a flat best-so-far event count; never equate a plateau with solving."""
    if not history:
        return {"available": False, "plateau": False}
    latest = history[-1]["simulator_transitions"]
    before = [
        r for r in history if r["simulator_transitions"] <= latest - window_transitions
    ]
    if not before:
        return {"available": False, "plateau": False}
    old_best = max(r["mean_success_events"] for r in before)
    best = max(r["mean_success_events"] for r in history)
    gain = best - old_best
    return dict(
        available=True,
        plateau=gain < min_improvement,
        best_event_gain=gain,
        window_transitions=window_transitions,
        solved_claim=False,
    )


def selection_score(summary):
    return (
        summary["five_success_rate"],
        summary["mean_success_events"],
        -summary["drop_rate"],
        summary["mean_return"],
    )
