"""Read-only Cartpole derivative probes; never supply training targets."""

import jax
import jax.numpy as jp
from jax.flatten_util import ravel_pytree

from learning.supermimic.objectives import survival_return


def derivative_metrics(predicted, measured, repeated):
    """Compare action derivatives, including finite-difference sensitivity."""
    cosine = jp.sum(predicted * measured) / jp.maximum(
        jp.linalg.norm(predicted) * jp.linalg.norm(measured), 1e-12
    )
    return dict(
        action_state_derivative_rmse=jp.sqrt(jp.mean((predicted - measured) ** 2)),
        action_state_derivative_cosine=cosine,
        action_state_derivative_real_norm=jp.linalg.norm(measured),
        action_state_derivative_model_norm=jp.linalg.norm(predicted),
        finite_difference_sensitivity=jp.sqrt(jp.mean((measured - repeated) ** 2)),
    )


def make_diagnostics(learner, epsilon):
    """Probe one-step dynamics and separate reward/bootstrap actor gradients.

    The finite differences use +/- epsilon and +/- epsilon/2 on copied native
    simulator states from excluded training lanes. No validation/test seeds,
    replay insertion, optimizer updates or qualification decisions are involved.
    """
    task, network = learner.task, learner.network
    if not task.name.startswith("Cartpole") or task.action_size != 1:
        raise ValueError("Action derivative diagnostics currently require Cartpole")

    def diagnose(model, params, normalizer, real_state, key):
        starts = jax.vmap(task.encode)(real_state)
        logits = network.policy_network.apply(normalizer, params.policy, real_state.obs)
        # Keep both perturbations inside the executed-action clipping boundary.
        action = jp.clip(
            network.parametric_action_distribution.mode(logits),
            -1 + 2 * epsilon,
            1 - 2 * epsilon,
        )

        def prediction(action):
            following, reward, _ = learner.predict(model, starts, action)
            return following / learner.scale, reward

        _, (predicted, reward_derivative) = jax.jvp(
            prediction, (action,), (jp.ones_like(action),)
        )

        def physical(action):
            following = jax.vmap(task.env.step)(
                real_state.replace(info=dict(real_state.info)), action
            )
            return jax.vmap(task.encode)(following) / learner.scale, following.reward

        def difference(eps):
            plus, minus = physical(action + eps), physical(action - eps)
            return jax.tree.map(lambda a, b: (a - b) / (2 * eps), plus, minus)

        measured, reward_measured = difference(epsilon)
        repeated, _ = difference(epsilon / 2)
        metrics = derivative_metrics(predicted, measured, repeated)
        metrics["action_reward_derivative_rmse"] = jp.sqrt(
            jp.mean((reward_derivative - reward_measured) ** 2)
        )
        noise_key, final_key = jax.random.split(key)

        def components(actor):
            final, rollout = learner.imagine(
                actor, model, normalizer, starts, noise_key
            )
            rewards, terminals = rollout[1:3]
            value = network.value_network.apply(
                normalizer,
                jax.lax.stop_gradient(params.value),
                learner.imagined_observation(final, normalizer, final_key),
            )
            reward_return = survival_return(
                rewards, terminals, jp.zeros_like(value), learner.gamma
            )
            bootstrap = (
                learner.gamma ** learner.options["horizon_steps"]
                * jp.prod(1 - terminals, axis=0)
                * value
            )
            return jp.stack((jp.mean(reward_return), jp.mean(bootstrap)))

        gradients = jax.jacrev(components)(params.policy)
        reward_grad, _ = ravel_pytree(jax.tree.map(lambda x: x[0], gradients))
        bootstrap_grad, _ = ravel_pytree(jax.tree.map(lambda x: x[1], gradients))
        reward_norm = jp.linalg.norm(reward_grad)
        bootstrap_norm = jp.linalg.norm(bootstrap_grad)
        metrics.update(
            reward_actor_grad_norm=reward_norm,
            bootstrap_actor_grad_norm=bootstrap_norm,
            bootstrap_gradient_fraction=bootstrap_norm
            / jp.maximum(reward_norm + bootstrap_norm, 1e-12),
            reward_bootstrap_gradient_cosine=jp.sum(reward_grad * bootstrap_grad)
            / jp.maximum(reward_norm * bootstrap_norm, 1e-12),
        )
        return metrics

    return diagnose
