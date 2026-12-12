"""The sole task boundary used by collection, training and evaluation."""

import copy

import jax
import jax.numpy as jp

from learning.contracts import LearningContract
from learning.evaluation.rollouts import create_environment


class Task:
    """Batch raw environment state; expose normalized commands and privileged factors.

    Custom environments provide info['privileged'] and info['executed_action'].
    The latter is in physical command units, after controller clipping/filtering.
    There is no automatic reset: the collector owns episode boundaries.
    """

    def __init__(self, config, *, domain_level=None):
        self.contract = LearningContract.from_config(config)
        cfg = copy.deepcopy(config)
        if domain_level is not None:
            cfg["task"]["env"]["domain_level"] = domain_level
        self.base = create_environment(cfg)
        self.contract.require(self.base.learning_contract)
        self.reset = jax.jit(jax.vmap(self._reset))
        self.step = jax.jit(jax.vmap(self._step))
        self.action_size = len(self.contract.action_low)
        self.observation_size = len(self.contract.observation_layout)

    def _reset(self, key):
        state = self.base.reset(key)
        return state.replace(
            obs=jp.concatenate((state.obs, state.info["privileged"], state.obs)),
            info={
                **state.info,
                "executed_normalized_action": jp.zeros_like(
                    state.info["executed_action"]
                ),
            },
        )

    def _step(self, state, normalized):
        low, high = (
            jp.asarray(self.contract.action_low),
            jp.asarray(self.contract.action_high),
        )
        physical = low + (jp.clip(normalized, -1, 1) + 1) * 0.5 * (high - low)
        following = self.base.step(state, physical)
        executed = self.executed(following)
        return following.replace(
            obs=jp.concatenate(
                (
                    following.obs,
                    following.info["privileged"],
                    state.obs[: self.observation_size],
                )
            ),
            info={**following.info, "executed_normalized_action": executed},
        )

    def executed(self, state):
        action = state.info["executed_action"]
        low, high = (
            jp.asarray(self.contract.action_low),
            jp.asarray(self.contract.action_high),
        )
        return 2 * (action - low) / (high - low) - 1

    def logging_metrics(self, state):
        """Return optional physical diagnostics using native task observations."""
        hook = getattr(self.base, "logging_metrics", None)
        if hook is None:
            return {}
        return hook(state.replace(obs=state.obs[..., : self.observation_size]))

    def model_state(self, state):
        """Privileged Markov state, separate from the deployed actor observation."""
        raw = state.replace(obs=state.obs[..., : self.observation_size])
        return jax.vmap(self.base.model_state)(raw)

    def model_goal(self, state):
        return jax.vmap(self.base.model_goal)(state)

    def model_context(self, state):
        return state.info["privileged"]

    def model_observation(self, state, goal, context):
        return jax.vmap(self.base.model_observation)(state, goal, context)

    def model_project(self, state):
        return jax.vmap(self.base.model_project)(state)

    def model_action(self, state, requested):
        if hasattr(self.base, "model_action"):
            return jax.vmap(self.base.model_action)(state, requested)
        return jp.clip(requested, -1.0, 1.0)

    def model_transition(self, predicted, state, executed):
        predicted = self.model_project(predicted)
        if hasattr(self.base, "model_transition"):
            return jax.vmap(self.base.model_transition)(predicted, state, executed)
        return predicted

    def close(self):
        self.base.close()
