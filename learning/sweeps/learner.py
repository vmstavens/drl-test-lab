"""Task-general SuperMimic actor/critic; inherits no PPO optimization calls."""

import jax
import jax.numpy as jp
import optax

from learning.supermimic.playground import ModelBasedLearner


class SweepLearner(ModelBasedLearner):
    model_contract_version = 3

    def initialize(self, key, policy):
        state = super().initialize(key, policy)
        # 1B real transitions can imply >2^31 fitting transitions.
        return state.replace(
            fitted=jp.array(0, jp.uint32), imagined=jp.array(0, jp.uint32)
        )

    def predict(self, params, state, action, goal_velocity=None):
        action = self.task.model_action(state, action)
        context = jp.zeros((*state.shape[:-1], 1))
        predicted = (
            self.model.apply(params, state / self.scale, action, context) * self.scale
        )
        if goal_velocity is None:
            goal_velocity = jp.full((*state.shape[:-1], 3), 3.0)
        following = jax.vmap(self.task.transition)(
            predicted, state, action, goal_velocity
        )
        reward, logit = self.model.apply(
            params,
            state / self.scale,
            action,
            following / self.scale,
            context,
            context,
            method=self.model.outcomes,
        )
        reward, logit = self.task.outcomes(following, action, reward, logit)
        return following, reward, logit

    def imagined_observation(self, state, normalizer, key=None):
        key = jax.random.PRNGKey(0) if key is None else key
        obs = self.task.observation(state, key)
        radius = self.options["observation_clip_std"]
        return {
            name: jp.clip(
                value,
                normalizer.mean[name] - radius * normalizer.std[name],
                normalizer.mean[name] + radius * normalizer.std[name],
            )
            for name, value in obs.items()
        }

    def windows(self, data, key, count, *, holdout=False):
        batch = super().windows(data, key, count, holdout=holdout)
        batch["action"] = batch["executed"]
        return batch

    def errors(self, params, batch):
        def step(carry, transition):
            state, alive = carry
            goal = transition["next_state"][:, 65:68] if self.task.delegate else None
            following, reward, logit = self.predict(
                params, state, transition["action"], goal
            )
            error = (following - transition["next_state"]) / self.scale
            parts = jp.stack(
                (
                    jp.mean(error**2, -1),
                    (reward - transition["reward"]) ** 2,
                    optax.sigmoid_binary_cross_entropy(logit, transition["terminal"]),
                ),
                -1,
            )
            return (following, alive * (1 - transition["done"])), (
                jp.sum(parts * alive[:, None], 0),
                jp.sum(alive),
                jp.max(jp.abs(following / self.scale)),
            )

        return jax.lax.scan(
            step,
            (batch["state"][:, 0], jp.ones(len(batch["state"]))),
            jax.tree.map(lambda x: jp.swapaxes(x, 0, 1), batch),
        )[1]

    def model_loss(self, params, batch):
        sums, weights, _ = self.errors(params, batch)
        parts = jp.sum(sums, 0) / jp.maximum(jp.sum(weights), 1)
        return jp.sum(parts), parts

    def validate_rollout(self, model, data):
        extra = data.extras["state_extras"]
        n = len(data.reward)
        split = min(n - 1, max(1, int(n * (1 - self.options["holdout_fraction"]))))
        h = self.options["horizon_steps"]
        batch = dict(
            state=extra["sm_before"],
            next_state=extra["sm_after"],
            action=extra["sm_executed"],
            reward=data.reward,
            terminal=extra["sm_terminal"],
            done=1 - data.discount,
        )
        batch = jax.tree.map(lambda x: x[split:, :h], batch)
        sums, weights, maximum = self.errors(model, batch)
        parts = jp.sum(sums, 0) / jp.maximum(jp.sum(weights), 1)
        result = dict(
            rollout_state_rmse=jp.sqrt(parts[0]),
            rollout_reward_rmse=jp.sqrt(parts[1]),
            rollout_terminal_bce=parts[2],
            rollout_state_abs_max=jp.max(maximum),
        )
        if self.task.delegate:
            # Preserve separate V2 physics and observation gates; an aggregate
            # error must not hide a poor observation model behind easy channels.
            original = super().validate_rollout(
                model, data._replace(action=extra["sm_executed"])
            )
            result.update(original)
        return result
