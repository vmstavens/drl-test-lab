"""Nominal Playground PointMass with the lab's terminal-success contract."""

import jax.numpy as jp
from mujoco_playground._src.dm_control_suite import point_mass

from envs.registry import register_environment

ENVIRONMENT = "PointMassBaselineV1"


def default_config():
    config = point_mass.default_config()
    config.impl = "jax"
    config.domain_level = 0.0
    return config


class PointMassBaseline(point_mass.PointMass):
    def __init__(self, config=None, config_overrides=None):
        super().__init__(config or default_config(), config_overrides)
        if self._config.domain_level != 0.0:
            raise ValueError("PointMassBaselineV1 supports nominal dynamics only")
        if self.dt != 0.02 or self.sim_dt != 0.02:
            raise ValueError("PointMassBaselineV1 uses 20 ms physics and control")

    @property
    def learning_contract(self):
        return dict(
            environment=ENVIRONMENT,
            observation_layout=["x_m", "y_m", "vx_m_s", "vy_m_s"],
            action_id="pointmass_motor_xy_v1",
            action_low=[-1.0, -1.0],
            action_high=[1.0, 1.0],
            action_units=["dimensionless", "dimensionless"],
            control_dt=self.dt,
            sim_dt=self.sim_dt,
            coordinate_frame="world_xy",
            privileged_layout=["actuator_gain_normalized", "viscous_load_normalized"],
            preprocessing="identity_v1",
            previous_action_source="executed",
        )

    def reset(self, rng):
        state = super().reset(rng)
        return state.replace(
            metrics={**state.metrics, "is_success": jp.float32(0)},
            info={
                **state.info,
                "privileged": jp.zeros(2),
                "steps": jp.int32(0),
                "executed_action": jp.zeros(2),
                "logging_failure": jp.bool_(False),
            },
        )

    def step(self, state, action):
        command = jp.clip(action, -1.0, 1.0)
        following = super().step(state, command)
        steps = state.info["steps"] + 1
        finite = jp.all(jp.isfinite(following.obs))
        distance = jp.linalg.norm(following.obs[:2])
        speed = jp.linalg.norm(following.obs[2:])
        success = finite & (distance <= self._target_size) & (speed <= 0.03)
        done = success | (steps >= self._config.episode_length) | ~finite
        return following.replace(
            reward=jp.where(success, 99.99, -0.01),
            done=done.astype(jp.float32),
            metrics={**following.metrics, "is_success": success.astype(jp.float32)},
            info={
                **following.info,
                "steps": steps,
                "executed_action": command,
                "logging_failure": ~finite,
            },
        )

    def logging_metrics(self, state):
        return {
            "Task / Distance to target m": jp.mean(
                jp.linalg.norm(state.obs[..., :2], axis=-1)
            )
        }

    @staticmethod
    def expert(observation):
        return jp.clip(-24 * observation[..., :2] - 2 * observation[..., 2:4], -1, 1)

    def close(self):
        pass


register_environment(ENVIRONMENT, PointMassBaseline, default_config)
