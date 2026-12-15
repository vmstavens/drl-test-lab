"""Nominal Playground ReacherHard with the lab's terminal-success contract."""

import jax.numpy as jp
import mujoco
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.dm_control_suite import common, reacher

from envs.registry import register_environment

ENVIRONMENT = "ReacherHardBaselineV1"
LINK_LENGTH = 0.12
SETTLED_SPEED = 0.03
OBSERVATION_LAYOUT = (
    "shoulder_cos",
    "shoulder_sin",
    "wrist_rad",
    "tip_to_target_x_m",
    "tip_to_target_y_m",
    "shoulder_velocity_rad_s",
    "wrist_velocity_rad_s",
)


def default_config():
    config = reacher.default_config()
    config.impl = "jax"
    config.domain_level = 0.0
    return config


class ReacherHardBaseline(reacher.Reacher):
    def __init__(self, config=None, config_overrides=None):
        # Playground 0.2.0 compares versions as strings and selects the removed
        # MjSpec.find_body on MuJoCo 3.11. Build the same model using MjSpec.body.
        mjx_env.MjxEnv.__init__(self, config or default_config(), config_overrides)
        if self._config.domain_level != 0.0 or self._config.vision:
            raise ValueError(
                "ReacherHardBaselineV1 supports nominal state observations"
            )
        if self.dt != 0.02 or self.sim_dt != 0.005:
            raise ValueError(
                "ReacherHardBaselineV1 uses 5 ms physics and 20 ms control"
            )
        self._target_size = reacher.SMALL_TARGET
        self._xml_path = reacher._XML_PATH.as_posix()
        self._model_assets = common.get_assets()
        spec = mujoco.MjSpec.from_string(
            reacher._XML_PATH.read_text(), self._model_assets
        )
        spec.body("target").first_geom().size[0] = self._target_size
        self._mj_model = spec.compile()
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        self._post_init()

    @property
    def learning_contract(self):
        return dict(
            environment=ENVIRONMENT,
            observation_layout=list(OBSERVATION_LAYOUT),
            action_id="reacher_hard_motor_shoulder_wrist_v1",
            action_low=[-1.0, -1.0],
            action_high=[1.0, 1.0],
            action_units=["dimensionless", "dimensionless"],
            control_dt=self.dt,
            sim_dt=self.sim_dt,
            coordinate_frame="world_xy",
            privileged_layout=["actuator_gain_normalized", "viscous_load_normalized"],
            preprocessing="reacher_shoulder_sincos_v1",
            previous_action_source="executed",
        )

    def _get_obs(self, data, info):
        del info
        shoulder, wrist = data.qpos
        # The target mocap position is sampled after the reset's mjx.forward.
        # Read that position directly so the first observation uses the new goal.
        target = data.mocap_pos[self._target_mocap_body_id, :2]
        offset = target - data.geom_xpos[self._finger_geom_id, :2]
        return jp.concatenate(
            (jp.stack((jp.cos(shoulder), jp.sin(shoulder), wrist)), offset, data.qvel)
        )

    def reset(self, rng):
        state = super().reset(rng)
        return state.replace(
            metrics={"is_success": jp.float32(0)},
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
        distance = jp.linalg.norm(following.obs[3:5])
        angles = jp.cumsum(following.data.qpos)
        rates = jp.cumsum(following.data.qvel)
        tip_velocity = LINK_LENGTH * jp.stack(
            (-jp.sum(jp.sin(angles) * rates), jp.sum(jp.cos(angles) * rates))
        )
        success = (
            finite
            & (distance <= self._target_size)
            & (jp.linalg.norm(tip_velocity) <= SETTLED_SPEED)
        )
        done = success | (steps >= self._config.episode_length) | ~finite
        return following.replace(
            reward=jp.where(success, 99.99, -0.01),
            done=done.astype(jp.float32),
            metrics={"is_success": success.astype(jp.float32)},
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
                jp.linalg.norm(state.obs[..., 3:5], axis=-1)
            )
        }

    @staticmethod
    def expert(observation):
        cosine, sine, wrist = jp.moveaxis(observation[..., :3], -1, 0)
        shoulder = jp.arctan2(sine, cosine)
        forearm = shoulder + wrist
        fingertip = LINK_LENGTH * jp.stack(
            (cosine + jp.cos(forearm), sine + jp.sin(forearm)), axis=-1
        )
        target = fingertip + observation[..., 3:5]
        elbow_cosine = jp.sum(target**2, axis=-1) / (2 * LINK_LENGTH**2) - 1
        # A fixed IK branch and smooth shoulder error keep demonstration actions
        # consistent at the angle wrap and through the final approach.
        desired_wrist = jp.arccos(jp.clip(elbow_cosine, -1.0, 1.0))
        desired_shoulder = (
            jp.arctan2(target[..., 1], target[..., 0]) - desired_wrist / 2
        )
        shoulder_error = jp.sin(desired_shoulder - shoulder)
        error = jp.stack((shoulder_error, desired_wrist - wrist), axis=-1)
        velocity = observation[..., 5:7]
        command = jp.array([1.2, 0.35]) * error - jp.array([0.15, 0.025]) * velocity
        return jp.clip(command, -1.0, 1.0)

    def close(self):
        pass


register_environment(ENVIRONMENT, ReacherHardBaseline, default_config)
