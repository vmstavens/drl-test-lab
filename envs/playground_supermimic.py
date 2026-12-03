"""Task adapter for the exact upstream LEAP benchmark used by official PPO.

Simulation, noisy observations, rewards and moving goals delegate to Playground.
The learned state includes controller memory and the actual noisy observation.
"""

import hashlib

import jax.numpy as jp
from ml_collections import ConfigDict

from envs.playground_baseline import load_reference_environment, upstream_clip_keyword
from envs.registry import register_environment

OBSERVATIONS = [f"upstream_state_{i}" for i in range(57)]


def default_config():
    return ConfigDict(
        dict(
            impl="warp",
            menagerie_path="data/assets/mujoco_menagerie",
            ctrl_dt=0.05,
            sim_dt=0.01,
            episode_length=1000,
        )
    )


class PlaygroundReorientTask:
    def __init__(self, config=None, config_overrides=None):
        self._config = config or default_config()
        self._config.update(config_overrides or {})
        if self._config.ctrl_dt != 0.05 or self._config.sim_dt != 0.01:
            raise ValueError("The aligned benchmark preserves upstream timing")
        self.upstream, native_config = load_reference_environment(
            dict(
                name="LeapCubeReorient",
                impl=self._config.impl,
                menagerie_path=self._config.menagerie_path,
            )
        )
        if native_config.history_len != 1 or native_config.ema_alpha != 1.0:
            raise ValueError(
                "Revise the adapter contract for upstream history/EMA changes"
            )
        self.dt = self.upstream.dt
        self.action_size = 16
        self.observation_size = 57
        self._lowers, self._uppers = self.upstream._lowers, self.upstream._uppers
        digest = hashlib.sha256()
        for name, content in sorted(self.upstream.model_assets.items()):
            digest.update(name.encode())
            digest.update(content)
        self.asset_digest = digest.hexdigest()

    @property
    def learning_contract(self):
        return dict(
            environment="PlaygroundReorientAlignedV1",
            observation_layout=OBSERVATIONS,
            action_id="playground_normalized_controller_input_v1",
            action_low=[-1.0] * 16,
            action_high=[1.0] * 16,
            action_units=["normalized_controller_command"] * 16,
            control_dt=0.05,
            sim_dt=0.01,
            coordinate_frame="playground_leap_world_wxyz_v1",
            privileged_layout=["nominal_context"],
            preprocessing="upstream_noisy_state57_v1",
            previous_action_source="executed",
        )

    @property
    def model_spec(self):
        return dict(
            version=1,
            asset_sha256=self.asset_digest,
            controller="upstream_increment_and_goal_progression_v1",
            state_layout=[
                *[f"qpos_{i}" for i in range(23)],
                *[f"qvel_{i}" for i in range(22)],
                *[f"motor_target_{i}" for i in range(16)],
                *[f"goal_quat_{i}" for i in range(4)],
                *[f"goal_velocity_{i}" for i in range(3)],
                *[f"last_command_{i}" for i in range(16)],
                *[f"last_last_command_{i}" for i in range(16)],
                *[f"upstream_privileged_{i}" for i in range(128)],
            ],
            state_scale=[1.0] * 23 + [5.0] * 22 + [1.0] * 183,
            goal_layout=["unused_goal_dynamic_goal_in_state"],
            dynamics_input="requested_controller_command",
            append_previous_action=False,
            upstream_evaluation=True,
            observation_slice=[100, 157],
            value_slice=[100, 228],
            noisy_observation_model="deterministic_conditional_mean",
        )

    def _adapt(self, state, command, steps):
        native = state.obs
        physical_terminal = state.done.astype(bool)
        info = {
            **state.info,
            "native_observation": native,
            "privileged": jp.zeros(1),
            "executed_action": command,
            "terminated": physical_terminal,
            "steps": steps,
        }
        metrics = {
            **state.metrics,
            "is_success": state.metrics["reward/success"],
            "dropped": (self.upstream.get_cube_position(state.data)[2] < -0.05).astype(
                jp.float32
            ),
        }
        return state.replace(
            obs=native["state"],
            info=info,
            metrics=metrics,
            done=(physical_terminal | (steps >= self._config.episode_length)).astype(
                jp.float32
            ),
        )

    def reset(self, key):
        return self._adapt(self.upstream.reset(key), jp.zeros(16), jp.array(0))

    def step(self, state, action):
        command = jp.clip(action, -1, 1)
        native = state.replace(obs=state.info["native_observation"])
        with upstream_clip_keyword():
            following = self.upstream.step(native, command)
        executed = (following.data.ctrl - state.data.ctrl) / 0.5
        return self._adapt(following, executed, state.info["steps"] + 1)

    def model_state(self, state):
        return jp.concatenate(
            (
                state.data.qpos,
                state.data.qvel,
                state.data.ctrl,
                state.data.mocap_quat[0],
                state.info["goal_quat_dquat"],
                state.info["last_act"],
                state.info["last_last_act"],
                state.info["native_observation"]["privileged_state"],
            )
        )

    def model_goal(self, state):
        return jp.zeros(1)

    def model_observation(self, state, goal, context):
        return state[100:157]

    def model_value_observation(self, state, goal, context):
        return state[..., 100:228]

    def model_project(self, state):
        for start in (19, 61):
            quaternion = state[start : start + 4]
            norm = jp.sqrt(jp.maximum(jp.sum(quaternion**2), 1e-12))
            quaternion = jp.where(
                norm > 1e-6,
                quaternion / jp.maximum(norm, 1e-6),
                jp.array([1.0, 0, 0, 0]),
            )
            state = state.at[start : start + 4].set(quaternion)
        return state

    def model_action(self, state, requested):
        targets = jp.clip(
            state[45:61] + jp.clip(requested, -1, 1) * 0.5, self._lowers, self._uppers
        )
        return (targets - state[45:61]) / 0.5

    def model_transition(self, predicted, state, command):
        targets = jp.clip(state[45:61] + command * 0.5, self._lowers, self._uppers)
        return (
            predicted.at[45:61]
            .set(targets)
            .at[68:84]
            .set(command)
            .at[84:100]
            .set(state[68:84])
            .at[141:157]
            .set(state[68:84])
        )

    def close(self):
        pass


register_environment(
    "PlaygroundReorientAlignedV1", PlaygroundReorientTask, default_config
)
