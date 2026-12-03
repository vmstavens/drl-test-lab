"""Extra physical model targets without changing upstream policy inputs/physics."""

import jax.numpy as jp
from mujoco_playground import wrapper


class ModelDataWrapper(wrapper.Wrapper):
    extra_fields = ("sm_before", "sm_after", "sm_terminal", "sm_executed")

    @staticmethod
    def encode(state):
        return jp.concatenate(
            (
                state.data.qpos,
                state.data.qvel,
                state.data.ctrl,
                state.data.mocap_quat[..., 0, :],
                state.info["goal_quat_dquat"],
                state.info["last_act"],
                state.info["last_last_act"],
                state.obs["privileged_state"],
            ),
            axis=-1,
        )

    def reset(self, key):
        state = self.env.reset(key)
        encoded = self.encode(state)
        return state.replace(
            info={
                **state.info,
                "sm_before": encoded,
                "sm_after": encoded,
                "sm_terminal": state.done,
                "sm_executed": jp.zeros(16),
            }
        )

    def step(self, state, action):
        before = self.encode(state)
        following = self.env.step(state, action)
        # Captured BEFORE the outer Episode/AutoReset wrappers. These targets
        # therefore never pair a terminal transition with a reset observation.
        return following.replace(
            info={
                **following.info,
                "sm_before": before,
                "sm_after": self.encode(following),
                "sm_terminal": following.done,
                "sm_executed": (following.data.ctrl - state.data.ctrl) / 0.5,
            }
        )
