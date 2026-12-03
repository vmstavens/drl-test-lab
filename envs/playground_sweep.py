"""Versioned nominal Playground tasks for the difficulty sweep.

The first five surrogates predict clean observable state plus task memory. They
are observation-space approximations, not full MuJoCo state replacements. The
reorientation adapter retains the separately tested clean physical V2 model.
"""

from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.envs.wrappers import training
from mujoco_playground import registry, wrapper
from mujoco_playground._src import mjx_env, reward

from envs.playground_model_v2 import CleanModelDataWrapper, CleanReorientModel

TASKS = (
    "CartpoleBalance",
    "CartpoleSwingup",
    "WalkerWalk",
    "Go1JoystickFlatTerrain",
    "LeapCubeRotateZAxis",
    "LeapCubeReorient",
)


class NominalEnvironment(wrapper.Wrapper):
    """Common executed-action and fixed-command semantics for both methods."""

    def __init__(self, env, name):
        super().__init__(env)
        self.name = name

    @property
    def observation_size(self):
        size = self.env.observation_size
        return size if isinstance(size, dict) else {"state": (size,)}

    def _observation(self, state):
        if isinstance(state.obs, dict):
            return state
        return state.replace(obs={"state": state.obs})

    def reset(self, key):
        state = self.env.reset(key)
        if self.name == "Go1JoystickFlatTerrain":
            state.info["command"] = jp.array([0.5, 0.0, 0.0])
            state.info["steps_until_next_cmd"] = jp.array(1_000_000, jp.int32)
            state = state.replace(obs=self.env._get_obs(state.data, state.info))
        return self._observation(state)

    def executed(self, state, action):
        action = jp.clip(action, -1, 1)
        if self.name.startswith("Leap") or self.name.startswith("Go1"):
            scale = self.env._config.action_scale
            origin = (
                state.data.ctrl
                if self.name == "LeapCubeReorient"
                else self.env._default_pose
            )
            limits = self.mj_model.actuator_ctrlrange
            command = jp.clip(origin + scale * action, limits[:, 0], limits[:, 1])
            action = (command - origin) / scale
        return action

    def step(self, state, action):
        action = self.executed(state, action)
        if self.name == "Go1JoystickFlatTerrain":
            state.info["command"] = jp.array([0.5, 0.0, 0.0])
            state.info["steps_until_next_cmd"] = jp.array(1_000_000, jp.int32)
        if not isinstance(self.env.observation_size, dict):
            state = state.replace(obs=state.obs["state"])
        return self._observation(self.env.step(state, action))


def load_task(name, *, impl, assets):
    if name not in TASKS:
        raise ValueError(f"Unsupported sweep task: {name}")
    assets = Path(assets).resolve()
    required = "unitree_go1" if name.startswith("Go1") else "leap_hand"
    if name.startswith(("Go1", "Leap")) and not (assets / required / "assets").is_dir():
        raise FileNotFoundError(f"Missing {required} assets under {assets}")
    config = registry.get_default_config(name)
    config.impl = impl
    # Nominal dynamics; disable observation noise for new observation-space models.
    # Reorientation keeps its tested V2 external-noise contract.
    if "noise_config" in config:
        config.noise_config.level = 0.0
    if "pert_config" in config:
        config.pert_config.enable = False
    original = mjx_env.MENAGERIE_PATH
    try:
        mjx_env.MENAGERIE_PATH = assets
        native = registry.load(name, config=config)
    finally:
        mjx_env.MENAGERIE_PATH = original
    return NominalEnvironment(native, name), config


class SweepTask:
    """All task semantics used by the learned simulator live at this boundary."""

    def __init__(self, env, *, assets, impl):
        self.env = env
        self.name = env.name
        self.action_size = env.action_size
        self.actor_size = int(np.prod(env.observation_size["state"]))
        self.obs_key = (
            "privileged_state"
            if "privileged_state" in env.observation_size
            else "state"
        )
        self.obs_size = int(np.prod(env.observation_size[self.obs_key]))
        self.delegate = None
        if self.name == "LeapCubeReorient":
            self.delegate = CleanReorientModel(
                config_overrides={
                    "impl": impl,
                    "menagerie_path": str(assets),
                }
            )
            self.scale = jp.asarray(self.delegate.model_spec["state_scale"])
        else:
            # Extra memory not exposed in the policy observation: walker absolute
            # root coordinates and Go1 contact timers/peaks/current command history.
            extra = {
                "WalkerWalk": env.mj_model.nq,
                "Go1JoystickFlatTerrain": 4 + 4 + 4 + 1 + 12,
                "LeapCubeRotateZAxis": 16,
            }.get(self.name, 0)
            scale = np.ones(self.obs_size + extra, np.float32)
            if self.name.startswith("Cartpole"):
                scale[3:] = 5.0
            elif self.name == "WalkerWalk":
                scale[self.obs_size - env.mj_model.nv : self.obs_size] = 10.0
            elif self.name == "Go1JoystickFlatTerrain":
                scale[21:33] = 10.0
                scale[75:87] = 10.0
                scale[87:99] = 20.0
            elif self.name == "LeapCubeRotateZAxis":
                scale[48:64] = 10.0
                scale[64:80] = 5.0
                scale[99:105] = 5.0
            self.scale = jp.asarray(scale)
        self.model_spec = dict(
            version=3,
            task=self.name,
            state_scale=np.asarray(self.scale).tolist(),
            representation=(
                "clean_physical_v2"
                if self.delegate
                else "clean_observation_and_task_memory_v1"
            ),
            observation_size=env.observation_size,
            action_size=self.action_size,
            ctrl_dt=env.dt,
            sim_dt=env.sim_dt,
            reset="cached_initial_data_observation_and_info_except_transition_targets",
            action="normalized_executed_controller_command",
            command=[0.5, 0.0, 0.0] if self.name.startswith("Go1") else None,
        )

    def encode(self, state):
        if self.delegate:
            return CleanModelDataWrapper.encode(state)
        obs = state.obs[self.obs_key]
        if self.name == "WalkerWalk":
            extra = state.data.qpos
        elif self.name == "Go1JoystickFlatTerrain":
            extra = jp.concatenate(
                (
                    state.info["feet_air_time"],
                    state.info["swing_peak"],
                    state.info["last_contact"].astype(jp.float32),
                    state.data.qpos[..., 2:3],
                    state.info["last_act"],
                ),
                -1,
            )
        elif self.name == "LeapCubeRotateZAxis":
            extra = state.info["last_act"]
        else:
            return obs
        return jp.concatenate((obs, extra), -1)

    def model_action(self, state, action):
        action = jp.clip(action, -1, 1)
        if self.name.startswith(("Leap", "Go1")):
            scale = self.env._config.action_scale
            origin = state[..., 45:61] if self.delegate else self.env._default_pose
            limits = self.env.mj_model.actuator_ctrlrange
            command = jp.clip(origin + scale * action, limits[:, 0], limits[:, 1])
            return (command - origin) / scale
        return action

    def transition(self, predicted, before, action, goal_velocity):
        if self.delegate:
            return self.delegate.model_transition(
                predicted, before, action, goal_velocity
            )
        if self.name.startswith("Cartpole"):
            pair = predicted[1:3]
            pair = pair / jp.sqrt(jp.maximum(jp.sum(pair**2), 1e-8))
            predicted = predicted.at[1:3].set(pair)
        elif self.name == "Go1JoystickFlatTerrain":
            # Native observation reads previous executed action before updating it.
            predicted = predicted.at[33:45].set(before[-12:])
            predicted = predicted.at[45:48].set(jp.array([0.5, 0.0, 0.0]))
            # The privileged tail duplicates clean actor channels: tie them exactly.
            predicted = predicted.at[48:51].set(predicted[3:6])
            predicted = predicted.at[54:57].set(predicted[6:9])
            predicted = predicted.at[57:60].set(predicted[0:3])
            predicted = predicted.at[63:87].set(predicted[9:33])
            predicted = predicted.at[-12:].set(action)
        elif self.name == "LeapCubeRotateZAxis":
            predicted = predicted.at[16:32].set(before[-16:])
            predicted = predicted.at[32:48].set(predicted[:16])
            predicted = predicted.at[-16:].set(action)
            quat = predicted[95:99]
            predicted = predicted.at[95:99].set(
                quat / jp.sqrt(jp.maximum(jp.sum(quat**2), 1e-8))
            )
        return predicted

    def observation(self, state, key):
        if self.delegate:
            return self.delegate.noisy_observation(state, key)
        result = {"state": state[..., : self.actor_size]}
        if self.obs_key != "state":
            result[self.obs_key] = state[..., : self.obs_size]
        return result

    def outcomes(self, following, action, learned_reward, terminal_logit):
        if self.name.startswith("Cartpole"):
            upright = (following[..., 1] + 1) / 2
            centered = (1 + reward.tolerance(following[..., 0], margin=2)) / 2
            control = (
                4
                + reward.tolerance(
                    action[..., 0], margin=1, value_at_margin=0, sigmoid="quadratic"
                )
            ) / 5
            velocity = (1 + reward.tolerance(following[..., 4], margin=5)) / 2
            return upright * centered * control * velocity, jp.full_like(
                terminal_logit, -20
            )
        if self.delegate:
            learned_reward = 100.275 - jax.nn.softplus(100.275 - learned_reward)
        return learned_reward, terminal_logit

    def signals(self, state):
        result = {
            "success_events": jp.array(0.0),
            "turns": jp.array(0.0),
            "velocity_squared_error": jp.array(0.0),
        }
        if self.name == "LeapCubeReorient":
            result["success_events"] = state.metrics["reward/success"]
        elif self.name == "LeapCubeRotateZAxis":
            result["turns"] = (
                self.env.get_cube_angvel(state.data)[2] * self.env.dt / (2 * jp.pi)
            )
        elif self.name == "Go1JoystickFlatTerrain":
            velocity = self.env.get_local_linvel(state.data)
            result["velocity_squared_error"] = jp.sum(
                (velocity[:2] - jp.array([0.5, 0])) ** 2
            )
        return result


class ModelTargets(wrapper.Wrapper):
    extra_fields = ("sm_before", "sm_after", "sm_terminal", "sm_executed")

    def __init__(self, env, task):
        super().__init__(env)
        self.task = task

    def reset(self, key):
        state = self.env.reset(key)
        encoded = self.task.encode(state)
        return state.replace(
            info={
                **state.info,
                "sm_before": encoded,
                "sm_after": encoded,
                "sm_terminal": state.done,
                "sm_executed": jp.zeros(self.action_size),
            }
        )

    def step(self, state, action):
        before = self.task.encode(state)
        executed = self.env.executed(state, action)
        following = self.env.step(state, executed)
        return following.replace(
            info={
                **following.info,
                "sm_before": before,
                "sm_after": self.task.encode(following),
                "sm_terminal": following.done,
                "sm_executed": executed,
            }
        )


class CachedReset(wrapper.Wrapper):
    """Reset task memory too; retain pre-reset supervised transition targets."""

    def reset(self, keys):
        state = self.env.reset(keys)
        return state.replace(
            info={**state.info, "sweep_initial": (state.data, state.obs, state.info)}
        )

    def step(self, state, action):
        initial = state.info["sweep_initial"]
        info = {k: v for k, v in state.info.items() if k != "sweep_initial"}
        info["steps"] = jp.where(state.done, 0, info["steps"])
        following = self.env.step(
            state.replace(info=info, done=jp.zeros_like(state.done)), action
        )
        done = following.done.astype(bool)
        data = jax.vmap(lambda old, new, mask: new.where(mask, old))(
            initial[0], following.data, done
        )

        def choose(old, new):
            return jp.where(
                done.reshape(done.shape + (1,) * (new.ndim - done.ndim)), old, new
            )

        obs = jax.tree.map(choose, initial[1], following.obs)
        info = jax.tree.map(choose, initial[2], following.info)
        for key in (
            *ModelTargets.extra_fields,
            "truncation",
            "episode_done",
            "episode_metrics",
        ):
            if key in following.info:
                info[key] = following.info[key]
        return following.replace(
            data=data, obs=obs, info={**info, "sweep_initial": initial}
        )


def wrap_training(env, episode_length, action_repeat=1, randomization_fn=None):
    if randomization_fn is not None or action_repeat != 1:
        raise ValueError("Sweep requires nominal dynamics and action_repeat=1")
    return CachedReset(
        training.EpisodeWrapper(training.VmapWrapper(env), episode_length, 1)
    )
