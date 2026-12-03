"""Clean-state surrogate contract for the unmodified Playground hand task.

Only the model representation changes. Native simulation and deployed policy
observations still use Playground's original noise, reward and reset semantics.
"""

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco.mjx._src import math

from envs.playground_model_data import ModelDataWrapper
from envs.playground_supermimic import PlaygroundReorientTask


class CleanModelDataWrapper(ModelDataWrapper):
    @staticmethod
    def encode(state):
        encoded = ModelDataWrapper.encode(state)
        privileged = state.obs["privileged_state"]
        # The native privileged tail contains the noise-free sensor readings.
        clean = jp.concatenate(
            (
                privileged[..., 57:73],
                privileged[..., 57:73] - state.data.ctrl,
                privileged[..., 101:110],
                privileged[..., 41:57],
            ),
            axis=-1,
        )
        return encoded.at[..., 100:157].set(clean)


class CleanReorientModel(PlaygroundReorientTask):
    """Version two: derived geometry and controller memory, separate sensor noise."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.upstream._config
        if cfg.pert_config.enable or cfg.obs_noise.random_ori_injection_prob != 0:
            raise ValueError("V2 requires nominal dynamics and additive sensor noise")
        scales = cfg.reward_config.scales
        if (
            cfg.reward_config.success_reward != 100.0
            or scales.orientation != 5.0
            or scales.position != 0.5
            or any(
                value > 0
                for name, value in scales.items()
                if name not in ("orientation", "position")
            )
        ):
            raise ValueError(
                "V2 reward bound requires the declared native reward contract"
            )
        self.noise = cfg.obs_noise
        model = self.upstream.mj_model
        # A compact differentiable kinematic tree; no collision/physics calls.
        if np.any(model.body_jntnum > 1):
            raise ValueError("V2 kinematics requires at most one joint per body")
        self.parents = jp.asarray(model.body_parentid)
        self.body_pos = jp.asarray(model.body_pos)
        self.body_quat = jp.asarray(model.body_quat)
        joint = np.maximum(model.body_jntadr, 0)
        self.hinges = jp.asarray(
            (model.body_jntnum == 1)
            & (model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE)
        )
        self.qadr = jp.asarray(model.jnt_qposadr[joint])
        self.qzero = jp.asarray(model.qpos0)
        self.axes = jp.asarray(model.jnt_axis[joint])
        self.anchors = jp.asarray(model.jnt_pos[joint])
        names = ("grasp_site", "th_tip", "if_tip", "mf_tip", "rf_tip")
        sites = [model.site(name).id for name in names]
        self.site_bodies = jp.asarray(model.site_bodyid[sites])
        self.site_pos = jp.asarray(model.site_pos[sites])
        self.site_quat = jp.asarray(model.site_quat[sites])

    @property
    def model_spec(self):
        spec = super().model_spec
        spec.update(
            version=2,
            controller="clean_state_analytic_geometry_v2",
            noisy_observation_model="clean_targets_external_native_noise_v2",
            goal_transition="analytic_success_with_external_uniform_velocity",
            reward_head="learned_reward_smooth_upper_bound_100.275",
            reward_upper_bound=100.275,
        )
        spec["state_layout"][100:] = [f"clean_privileged_{i}" for i in range(128)]
        return spec

    def geometry(self, qpos):
        count = len(self.parents)
        positions = jp.zeros((count, 3))
        quaternions = jp.tile(jp.array([1.0, 0, 0, 0]), (count, 1))

        def body(i, carry):
            positions, quaternions = carry
            angle = jp.where(
                self.hinges[i], qpos[self.qadr[i]] - self.qzero[self.qadr[i]], 0
            )
            rotation = jp.concatenate(
                (jp.cos(angle / 2)[None], self.axes[i] * jp.sin(angle / 2))
            )
            local_quat = math.quat_mul(self.body_quat[i], rotation)
            local_pos = (
                self.body_pos[i]
                + math.rotate(self.anchors[i], self.body_quat[i])
                - math.rotate(self.anchors[i], local_quat)
            )
            parent = self.parents[i]
            position = positions[parent] + math.rotate(local_pos, quaternions[parent])
            quat = math.quat_mul(quaternions[parent], local_quat)
            return positions.at[i].set(position), quaternions.at[i].set(quat)

        positions, quaternions = jax.lax.fori_loop(
            1, count, body, (positions, quaternions)
        )
        site_quats = jax.vmap(math.quat_mul)(
            quaternions[self.site_bodies], self.site_quat
        )
        sites = positions[self.site_bodies] + jax.vmap(math.rotate)(
            self.site_pos, quaternions[self.site_bodies]
        )
        fingertips = jax.vmap(
            lambda p: math.rotate(p - sites[0], math.quat_inv(site_quats[0]))
        )(sites[1:])
        return sites[0], fingertips.reshape(-1)

    def model_transition(self, predicted, state, command, goal_velocity=None):
        predicted = self.model_project(predicted)
        targets = jp.clip(state[45:61] + command * 0.5, self._lowers, self._uppers)
        palm, fingertips = self.geometry(predicted[:23])
        difference = math.quat_mul(predicted[19:23], math.quat_inv(state[61:65]))
        orientation = math.quat_to_mat(difference).reshape(-1)[3:]
        position = palm - predicted[16:19]
        # The observation is produced BEFORE goal progression and history update.
        clean = jp.concatenate(
            (
                predicted[:16],
                predicted[:16] - targets,
                position,
                orientation,
                state[68:84],
            )
        )
        privileged = jp.concatenate(
            (
                clean,
                predicted[:16],
                predicted[23:39],
                fingertips,
                position,
                orientation,
                predicted[39:42],
                math.rotate(predicted[42:45], predicted[19:23]),
                jp.zeros(12),
            )
        )
        angle = 2 * jp.arctan2(jp.linalg.norm(difference[1:]), jp.abs(difference[0]))
        velocity = jp.where(
            angle < 0.1,
            jp.full(3, 3.0) if goal_velocity is None else goal_velocity,
            state[65:68] * 0.8,
        )
        goal = math.quat_integrate(state[61:65], velocity, 2 * jp.array(self.dt))
        return (
            predicted.at[45:61]
            .set(targets)
            .at[61:65]
            .set(goal)
            .at[65:68]
            .set(velocity)
            .at[68:84]
            .set(command)
            .at[84:100]
            .set(state[68:84])
            .at[100:228]
            .set(privileged)
        )

    def noisy_observation(self, state, key):
        clean = state[..., 100:157]
        joint_key, position_key, orientation_key = jax.random.split(key, 3)
        joint_noise = (
            jax.random.uniform(joint_key, clean[..., :16].shape, minval=-1, maxval=1)
            * self.noise.level
            * self.noise.scales.joint_pos
        )
        position_noise = (
            jax.random.uniform(
                position_key, clean[..., 32:35].shape, minval=-1, maxval=1
            )
            * self.noise.level
            * self.noise.scales.cube_pos
        )
        rows = clean[..., 35:41].reshape((*clean.shape[:-1], 2, 3))
        matrix = jp.concatenate(
            (jp.cross(rows[..., 0, :], rows[..., 1, :])[..., None, :], rows), axis=-2
        )
        # Isotropic quaternion noise can equivalently be sampled about identity
        # and left-multiplied: this preserves the native conditional distribution.
        noise = (
            jax.random.normal(orientation_key, (*clean.shape[:-1], 4))
            * self.noise.level
            * self.noise.scales.cube_ori
        )
        noise = noise.at[..., 0].add(1)
        noise = noise / jp.maximum(jp.linalg.norm(noise, axis=-1, keepdims=True), 1e-8)
        rotation = jax.vmap(math.quat_to_mat)(noise)
        noisy_orientation = (rotation @ matrix).reshape((*clean.shape[:-1], 9))[..., 3:]
        noisy = (
            clean.at[..., :16]
            .add(joint_noise)
            .at[..., 16:32]
            .add(joint_noise)
            .at[..., 32:35]
            .add(-position_noise)
            .at[..., 35:41]
            .set(noisy_orientation)
        )
        return {
            "state": noisy,
            "privileged_state": state[..., 100:228].at[..., :57].set(noisy),
        }
