"""Render reproducible examples of the DLO reset modes for the environment guide."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402

from envs.grasped_end_dlo.dlo import bernstein_curvature  # noqa: E402
from envs.grasped_end_dlo.insert.config import default_config  # noqa: E402
from envs.grasped_end_dlo.insert.task import GraspedEndDloInsert  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seed = 23
    pictures = []
    coefficients = None
    for mode in ("keyframe", "angle_v1", "bernstein_v1"):
        config = default_config()
        config.impl = "jax"
        # Keep the same root pose to isolate rest-shape differences.
        config.reset_pos_min = config.reset_pos_max = [0.0, 0.0, 0.0]
        config.reset_rot_min = config.reset_rot_max = [0.0, 0.0, 0.0]
        config.initial_curvature_randomization = mode != "keyframe"
        if mode != "keyframe":
            config.curvature_mode = mode
        if mode == "angle_v1":
            # Pure local-Z bending, as local Y is the cable axis.
            config.curvature_theta_min = config.curvature_theta_max = np.pi / 3
            config.curvature_phi_min = config.curvature_phi_max = np.pi / 2
        env = GraspedEndDloInsert(config)
        try:
            state = env.reset(jax.random.PRNGKey(seed))
            if mode == "bernstein_v1":
                coefficients = np.asarray(
                    state.info["curvature_bernstein_coefficients"]
                )
            data = env.update_mj_data(state)
            # Visualization only: improve contrast without changing the reset.
            for geom_id in range(env.mj_model.ngeom):
                name = mj.mj_id2name(env.mj_model, mj.mjtObj.mjOBJ_GEOM, geom_id) or ""
                if name.startswith("cable:"):
                    env.mj_model.geom_rgba[geom_id] = [0.12, 0.8, 0.75, 1.0]
                elif name.startswith("pipe:"):
                    env.mj_model.geom_rgba[geom_id] = [0.75, 0.8, 0.9, 0.45]
            mj.mj_forward(env.mj_model, data)
            camera = mj.MjvCamera()
            camera.lookat[:] = [0.0, 0.2, 0.15]
            camera.distance = 0.7
            camera.azimuth = 135
            camera.elevation = -20
            with mj.Renderer(env.mj_model, height=500, width=600) as renderer:
                renderer.update_scene(data, camera=camera)
                pictures.append(renderer.render().copy())
        finally:
            env.close()
    assert coefficients is not None

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    titles = ("Keyframe", "Angle: 60° around local Z", "Bernstein: seed 23")
    for axis, picture, title in zip(axes, pictures, titles, strict=True):
        axis.imshow(picture)
        axis.set_title(title, fontsize=11)
        axis.axis("off")
    fig.savefig(args.output / "dlo-initialization-examples.png", dpi=160)
    plt.close(fig)

    s = np.linspace(0, 1, 201)
    profile = np.asarray(bernstein_curvature(jp.asarray(coefficients), jp.asarray(s)))
    b1 = 3 * s * (1 - s) ** 2
    b2 = 3 * s**2 * (1 - s)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    axes[0].plot(s, b1, label="first interior coefficient")
    axes[0].plot(s, b2, label="second interior coefficient")
    axes[0].set(
        title="Bernstein weights", ylabel="Weight", xlabel="Fraction along cable"
    )
    axes[0].legend(fontsize=8)
    axes[1].plot(s, profile[:, 0], label="local X curvature")
    axes[1].plot(s, profile[:, 1], label="local Z curvature")
    axes[1].axhline(0, color="0.6", linewidth=0.7)
    axes[1].set(
        title="Rendered sample (seed 23)",
        ylabel="Curvature (1/m)",
        xlabel="Fraction along cable",
    )
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.savefig(args.output / "dlo-bernstein-profile.png", dpi=160)
    plt.close(fig)
    print("Bernstein coefficients [x1, x2, z1, z2] (1/m):", coefficients.tolist())


if __name__ == "__main__":
    main()
