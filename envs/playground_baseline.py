"""Load the unmodified upstream benchmark with explicitly fetched local assets."""

from contextlib import contextmanager
from pathlib import Path

import jax.numpy as jnp
from mujoco_playground import registry
from mujoco_playground._src import mjx_env
from mujoco_playground._src.manipulation.leap_hand import reorient


def load_reference_environment(task):
    if task["name"] != "LeapCubeReorient":
        raise ValueError("This reference recipe supports only LeapCubeReorient")
    assets = Path(task["menagerie_path"]).resolve()
    if not (assets / "leap_hand" / "assets").is_dir():
        raise FileNotFoundError(
            "Fetch LEAP assets with: uv run --no-sync python "
            "-m tools.fetch_research_assets --run"
        )
    config = registry.get_default_config(task["name"])
    config.impl = task["impl"]
    original = mjx_env.MENAGERIE_PATH
    try:
        # Upstream exposes asset location as a module constant, not a load option.
        # Scope the path change to construction; never patch task/control code.
        mjx_env.MENAGERIE_PATH = assets
        environment = registry.load(task["name"], config=config)
    finally:
        mjx_env.MENAGERIE_PATH = original
    return environment, config


class _NumpyKeywordAdapter:
    def __getattr__(self, name):
        return getattr(jnp, name)

    @staticmethod
    def clip(value, min=None, max=None, *, a_max=None):
        # The pinned upstream orientation error uses the removed a_max spelling.
        return jnp.clip(value, min=min, max=max if a_max is None else a_max)


@contextmanager
def upstream_clip_keyword():
    original = reorient.jp
    reorient.jp = _NumpyKeywordAdapter()
    try:
        yield
    finally:
        reorient.jp = original
