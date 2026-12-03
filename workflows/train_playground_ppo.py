"""Train the upstream Playground LEAP baseline with official Brax PPO."""

import os

# Leave GPU memory for Warp collision buffers alongside JAX arrays.
# Set before importing modules that initialize JAX; explicit user settings win.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import hydra
from omegaconf import DictConfig

from learning.baselines.playground_ppo import train, validate_config
from learning.config import execute_workflow
from learning.config.runtime import resolved_mapping


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="train_playground_ppo"
)
def main(config: DictConfig):
    validate_config(resolved_mapping(config))
    execute_workflow(config, train)


if __name__ == "__main__":
    main()
