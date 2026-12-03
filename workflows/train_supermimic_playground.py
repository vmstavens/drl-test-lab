"""Train the learned-simulator actor–critic pilot on upstream LEAP reorientation."""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import hydra
from omegaconf import DictConfig

from learning.config import execute_workflow
from learning.config.runtime import resolved_mapping


@hydra.main(
    version_base="1.3",
    config_path="../configs",
    config_name="train_supermimic_playground",
)
def main(config: DictConfig):
    # Preview must not reserve CUDA memory through imported JAX constants.
    if config.runtime.dry_run:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from learning.supermimic.playground import train, validate_config

    validate_config(resolved_mapping(config))
    execute_workflow(config, train)


if __name__ == "__main__":
    main()
