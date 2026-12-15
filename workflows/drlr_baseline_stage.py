"""Execute a baseline sweep stage with the canonical DRLR configuration."""

import hydra

from learning.config import execute_workflow, register_configs
from learning.sweeps.drlr_baseline import run_stage

register_configs()


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="train_recursive_drlr_rma"
)
def main(config):
    execute_workflow(config, run_stage)


if __name__ == "__main__":
    main()
