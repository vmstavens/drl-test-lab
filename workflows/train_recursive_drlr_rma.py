"""Train the canonical recursive DRLR/RMA phase-one recipe; dry-run by default."""

import hydra
from omegaconf import DictConfig

from learning.config import execute_workflow, register_configs
from learning.reinforcement.recursive import train_recursive

register_configs()


def run_recursive(config, output_dir):
    settings = None
    if config["runtime"].get("phase2_after_each_stage", False):
        from learning.config.runtime import resolved_mapping

        phase2 = hydra.compose(config_name="train_recursive_rma_phase2")
        settings = resolved_mapping(phase2)["rma"]
    return train_recursive(config, output_dir, phase2_settings=settings)


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="train_recursive_drlr_rma"
)
def main(config: DictConfig):
    execute_workflow(config, run_recursive)


if __name__ == "__main__":
    main()
