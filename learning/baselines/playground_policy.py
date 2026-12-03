"""Reload native Brax parameters using the reference run's explicit recipe.

Brax 0.14.2's convenience load_policy cannot decode its own null initializer
and serialized abstract observation shapes. Rebuild the identical network from
the recorded recipe and upstream environment, then load unmodified native arrays.
"""

import importlib.metadata
import json
from pathlib import Path

from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks
from omegaconf import OmegaConf

from envs.playground_baseline import load_reference_environment


def load_reference_policy(run, step, *, deterministic=True):
    run = Path(run).resolve()
    reference = json.loads((run / "reference_config.json").read_text())
    if reference["checkpoint_format"] != "native_brax_ppo":
        raise ValueError("Expected a native Brax reference checkpoint")
    for name, version in reference["packages"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Incompatible checkpoint package version: {name}")
    config = OmegaConf.to_container(OmegaConf.load(run / "resolved_config.yaml"))
    env, env_config = load_reference_environment(config["task"])
    if env_config.to_dict() != reference["environment_config"]:
        raise ValueError("Upstream environment settings differ from the saved run")
    ppo = reference["ppo"]
    architecture = dict(ppo["network_factory"])
    for key in ("policy_hidden_layer_sizes", "value_hidden_layer_sizes"):
        architecture[key] = tuple(architecture[key])
    kwargs = {}
    if ppo["normalize_observations"]:
        kwargs["preprocess_observations_fn"] = running_statistics.normalize
    network = networks.make_ppo_networks(
        env.observation_size, env.action_size, **architecture, **kwargs
    )
    params = checkpoint.load(run / "checkpoints" / f"{int(step):012d}")
    return env, networks.make_inference_fn(network)(params, deterministic=deterministic)
