import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from ml_collections import ConfigDict
from mujoco_playground.config import manipulation_params
from omegaconf import OmegaConf

from envs import playground_baseline
from learning.baselines import playground_ppo


def configuration():
    config = OmegaConf.to_container(
        OmegaConf.load(Path(__file__).parents[1] / "configs/train_playground_ppo.yaml")
    )
    config["runtime"] = {"device": "cpu", "dry_run": False}
    config["task"]["impl"] = "jax"
    return config


def test_default_recipe_matches_installed_upstream():
    actual = configuration()["ppo"]
    upstream = manipulation_params.brax_ppo_config("LeapCubeReorient").to_dict()
    # Config serialization turns layer-size tuples into lists.
    assert json.loads(json.dumps(actual)) == json.loads(json.dumps(upstream))


def test_reject_incomplete_ppo_batches():
    config = configuration()
    config["ppo"]["num_envs"] = 7
    with pytest.raises(ValueError, match="full env batches"):
        playground_ppo.validate_config(config)


def test_assets_are_scoped_and_environment_config_is_upstream(tmp_path, monkeypatch):
    (tmp_path / "leap_hand/assets").mkdir(parents=True)
    upstream = ConfigDict({"impl": "warp", "success_threshold": 0.1})
    original_path = playground_baseline.mjx_env.MENAGERIE_PATH
    monkeypatch.setattr(
        playground_baseline.registry, "get_default_config", lambda _: upstream
    )

    def load(name, config):
        assert name == "LeapCubeReorient"
        assert config.to_dict() == {"impl": "jax", "success_threshold": 0.1}
        assert playground_baseline.mjx_env.MENAGERIE_PATH == tmp_path
        raise RuntimeError("construction failed")

    monkeypatch.setattr(playground_baseline.registry, "load", load)
    with pytest.raises(RuntimeError, match="construction failed"):
        playground_baseline.load_reference_environment(
            {"name": "LeapCubeReorient", "impl": "jax", "menagerie_path": tmp_path}
        )
    assert playground_baseline.mjx_env.MENAGERIE_PATH == original_path


def test_official_training_wiring_and_saved_metrics(tmp_path, monkeypatch):
    config = configuration()
    environment = SimpleNamespace()
    monkeypatch.setattr(playground_ppo.jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(
        playground_ppo,
        "load_reference_environment",
        lambda _: (environment, ConfigDict({"impl": "jax"})),
    )
    monkeypatch.setattr(playground_ppo.inspect, "getfile", lambda _: __file__)

    def train(**kwargs):
        assert kwargs["environment"] is environment
        assert kwargs["eval_env"] is environment
        assert kwargs["wrap_env_fn"] is playground_ppo.wrapper.wrap_for_brax_training
        assert kwargs["network_factory"].keywords["policy_obs_key"] == "state"
        assert kwargs["network_factory"].keywords["value_obs_key"] == "privileged_state"
        assert kwargs["save_checkpoint_path"] == str(tmp_path / "checkpoints")
        assert kwargs["num_timesteps"] == 200_000_000
        assert "randomization_fn" not in kwargs
        metrics = {"eval/episode_reward": 12.0}
        kwargs["progress_fn"](128, metrics)
        return None, None, metrics

    monkeypatch.setattr(playground_ppo.ppo_train, "train", train)
    playground_ppo.train(config, tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["simulator_transitions"] == 128
    assert summary["stop_reason"] == "training_budget_completed"
    assert not summary["convergence_claim"]
    record = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert record["eval/episode_reward"] == 12.0
    assert list((tmp_path / "tensorboard").glob("events.out.tfevents.*"))


def test_device_placement_adapter_preserves_pytree_and_restores_module():
    import jax
    import numpy as np

    from learning.baselines.brax_compat import brax_device_placement

    module = SimpleNamespace(jax=jax)
    with pytest.raises(RuntimeError, match="test failure"):
        with brax_device_placement(module):
            assert module.jax.random is jax.random
            result = module.jax.device_put_replicated(
                {"weights": np.array([1.0, 2.0]), "step": 7}, jax.local_devices()[:1]
            )
            np.testing.assert_array_equal(result["weights"], [[1.0, 2.0]])
            np.testing.assert_array_equal(result["step"], [7])
            raise RuntimeError("test failure")
    assert module.jax is jax


def test_upstream_clip_adapter_keeps_orientation_math_and_restores_binding():
    import jax
    import jax.numpy as jnp
    import numpy as np

    original = playground_baseline.reorient.jp
    with playground_baseline.upstream_clip_keyword():
        operation = jax.jit(
            lambda value: playground_baseline.reorient.jp.clip(value, a_max=1.0)
        )
        np.testing.assert_array_equal(
            operation(jnp.array([-0.5, 0.5, 1.5])), [-0.5, 0.5, 1.0]
        )
    assert playground_baseline.reorient.jp is original


def test_reference_policy_rejects_package_mismatch_before_loading(tmp_path):
    from learning.baselines.playground_policy import load_reference_policy

    (tmp_path / "reference_config.json").write_text(
        json.dumps(
            {
                "checkpoint_format": "native_brax_ppo",
                "packages": {"brax": "incompatible"},
            }
        )
    )
    with pytest.raises(ValueError, match="package version: brax"):
        load_reference_policy(tmp_path, 16)
