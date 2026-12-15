import jax
import jax.numpy as jp
import numpy as np
import pytest
from omegaconf import OmegaConf

from learning.publication.io import read_json
from learning.reinforcement.task import Task
from learning.sweeps.drlr_baseline import validate_evaluation_seeds
from tools.run_drlr_baseline import PROFILES, ROOT, build_plan, main

DEFAULTS = PROFILES["pointmass"]


def load_config(path):
    return OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / path))


def test_pointmass_distinguishes_terminal_success_from_timeout():
    task_config = load_config("task/pointmass_baseline.yaml")
    task_config["env"]["episode_length"] = 1
    task = Task(
        {
            "task": task_config,
            "contract": load_config("contract/pointmass_baseline.yaml"),
        }
    )
    try:
        reset = task.reset(jax.random.split(jax.random.key(42), 2))
        np.testing.assert_array_equal(reset.info["executed_normalized_action"], 0)
        np.testing.assert_array_equal(reset.info["privileged"], 0)
        reset = reset.replace(
            data=reset.data.replace(qpos=jp.array([[0.0, 0.0], [0.2, 0.2]]))
        )
        following = task.step(reset, jp.array([[0.0, 0.0], [2.0, -2.0]]))
        np.testing.assert_array_equal(following.done, [1, 1])
        np.testing.assert_array_equal(following.metrics["is_success"], [1, 0])
        np.testing.assert_allclose(following.reward, [99.99, -0.01])
        np.testing.assert_array_equal(task.executed(following), [[0, 0], [1, -1]])
        assert task.contract.control_dt == task.contract.sim_dt == 0.02
    finally:
        task.close()


def test_sweep_uses_one_bootstrap_and_promotes_at_the_shared_budget(tmp_path):
    settings = {**read_json(DEFAULTS), "num_envs": [128, 1024], "seeds": [4, 5]}
    checkpoint = tmp_path / "dp.pkl"
    plan = build_plan(settings, tmp_path, "cpu", checkpoint)
    assert len(plan["setup"]) == 1
    bootstrap = plan["setup"][0]["command"]
    assert "+drlr_baseline.mode=bootstrap" in bootstrap
    assert [(arm["num_envs"], arm["seed"]) for arm in plan["arms"]] == [
        (128, 4),
        (128, 5),
        (1024, 4),
        (1024, 5),
    ]
    for arm in plan["arms"]:
        command = arm["command"]
        assert f"rl.budget.value={settings['transitions']}" in command
        assert (
            f"rl.evaluation_gate.minimum_transitions={settings['transitions']}"
            in command
        )
        assert f'+drlr_baseline.bootstrap_dir="{tmp_path / "bootstrap"}"' in command
        assert f'il.checkpoint="{checkpoint}"' in command
        assert not any(arg.startswith("rl.warmup_vector_steps=") for arg in command)


def test_sweep_can_match_warmup_transitions(tmp_path):
    settings = {
        **read_json(DEFAULTS),
        "num_envs": [128, 1024],
        "seeds": [0],
        "warmup_transitions": 512_000,
    }
    plan = build_plan(settings, tmp_path, "cpu", tmp_path / "dp.pkl")
    assert plan["settings"]["warmup_transitions"] == 512_000
    assert "rl.warmup_vector_steps=4000" in plan["arms"][0]["command"]
    assert "rl.warmup_vector_steps=500" in plan["arms"][1]["command"]


def test_sweep_rejects_misaligned_warmup_budget(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--envs", "128", "1024", "--warmup-transitions", "512001"])
    assert error.value.code == 2
    assert (
        "Warmup transitions must be nonnegative and divisible"
        in capsys.readouterr().err
    )


def test_curve_and_endpoint_panels_stay_disjoint_from_acceptance_and_each_other():
    rl = load_config("rl/drlr2_sac.yaml")
    settings = read_json(DEFAULTS)
    validate_evaluation_seeds(rl, settings)
    for start in (settings["curve_seed_start"], rl["evaluation_gate"]["seed_start"]):
        with pytest.raises(ValueError, match="must be disjoint"):
            validate_evaluation_seeds(rl, {**settings, "endpoint_seed_start": start})
