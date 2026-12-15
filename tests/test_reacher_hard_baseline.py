import jax
import jax.numpy as jp
import numpy as np
import pytest
from mjxsim.agents.jax import DP_CFG, DiffusionPolicy
from omegaconf import OmegaConf

from learning.contracts import LearningContract
from learning.imitation.diffusion_policy import (
    DPReference,
    _MixedPrecisionDiffusionPolicy,
)
from learning.publication.io import read_json, write_json
from learning.reinforcement.task import Task
from learning.sweeps.drlr_baseline import sustained_success
from tools.run_drlr_baseline import PROFILES, ROOT, build_plan


def task_config(name):
    return {
        group: OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / group / name))
        for group in ("task", "contract")
    }


def test_reacher_hard_uses_new_goal_on_reset_and_reports_terminal_success():
    config = task_config("reacher_hard_baseline.yaml")
    config["task"]["env"]["episode_length"] = 1
    task = Task(config)
    try:
        reset = task.reset(jax.random.split(jax.random.key(42), 2))
        finger = reset.data.geom_xpos[:, task.base.mj_model.geom("finger").id, :2]
        target = reset.data.mocap_pos[:, 0, :2]
        np.testing.assert_allclose(reset.obs[:, 3:5], target - finger, atol=1e-7)
        np.testing.assert_array_equal(reset.info["executed_normalized_action"], 0)
        assert task.base.expert(reset.obs).shape == (2, 2)

        data = reset.data.replace(
            qpos=jp.array([[-jp.pi / 3, 2 * jp.pi / 3], [jp.pi / 2, 0.0]]),
            mocap_pos=reset.data.mocap_pos.at[:, 0, :2].set(jp.array([0.12, 0.0])),
        )
        following = task.step(reset.replace(data=data), jp.array([[0, 0], [2, -2]]))
        np.testing.assert_array_equal(following.done, [1, 1])
        np.testing.assert_array_equal(following.metrics["is_success"], [1, 0])
        np.testing.assert_allclose(following.reward, [99.99, -0.01])
        np.testing.assert_array_equal(task.executed(following), [[0, 0], [1, -1]])
        assert task.contract.control_dt == 0.02 and task.contract.sim_dt == 0.005
    finally:
        task.close()


def test_reacher_hard_checkpoint_cannot_reuse_pointmass(tmp_path):
    reacher = LearningContract.from_config(task_config("reacher_hard_baseline.yaml"))
    pointmass = LearningContract.from_config(task_config("pointmass_baseline.yaml"))
    checkpoint = tmp_path / "dp.pkl"
    write_json(checkpoint.with_suffix(".json"), {"contract": pointmass.to_dict()})
    with pytest.raises(ValueError, match="Learning contract differs"):
        DPReference(checkpoint, reacher)


def test_mixed_precision_dp_compiles_bf16_kernels_with_fp32_actions():
    config = DP_CFG(
        obs_horizon=2,
        pred_horizon=4,
        action_horizon=1,
        num_diffusion_iters=8,
        diffusion_step_embed_dim=8,
        down_dims=(8, 16),
        n_groups=2,
    )
    full = DiffusionPolicy(o_dim=3, a_dim=2, config=config)
    reduced = _MixedPrecisionDiffusionPolicy(o_dim=3, a_dim=2, config=config)
    observations = jp.linspace(-1.0, 1.0, 12).reshape(2, 2, 3)
    key = jax.random.PRNGKey(42)
    args = (full.params, observations, key)
    before = full._sample_actions_jit(*args, num_steps=2)
    lowered = reduced._sample_actions_jit.lower(*args, num_steps=2)
    operators = {
        op: [
            line for line in lowered.as_text().splitlines() if f"stablehlo.{op}" in line
        ]
        for op in ("dot_general", "convolution")
    }
    assert all(
        rows and all("xbf16>" in row for row in rows) for rows in operators.values()
    )
    mixed = lowered.compile()(*args)
    assert mixed.dtype == before.dtype == jp.float32
    assert np.isfinite(mixed).all()
    np.testing.assert_array_equal(full._sample_actions_jit(*args, num_steps=2), before)


def test_reacher_hard_sweep_uses_its_own_task_and_more_frequent_evaluation(tmp_path):
    settings = {**read_json(PROFILES["reacher-hard"]), "warmup_transitions": 512_000}
    plan = build_plan(settings, tmp_path, "cpu", None)
    assert len(plan["setup"]) == 4
    for job in (*plan["setup"], *plan["arms"]):
        assert "task=reacher_hard_baseline" in job["command"]
        assert "contract=reacher_hard_baseline" in job["command"]
    assert "dataset=reacher_hard_raw_v1" in plan["setup"][0]["command"]
    assert "dataset=reacher_hard_processed_v1" in plan["setup"][2]["command"]
    for arm in plan["arms"]:
        assert "+drlr_baseline.curve_checkpoints=32" in arm["command"]
        assert "+drlr_baseline.curve_success_threshold=0.9" in arm["command"]
        steps = 512_000 // arm["num_envs"]
        assert f"rl.warmup_vector_steps={steps}" in arm["command"]


def test_sustained_success_requires_two_consecutive_curve_measurements():
    curve = [
        {
            "transitions": 256 * index,
            "elapsed_wall_seconds": 4 * index,
            "success_rate": rate,
            "endpoint": False,
        }
        for index, rate in enumerate([0.9, 0.89, 0.95, 0.91], 1)
    ]
    endpoint = {"transitions": 8_192, "success_rate": 1.0, "endpoint": True}
    assert sustained_success([*curve, endpoint], 0.9) == 1_024
    assert (
        sustained_success([*curve, endpoint], 0.9, metric="elapsed_wall_seconds") == 16
    )
    assert sustained_success([*curve[:-1], endpoint], 0.9) is None
