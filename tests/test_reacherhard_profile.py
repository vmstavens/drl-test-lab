import gzip
import json

import jax
import jax.numpy as jp
import pytest
from flax import struct

from learning.publication.io import read_json
from learning.sweeps.drlr_profile import profile_training
from tests.test_learning_infrastructure import compose_workflow
from tests.test_reacherhard_overnight import campaign
from tools import run_reacherhard_profile


def test_fifo_profile_plan_uses_three_matched_schedules(tmp_path, capsys):
    _, output = campaign(tmp_path)
    assert (
        run_reacherhard_profile.main(
            ["--reference", str(tmp_path / "reference"), "--output", str(output)]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["setup"] == []
    assert not output.exists()
    assert len(plan["arms"]) == 3
    for arm, expected in zip(
        plan["arms"], ((2048, 32), (2048, 16), (1024, 16)), strict=True
    ):
        cfg = compose_workflow("train_recursive_drlr_rma", arm["command"][3:])
        rl, settings = cfg["rl"], cfg["drlr_baseline"]
        width, updates = expected
        assert cfg["seed"] == 4
        assert rl["num_envs"] == width
        assert (
            rl["gradient_steps"] * width // rl["update_reference_num_envs"] == updates
        )
        assert rl["batch_size"] == 512
        assert rl["memory_size"] == 250_000
        assert rl["budget"]["value"] == 2_097_152
        assert rl["warmup_vector_steps"] * width == 512_000
        assert settings["profile_start_transitions"] == 1_048_576
        assert settings["profile_probe_transitions"] == 131_072
        assert "flow_artifact" not in settings


def test_optimizer_profile_plans_one_warmed_fifo_chunk(tmp_path, capsys):
    _, output = campaign(tmp_path)
    assert (
        run_reacherhard_profile.main(
            [
                "--optimizer",
                "--reference",
                str(tmp_path / "reference"),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["setup"] == []
    assert not output.exists()
    (arm,) = plan["arms"]
    cfg = compose_workflow("train_recursive_drlr_rma", arm["command"][3:])
    settings = cfg["drlr_baseline"]
    assert arm["num_envs"] == 1024
    assert arm["optimizer_schedule"]["updates_per_vector_step"] == 16
    assert settings["profile_optimizer"] is True
    assert settings["profile_start_transitions"] == 1_048_576
    assert cfg["rl"]["budget"]["value"] == 1_048_576 + 1024 * cfg["rl"]["chunk_steps"]


def test_target_precision_profile_uses_one_shared_fifo_worker(tmp_path, capsys):
    _, output = campaign(tmp_path)
    assert (
        run_reacherhard_profile.main(
            [
                "--target-precision",
                "--reference",
                str(tmp_path / "reference"),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["setup"] == []
    assert not output.exists()
    (arm,) = plan["arms"]
    cfg = compose_workflow("train_recursive_drlr_rma", arm["command"][3:])
    assert (cfg["seed"], cfg["rl"]["num_envs"], cfg["rl"]["memory_size"]) == (
        4,
        1024,
        250_000,
    )
    assert cfg["rl"]["gradient_steps"] == 16
    assert cfg["rl"]["batch_size"] == 512
    assert cfg["rl"]["budget"]["value"] == 1_114_112
    assert cfg["drlr_baseline"]["profile_precision_repeats"] == 4
    assert cfg["drlr_baseline"]["profile_precision_batches"] == 8
    assert "flow_artifact" not in cfg["drlr_baseline"]


@struct.dataclass
class State:
    vector_steps: jax.Array
    updates: jax.Array
    rng: jax.Array
    replay: dict

    @property
    def policy_params(self):
        return self.vector_steps


@pytest.mark.parametrize("optimizer", [False, True])
def test_profile_measures_only_warmed_window_and_preserves_endpoint(
    tmp_path, optimizer
):
    class Trainer:
        config = {"seed": 4}
        rl = {
            "num_envs": 2,
            "chunk_steps": 2,
            "warmup_vector_steps": 1,
            "budget": {"value": 20},
            "training_execution": "fused",
            "batch_size": 4,
            "memory_size": 8,
        }

        def updates_at_step(self, step):
            return jp.where(step <= 1, 1, 2)

        def environment_step(self, state):
            return state.replace(vector_steps=state.vector_steps + 1), jp.array(0)

        def gradient_update(self, state, replay):
            return state.replace(updates=state.updates + 1), replay["reward"].sum()

        def fused_train_chunk(self, steps):
            @jax.jit
            def chunk(state, replay):
                def step(carry, _):
                    carry, _ = self.environment_step(carry)
                    updates = self.updates_at_step(carry.vector_steps)
                    return carry.replace(updates=carry.updates + updates), updates

                return jax.lax.scan(step, state, None, length=steps)

            return chunk

        def rollout(self, params, *, episodes, seed_start):
            assert params == 10
            assert seed_start == 500
            return {"success_rate": 1.0, "episodes": episodes}, []

    profile_training(
        Trainer(),
        State(jp.array(0), jp.array(0), jax.random.PRNGKey(0), {"reward": jp.zeros(8)}),
        {"reward": jp.zeros(2)},
        tmp_path,
        {
            "profile_start_transitions": 8,
            "profile_probe_transitions": 4,
            "profile_optimizer": optimizer,
            "evaluation_episodes": 100,
            "endpoint_seed_start": 500,
        },
    )
    report = read_json(tmp_path / "profile.json")
    assert report["measured_transitions"] == 12
    assert report["measured_gradient_updates"] == 12
    assert report["training_gradient_updates"] == 19
    if optimizer:
        trace = report["optimizer_trace"]
        with gzip.open(tmp_path / trace["perfetto_trace"], "rt") as source:
            events = json.load(source)["traceEvents"]
        assert any(event.get("name") == "DRLR warmed fused chunk" for event in events)
        assert (tmp_path / trace["optimized_hlo"]).read_text().startswith("HloModule")
    else:
        assert report["rollout_probe_vector_steps"] == 2
        assert report["optimizer_probe_updates"] == 4
    assert report["endpoint"]["success_rate"] == 1.0
