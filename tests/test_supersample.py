"""SuperSample artifact, pairing, and online replay contracts."""

import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from learning.publication.io import digest, read_json, write_json
from learning.reinforcement.supersample import (
    admission_probability,
    weighted_admission_mask,
)
from learning.sweeps.drlr_baseline import curve_milestones
from learning.sweeps.supersample import fit_flow, load_admission
from tests.test_learning_infrastructure import compose_workflow
from tests.test_reacherhard_overnight import campaign, write_measurement
from tools import run_reacherhard_overnight as overnight


def test_weighted_admission_is_fixed_size_and_favors_higher_weights():
    keys = jax.random.split(jax.random.PRNGKey(42), 1_024)
    weights = jp.array([0.01, 0.1, 0.9, 0.0])
    masks = jax.jit(jax.vmap(lambda key: weighted_admission_mask(key, weights, 2)))(
        keys
    )
    np.testing.assert_array_equal(masks.sum(axis=1), 2)
    frequencies = np.asarray(masks).mean(axis=0)
    assert frequencies[2] > frequencies[1] > frequencies[0]
    assert frequencies[-1] == 0
    mask = weighted_admission_mask(keys[0], jp.array([1.0, 0.0]), 2)
    np.testing.assert_array_equal(mask, [True, False])


def test_frozen_flow_episode_split_calibration_and_matched_campaign(tmp_path, capsys):
    campaign(tmp_path)
    reference = tmp_path / "reference"
    bootstrap = reference / "bootstrap"
    manifest = read_json(bootstrap / "bootstrap.json")
    manifest.update(
        summary={"successes": 6},
        contract={
            "observation_layout": ["x", "y"],
            "action_low": [-1],
            "privileged_layout": ["factor"],
        },
    )
    rng = np.random.default_rng(42)
    replay = {
        "observation": rng.normal(size=(24, 4)).astype(np.float32),
        "next_observation": rng.normal(size=(24, 4)).astype(np.float32),
        "action": rng.normal(size=(24, 1)).astype(np.float32),
        "reward": np.tile(np.array([-0.01, -0.01, -0.01, 99.99], np.float32), 6),
        "discount": np.tile(np.array([1, 1, 1, 0], np.float32), 6),
    }
    replay_file = bootstrap / "reference_replay.npz"
    np.savez(replay_file, **replay)
    manifest["replay_sha256"] = digest(replay_file)
    write_json(bootstrap / "bootstrap.json", manifest)
    artifact = tmp_path / "flow.npz"
    settings = {
        "seed": 42,
        "layers": 2,
        "hidden_width": 8,
        "epochs": 2,
        "batch_size": 4,
        "learning_rate": 0.0003,
    }
    report = fit_flow(bootstrap, artifact, settings)
    assert sorted(sum(report["episode_splits"].values(), [])) == list(range(6))
    assert report["transition_counts"] == {"fit": 16, "calibration": 4, "test": 4}
    assert 0 < report["test_mean_admission_probability"] <= 1
    scorer = load_admission(artifact, sha256=digest(artifact), bootstrap=manifest)
    probabilities = jax.jit(scorer)(replay)
    assert probabilities.shape == (24,)
    assert np.all((probabilities > 0) & (probabilities <= 1))
    with pytest.raises(ValueError, match="differs from the sweep plan"):
        load_admission(artifact, sha256="wrong", bootstrap=manifest)
    with pytest.raises(ValueError, match="archived DP replay or contract"):
        load_admission(
            artifact,
            sha256=digest(artifact),
            bootstrap={**manifest, "dp_fingerprint": "wrong"},
        )
    np.testing.assert_allclose(
        admission_probability(
            jp.array([1.0, 2.0, 3.0]), jp.array([0.0, 1.5, 4.0, jp.nan])
        ),
        [0.25, 0.5, 1.0, 0.0],
    )

    assert (
        overnight.main(
            ["--supersample-flow", str(artifact), "--reference", str(reference)]
        )
        == 0
    )
    arms = json.loads(capsys.readouterr().out)["arms"]
    assert [a["seed"] for a in arms] == [4, 4, 5, 5, 6, 6]
    assert [a["variant"] for a in arms[:4]] == [
        "u16-b512",
        "u16-b512-flow",
        "u16-b512-flow",
        "u16-b512",
    ]
    control, flow = arms[:2]
    assert control["optimizer_schedule"] == flow["optimizer_schedule"]
    assert control["expected_gradient_updates"] == flow["expected_gradient_updates"]
    cfgs = [
        compose_workflow("train_recursive_drlr_rma", a["command"][3:])
        for a in (control, flow)
    ]
    assert cfgs[0]["rl"] == cfgs[1]["rl"]
    assert cfgs[1]["drlr_baseline"] == {
        **cfgs[0]["drlr_baseline"],
        "flow_artifact": str(artifact),
        "flow_sha256": digest(artifact),
    }


def test_smaller_buffer_pilot_matches_random_to_its_own_flow_and_resumes(
    tmp_path, capsys, monkeypatch
):
    _, output = campaign(tmp_path)
    reference = tmp_path / "reference"
    bootstrap = reference / "bootstrap" / "bootstrap.json"
    manifest = {**read_json(bootstrap), "contract": {}}
    write_json(bootstrap, manifest)
    artifact = tmp_path / "flow.npz"
    np.savez(
        artifact, metadata=np.asarray(json.dumps({"version": 1, "reference": manifest}))
    )
    overnight.main(
        [
            "--supersample-stress",
            str(artifact),
            "--reference",
            str(reference),
            "--output",
            str(output),
            "--max-seeds",
            "2",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    arms = plan["arms"]
    settings = plan["settings"]
    flow_variant = "u16-b512-flow"
    random_variant = "u16-b512-random"
    assert [a["variant"] for a in arms] == [
        "u16-b512",
        flow_variant,
        random_variant,
        flow_variant,
        "u16-b512",
        random_variant,
    ]
    assert all("rl.memory_size=250000" in arm["command"] for arm in arms)
    assert all(
        arm["optimizer_schedule"] == arms[0]["optimizer_schedule"] for arm in arms
    )
    rates = {4: 0.7, 5: 0.8}
    fail = True
    calls = []

    def execute(job):
        calls.append((job["seed"], job["variant"]))
        directory = Path(job["directory"])
        if fail and calls[-1] == (4, flow_variant):
            directory.mkdir(parents=True)
            return 1
        config = compose_workflow("train_recursive_drlr_rma", job["command"][3:])
        write_measurement(job, settings)
        write_json(directory / "stage_config.json", config)
        summary_path = directory / "summary.json"
        summary = read_json(summary_path)
        count = sum(job["expected_gradient_updates"].values())
        summary["gradient_updates"] = summary["endpoint"]["gradient_updates"] = count
        summary["wall_seconds_to_sustained_success"] = None
        if job["variant"] == flow_variant:
            considered = settings["transitions"] - settings["warmup_transitions"]
            summary["replay_admission"] = {
                "flow_sha256": digest(artifact),
                "considered": considered,
                "admitted": int(considered * rates[job["seed"]]),
            }
        if job["variant"] == random_variant:
            rate = config["drlr_baseline"]["random_admission_probability"]
            assert rate == rates[job["seed"]]
            summary["replay_admission"] = {"random_admission_probability": rate}
        write_json(summary_path, summary)
        return 0

    monkeypatch.setattr(overnight, "execute_job", execute)
    monkeypatch.setattr(overnight, "render", lambda *_: None)
    assert overnight.run_campaign(plan, output, hours=1) == 1
    assert (4, random_variant) not in calls
    assert (5, random_variant) in calls
    fail = False
    calls.clear()
    assert overnight.run_campaign(plan, output, hours=1) == 0
    assert calls == [(4, flow_variant), (4, random_variant)]


def test_wall_time_pilot_matches_training_and_evaluation_budgets(tmp_path, capsys):
    _, output = campaign(tmp_path)
    reference = tmp_path / "reference"
    bootstrap = reference / "bootstrap" / "bootstrap.json"
    manifest = {**read_json(bootstrap), "contract": {}}
    write_json(bootstrap, manifest)
    artifact = tmp_path / "flow.npz"
    np.savez(
        artifact, metadata=np.asarray(json.dumps({"version": 1, "reference": manifest}))
    )
    assert (
        overnight.main(
            [
                "--supersample-wall-time",
                str(artifact),
                "--reference",
                str(reference),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert not output.exists()
    assert plan["setup"] == []
    assert plan["settings"]["seeds"] == [4, 5, 6]
    arms = plan["arms"]
    variants = [
        "u32-b512",
        "u32-b512-flow",
        "u16-b512-low-utd",
        "u16-b512-low-utd-flow",
        "u16-b512",
    ]
    assert [arm["variant"] for arm in arms] == variants + variants[::-1] + variants
    assert [arm["seed"] for arm in arms] == [4] * 5 + [5] * 5 + [6] * 5

    measured = []
    for arm, (width, updates, uses_flow) in zip(
        arms[:5],
        [
            (2048, 32, False),
            (2048, 32, True),
            (2048, 16, False),
            (2048, 16, True),
            (1024, 16, False),
        ],
        strict=True,
    ):
        cfg = compose_workflow("train_recursive_drlr_rma", arm["command"][3:])
        rl, evaluation = cfg["rl"], cfg["drlr_baseline"]
        assert arm["num_envs"] == rl["num_envs"] == width
        assert rl["memory_size"] == 250_000
        assert rl["batch_size"] == rl["warmup_batch_size"] == 512
        assert rl["warmup_vector_steps"] * width == 512_000
        assert (
            rl["gradient_steps"] * width // rl["update_reference_num_envs"] == updates
        )
        assert arm["expected_gradient_updates"] == {
            "warmup": 4_000,
            "post_warmup": 7_680_000 * updates // width,
        }
        assert (
            rl["budget"]["value"]
            == rl["evaluation_gate"]["minimum_transitions"]
            == 8_192_000
        )
        if uses_flow:
            assert evaluation.pop("flow_artifact") == str(artifact)
            assert evaluation.pop("flow_sha256") == digest(artifact)
        assert "flow_artifact" not in evaluation
        assert "random_admission_probability" not in evaluation
        assert evaluation == {
            "mode": "train",
            "bootstrap_dir": str(bootstrap.parent),
            "evaluation_episodes": 100,
            "curve_seed_start": 2028090000,
            "endpoint_seed_start": 2028090900,
            "curve_checkpoints": 32,
            "curve_success_threshold": 0.9,
            "curve_checkpoint_alignment": 131_072,
        }
        raw_chunk = rl["chunk_steps"] * width
        checkpoints = curve_milestones(
            rl["budget"]["value"],
            evaluation["curve_checkpoints"],
            alignment=evaluation["curve_checkpoint_alignment"],
        )
        assert all(checkpoint % raw_chunk == 0 for checkpoint in checkpoints[:-1])
        measured.append(checkpoints)

    assert all(checkpoints == measured[0] for checkpoints in measured)
    assert len(measured[0]) == 32
    assert measured[0][0] == 262_144
    assert measured[0][-1] == 8_192_000


def test_half_flow_campaign_matches_speed_controls_and_replay_budget(tmp_path, capsys):
    _, output = campaign(tmp_path)
    reference = tmp_path / "reference"
    bootstrap = reference / "bootstrap" / "bootstrap.json"
    manifest = {**read_json(bootstrap), "contract": {}}
    write_json(bootstrap, manifest)
    artifact = tmp_path / "flow.npz"
    np.savez(
        artifact, metadata=np.asarray(json.dumps({"version": 1, "reference": manifest}))
    )
    assert (
        overnight.main(
            [
                "--supersample-half-flow",
                str(artifact),
                "--reference",
                str(reference),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    arms = plan["arms"]
    assert [a["seed"] for a in arms] == [4, 4, 5, 5, 6, 6]
    assert ["flow_admission_count" in a for a in arms] == [
        False,
        True,
        True,
        False,
        False,
        True,
    ]
    fifo, flow = arms[:2]
    assert fifo["num_envs"] == flow["num_envs"] == 2_048
    assert fifo["optimizer_schedule"] == flow["optimizer_schedule"]
    assert flow["optimizer_schedule"]["updates_per_vector_step"] == 16
    assert flow["expected_gradient_updates"] == {"warmup": 4_000, "post_warmup": 60_000}
    control, selective = (
        compose_workflow("train_recursive_drlr_rma", a["command"][3:])
        for a in (fifo, flow)
    )
    assert control["rl"] == selective["rl"]
    assert control["rl"]["memory_size"] == 250_000
    assert control["rl"]["batch_size"] == 512
    assert selective["drlr_baseline"] == {
        **control["drlr_baseline"],
        "flow_artifact": str(artifact),
        "flow_sha256": digest(artifact),
        "flow_admission_count": 1_024,
    }

    settings = plan["settings"]
    write_measurement(flow, settings)
    directory = Path(flow["directory"])
    write_json(directory / "stage_config.json", selective)
    path = directory / "summary.json"
    summary = read_json(path)
    summary["gradient_updates"] = summary["endpoint"]["gradient_updates"] = 64_000
    summary["replay_admission"] = {
        "flow_sha256": digest(artifact),
        "flow_admission_count": 1_024,
        "considered": 7_680_000,
        "admitted": 3_840_000,
    }
    write_json(path, summary)
    assert overnight.arm_result(flow, 0, settings)["outcome"] == "missed_gate"
    summary["replay_admission"]["admitted"] -= 1
    write_json(path, summary)
    assert overnight.arm_result(flow, 0, settings)["outcome"] == "invalid_summary"
