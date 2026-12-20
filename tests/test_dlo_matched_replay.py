import json

from tools import run_dlo_matched_replay as sweep


def test_matched_schedule_preserves_the_pilot_contract(tmp_path, monkeypatch):
    profile = sweep.read_json(sweep.CRITIC_PROFILE)
    sidecar = {
        **profile["confirmation_reference"],
        "collection": {"batch_size": 64},
    }
    monkeypatch.setattr(
        sweep,
        "verified_reference",
        lambda root: (root / "dp", root / "reference.npz", sidecar),
    )
    monkeypatch.setattr(
        sweep, "native_python", lambda root, commit: root / ".venv/bin/python"
    )
    plan = sweep.build_comparison(tmp_path, tmp_path, tmp_path / "output")
    assert [arm["name"] for arm in plan["arms"]] == [
        "control",
        "matched_draws",
        "matched_draws",
        "control",
    ]
    baseline, candidate = [arm["command"] for arm in plan["arms"][:2]]
    assert [
        (a.split("=")[0], b.split("=")[0])
        for a, b in zip(baseline, candidate, strict=True)
        if a != b
    ] == [
        ("hydra.run.dir", "hydra.run.dir"),
        ("sweep.drlr2.gradient_steps", "sweep.drlr2.gradient_steps"),
        ("sweep.drlr2.batch_size", "sweep.drlr2.batch_size"),
    ]
    assert "+sweep.drlr2.warmup_batch_size=512" in candidate
    assert "sweep.drlr2.evaluation_gate.episodes=512" in candidate
    assert "sweep.drlr2.evaluation_gate.success_threshold=0.95" in candidate
    assert "runtime.training_execution=fused_dp" in candidate
    assert all(
        arm["batch_size"] * arm["gradient_steps"] == 1024 for arm in plan["arms"]
    )
    assert not (tmp_path / "output").exists()

    ring = sweep.build_comparison(
        tmp_path, tmp_path, tmp_path / "ring", circular_replay=True
    )
    assert [arm["name"] for arm in ring["arms"]] == [
        "rolling",
        "circular",
        "circular",
        "rolling",
    ]
    assert [arm["seed"] for arm in ring["arms"]] == [54, 54, 55, 55]
    baseline, candidate = [arm["command"] for arm in ring["arms"][:2]]
    assert [
        a.split("=")[0] for a, b in zip(baseline, candidate, strict=True) if a != b
    ] == ["hydra.run.dir", "+sweep.drlr2.dlo_replay_storage"]
    assert ring["circular_module_sha256"] == sweep.digest(
        sweep.ROOT / sweep.CIRCULAR_MODULE
    )

    both = sweep.build_comparison(
        tmp_path, tmp_path, tmp_path / "both", both_variants=True
    )
    assert [arm["name"] for arm in both["arms"]] == [
        "control",
        "circular",
        "matched_draws",
        "matched_draws",
        "circular",
        "control",
    ]
    control, circular, _ = [arm["command"] for arm in both["arms"][:3]]
    assert [
        a.split("=")[0] for a, b in zip(control, circular, strict=True) if a != b
    ] == ["hydra.run.dir", "+sweep.drlr2.dlo_replay_storage"]


def test_smoke_checks_the_resolved_and_executed_schedule(tmp_path, monkeypatch):
    arm = {
        "batch_size": 1024,
        "warmup_batch_size": 512,
        "gradient_steps": 1,
        "warmup_vector_steps": 2000,
        "transition_cap": 1_012_480,
        "num_envs": 256,
    }
    stage = tmp_path / "summary.json"
    stage.write_text(json.dumps({"warmup_batch_size": 512}))
    (tmp_path / "stage_config.json").write_text(
        json.dumps({"rl": {"batch_size": 1024}})
    )
    saved = {
        "outcome": "missed_gate_at_cap",
        "trained_transitions": arm["transition_cap"],
        "gradient_updates": arm["transition_cap"] // arm["num_envs"],
        "stage_summary": str(stage),
    }
    monkeypatch.setattr(sweep, "collect_result", lambda *args: saved.copy())
    assert (
        sweep.summarize(arm, tmp_path, 0, 60, 0.95, smoke=True)["outcome"]
        == "smoke_passed"
    )
    assert (
        sweep.summarize(
            {**arm, "replay_storage": "circular"}, tmp_path, 0, 60, 0.95, smoke=True
        )["outcome"]
        == "invalid_summary"
    )
    ring = {**arm, "replay_storage": "circular"}
    (tmp_path / "stage_config.json").write_text(
        json.dumps(
            {
                "rl": {
                    "batch_size": 1024,
                    "memory_size": 1_000_000,
                    "dlo_replay_storage": "circular",
                }
            }
        )
    )
    actual_ring = {"capacity": 1_000_000, "size": 1_000_000, "oldest": 12_480}
    actual = {
        "warmup_batch_size": 512,
        "replay_storage": "circular",
        "circular_replay": actual_ring,
    }
    stage.write_text(json.dumps(actual))
    assert (
        sweep.summarize(ring, tmp_path, 0, 60, 0.95, smoke=True)["outcome"]
        == "smoke_passed"
    )
    actual_ring["oldest"] = 0
    stage.write_text(json.dumps(actual))
    assert (
        sweep.summarize(ring, tmp_path, 0, 60, 0.95, smoke=True)["outcome"]
        == "invalid_summary"
    )
    saved["gradient_updates"] += 1
    assert (
        sweep.summarize(arm, tmp_path, 0, 60, 0.95, smoke=True)["outcome"]
        == "invalid_summary"
    )
