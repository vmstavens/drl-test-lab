import json

import pytest

from tools import run_dlo_batch_update_sweep as sweep


def test_factorial_design_and_update_rates_are_paired():
    plan = sweep.design()
    arms = plan["arms"]
    assert len(arms) == 10
    assert [a["name"] for a in arms[5:]] == [a["name"] for a in reversed(arms[:5])]
    for seed in (6, 7):
        pair = [a for a in arms if a["seed"] == seed and not a["original_control"]]
        control = next(a for a in arms if a["seed"] == seed and a["original_control"])
        assert control["execution"] == "fused_dp"
        assert control["warmup_updates"] == 2000
        assert {
            (a["batch_size"], a["updates"], a["per_transitions"]) for a in pair
        } == {
            (512, 2, 256),
            (2048, 2, 256),
            (512, 1, 1024),
            (2048, 1, 1024),
        }
        assert {a["critic_head"] for a in pair} == {"categorical"}
        assert {a["actor_architecture"] for a in pair} == {"mlp"}
        assert {a["transition_cap"] for a in pair} == {100_000_000}
        assert {a["execution"] for a in pair} == {"decoupled"}
        assert {a["replay_samples_per_transition"] for a in pair} == {0.5, 2, 4, 16}
        assert {a["warmup_updates"] for a in pair} == {500, 4000}
    assert len(sweep.design(smoke=True)["arms"]) == 5
    assert {a["seed"] for a in sweep.design(confirmation=True)["arms"]} == set(
        range(8, 14)
    )
    with pytest.raises(ValueError):
        sweep.design(smoke=True, confirmation=True)


def test_commands_share_gate_reference_and_use_fractional_schedule(
    tmp_path, monkeypatch
):
    replay = tmp_path / "bootstrap/reference.npz"
    monkeypatch.setattr(
        sweep,
        "verified_reference",
        lambda _: (
            tmp_path / "dp.pkl",
            replay,
            {
                "checkpoint_sha256": "dp",
                "replay_sha256": "replay",
                "collection": {"batch_size": 16},
            },
        ),
    )
    monkeypatch.setattr(
        sweep, "native_python", lambda root, _: root / ".venv/bin/python"
    )
    arms = sweep.build_comparison(tmp_path, tmp_path, tmp_path / "out")["arms"]
    for arm in arms:
        command = arm["command"]
        assert f"runtime.training_execution={arm['execution']}" in command
        if arm["original_control"]:
            assert "sweep.drlr2.gradient_steps=2" in command
            assert all("update_schedule=" not in arg for arg in command)
        else:
            assert "sweep.drlr2.gradient_steps=1" in command
            assert "sweep.drlr2.gradient_steps=2" not in command
            assert (
                f"+sweep.drlr2.update_schedule={{updates:{arm['updates']},"
                f"per_transitions:{arm['per_transitions']}}}"
            ) in command
        assert f"sweep.drlr2.batch_size={arm['batch_size']}" in command
        assert "+sweep.drlr2.dlo_research_q_head=categorical" in command
        assert "+reference_refresh.enabled=false" in command
        assert "sweep.bootstrap_reference.batch_size=16" in command
        assert "sweep.drlr2.evaluation_gate.episodes=512" in command
        assert "sweep.drlr2.evaluation_gate.success_threshold=0.95" in command
    assert not (tmp_path / "out").exists()


def test_smoke_checks_fractional_update_count_including_warmup(tmp_path, monkeypatch):
    arm = next(
        a for a in sweep.design(smoke=True)["arms"] if a["name"] == "batch2048_few"
    )
    transitions = arm["transition_cap"]
    expected = transitions * arm["updates"] // arm["per_transitions"]
    saved = {
        "outcome": "missed_gate_at_cap",
        "trained_transitions": transitions,
        "gradient_updates": expected,
        "wall_seconds_to_gate": None,
    }
    monkeypatch.setattr(sweep, "collect_result", lambda *a, **k: dict(saved))
    result = sweep.summarize(arm, tmp_path, 0, 1, 0.95, smoke=True)
    assert result["outcome"] == "smoke_passed"
    saved["gradient_updates"] -= 1
    assert sweep.summarize(arm, tmp_path, 0, 1, 0.95, smoke=True)["outcome"] == (
        "invalid_summary"
    )


def test_original_control_keeps_one_warmup_update_per_vector_step(
    tmp_path, monkeypatch
):
    arm = next(a for a in sweep.design(smoke=True)["arms"] if a["original_control"])
    warmup = sweep.WARMUP_TRANSITIONS
    transitions = arm["transition_cap"]
    expected = warmup // 256 + (transitions - warmup) * 2 // 256
    saved = {
        "outcome": "missed_gate_at_cap",
        "trained_transitions": transitions,
        "gradient_updates": expected,
        "wall_seconds_to_gate": None,
    }
    monkeypatch.setattr(sweep, "collect_result", lambda *a, **k: dict(saved))
    assert sweep.summarize(arm, tmp_path, 0, 1, 0.95, smoke=True)["outcome"] == (
        "smoke_passed"
    )
    saved["gradient_updates"] += 1
    assert sweep.summarize(arm, tmp_path, 0, 1, 0.95, smoke=True)["outcome"] == (
        "invalid_summary"
    )


def test_design_preview_needs_no_assets_and_does_not_execute(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    assert sweep.main([]) == 0
    assert len(json.loads(capsys.readouterr().out)["arms"]) == 10
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(SystemExit):
        sweep.main(["--run"])
