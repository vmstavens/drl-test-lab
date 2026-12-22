"""Contract checks for the isolated nominal Over-the-Peg pilot."""

import json

import pytest

from workflows import otp_nominal_sweep as sweep


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "campaign"
    dataset = (
        root
        / "otp-compliant-tcp/runs/otp-nominal-compliant-drlr"
        / "dp-working-collection-20261218/processed-train"
    )
    dataset.mkdir(parents=True)
    (dataset / "manifest.json").write_text("{}")
    plan = {
        "reference": {"checkpoint_sha256": "dp", "replay_sha256": "replay"},
        "profile": {"admitted_per_vector_step": 64, "minimum_weight": 0.1},
        "flow_sha256": "flow",
    }
    (root / "plan.json").write_text(json.dumps(plan))
    return root


def test_preview_preserves_inputs_and_separates_learners(campaign, tmp_path, capsys):
    workspace = tmp_path / "work"
    sweep.main(["--campaign", str(campaign), "--workspace", str(workspace)])
    preview = json.loads(capsys.readouterr().out)
    assert not workspace.exists()
    assert len(set(preview["jobs"])) == 3
    plan = sweep.read_json(campaign / "plan.json")
    commands = []
    for seed in preview["learner_seeds"]:
        study, command = sweep.command_for(campaign, workspace, plan, preview, seed)
        assert str(study) in preview["jobs"]
        assert f"+nominal_experiment.learner_seed={seed}" in command
        assert "+nominal_experiment.cap=20000000" in command
        assert "+nominal_experiment.loss_exit=true" in command
        assert "+nominal_experiment.full_screen_every=5" in command
        assert "seed=171244" in command
        assert "+runtime.learner_worlds=512" in command
        assert "+replay_admission.mode=flow" in command
        commands.append(
            [
                arg
                for arg in command
                if not arg.startswith(
                    (
                        "+nominal_experiment.learner_seed=",
                        "study_root=",
                        "hydra.run.dir=",
                    )
                )
            ]
        )
    assert commands[0] == commands[1] == commands[2]


def test_prepare_requires_accepted_qualification(campaign, tmp_path, monkeypatch):
    work = tmp_path / "work"
    qualification = work / "qualification/qualification.json"
    qualification.parent.mkdir(parents=True)
    qualification.write_text('{"accepted": false}')
    monkeypatch.setattr(sweep, "validate_workspace", lambda *_: "abc")
    with pytest.raises(ValueError, match="qualification"):
        sweep.main(
            [
                "--execute",
                "--prepare-only",
                "--campaign",
                str(campaign),
                "--workspace",
                str(work),
            ]
        )
    assert not (work / "nominal-sweep.json").exists()


@pytest.mark.parametrize(
    "outcome", ["budget_exhausted", "gate_failed", "phase1_accepted"]
)
def test_terminal_outcomes_are_skipped_but_partial_runs_are_preserved(
    tmp_path, outcome
):
    status = tmp_path / "phase1/status.json"
    status.parent.mkdir()
    assert sweep.completed(tmp_path) is None
    status.write_text('{"status":"running"}')
    assert sweep.completed(tmp_path) is None
    status.write_text(json.dumps({"status": outcome}))
    assert sweep.completed(tmp_path) == outcome


def test_prepare_records_commands_without_training(campaign, tmp_path, monkeypatch):
    work = tmp_path / "work"
    qualification = work / "qualification/qualification.json"
    qualification.parent.mkdir(parents=True)
    evidence = {
        "accepted": True,
        "source_commit": "abc",
        "num_envs": 512,
        "checks": dict.fromkeys(sweep.REQUIRED_CHECKS, True),
        "measurements": {"replay_admission": {"flow_sha256": "flow"}},
        "nominal_experiment": {
            "learner_seed": 171244,
            "cap": 20000000,
            "loss_exit": True,
            "full_screen_every": 5,
        },
    }
    qualification.write_text(json.dumps(evidence))
    monkeypatch.setattr(sweep, "validate_workspace", lambda *_: "abc")
    monkeypatch.setattr(
        sweep.subprocess, "run", lambda *a, **k: pytest.fail("launched")
    )
    args = [
        "--execute",
        "--prepare-only",
        "--campaign",
        str(campaign),
        "--workspace",
        str(work),
    ]
    sweep.main(args)
    assert len(sweep.read_json(work / "nominal-sweep.json")["commands"]) == 3
    del evidence["checks"]["actor_authority"]
    qualification.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="qualification"):
        sweep.main(args)


def test_full_screens_preserves_the_original_profile(campaign, capsys):
    sweep.main(["--full-screens", "--campaign", str(campaign)])
    preview = json.loads(capsys.readouterr().out)
    assert "full_screen_every" not in preview
    assert preview["workspace"] == str(sweep.FULL_WORK.resolve())
    _, command = sweep.command_for(
        campaign,
        sweep.FULL_WORK.resolve(),
        sweep.read_json(campaign / "plan.json"),
        preview,
        171244,
    )
    assert not any("full_screen_every" in arg for arg in command)
