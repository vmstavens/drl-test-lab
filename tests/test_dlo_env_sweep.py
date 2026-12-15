import json
from subprocess import CompletedProcess

import pytest

from tools import run_dlo_env_sweep
from tools.plot_dlo_env_sweep import summarize
from tools.run_dlo_env_sweep import (
    ENV_COUNTS,
    EVALUATION_INTERVAL,
    MAX_TRANSITIONS,
    arm_result,
    build_plan,
    main,
    training_command,
)


def test_preview_is_read_only_and_ordered(tmp_path, capsys):
    output = tmp_path / "unused"
    assert main(["--output", str(output), "--envs", "128", "8192"]) == 0
    arms = json.loads(capsys.readouterr().out)
    assert [arm["num_envs"] for arm in arms] == [8192, 128]
    assert not output.exists()


def test_five_seed_preview_repeats_all_widths(tmp_path, capsys):
    output = tmp_path / "seeds-1-5"
    assert main(["--output", str(output), "--seeds", "1", "2", "3", "4", "5"]) == 0
    arms = json.loads(capsys.readouterr().out)
    assert [(arm["seed"], arm["num_envs"]) for arm in arms] == [
        (seed, width) for seed in range(1, 6) for width in ENV_COUNTS
    ]
    assert not output.exists()


def test_arms_use_same_cap_and_bootstrap_but_fresh_nominal_learners(tmp_path):
    plans = build_plan(0, ENV_COUNTS)
    shared = set()
    checkpoint = tmp_path / "teacher path" / "models" / "final_model.pkl"
    for arm in plans:
        width = arm["num_envs"]
        cap = arm["transition_cap"]
        assert cap == width * arm["vector_steps"] <= MAX_TRANSITIONS
        assert cap == 10 * EVALUATION_INTERVAL
        assert EVALUATION_INTERVAL % width == 0
        command = training_command(arm, checkpoint, tmp_path / f"arm-{width}")
        assert "sweep.dr_levels=[]" in command
        assert "sweep.initial_parent_actors.rma_sparse=null" in command
        assert "sweep.drlr2.evaluation_gate.accept_warmup_actor=false" in command
        shared.add(next(arg for arg in command if arg.startswith("dataset.path=")))
    assert shared == {
        f"dataset.path={json.dumps(str(tmp_path / 'bootstrap/reference.npz'))}"
    }


def test_warmup_targets_same_transition_count_and_rounds_up_by_one_batch(tmp_path):
    plans = build_plan(0, ENV_COUNTS)
    assert [arm["warmup_vector_steps"] for arm in plans] == [
        63,
        125,
        250,
        500,
        1000,
        2000,
        4000,
    ]
    for arm in plans:
        width = arm["num_envs"]
        warmup = arm["warmup_transitions"]
        assert warmup == arm["warmup_vector_steps"] * width
        assert 512_000 <= warmup < 512_000 + width
        command = training_command(arm, tmp_path / "teacher.pkl", tmp_path / "arm")
        assert "~sweep.drlr2.warmup_vector_steps" in command
        assert "++sweep.drlr2.warmup.unit=transitions" in command
        assert "++sweep.drlr2.warmup.value=512000" in command
        assert "sweep.drlr2.gradient_steps=2" in command


def test_existing_bootstrap_replay_keeps_native_validation_enabled(tmp_path):
    arm = build_plan(0, (8192,))[0]
    replay = tmp_path / "verified replay" / "reference.npz"
    command = training_command(
        arm,
        tmp_path / "teacher.pkl",
        tmp_path / "arm-8192",
        bootstrap_replay=replay,
        bootstrap_batch_size=64,
    )
    assert f"dataset.path={json.dumps(str(replay))}" in command
    assert f"dataset.manifest={json.dumps(str(replay.with_suffix('.json')))}" in command
    assert "sweep.bootstrap_reference.enabled=true" in command
    assert "sweep.bootstrap_reference.batch_size=64" in command


def test_gate_miss_at_cap_is_a_completed_measurement(tmp_path):
    arm = build_plan(0, (8192,))[0]
    cap = arm["transition_cap"]
    summary = tmp_path / "jobs/drlr2_rma_sparse_dr000_seed0/summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(
        json.dumps(
            {
                "trained_transitions": cap,
                "gradient_updates": 8200,
                "steady_state_transitions_per_second": 1000,
                "evaluation_gate": {
                    "accepted": False,
                    "history": [
                        {
                            "transition_step": cap,
                            "phase": "progress",
                            "success_rate": 0.6,
                        }
                    ],
                },
            }
        )
    )
    assert arm_result(arm, tmp_path, 0)["outcome"] == "missed_gate_at_cap"
    assert arm_result(arm, tmp_path, 1)["outcome"] == "execution_error"
    assert (
        arm_result({**arm, "transition_cap": cap + 128}, tmp_path, 0)["outcome"]
        == "invalid_summary"
    )


def test_execution_error_preserves_remaining_arms(tmp_path, monkeypatch):
    root = tmp_path / "native"
    trainer = root / "learning/reinforcement/compiled_drlr.py"
    trainer.parent.mkdir(parents=True)
    trainer.touch()
    checkpoint = root / "dp/models/final_model.pkl"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"fixture")
    (checkpoint.parent.parent / "training_metrics.json").write_text("{}")
    replay = root / "reference.npz"
    replay.touch()
    replay.with_suffix(".json").write_text(
        json.dumps({"collection": {"batch_size": 64}})
    )
    output = tmp_path / "outputs"
    commands = []

    def failed_process(command, *, cwd, **kwargs):
        assert cwd == root
        commands.append(command)
        return CompletedProcess(command, 1)

    monkeypatch.setattr(run_dlo_env_sweep.subprocess, "run", failed_process)
    assert (
        main(
            [
                "--run",
                "--trainer-root",
                str(root),
                "--checkpoint",
                str(checkpoint),
                "--bootstrap-replay",
                str(replay),
                "--output",
                str(output),
            ]
        )
        == 1
    )
    results = json.loads((output / "sweep_results.json").read_text())
    assert [arm["num_envs"] for arm in results] == list(ENV_COUNTS)
    assert all(arm["outcome"] == "execution_error" for arm in results)
    assert len(commands) == len(ENV_COUNTS)
    assert all("sweep.bootstrap_reference.batch_size=64" in argv for argv in commands)


def write_sweep(root, seeds):
    root.mkdir(exist_ok=True)
    plan = {
        "checkpoint_sha256": "same-checkpoint",
        "bootstrap_replay": "same-reference-replay",
        "evaluation_interval": 100,
        "warmup_target_transitions": 512_000,
        "arms": [
            {"num_envs": 128, "seed": seed, "transition_cap": 200} for seed in seeds
        ],
    }
    (root / "sweep_plan.json").write_text(json.dumps(plan))
    results = []
    for seed, scores in seeds.items():
        result = {"num_envs": 128, "seed": seed, "outcome": "execution_error"}
        if scores:
            history = []
            accepted = len(scores) == 1
            for index, value in enumerate(scores, 1):
                screen = {
                    "episodes": 100,
                    "evaluation_policy": "learner_only",
                    "success_rate": value,
                }
                entry = dict(transition_step=100 * index, phase="progress", **screen)
                if accepted:
                    entry.update(
                        phase="promotion",
                        episodes=512,
                        success_rate=1.0,
                        progress_evaluation=screen,
                    )
                history.append(entry)
            stage = root / f"seed_{seed}.json"
            stage.write_text(
                json.dumps(
                    {
                        "seed": seed,
                        "training_budget": {"num_envs": 128},
                        "evaluation_gate": {
                            "accepted": accepted,
                            "interval_transitions": 100,
                            "minimum_transitions": 100,
                            "progress_episodes": 100,
                            "progress_seed_start": 10000,
                            "episodes": 512,
                            "seed_start": 20000,
                            "success_threshold": 0.95,
                            "history": history,
                        },
                    }
                )
            )
            result.update(
                outcome="passed_gate" if accepted else "missed_gate_at_cap",
                stage_summary=str(stage),
            )
        results.append(result)
    (root / "sweep_results.json").write_text(json.dumps(results))


def test_mean_std_uses_only_learner_screen_and_keeps_accepted_seed(tmp_path):
    baseline = tmp_path / "baseline"
    followup = baseline / "seeds-1-5"
    write_sweep(baseline, {0: [0.96]})
    write_sweep(followup, {1: [0.4, 0.8], 2: []})
    width = summarize([baseline, followup])["widths"][0]
    assert [run["outcome"] for run in width["runs"]] == [
        "passed_gate",
        "missed_gate_at_cap",
        "execution_error",
    ]
    first, last = width["points"]
    assert first["mean"] == pytest.approx((0.96 + 0.4) / 2)
    assert last["mean"] == pytest.approx((0.96 + 0.8) / 2)
    assert last["sample_std"] == pytest.approx((0.96 - 0.8) / 2**0.5)
    assert first["n"] == last["n"] == 2
    assert (first["frozen"], last["frozen"]) == (0, 1)
    with pytest.raises(ValueError, match="Repeated environment count and seed"):
        summarize([baseline, baseline])
