import json
from datetime import datetime

import jax
import jax.numpy as jp
import numpy as np
import pytest
from brax.training.types import Transition

from learning.reinforcement.supersample import state_action_features
from learning.sweeps.otp_flow import PegReplayAdmission
from learning.sweeps.supersample import fit_reference_flow, load_reference_admission
from tools.run_otp_flow_comparison import arm_result, recover_finished_arms


def test_state_action_flow_roundtrip_ignores_successor(tmp_path):
    observations = np.arange(30, dtype=np.float32).reshape(10, 3) / 10
    actions = np.linspace(-1, 1, 10, dtype=np.float32)[:, None]
    terminal = np.tile([False, True], 5)
    replay = tmp_path / "reference.npz"
    np.savez(
        replay,
        observation=observations,
        next_observation=observations + 1,
        action=actions,
        reward=terminal.astype(np.float32),
        discount=(~terminal).astype(np.float32),
    )
    from learning.publication.io import digest

    reference = {"replay_sha256": digest(replay)}
    artifact = tmp_path / "flow.npz"
    fit_reference_flow(
        replay,
        artifact,
        dict(
            seed=0,
            layers=2,
            hidden_width=4,
            epochs=1,
            batch_size=4,
            learning_rate=0.0003,
        ),
        reference=reference,
        successes=5,
        observable_dim=2,
        action_dim=1,
        replay_width=3,
        feature_mode="state_action",
    )
    batch = dict(observation=observations, action=actions)
    np.testing.assert_array_equal(
        state_action_features(batch, 2), np.c_[observations[:, :2], actions]
    )
    settings = dict(
        sha256=digest(artifact),
        reference=reference,
        observable_dim=2,
        action_dim=1,
        expert_similarity=True,
    )
    score = load_reference_admission(artifact, **settings, feature_mode="state_action")
    assert np.isfinite(score(batch)).all()
    np.testing.assert_array_equal(
        score(batch), score(dict(batch, next_observation=None))
    )
    with pytest.raises(ValueError, match="feature mode"):
        load_reference_admission(artifact, **settings)


def test_both_otp_modes_keep_exactly_the_same_admission_count():
    width = 128
    observation = jp.zeros((width, 89))
    transition = Transition(
        observation,
        jp.zeros((width, 7)),
        jp.zeros(width),
        jp.ones(width),
        observation,
        {},
    )
    admission = PegReplayAdmission(
        dict(mode="uniform", count=64, minimum_weight=0.1), width
    )
    key = jax.random.PRNGKey(42)
    result = jax.jit(admission.mask)(key, transition)
    assert int(result.sum()) == 64
    # Test the weighting path even when every learned likelihood is negligible.
    admission.score = lambda _: jp.zeros(width)
    result = jax.jit(admission.mask)(key, transition)
    assert int(result.sum()) == 64


def test_otp_capped_learning_miss_requires_cap_and_native_gate_error(tmp_path):
    study = tmp_path / "flow"
    training = study / "phase1/stage00_nominal/training"
    training.mkdir(parents=True)
    progress = training / "progress.json"
    progress.write_text(json.dumps({"transitions": 99_999_872}))
    monitor = tmp_path / "flow-monitor"
    monitor.mkdir()
    log = monitor / "process.log"
    log.write_text("RuntimeError: No independently selected eligible actor")
    history = training.parent / "selection-history.json"
    history.write_text(json.dumps([{"step": 100_000_000, "eligible": False}]))
    run = {"returncode": 1, "wall_seconds": 100.0}
    with pytest.raises(RuntimeError, match="verified training outcome"):
        arm_result(study, run)
    progress.write_text(json.dumps({"transitions": 100_000_000}))
    assert arm_result(study, run)["outcome"] == "missed_gate_at_cap"
    log.write_text("RuntimeError: CUDA error")
    with pytest.raises(RuntimeError, match="verified training outcome"):
        arm_result(study, run)


@pytest.mark.parametrize("rotation", ["none", "started_in_archive", "start_expired"])
def test_resume_keeps_a_capped_flow_arm_and_requires_terminal_monitor_evidence(
    tmp_path,
    monkeypatch,
    rotation,
):
    stage = tmp_path / "flow/phase1/stage00_nominal"
    (stage / "training").mkdir(parents=True)
    (stage / "training/progress.json").write_text(
        json.dumps({"transitions": 100_000_000})
    )
    (stage / "selection-history.json").write_text(
        json.dumps([{"step": 100_000_000, "eligible": False}])
    )
    (tmp_path / "status.json").write_text(
        json.dumps({"phase": "failed", "pid": 2147483647})
    )
    monitor = tmp_path / "flow-monitor"
    monitor.mkdir()
    (monitor / "process.log").write_text(
        "RuntimeError: No independently selected eligible actor"
    )
    started = "2026-12-21T11:00:00+00:00"
    events = [
        {"event": "start", "time_utc": started},
        {"event": "sample", "time_utc": "2026-12-21T11:30:00+00:00"},
    ]
    journal = monitor / "hardware.jsonl"
    if rotation != "none":
        archive = events if rotation == "started_in_archive" else events[1:]
        (monitor / "hardware.jsonl.8").write_text("\n".join(map(json.dumps, archive)))
        events = [{"event": "sample", "time_utc": "2026-12-21T11:45:00+00:00"}]
    if rotation == "start_expired":
        launch_log = tmp_path / "flow.log"
        launch_log.touch()

        def stat_birth(command, *, text):
            assert command == ["stat", "--format=%W", "--", launch_log] and text
            return str(int(datetime.fromisoformat(started).timestamp()))

        monkeypatch.setattr("subprocess.check_output", stat_birth)
    journal.write_text("\n".join(map(json.dumps, events)))
    with pytest.raises(RuntimeError, match="no uninterrupted terminal record"):
        recover_finished_arms(tmp_path, ["flow", "uniform"])
    events.append(
        {
            "event": "stop",
            "time_utc": "2026-12-21T12:00:00+00:00",
            "returncode": 1,
            "signal": None,
        }
    )
    journal.write_text("\n".join(map(json.dumps, events)))
    [done] = recover_finished_arms(tmp_path, ["flow", "uniform"])
    assert done["arm"] == "flow"
    assert done["outcome"] == "missed_gate_at_cap"
    assert done["wall_seconds"] == 3600.0
    assert done["wall_clock_source"] == (
        "launch_log_creation" if rotation == "start_expired" else "hardware_monitor"
    )
