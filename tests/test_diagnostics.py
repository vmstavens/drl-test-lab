"""Event-file semantics and instrumentation must not change the learner."""

import json
from types import SimpleNamespace

import jax
import jax.numpy as jp
import numpy as np
import pytest
from skrl.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from learning.reinforcement.diagnostics import (
    LABELS,
    UPDATE_KEYS,
    TrainingLogger,
    snapshot_metrics,
    write_evaluation,
)
from learning.reinforcement.drlr2 import Trainer
from learning.reinforcement.recursive import run_learning
from learning.reinforcement.task import Task
from tests.test_research_learning import small_config


def stub_trainer():
    return SimpleNamespace(
        config={
            "runtime": {"log_interval_transitions": 100},
            "task": {"env": {"episode_length": 3}},
        },
        rl={"num_envs": 2},
        o=4,
        a=2,
        f=2,
        center=np.zeros(4),
        scale=np.ones(4),
        actor=SimpleNamespace(
            apply=lambda params, obs: (np.zeros((2, 2)), np.full((2, 2), 0.02))
        ),
        features=lambda obs, previous: obs,
        task=SimpleNamespace(
            contract=SimpleNamespace(control_dt=0.002),
            logging_metrics=lambda state: {"Task / Example force N": 3.0},
        ),
    )


def stub_state(step):
    return SimpleNamespace(
        vector_steps=step,
        policy_params=(),
        environment=SimpleNamespace(obs=np.zeros((2, 10))),
        previous_action=np.zeros((2, 2)),
        log_alpha=np.log(0.001),
    )


def events():
    # reward, done, teacher, explicit physical failure
    return np.array(
        [
            [[-0.1, 0, 1, 0], [-0.1, 0, 0, 0]],
            [[10.0, 1, 1, 0], [-0.1, 0, 1, 0]],
            [[-0.1, 0, 0, 0], [-0.1, 1, 1, 0]],
        ]
    )


def metrics(event, *, updates=2.0, loss=4.0):
    result = {key: loss for key in UPDATE_KEYS}
    result.update({key: 0.5 for key in LABELS if key not in UPDATE_KEYS})
    result.update(
        _episode_events=event,
        _updates=updates,
        instant_reward_mean=1.0,
        instant_reward_min=-0.1,
        instant_reward_max=3.0,
        teacher_action_mse=0.04,
        executed_saturation=0.25,
    )
    return result


def scalars(path):
    a = EventAccumulator(str(path)).Reload()
    return {
        tag: [(x.step, x.value) for x in a.Scalars(tag)] for tag in a.Tags()["scalars"]
    }


def test_default_event_labels_values_and_partial_episode_recovery(tmp_path):
    trainer = stub_trainer()
    writer = SummaryWriter(str(tmp_path))
    first = TrainingLogger(writer, trainer)
    first.observe(metrics(events()[:1], updates=1, loss=2), 1)
    # No emission yet. Both partially completed episodes and weighted pending
    # optimizer statistics must survive serialization/restart.
    saved = json.loads(json.dumps(first.state()))
    recovered = TrainingLogger(writer, trainer, saved)
    recovered.start(stub_state(1), restored=True)
    recovered.observe(metrics(events()[1:], updates=3, loss=6), 2)
    recovered.flush(stub_state(3), force=True)
    write_evaluation(
        writer,
        dict(
            success_rate=0.98,
            episodes=100,
            successes=98,
            mean_length=2.0,
            successful_mean_length=1.5,
            mean_reward=99.0,
            wall_seconds=4.0,
            vector_steps=3,
        ),
        6,
    )
    write_evaluation(writer, dict(success_rate=0.5), 6, prefix="Progress evaluation")
    writer.close()
    values = scalars(tmp_path)
    assert values["Loss / Actor"] == [(6, 5.0)]  # (1*2+3*6)/4 updates
    assert values["Episode / Sum reward (mean)"][0][1] == pytest.approx(4.8)
    assert values["Episode / Length (mean)"] == [(6, 2.5)]
    assert values["Episode / Length seconds (mean)"][0][1] == pytest.approx(0.005)
    assert values["Which / Teacher fraction (episode mean)"][0][1] == pytest.approx(
        5 / 6
    )
    assert values["Policy / Teacher action RMSE"][0][1] == pytest.approx(0.2)
    assert values["Episode / Success rate"] == [(6, 0.5)]
    assert values[
        "Training outcomes (mixed, last 100 episodes) / Timeout fraction"
    ] == [(6, 0.5)]
    assert values["Evaluation / Success rate"][0][1] == pytest.approx(0.98)
    assert values["Progress evaluation / Success rate"] == [(6, 0.5)]
    assert "Task / Example force N" in values
    assert "Safety / Minimum clearance m" not in values
    assert all(tag in values for tag in LABELS.values())
    assert not any(
        "Observation dimension " in tag or "Action dimension " in tag for tag in values
    )


def test_logger_uses_last_100_completed_episodes_and_failure_precedence():
    trainer = stub_trainer()
    logger = TrainingLogger(SimpleNamespace(add_scalar=lambda **kw: None), trainer)
    e = np.zeros((60, 2, 4))
    e[..., 0], e[..., 1] = 10.0, 1
    e[-1, -1] = [-0.1, 1, 0, 1]
    logger.observe(metrics(e), 60)
    assert len(logger.outcomes) == 100
    assert list(logger.outcomes).count(1) == 99
    assert list(logger.outcomes)[-1] == 3
    assert np.all(logger.partial_length == 0)


def test_legacy_recovery_does_not_report_partial_episode_as_complete():
    trainer = stub_trainer()
    logger = TrainingLogger(SimpleNamespace(add_scalar=lambda **kw: None), trainer)
    logger.start(stub_state(1))
    logger.observe(metrics(events()[1:]), 2)
    assert not logger.completed
    assert all(logger.valid_episode)
    logger.observe(metrics(events()), 3)
    assert len(logger.completed) == 2


def test_debug_channel_stats_units_and_nonfinite_diagnostics(tmp_path):
    trainer = stub_trainer()
    trainer.config["runtime"].update(metric_detail="debug")
    snapshot = snapshot_metrics(trainer, stub_state(0), per_dimension=True)
    assert snapshot["Diagnostics / Observation dimension 00 normalizer std"] == 1
    assert snapshot["Policy / Action std 0"] == pytest.approx(0.02)
    writer = SummaryWriter(str(tmp_path))
    logger = TrainingLogger(writer, trainer)
    m = metrics(events())
    for key in (
        "action_actor_mean",
        "action_actor_std",
        "action_executed_mean",
        "action_physical_mean",
    ):
        m[key] = np.array([0.1, -0.2])
    logger.observe(m, 3)
    logger.flush(stub_state(3), force=True)
    writer.close()
    values = scalars(tmp_path)
    assert values["Diagnostics / Action dimension 1 physical mean"][0][
        1
    ] == pytest.approx(-0.2)
    assert (
        "Diagnostics / Observation observable network_input nonfinite fraction"
        in values
    )


def test_no_success_evaluation_does_not_fabricate_successful_episode_length(tmp_path):
    writer = SummaryWriter(str(tmp_path))
    write_evaluation(writer, dict(success_rate=0.0, successful_mean_length=1000), 4)
    writer.close()
    assert np.isnan(
        scalars(tmp_path)["Evaluation / Successful mean episode length"][0][1]
    )


@pytest.mark.parametrize("detail", ["essential", "debug", "off"])
def test_logging_preserves_real_training_state_exactly(tmp_path, detail):
    config = small_config()
    config["rl"]["budget"]["value"] = 8
    config["rl"]["evaluation_gate"]["minimum_transitions"] = 100
    config["runtime"].update(metric_detail=detail, log_interval_transitions=2)
    task = Task(config, domain_level=0.5)

    def reference(raw, past, previous, factors, key):
        return jp.full((len(raw), 2), 0.6)

    reference.fingerprint = "scripted-test"
    trainer = Trainer(config, task, reference, center=np.zeros(4), scale=np.ones(4))
    try:
        state = trainer.initialize()
        seed_step, _ = trainer._step(state)
        replay = jax.tree.map(lambda x: x[:2], seed_step.replay)
        np.savez(tmp_path / "reference_replay.npz", **jax.device_get(replay))
        # Identical chunks, state and RNG; logger is the only extra operation.
        expected = state
        for _ in range(2):
            expected, _ = trainer.train_chunk(expected, replay, 2)
        writer = SummaryWriter(str(tmp_path / "training"))
        actual, _ = run_learning(trainer, state, replay, tmp_path, writer)
        writer.close()
        for a, b in zip(
            jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
        ):
            np.testing.assert_array_equal(a, b)
        recorded = scalars(tmp_path / "training")
        if detail == "off":
            assert not recorded
        else:
            assert "Replay / Reference sample fraction" in recorded
            assert "Selection / Conservative advantage" in recorded
            assert "Task / Distance to target m" in recorded
    finally:
        task.close()


def test_task_hook_receives_task_native_observation_layout():
    task = Task(small_config())
    try:
        state = task.reset(jax.random.split(jax.random.PRNGKey(3), 2))
        original = np.asarray(state.obs).copy()

        def hook(native):
            assert native.obs.shape == (2, task.observation_size)
            return {"Task / First coordinate": jp.mean(native.obs[:, 0])}

        task.base.logging_metrics = hook
        values = task.logging_metrics(state)
        assert values["Task / First coordinate"] == pytest.approx(original[:, 0].mean())
        np.testing.assert_array_equal(state.obs, original)
    finally:
        task.close()


def test_debug_group_summaries_do_not_require_per_channel_logging(tmp_path):
    trainer = stub_trainer()
    trainer.config["runtime"].update(
        metric_detail="debug", log_per_dimension_diagnostics=False
    )
    writer = SummaryWriter(str(tmp_path))
    logger = TrainingLogger(writer, trainer)
    logger.observe(metrics(events()), 3)
    logger.flush(stub_state(3), force=True)
    writer.close()
    values = scalars(tmp_path)
    assert "Diagnostics / Observation observable raw mean" in values
    assert not any("Observation dimension " in tag for tag in values)


def test_disabled_logging_does_not_save_stale_partial_episode_state():
    trainer = stub_trainer()
    trainer.config["runtime"]["metric_detail"] = "off"
    logger = TrainingLogger(SimpleNamespace(add_scalar=lambda **kw: None), trainer)
    logger.observe(metrics(events()), 3)
    assert logger.state() is None


@pytest.mark.parametrize("fraction", [0.01, 0.99])
def test_small_batches_preserve_rounded_empty_replay_source_support(fraction):
    config = small_config()
    config["rl"]["reference_replay_fraction"] = fraction
    task = Task(config)
    try:

        def reference(raw, past, previous, factors, key):
            return jp.zeros((len(raw), 2))

        trainer = Trainer(config, task, reference, center=np.zeros(4), scale=np.ones(4))
        state, _ = trainer._step(trainer.initialize())
        replay = jax.tree.map(lambda x: x[:2], state.replay)
        _, measured = trainer.gradient_update(state, replay)
        assert all(np.isfinite(value).all() for value in jax.tree.leaves(measured))
        key = (
            "reference_positive_fraction"
            if fraction < 0.5
            else "online_positive_fraction"
        )
        assert float(measured[key]) == 0.0
    finally:
        task.close()
