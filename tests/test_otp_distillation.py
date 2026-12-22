import json

import jax
import jax.numpy as jp
import numpy as np
import pytest

from learning.sweeps.otp_distillation import (
    combine,
    loss_value,
    validate_cases,
    validate_profile,
)
from workflows.otp_distillation import PROFILE, main


def test_distillation_preview_does_not_run_or_create_output(tmp_path, capsys):
    target = tmp_path / "output"
    main(["run", "--output", str(target)])
    preview = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [p["platform"] for p in preview] == ["cpu", "cuda"]
    assert not any(p["execute"] for p in preview)
    assert not target.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"seeds": [1, 1]},
        {"seeds": []},
        {"epochs": 0},
        {"held_scale": 1.1},
        {"learning_rate": float("nan")},
    ],
)
def test_distillation_profile_rejects_bad_grid(change):
    profile = json.loads(PROFILE.read_text())
    validate_profile(profile)
    with pytest.raises(ValueError):
        validate_profile(profile | change)


def test_supervised_motion_targets_requests_and_grip_uses_sign():
    target = jp.array([[0.5, 0, 0, 0, 0, 0, -0.98]])
    mu = jp.zeros_like(target)
    gradient = jax.grad(loss_value)(mu, target, 0.1)
    assert gradient[0, 0] < 0 and gradient[0, 6] > 0
    np.testing.assert_array_equal(gradient[0, 1:6], 0)
    assert loss_value(mu, target, 0.1) == loss_value(mu, target.at[0, 6].set(-0.2), 0.1)


def test_held_motion_scale_preserves_binary_majority_and_unheld_motion():
    actions = jp.zeros((3, 2, 7)).at[:, :, :6].set(0.25)
    actions = actions.at[:, :, 6].set(jp.array([[1, -1], [-1, 1], [1, -1]]))
    obs = jp.zeros((2, 107)).at[0, 58].set(1).at[1, 57].set(1)
    result = jax.jit(combine)(actions, obs, 0.85)
    np.testing.assert_allclose(result[0, :6], 0.25 * 0.85)
    np.testing.assert_allclose(result[1, :6], 0.25)
    np.testing.assert_array_equal(result[:, 6], [1, -1])


def test_frozen_panels_reject_seed_overlap_or_reordered_replay():
    families = {
        name: [dict(family=f"{name}-{i}", cable_seed=k * 100 + i) for i in range(100)]
        for k, name in enumerate(("reference", "selection", "test-a", "test-b"))
    }
    records = [dict(case=case) for case in families["reference"]]
    validate_cases(families, records)
    with pytest.raises(ValueError, match="order"):
        validate_cases(families, records[::-1])
    families["test-b"][0]["cable_seed"] = 0
    with pytest.raises(ValueError, match="cable_seed"):
        validate_cases(families, records)


def test_guidance_uses_fitting_episodes_and_executed_gripper():
    from types import SimpleNamespace

    from learning.sweeps.otp_distillation import fit_guidance, guide_request

    settings = json.loads(PROFILE.read_text())["guidance"] | {"open_tail_steps": 2}
    replay = SimpleNamespace(
        observation=np.zeros((8, 107), np.float32),
        action=np.zeros((8, 7), np.float32),
        discount=np.tile([1, 1, 1, 0], 2),
    )
    replay.observation[[1, 5], 58] = 1
    replay.observation[[1, 5], 48] = [0.09, 0.12]
    replay.action[2:4, 2] = 0.03
    replay.action[2:4, 6] = -0.9
    learned = fit_guidance(replay, [0], settings)
    assert learned["grasp_x_m"] == pytest.approx(0.09)
    assert learned["open_request"][6] == -1
    action = jp.zeros((4, 7)).at[:, 6].set(1).at[1, :3].set(0.2)
    obs = jp.zeros((4, 107)).at[:, 48].set(0.08)
    obs = obs.at[:2, 72].set(1).at[1:3, 65].set(1).at[2:, 75].set(1)
    result = guide_request(action, obs, settings, learned)
    assert float(result[0, 0]) == pytest.approx(0.075)
    np.testing.assert_allclose(result[1, :3], [0.05, 0.05, 0.2])
    np.testing.assert_array_equal(result[2], action[2])
    np.testing.assert_allclose(result[3], learned["open_request"])
    with pytest.raises(ValueError, match="open tail"):
        fit_guidance(replay, [1], settings)


def test_width_workflow_never_launches_by_default(tmp_path, capsys):
    from workflows.otp_width import main as width_main

    target = tmp_path / "trial"
    width_main(["train", "--worlds", "512", "--output", str(target)])
    preview = json.loads(capsys.readouterr().out)
    assert preview["evaluation_worlds"] == 128
    assert preview["learner_worlds"] == 512
    assert not preview["execute"] and not target.exists()


def test_pilot_has_matched_families_members_and_rates():
    from learning.sweeps.otp_distillation import pilot_grid

    cases, arms = pilot_grid([1, 2, 3], list(range(100)))
    assert len(set(cases)) == 16 and len(arms) * len(cases) == 128
    for scale in (0.85, 1.0):
        group = [a for a in arms if a["held_scale"] == scale]
        assert [a["seed"] for a in group] == [1, 2, 3, None]
        np.testing.assert_array_equal([a["weights"] for a in group[:3]], np.eye(3))
        np.testing.assert_allclose(group[-1]["weights"], [1 / 3] * 3)
    with pytest.raises(ValueError, match="three seeds"):
        pilot_grid([1, 2], list(range(100)))
