"""Keep capped and incomplete arms out of time-to-gate estimates."""

import pytest

from learning.publication.io import write_json
from tools.report_dlo_replay_sweep import ACCEPTED, CAPPED, build_report, compare


def test_paired_timing_uses_only_dual_acceptances():
    arms = {}
    for seed, a, b, control_time, candidate_time in (
        (1, ACCEPTED, ACCEPTED, 100.0, 90.0),
        (2, ACCEPTED, ACCEPTED, 120.0, 96.0),
        (3, ACCEPTED, CAPPED, 110.0, None),
        (4, CAPPED, ACCEPTED, None, 95.0),
        (5, CAPPED, CAPPED, None, None),
        (6, ACCEPTED, "pending", 105.0, None),
        (7, "pending", "execution_error", None, None),
    ):
        for label, outcome, seconds in (
            ("control", a, control_time),
            ("candidate", b, candidate_time),
        ):
            arms[seed, label] = {"outcome": outcome, "wall_seconds_to_gate": seconds}

    result = compare("control", "candidate", range(1, 8), arms)
    assert result["pair_outcomes"] == {
        "both_passed": 2,
        "only_control_passed": 1,
        "only_candidate_passed": 1,
        "both_capped": 1,
        "pending": 1,
        "invalid_or_execution_error": 1,
    }
    assert [row["seed"] for row in result["accepted_pairs"]] == [1, 2]
    assert result["median_reduction_percent_among_dual_passes"] == pytest.approx(15)
    assert result["two_sided_sign_test_p_among_dual_passes"] == 0.5


def test_report_rechecks_the_native_promotion_count(tmp_path):
    settings = {
        "seed": 1,
        "num_envs": 256,
        "batch_size": 512,
        "gradient_steps": 2,
        "warmup_batch_size": 512,
        "warmup_vector_steps": 2,
        "transition_cap": 2048,
    }
    write_json(
        tmp_path / "sweep_plan.json",
        {
            "smoke": False,
            "profile": {
                "promotion_threshold": 0.95,
                "arms": [{"name": "control"}, {"name": "candidate"}],
            },
            "arms": [{**settings, "name": name} for name in ("control", "candidate")],
        },
    )
    write_json(
        tmp_path / "sweep_results.json",
        [
            {
                "seed": 1,
                "name": "control",
                "outcome": ACCEPTED,
                "returncode": 0,
                "trained_transitions": 1024,
                "wall_seconds_to_gate": 10.0,
                "job_wall_seconds": 11.0,
            }
        ],
    )
    stage = tmp_path / "control/seed_1/jobs/drlr2_rma_sparse_dr000_seed1"
    stage.mkdir(parents=True)
    write_json(stage / "stage_config.json", {"rl": {"batch_size": 512}})
    gate = {
        "transition_step": 1024,
        "episodes": 512,
        "successes": 512,
        "success_rate": 1.0,
        "evaluation_policy": "learner_only",
        "promotion_evaluated": True,
        "elapsed_seconds_from_stage_start": 10.0,
    }
    summary = {
        "trained_transitions": 1024,
        "gradient_updates": 6,
        "warmup_batch_size": 512,
        "steady_state_transitions_per_second": 500.0,
        "evaluation_gate": {"accepted": True, "history": [gate]},
    }
    write_json(stage / "summary.json", summary)
    assert build_report(tmp_path)["arms"][0]["evaluation_successes"] == 512

    gate["successes"] = 486
    write_json(stage / "summary.json", summary)
    with pytest.raises(ValueError, match="Invalid acceptance counts"):
        build_report(tmp_path)
