import json

import pytest

from learning.publication.io import read_json
from tests.test_learning_infrastructure import compose_workflow
from tests.test_reacherhard_overnight import campaign
from tools import run_reacherhard_precision_campaign as precision


def test_precision_campaign_launch_plan_matches_arms(tmp_path, capsys):
    _, output = campaign(tmp_path)
    assert (
        precision.main(
            ["--reference", str(tmp_path / "reference"), "--output", str(output)]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert not output.exists()
    assert not plan["setup"]
    assert plan["stages"] == {
        "qualification": [4, 5, 6],
        "confirmation": list(range(7, 14)),
    }
    arms = plan["arms"]
    assert len(arms) == 20
    assert [a["variant"] for a in arms[:4]] == ["fp32", "bf16", "bf16", "fp32"]
    configs = [
        compose_workflow("train_recursive_drlr_rma", a["command"][3:]) for a in arms[:2]
    ]
    for arm, cfg in zip(arms[:2], configs, strict=True):
        assert cfg["drlr_baseline"]["target_dp_precision"] == arm["target_dp_precision"]
        assert cfg["drlr_baseline"]["curve_checkpoint_alignment"] == 131_072
        assert cfg["rl"]["warmup_vector_steps"] * cfg["rl"]["num_envs"] == 512_000
    assert configs[0]["rl"] == configs[1]["rl"]
    assert configs[0]["rl"]["num_envs"] == 1_024
    assert configs[0]["rl"]["gradient_steps"] == 16
    assert configs[0]["rl"]["batch_size"] == 512
    assert configs[0]["rl"]["memory_size"] == 250_000


def completed_row(arm, *, seconds, rate=1.0, outcome="passed_gate"):
    return {
        **{key: arm[key] for key in ("seed", "num_envs", "variant", "directory")},
        "wall_seconds_to_sustained_success": seconds,
        "endpoint": {"success_rate": rate},
        "outcome": outcome,
    }


@pytest.mark.parametrize("failure", [None, "speed", "held_out", "promotion"])
def test_precision_campaign_advances_only_on_speed_and_quality(
    tmp_path, monkeypatch, failure
):
    _, output = campaign(tmp_path)
    plan = precision.build_precision_campaign(output, tmp_path / "reference")
    # Disk serialization sorts dictionaries. Qualification still runs first.
    plan = json.loads(json.dumps(plan, sort_keys=True))
    calls = []

    def run(arm, _):
        calls.append(arm["seed"])
        if arm["variant"] == "fp32":
            return completed_row(arm, seconds=220)
        return completed_row(
            arm,
            seconds=221 if failure == "speed" else 210,
            rate=0.89 if failure == "held_out" else 1.0,
            outcome="missed_gate" if failure == "promotion" else "passed_gate",
        )

    monkeypatch.setattr(precision, "run_arm", run)
    assert precision.run_precision_campaign(plan, output) == 0
    report = read_json(output / "campaign_report.json")
    assert calls[:6] == [4, 4, 5, 5, 6, 6]
    if failure:
        assert len(calls) == 6
        assert report["status"] == "qualification_did_not_pass"
        assert not report["stages"]["qualification"]["passed"]
    else:
        assert len(calls) == 20
        assert report["status"] == "confirmed_on_reacherhard"
        assert (
            report["stages"]["confirmation"]["median_paired_bf16_minus_fp32_seconds"]
            == -10
        )


def test_precision_campaign_retries_and_resumes_completed_work(tmp_path, monkeypatch):
    _, output = campaign(tmp_path)
    calls = []
    fail = True

    def run(arm, _):
        key = (arm["seed"], arm["variant"])
        calls.append(key)
        if fail and key == (4, "bf16"):
            return completed_row(arm, seconds=None, outcome="execution_error")
        return completed_row(arm, seconds=220 if arm["variant"] == "fp32" else 210)

    monkeypatch.setattr(precision, "run_arm", run)
    args = [
        "--reference",
        str(tmp_path / "reference"),
        "--output",
        str(output),
        "--run",
    ]
    assert precision.main(args) == 1
    assert calls == [(4, "fp32"), (4, "bf16"), (4, "bf16")]
    assert read_json(output / "campaign_report.json")["status"] == "worker_failed"
    fail = False
    calls.clear()
    assert precision.main([*args, "--resume"]) == 0
    assert len(calls) == 19 and (4, "fp32") not in calls
    assert (
        read_json(output / "campaign_report.json")["status"]
        == "confirmed_on_reacherhard"
    )
