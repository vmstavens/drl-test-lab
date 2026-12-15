import hashlib
import json
from pathlib import Path

from learning.publication.io import digest, read_json, write_json
from tools import run_reacherhard_overnight as overnight


def campaign(tmp_path):
    reference = tmp_path / "reference"
    checkpoint = reference / "dp/models/final_model.pkl"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"dp")
    sidecar = checkpoint.with_suffix(".json")
    write_json(sidecar, {})
    bootstrap = reference / "bootstrap"
    bootstrap.mkdir()
    replay = bootstrap / "reference_replay.npz"
    replay.write_bytes(b"replay")
    write_json(
        bootstrap / "bootstrap.json",
        {
            "dp_fingerprint": hashlib.sha256(
                checkpoint.read_bytes() + sidecar.read_bytes()
            ).hexdigest(),
            "replay_sha256": digest(replay),
        },
    )
    settings = {
        **read_json(overnight.PROFILES["reacher-hard"]),
        "num_envs": [128, 1024],
        "seeds": [1, 2],
        "warmup_transitions": 512_000,
    }
    output = tmp_path / "run"
    return overnight.build_campaign(settings, output, reference), output


def write_measurement(job, settings):
    directory = Path(job["directory"])
    write_json(directory / "provenance.json", {"status": "succeeded"})
    write_json(
        directory / "summary.json",
        {
            "num_envs": job["num_envs"],
            "seed": job["seed"],
            "accepted": False,
            "transitions": settings["transitions"],
            "endpoint": {
                "seed_start": settings["endpoint_seed_start"],
                "episodes": settings["evaluation_episodes"],
                "evaluation_policy": "learner_only",
                "success_rate": 0.8,
            },
        },
    )


def test_campaign_finishes_pairs_and_resumes_with_fresh_seeds(tmp_path, monkeypatch):
    plan, output = campaign(tmp_path)
    assert plan["setup"] == []
    assert [overnight.arm_key(job) for job in plan["arms"]] == [
        (1, 128),
        (1, 1024),
        (2, 128),
        (2, 1024),
    ]
    clock = [0.0]
    calls = []
    plots = []

    def execute(job):
        calls.append(overnight.arm_key(job))
        clock[0] += 4
        write_measurement(job, plan["settings"])
        return 0

    monkeypatch.setattr(overnight, "execute_job", execute)
    monkeypatch.setattr(overnight.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(overnight, "render", lambda rows, *_: plots.append(rows))

    assert overnight.run_campaign(plan, output, hours=5 / 3600) == 0
    assert calls == [(1, 128), (1, 1024)]
    assert [overnight.arm_key(row) for row in plots[-1]] == calls
    assert overnight.run_campaign(plan, output, hours=5 / 3600) == 0
    assert calls == [(1, 128), (1, 1024), (2, 128), (2, 1024)]
    assert [
        overnight.arm_key(row) for row in read_json(output / "sweep_results.json")
    ] == calls


def test_campaign_recovers_completed_arms_and_retries_incomplete_attempts(
    tmp_path, monkeypatch
):
    plan, output = campaign(tmp_path)
    first, second = plan["arms"][:2]
    write_measurement(first, plan["settings"])
    existing = Path(second["directory"])
    existing.mkdir(parents=True)
    (existing / "terminal.log").write_text("interrupted")

    def execute(job):
        assert Path(job["directory"]) == existing / "attempt_002"
        write_measurement(job, plan["settings"])
        return 0

    monkeypatch.setattr(overnight, "execute_job", execute)
    assert overnight.completed(overnight.run_arm(first, plan["settings"]))
    assert overnight.completed(overnight.run_arm(second, plan["settings"]))
    assert (existing / "terminal.log").read_text() == "interrupted"


def test_matched_update_sweep_preview_uses_same_seeds_and_budget(tmp_path, capsys):
    campaign(tmp_path)
    overnight.main(["--match-updates", "--reference", str(tmp_path / "reference")])
    plan = json.loads(capsys.readouterr().out)
    assert plan["setup"] == []
    assert [overnight.arm_key(arm) for arm in plan["arms"]] == [
        (seed, 1024) for seed in range(1, 11)
    ]
    assert all(
        arm["expected_gradient_updates"] == {"warmup": 4000, "post_warmup": 120_000}
        for arm in plan["arms"]
    )
    assert "+rl.update_reference_num_envs=128" in plan["arms"][0]["command"]
    assert "rl.gradient_steps=2" in plan["arms"][0]["command"]


def test_replay_volume_sweep_keeps_every_variant_and_warmup_fixed(
    tmp_path, capsys, monkeypatch
):
    campaign(tmp_path)
    overnight.main(["--replay-volume", "--reference", str(tmp_path / "reference")])
    plan = json.loads(capsys.readouterr().out)
    first_seed = plan["arms"][:5]
    assert (
        len(plan["arms"]) == len({overnight.arm_key(arm) for arm in plan["arms"]}) == 15
    )
    assert all(
        arm["expected_gradient_updates"]["warmup"] == 4_000 for arm in plan["arms"]
    )
    assert all("+rl.warmup_batch_size=512" in arm["command"] for arm in plan["arms"])
    assert [
        arm["optimizer_schedule"]["replay_draws_per_transition"] for arm in first_seed
    ] == [1, 8, 8, 8, 8]
    assert [arm["expected_gradient_updates"]["post_warmup"] for arm in first_seed] == [
        15_000,
        15_000,
        30_000,
        60_000,
        120_000,
    ]

    output = tmp_path / "results"
    monkeypatch.setattr(
        overnight, "run_arm", lambda arm, _: {**arm, "outcome": "missed_gate"}
    )
    monkeypatch.setattr(overnight, "render", lambda *_: None)
    assert overnight.run_campaign(plan, output, hours=1) == 0
    assert len(read_json(output / "sweep_results.json")) == 15
    capsys.readouterr()

    overnight.main(
        [
            "--replay-volume",
            "--reference",
            str(tmp_path / "reference"),
            "--envs",
            "2048",
            "--variants",
            "u8-b1024",
            "--start-seed",
            "4",
            "--max-seeds",
            "7",
        ]
    )
    confirmation = json.loads(capsys.readouterr().out)
    assert len(confirmation["arms"]) == 7
    assert (
        confirmation["arms"][0]["optimizer_schedule"]["updates_per_vector_step"] == 16
    )
    assert (
        confirmation["arms"][0]["optimizer_schedule"]["replay_draws_per_transition"]
        == 8
    )


def test_wall_time_campaign_alternates_and_reports_qualified_seeds(
    tmp_path, capsys, monkeypatch
):
    campaign(tmp_path)
    overnight.main(["--wall-time", "--reference", str(tmp_path / "reference")])
    plan = json.loads(capsys.readouterr().out)
    assert [overnight.arm_key(arm) for arm in plan["arms"]] == [
        (1, 1024, "u2-b4096"),
        (1, 1024, "u16-b512"),
        (2, 1024, "u16-b512"),
        (2, 1024, "u2-b4096"),
        (3, 1024, "u2-b4096"),
        (3, 1024, "u16-b512"),
    ]
    assert all(
        arm["optimizer_schedule"]["replay_draws_per_transition"] == 8
        for arm in plan["arms"]
    )

    def measure(arm, _):
        return {
            **arm,
            "outcome": "missed_gate",
            "endpoint": {"success_rate": 0.8 if arm["seed"] == 3 else 0.95},
            "wall_seconds_to_sustained_success": 10.0 * arm["seed"],
        }

    monkeypatch.setattr(overnight, "run_arm", measure)
    monkeypatch.setattr(overnight, "render", lambda *_: None)
    assert overnight.run_campaign(plan, tmp_path / "results", hours=1) == 0
    output = capsys.readouterr().out
    for variant in ("u2-b4096", "u16-b512"):
        assert f"{variant} | 2/3 seeds reached and ended at ≥90%" in output
    assert output.count("median time to sustained 90%: 15.0 s") == 2


def test_extended_baseline_preserves_evaluation_spacing_and_fixed_endpoint(
    tmp_path, capsys
):
    campaign(tmp_path)
    overnight.main(
        [
            "--wall-time",
            "--variants",
            "u8-b512",
            "--reference",
            str(tmp_path / "reference"),
            "--transitions",
            "15872000",
            "--start-seed",
            "4",
            "--max-seeds",
            "10",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["settings"]["transitions"] == 15_872_000
    assert plan["settings"]["warmup_transitions"] == 512_000
    assert plan["settings"]["curve_checkpoints"] == 62
    assert [arm["seed"] for arm in plan["arms"]] == list(range(4, 14))
    for arm in plan["arms"]:
        assert arm["expected_gradient_updates"] == {
            "warmup": 4000,
            "post_warmup": 120_000,
        }
        assert "rl.evaluation_gate.minimum_transitions=15872000" in arm["command"]
        assert "+drlr_baseline.curve_checkpoints=62" in arm["command"]


def test_wide_model_probe_preserves_the_matched_training_schedule(tmp_path, capsys):
    campaign(tmp_path)
    overnight.main(
        [
            "--wall-time",
            "--reference",
            str(tmp_path / "reference"),
            "--variants",
            "u2-b4096",
            "u2-b4096-wide",
            "--max-seeds",
            "1",
        ]
    )
    standard, wide = json.loads(capsys.readouterr().out)["arms"]
    assert standard["optimizer_schedule"] == wide["optimizer_schedule"]
    assert standard["expected_gradient_updates"] == wide["expected_gradient_updates"]
    for arm in (standard, wide):
        assert "rl.batch_size=4096" in arm["command"]
        assert "rl.gradient_steps=2" in arm["command"]
    assert "rl.actor_hidden_sizes=[512,512]" in wide["command"]
    assert "rl.critic_hidden_sizes=[768,768,768,768,192]" in wide["command"]
    assert all("hidden_sizes" not in arg for arg in standard["command"])


def test_flash_critic_and_actor_rate_arms_resolve_to_matched_settings(tmp_path, capsys):
    from tests.test_learning_infrastructure import compose_workflow

    campaign(tmp_path)
    overnight.main(
        [
            "--wall-time",
            "--reference",
            str(tmp_path / "reference"),
            "--variants",
            "u2-b4096-wide",
            "u2-b4096-wide-lr1e4",
            "u2-b4096-flash-critic-lr1e4",
            "--max-seeds",
            "1",
        ]
    )
    arms = json.loads(capsys.readouterr().out)["arms"]
    assert len(arms) == 3
    assert all(
        arm["optimizer_schedule"] == arms[0]["optimizer_schedule"] for arm in arms
    )
    configurations = [
        compose_workflow("train_recursive_drlr_rma", arm["command"][3:]) for arm in arms
    ]
    control, rate, flash = (config["rl"] for config in configurations)
    assert control["actor_learning_rate"] == 1e-5
    assert rate == {**control, "actor_learning_rate": 1e-4}
    assert flash == {
        **rate,
        "critic_hidden_sizes": [512, 512, 256, 256, 128],
        "flash_critic": {"width": 256, "blocks": 2, "bins": 101},
    }
    assert all(
        config["drlr_baseline"] == configurations[0]["drlr_baseline"]
        for config in configurations
    )
