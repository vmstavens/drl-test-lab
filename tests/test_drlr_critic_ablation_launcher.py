"""The study launcher previews safely and refuses missing shared inputs."""

from tools import run_drlr_critic_ablation as launcher


def test_study_matrix_has_four_arms_and_five_common_seeds():
    jobs = launcher.plan_matrix(
        launcher.Path("configs/research/drlr_critic_ablation.json").resolve()
    )
    cells = {}
    for job in jobs:
        choices = job["choices"]
        key = (choices["+rl.critic_backbone"], choices["+rl.critic_value"])
        cells.setdefault(key, set()).add(choices["seed"])
    assert set(cells) == {
        ("mlp", "scalar"),
        ("mlp", "categorical"),
        ("residual", "scalar"),
        ("residual", "categorical"),
    }
    assert all(seeds == {11, 23, 37, 53, 71} for seeds in cells.values())
    assert len(jobs) == 20


def test_preview_and_run_fail_closed_when_checkpoint_is_missing(monkeypatch, capsys):
    jobs = [
        {"id": "trial", "choices": {}, "inputs": [{"path": "missing", "missing": True}]}
    ]
    monkeypatch.setattr(launcher, "plan_matrix", lambda path: jobs)
    monkeypatch.setattr(launcher, "job_status", lambda job: "missing")

    def forbidden(_jobs):
        raise AssertionError("Should not execute with missing inputs")

    monkeypatch.setattr(launcher, "execute_matrix", forbidden)
    assert launcher.main([]) == 0
    assert launcher.main(["--run"]) == 2
    assert "Missing required inputs" in capsys.readouterr().out
