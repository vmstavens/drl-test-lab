"""Protect the distinction between coordination probes and policy evaluation."""

import json

import pytest

from tools import run_uclip_coordination as pilot


def test_pilot_is_a_dry_run_and_uses_its_own_cases(tmp_path, capsys):
    out = tmp_path / "pilot"
    pilot.main(["--output", str(out)])
    assert "DRY RUN" in capsys.readouterr().out
    assert not out.exists()
    profile = json.loads(pilot.PROFILE.read_text())
    assert profile["pilot"]["orders"] == ["together", "A", "B"]
    assert profile["pilot"]["split"] == "marl-press-order-pilot"
    assert profile["proposed_learning_comparison"]["status"] == "design_only"


def test_rejects_reuse_and_source_changes(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        pilot.main(["--execute", "--output", str(tmp_path)])
    monkeypatch.setattr(pilot.subprocess, "check_output", lambda *a, **k: "other")
    with pytest.raises(SystemExit):
        pilot.main(["--execute", "--output", str(tmp_path / "new")])
    assert not (tmp_path / "new").exists()


def test_execute_uses_pinned_interpreter_and_cpu(tmp_path, monkeypatch):
    calls = []
    commit = json.loads(pilot.PROFILE.read_text())["source_commit"]
    source = tmp_path / "source"

    def check(cmd, **kwargs):
        assert kwargs["cwd"] == source
        return commit if "rev-parse" in cmd else b""

    monkeypatch.setattr(pilot.subprocess, "check_output", check)
    monkeypatch.setattr(
        pilot.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw))
    )
    pilot.main(
        ["--execute", "--output", str(tmp_path / "pilot"), "--source", str(source)]
    )
    ((command, kw),) = calls
    assert command[0] == str(source / ".venv/bin/python")
    assert kw["env"]["JAX_PLATFORMS"] == "cpu"
    assert kw["env"]["PYTHONPATH"] == str(source)
    assert kw["cwd"] == source and kw["check"]
