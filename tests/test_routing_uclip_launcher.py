"""Guard the external routing launcher against accidental execution or drift."""

import sys

import pytest

from tools import run_routing_uclip as launcher


@pytest.fixture
def routing_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    python = source / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(
        launcher.subprocess, "check_output", lambda *a, **k: launcher.SOURCE_COMMIT
    )
    return source


def test_qualify_defaults_to_preview(routing_source, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "uclip",
            "qualify",
            "--source",
            str(routing_source),
            "--output",
            str(tmp_path / "new"),
        ],
    )
    monkeypatch.setattr(
        launcher.subprocess, "run", lambda *a, **k: pytest.fail("preview ran a job")
    )
    launcher.main()
    assert "primitive=clip" in capsys.readouterr().out
    assert not (tmp_path / "new").exists()


def test_study_execution_retains_source_contract(routing_source, tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "uclip",
            "study",
            "--source",
            str(routing_source),
            "--output",
            str(tmp_path / "new"),
            "--execute",
        ],
    )
    monkeypatch.setattr(launcher.os, "sched_getaffinity", lambda _pid: set(range(8)))
    calls = []
    monkeypatch.setattr(
        launcher.subprocess, "run", lambda *a, **k: calls.append((a, k))
    )
    launcher.main()
    command = calls[0][0][0]
    assert "workflows.primitive_firm_progress" in command
    assert "runtime.dry_run=false" in command
    assert calls[0][1] == {"cwd": routing_source, "check": True}


def test_existing_output_rejected(routing_source, tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "uclip",
            "qualify",
            "--source",
            str(routing_source),
            "--output",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit):
        launcher.main()


def test_wrong_source_rejected(routing_source, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **k: "wrong")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "uclip",
            "qualify",
            "--source",
            str(routing_source),
            "--output",
            str(tmp_path / "new"),
        ],
    )
    with pytest.raises(SystemExit):
        launcher.main()
