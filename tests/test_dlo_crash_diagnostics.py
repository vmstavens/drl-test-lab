import json
import os
import signal
import sys
from pathlib import Path

from tools import dlo_crash_diagnostics as diag
from tools import run_dlo_flash_scaling as sweep


def test_process_kill_preserves_signal_boot_marker_and_durable_samples(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        diag, "kernel_evidence", lambda **kw: {"available": False, "error": "denied"}
    )
    monkeypatch.setattr(diag, "gpu_info", lambda: {"output": "mock GPU"})
    command = [
        sys.executable,
        "-c",
        "import os,signal,time; time.sleep(.15); os.kill(os.getpid(), signal.SIGKILL)",
    ]
    result = diag.run_monitored(
        command, Path.cwd(), os.environ.copy(), tmp_path, interval=0.05
    )
    assert result == -signal.SIGKILL
    state = json.loads((tmp_path / "diagnostics_state.json").read_text())
    assert state["status"] == "failed"
    assert state["signal"] == signal.SIGKILL
    assert state["boot_id"]
    samples = [
        json.loads(row)
        for row in (tmp_path / "resource_samples.jsonl").read_text().splitlines()
    ]
    assert samples[0]["phase"] == "before_launch"
    assert all(row["boot_id"] == state["boot_id"] for row in samples)
    assert any(row["processes"] for row in samples)


def test_postmortem_identifies_changed_boot_without_asserting_cause(
    tmp_path, monkeypatch
):
    diag.durable_json(
        tmp_path / "diagnostics_state.json",
        {
            "status": "running",
            "boot_id": "old",
            "worker_pid": 999999,
            "worker_start": "3",
        },
    )
    monkeypatch.setattr(diag, "boot_id", lambda: "new")
    monkeypatch.setattr(
        diag, "kernel_evidence", lambda **kw: {"available": False, "error": "denied"}
    )
    monkeypatch.setattr(
        diag, "pstore_evidence", lambda: {"available": False, "error": "denied"}
    )
    report = diag.inspect_run(tmp_path)
    assert report["jobs"][0]["boot_changed"]
    assert not report["jobs"][0]["worker_alive"]
    assert not report["previous_kernel"]["available"]


def test_incident_classification_reports_cuda_oom_even_on_zero_exit(tmp_path):
    diag.durable_json(tmp_path / "kernel_before.json", {"events": []})
    diag.durable_json(tmp_path / "kernel_after.json", {"events": []})
    (tmp_path / "terminal.log").write_text("worker: CUDA_ERROR_OUT_OF_MEMORY\n")
    assert sweep.incident_evidence(tmp_path)
    assert (
        "CUDA_ERROR_OUT_OF_MEMORY"
        in json.loads((tmp_path / "incident_evidence.json").read_text())[
            "worker_errors"
        ][0]
    )
