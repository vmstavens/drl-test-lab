"""Durable, best-effort resource and post-reboot diagnostics for DLO jobs."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

KERNEL_EVENTS = re.compile(
    r"NVRM|\bXid\b|\bOOM\b|out of memory|killed process|GPU has fallen off|"
    r"hardware error|mce:|kernel panic|watchdog|segfault|I/O error",
    re.IGNORECASE,
)


def utc_now():
    return dt.datetime.now(dt.UTC).isoformat()


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def boot_id():
    return read_text("/proc/sys/kernel/random/boot_id")


def process_start(pid):
    try:
        # The command name may contain spaces and is enclosed in parentheses.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19]
    except (OSError, IndexError):
        return None


def process_alive(pid, started):
    return bool(started and process_start(pid) == started)


def durable_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def append_sample(path, payload):
    with Path(path).open("a", encoding="utf-8") as output:
        output.write(json.dumps(payload, separators=(",", ":")) + "\n")
        output.flush()
        os.fsync(output.fileno())


def gpu_info():
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,temperature.gpu,power.draw,memory.used,"
        "memory.free,utilization.gpu,utilization.memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=4)
        info = {
            "returncode": result.returncode,
            "output": result.stdout.strip(),
            "error": result.stderr.strip()[:1000],
        }
        try:
            processes = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            info["compute_processes"] = processes.stdout.strip()
            info["compute_processes_returncode"] = processes.returncode
            info["compute_processes_error"] = processes.stderr.strip()[:1000]
        except (OSError, subprocess.TimeoutExpired) as error:
            info["compute_processes_error"] = str(error)
        return info
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def process_tree(root_pid):
    pending, found, result = [root_pid], set(), []
    while pending and len(found) < 4096:
        pid = pending.pop()
        if pid in found:
            continue
        found.add(pid)
        status = read_text(f"/proc/{pid}/status")
        if status is None:
            continue
        selected = {}
        for line in status.splitlines():
            key, _, value = line.partition(":")
            if key in {"Name", "State", "VmRSS", "VmHWM", "VmSize", "Threads"}:
                selected[key] = value.strip()
        result.append({"pid": pid, **selected})
        children = read_text(f"/proc/{pid}/task/{pid}/children") or ""
        pending.extend(int(child) for child in children.split() if child.isdigit())
    return result


def resource_sample(root_pid, output):
    memory = read_text("/proc/meminfo") or ""
    selected = {}
    for line in memory.splitlines():
        key, _, value = line.partition(":")
        if key in {"MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"}:
            selected[key] = value.strip()
    usage = shutil.disk_usage(output)
    thermal = [
        {
            "zone": zone.name,
            "type": read_text(zone / "type"),
            "temperature_millidegrees_c": read_text(zone / "temp"),
        }
        for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*"))
    ]
    return {
        "time": utc_now(),
        "monotonic": time.monotonic(),
        "boot_id": boot_id(),
        "memory": selected,
        "memory_pressure": read_text("/proc/pressure/memory"),
        "io_pressure": read_text("/proc/pressure/io"),
        "cpu_pressure": read_text("/proc/pressure/cpu"),
        "loadavg": read_text("/proc/loadavg"),
        "disk_free_bytes": usage.free,
        "cgroup_memory_current": read_text("/sys/fs/cgroup/memory.current"),
        "cgroup_memory_max": read_text("/sys/fs/cgroup/memory.max"),
        "cgroup_memory_events": read_text("/sys/fs/cgroup/memory.events"),
        "worker_cgroup": read_text(f"/proc/{root_pid}/cgroup"),
        "thermal_zones": thermal,
        "processes": process_tree(root_pid),
        "gpu": gpu_info(),
    }


def kernel_evidence(*, previous_boot=False):
    command = [
        "journalctl",
        "-k",
        "-b",
        "-1" if previous_boot else "0",
        "-n",
        "1000",
        "--no-pager",
        "-q",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        return {
            "command": command,
            "available": result.returncode == 0,
            "returncode": result.returncode,
            "events": [
                line
                for line in result.stdout.splitlines()
                if KERNEL_EVENTS.search(line)
            ],
            "error": result.stderr.strip()[:2000],
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "available": False, "error": str(error)}


def pstore_evidence():
    try:
        paths = sorted(Path("/sys/fs/pstore").iterdir())
        records = []
        for path in paths[:20]:
            if path.is_file():
                try:
                    records.append(
                        {
                            "name": path.name,
                            "text": path.read_text(errors="replace")[:100000],
                        }
                    )
                except OSError as error:
                    records.append({"name": path.name, "error": str(error)})
        return {"available": True, "records": records}
    except OSError as error:
        return {"available": False, "error": str(error)}


def run_monitored(command, cwd, env, directory, *, interval=5):
    """Record a durable in-flight marker and samples; return the subprocess code."""
    if interval <= 0:
        raise ValueError("Diagnostic sampling interval must be positive")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "diagnostics_state.json"
    samples = directory / "resource_samples.jsonl"
    state = {
        "status": "starting",
        "boot_id": boot_id(),
        "started_at": utc_now(),
        "command": command,
        "cwd": str(cwd),
        "monitor_pid": os.getpid(),
    }
    durable_json(marker, state)
    durable_json(directory / "kernel_before.json", kernel_evidence())
    before = resource_sample(os.getpid(), directory)
    before["phase"] = "before_launch"
    append_sample(samples, before)
    stop = threading.Event()
    errors = []
    with (directory / "terminal.log").open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            durable_json(
                marker,
                {
                    **state,
                    "status": "launch_failed",
                    "error": str(error),
                    "finished_at": utc_now(),
                },
            )
            raise
        state.update(
            status="running",
            worker_pid=process.pid,
            worker_start=process_start(process.pid),
        )
        durable_json(marker, state)

        def monitor():
            while not stop.is_set():
                try:
                    append_sample(samples, resource_sample(process.pid, directory))
                except (
                    Exception
                ) as error:  # Keep a diagnostics failure visible to the parent.
                    errors.append(f"{type(error).__name__}: {error}")
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    if not stop.wait(10) and process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    break
                stop.wait(interval)

        thread = threading.Thread(
            target=monitor, name="dlo-resource-monitor", daemon=True
        )
        thread.start()
        try:
            returncode = process.wait()
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            raise
        finally:
            stop.set()
            thread.join(timeout=10)
        log.flush()
        os.fsync(log.fileno())
    durable_json(directory / "kernel_after.json", kernel_evidence())
    state.update(
        status="completed" if returncode == 0 else "failed",
        returncode=returncode,
        signal=-returncode if returncode < 0 else None,
        finished_at=utc_now(),
        monitor_errors=errors,
    )
    durable_json(marker, state)
    return returncode


def inspect_run(directory):
    """Collect available previous-boot evidence and identify incomplete workers."""
    directory = Path(directory)
    reports = []
    current_boot = boot_id()
    for marker in sorted(directory.rglob("diagnostics_state.json")):
        try:
            state = json.loads(marker.read_text())
        except (OSError, ValueError) as error:
            reports.append({"marker": str(marker), "error": str(error)})
            continue
        worker = state.get("worker_pid")
        alive = bool(worker and process_alive(worker, state.get("worker_start")))
        changed = bool(
            state.get("boot_id") and current_boot and state["boot_id"] != current_boot
        )
        reports.append(
            {
                "marker": str(marker),
                "state": state.get("status"),
                "worker_alive": alive,
                "boot_changed": changed,
                "last_sample": str(marker.parent / "resource_samples.jsonl"),
            }
        )
    return {
        "inspected_at": utc_now(),
        "boot_id": current_boot,
        "jobs": reports,
        "current_kernel": kernel_evidence(),
        "previous_kernel": kernel_evidence(previous_boot=True),
        "pstore": pstore_evidence(),
    }
