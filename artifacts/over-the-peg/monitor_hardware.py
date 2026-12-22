"""Durable, best-effort system telemetry and an optional native crash wrapper."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

GPU_BASIC_FIELDS = (
    "timestamp,index,name,uuid,temperature.gpu,power.draw,power.limit,"
    "utilization.gpu,utilization.memory,memory.used,memory.free,"
    "clocks.current.graphics,clocks.current.memory,pcie.link.gen.current,"
    "pcie.link.width.current,fan.speed"
)
GPU_FIELDS = (
    GPU_BASIC_FIELDS + ",temperature.memory,clocks_event_reasons.active,"
    "clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_thermal_slowdown,"
    "clocks_event_reasons.hw_power_brake_slowdown,ecc.errors.uncorrected.volatile.total"
)


def read_text(path: Path, limit: int = 32768) -> str:
    try:
        return path.read_text(errors="replace")[:limit].strip()
    except OSError as exc:
        return f"unavailable: {type(exc).__name__}: {exc}"


def command_output(command: list[str], timeout: float = 3.0) -> dict:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
        return {
            "returncode": result.returncode,
            "stdout": result.stdout[-65536:],
            "stderr": result.stderr[-4096:],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def hardware_snapshot(progress: Path | None = None) -> dict:
    proc = Path("/proc")
    snapshot = {
        "time_utc": datetime.now(UTC).isoformat(),
        "monotonic_seconds": time.monotonic(),
        "uptime": read_text(proc / "uptime"),
        "loadavg": read_text(proc / "loadavg"),
        "meminfo": read_text(proc / "meminfo"),
        "pressure": {
            name: read_text(proc / "pressure" / name)
            for name in ("cpu", "memory", "io")
        },
        "kernel_tainted": read_text(proc / "sys/kernel/tainted"),
        "gpu": command_output(
            ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"]
        ),
        "gpu_processes": command_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ]
        ),
    }
    if snapshot["gpu"].get("returncode") != 0:
        snapshot["gpu_basic_fallback"] = command_output(
            [
                "nvidia-smi",
                f"--query-gpu={GPU_BASIC_FIELDS}",
                "--format=csv,noheader,nounits",
            ]
        )
    gpu_status = {}
    for line in snapshot["gpu_processes"].get("stdout", "").splitlines():
        pid = line.split(",", 1)[0].strip()
        if pid.isdigit():
            gpu_status[pid] = read_text(proc / pid / "status")
    snapshot["gpu_process_status"] = gpu_status
    for location, key, patterns in (
        (
            Path("/sys/class/hwmon"),
            "hwmon",
            (
                "name",
                "temp*_input",
                "temp*_label",
                "fan*_input",
                "power*_input",
                "in*_input",
            ),
        ),
        (Path("/sys/class/thermal"), "thermal", ("type", "temp")),
        (
            Path("/sys/bus/pci/devices"),
            "pcie_aer",
            (
                "aer_dev_correctable",
                "aer_dev_nonfatal",
                "aer_dev_fatal",
                "aer_rootport_total_err_cor",
                "aer_rootport_total_err_nonfatal",
                "aer_rootport_total_err_fatal",
            ),
        ),
        (Path("/sys/devices/system/edac/mc"), "edac", ("ce_count", "ue_count")),
    ):
        values = {}
        for pattern in patterns:
            for path in location.glob(f"*/{pattern}"):
                values[str(path)] = read_text(path, 4096)
        snapshot[key] = values
    try:
        disk = os.statvfs(
            progress.parent if progress and progress.parent.exists() else "."
        )
        snapshot["filesystem"] = {
            "available_bytes": disk.f_bavail * disk.f_frsize,
            "total_bytes": disk.f_blocks * disk.f_frsize,
        }
    except OSError as exc:
        snapshot["filesystem"] = {"error": str(exc)}
    if progress:
        try:
            snapshot["training_progress"] = json.loads(progress.read_text())
        except (OSError, ValueError) as exc:
            snapshot["training_progress_error"] = f"{type(exc).__name__}: {exc}"
    return snapshot


class DurableJournal:
    """Append and sync every complete record, rotating within a fixed disk budget."""

    def __init__(self, path: Path, max_bytes: int = 8 * 1024 * 1024, backups: int = 8):
        self.path, self.max_bytes, self.backups = path, max_bytes, backups

    def append(self, record: dict) -> None:
        payload = (json.dumps(record, sort_keys=True, default=str) + "\n").encode()
        if (
            self.path.exists()
            and self.path.stat().st_size + len(payload) > self.max_bytes
        ):
            for index in range(self.backups, 0, -1):
                source = (
                    self.path
                    if index == 1
                    else self.path.with_name(f"{self.path.name}.{index - 1}")
                )
                target = self.path.with_name(f"{self.path.name}.{index}")
                if source.exists():
                    os.replace(source, target)
            directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        with self.path.open("ab") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())


def gdb_command(command: list[str], core: Path | None = None) -> list[str]:
    commands = ["thread apply all bt full", "info registers", "info sharedlibrary"]
    if core:
        commands.append(f"generate-core-file {core}")
    script = (
        "import gdb\n"
        "if gdb.selected_inferior().threads():\n"
        f"    for command in {commands!r}:\n"
        "        try:\n"
        "            gdb.execute(command)\n"
        "        except gdb.error as error:\n"
        "            print('Postmortem capture failed:', error)\n"
        "    gdb.execute('quit 1')\n"
        "else:\n"
        "    code = gdb.parse_and_eval('$_exitcode')\n"
        "    status = int(code) if code.type.code != gdb.TYPE_CODE_VOID else 1\n"
        "    gdb.execute('quit %d' % status)\n"
    )
    return [
        "gdb",
        "--batch",
        "-ex",
        "set pagination off",
        "-ex",
        "set confirm off",
        "-ex",
        "set debuginfod enabled off",
        "-ex",
        "set print thread-events off",
        "-ex",
        "handle SIGSEGV stop print nopass",
        "-ex",
        "handle SIGABRT stop print nopass",
        "-ex",
        "run",
        "-ex",
        "python exec(" + repr(script) + ")",
        "--args",
        *command,
    ]


def run_monitor(
    output: Path,
    interval: float,
    progress: Path | None,
    command: list[str],
    use_gdb: bool,
    core: bool,
) -> int:
    if interval <= 0:
        raise ValueError("interval must be positive")
    if core and not use_gdb:
        raise ValueError("--core requires --gdb")
    if use_gdb and (not command or not shutil.which("gdb")):
        raise ValueError("--gdb requires a command and an installed gdb")
    output.mkdir(parents=True, exist_ok=False)
    journal = DurableJournal(output / "hardware.jsonl")
    boot = read_text(Path("/proc/sys/kernel/random/boot_id"))
    journal.append(
        {
            "event": "start",
            "time_utc": datetime.now(UTC).isoformat(),
            "boot_id": boot,
            "kernel": platform.release(),
            "monitor_pid": os.getpid(),
            "interval_seconds": interval,
            "gdb": use_gdb,
            "core": core,
            "progress_path": str(progress) if progress else None,
        }
    )
    inventory = {
        "event": "inventory",
        "nvidia_smi": command_output(["nvidia-smi", "-q"], timeout=10),
        "kernel_log_access": command_output(
            ["journalctl", "-k", "-b", "-n", "1", "--no-pager"], timeout=5
        ),
        "pstore": read_text(Path("/sys/fs/pstore/dmesg-erst-0")),
        "core_pattern": read_text(Path("/proc/sys/kernel/core_pattern")),
    }
    journal.append(inventory)
    child = None
    child_log = None
    stop_signal = None

    def stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum
        if child and child.poll() is None:
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    old_handlers = {
        sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        if command:
            child_log = (output / "process.log").open("ab", buffering=0)
            environment = dict(os.environ, PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1")
            actual = (
                gdb_command(command, output / "native-crash.core" if core else None)
                if use_gdb
                else command
            )
            child = subprocess.Popen(
                actual,
                stdin=subprocess.DEVNULL,
                stdout=child_log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
            journal.append(
                {
                    "event": "process_start",
                    "pid": child.pid,
                    "executable": Path(command[0]).name,
                    "time_utc": datetime.now(UTC).isoformat(),
                }
            )
        while True:
            sample = hardware_snapshot(progress)
            sample.update(
                event="sample", boot_id=boot, monitored_pid=child.pid if child else None
            )
            if child:
                sample["process_status"] = read_text(Path(f"/proc/{child.pid}/status"))
                os.fsync(child_log.fileno())
            journal.append(sample)
            if stop_signal or (child and child.poll() is not None):
                break
            time.sleep(interval)
        if child:
            try:
                returncode = child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                returncode = child.wait()
        else:
            returncode = 0
        journal.append(
            {
                "event": "stop",
                "time_utc": datetime.now(UTC).isoformat(),
                "returncode": returncode,
                "signal": stop_signal,
            }
        )
        return (
            128 + stop_signal
            if stop_signal
            else (returncode if returncode >= 0 else 128 - returncode)
        )
    finally:
        # Do not leave an unmonitored child running if collection fails.
        if child and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        if child_log:
            child_log.close()
        for sig, previous in old_handlers.items():
            signal.signal(sig, previous)


def kernel_input(output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    journal = DurableJournal(output)
    for line in sys.stdin:
        journal.append(
            {
                "time_utc": datetime.now(UTC).isoformat(),
                "boot_id": read_text(Path("/proc/sys/kernel/random/boot_id")),
                "kernel_message": line.rstrip("\n"),
            }
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New monitor directory, or JSONL file with --kernel-input",
    )
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--progress", type=Path)
    parser.add_argument(
        "--gdb",
        action="store_true",
        help="Run the child under GDB and record native stacks",
    )
    parser.add_argument(
        "--core",
        action="store_true",
        help="Also request a potentially very large core file",
    )
    parser.add_argument(
        "--kernel-input",
        action="store_true",
        help="Durably record kernel messages read from stdin",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually start monitoring; default is dry-run",
    )
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="Optional command after --"
    )
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.execute:
        print(
            f"DRY RUN: monitor output={args.output}, interval={args.interval}, "
            f"gdb={args.gdb}, child={bool(command)}"
        )
        return 0
    if args.kernel_input:
        if command or args.gdb or args.core:
            parser.error("--kernel-input cannot be combined with a command or GDB")
        return kernel_input(args.output)
    return run_monitor(
        args.output, args.interval, args.progress, command, args.gdb, args.core
    )


if __name__ == "__main__":
    raise SystemExit(main())
