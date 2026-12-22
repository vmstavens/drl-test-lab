"""Run the nominal Over-the-Peg flow and matched uniform arms in that order."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import psutil

from learning.publication.io import digest, read_json, write_json
from tools.run_drlr_baseline import check_output_location, path_override
from workflows.over_the_peg import PROFILE as HANDOFF_PROFILE
from workflows.over_the_peg import verify_source

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path("runs/over-the-peg-flow-20261221")
PROFILE = ROOT / "configs/research/over_the_peg_flow.json"
PATCH = ROOT / "configs/research/native_over_the_peg_flow.patch"
MODULES = (
    "learning/reinforcement/dlo_replay_admission.py",
    "learning/reinforcement/supersample.py",
    "learning/sweeps/otp_flow.py",
    "learning/sweeps/supersample.py",
)
ARMS = ("flow", "uniform")


def prepare(workspace, output):
    from learning.sweeps.otp_flow import fit, reference_identity
    from learning.sweeps.supersample import inspect_reference_flow

    handoff = read_json(HANDOFF_PROFILE)
    verify_source(workspace / "source", handoff["source_commit"])
    profile = read_json(PROFILE)
    source = output / "source"
    subprocess.run(
        ["git", "clone", "--quiet", str(workspace / "source"), str(source)], check=True
    )
    for name in ("otp-compliant-tcp", "otp-preparation-local"):
        (output / name).symlink_to(workspace / name, target_is_directory=True)
    (source / ".venv").symlink_to(workspace / "source/.venv", target_is_directory=True)
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(PATCH)], cwd=source, check=True
    )
    for name in MODULES:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    subprocess.run(["git", "add", "--", "learning"], cwd=source, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=DRL Test Lab",
            "-c",
            "user.email=research@localhost",
            "commit",
            "--quiet",
            "-m",
            "Add isolated peg replay admission comparison",
        ],
        cwd=source,
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip()
    artifacts = output / "artifacts"
    artifacts.mkdir(exist_ok=True)
    replay, flow = artifacts / "reference.npz", artifacts / "flow.npz"
    preparation = workspace / "otp-preparation-local"
    if not flow.exists():
        fit(preparation, replay, flow, profile["flow"])
    reference = reference_identity(preparation, digest(replay))
    metadata = inspect_reference_flow(flow, reference)
    if metadata["settings"] != profile["flow"]:
        raise ValueError("The fitted flow settings differ from the campaign profile")
    write_json(artifacts / "fit.json", metadata)
    plan = dict(
        profile=profile,
        source_commit=commit,
        native_base=handoff["source_commit"],
        reference=reference,
        flow_sha256=digest(flow),
        patch_sha256=digest(PATCH),
        frozen_cases_sha256=digest(preparation / "frozen-cases.json"),
        arms=list(ARMS),
    )
    write_json(output / "plan.json", plan)
    return plan


def native_command(workspace, output, plan, phase, arm):
    bootstrap = workspace / "otp-compliant-tcp/runs/otp-nominal-compliant-drlr"
    checkpoint = bootstrap / "dp-train-20261218/models/final_model.pkl"
    dataset = bootstrap / "dp-working-collection-20261218/processed-train"
    study = output / ("qualification" if phase == "qualify" else arm)
    profile = plan["profile"]
    # The relative checkpoint/dataset paths are part of the frozen scheme hash.
    checkpoint_rel = Path("..") / checkpoint.relative_to(workspace)
    dataset_rel = Path("..") / dataset.relative_to(workspace)
    command = [
        ".venv/bin/python",
        "-u",
        "-m",
        "workflows.train_compiled_peg_rma",
        "--config-name=train_otp_nominal_compliant_100hz",
        f"phase={phase}",
        "seed=171244",
        f"bootstrap.standalone_checkpoint={checkpoint_rel}",
        f"bootstrap.expected_checkpoint_sha256={plan['reference']['checkpoint_sha256']}",
        f"bootstrap.dataset_path={dataset_rel}",
        f"bootstrap.expected_dataset_sha256={digest(dataset / 'manifest.json')}",
        "preparation=../otp-preparation-local",
        path_override("study_root", study),
        path_override("hydra.run.dir", study / "launcher"),
        "+runtime.isolate_host_validation=true",
        "runtime.dry_run=false",
        f"+replay_admission.mode={arm}",
        f"+replay_admission.count={profile['admitted_per_vector_step']}",
        f"+replay_admission.minimum_weight={profile['minimum_weight']}",
    ]
    if phase == "phase1":
        command.append(
            path_override("qualification", output / "qualification/qualification.json")
        )
    if arm == "flow":
        command.extend(
            [
                path_override("+replay_admission.path", output / "artifacts/flow.npz"),
                f"+replay_admission.sha256={plan['flow_sha256']}",
                f"+replay_admission.replay_sha256={plan['reference']['replay_sha256']}",
            ]
        )
    return study, command


def run_native(
    workspace, output, plan, phase, arm, *, dry_run=False, memory_fraction="0.75"
):
    study, command = native_command(workspace, output, plan, phase, arm)
    env = dict(
        os.environ,
        JAX_PLATFORMS="cuda",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_PYTHON_CLIENT_MEM_FRACTION=memory_fraction,
        MUJOCO_GL="egl",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    env.pop("PYTHONPATH", None)
    if dry_run:
        command[command.index("runtime.dry_run=false")] = "runtime.dry_run=true"
        env["JAX_PLATFORMS"] = "cpu"
        command.append("--cfg=job")
        subprocess.run(command, cwd=output / "source", env=env, check=True)
        return None
    if study.exists():
        raise FileExistsError(f"Preserve the previous {study} and use a fresh output")
    monitor = workspace / "handoff/monitor_hardware.py"
    if digest(monitor) != read_json(HANDOFF_PROFILE)["sha256"][monitor.name]:
        raise ValueError("The transferred hardware monitor changed")
    started = time.monotonic()
    with (output / f"{study.name}.log").open("xb", buffering=0) as log:
        process = subprocess.run(
            [
                ".venv/bin/python",
                "-u",
                str(monitor),
                "--output",
                str(output / f"{study.name}-monitor"),
                "--interval",
                "2",
                "--gdb",
                "--execute",
                "--",
                *command,
            ],
            cwd=output / "source",
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return dict(returncode=process.returncode, wall_seconds=time.monotonic() - started)


def monitor_result(directory):
    journal_path = directory / "hardware.jsonl"
    with journal_path.open(encoding="utf-8") as journal:
        first_line = next(journal, "{}")
        last_line = first_line
        for line in journal:
            last_line = line
    stop = json.loads(last_line)
    if stop.get("event") != "stop" or stop.get("signal"):
        raise RuntimeError(
            f"Native run has no uninterrupted terminal record: {directory}"
        )

    rotations = (
        path for path in directory.glob("hardware.jsonl.*") if path.suffix[1:].isdigit()
    )
    oldest = max(rotations, key=lambda path: int(path.suffix[1:]), default=None)
    first = json.loads(first_line)
    if oldest is not None:
        with oldest.open(encoding="utf-8") as journal:
            first = json.loads(next(journal, "{}"))
    source = "hardware_monitor"
    if first.get("event") == "start":
        started = datetime.fromisoformat(first["time_utc"])
    elif oldest is not None and first.get("event") == "sample":
        # The launcher creates this log exclusively just before starting the monitor.
        name = directory.name.removesuffix("-monitor")
        launch_log = directory.with_name(f"{name}.log")
        birth = int(
            subprocess.check_output(
                ["stat", "--format=%W", "--", launch_log], text=True
            )
        )
        started = datetime.fromtimestamp(birth, UTC)
        if birth <= 0 or started > datetime.fromisoformat(first["time_utc"]):
            raise ValueError(f"Invalid native launch log creation time: {launch_log}")
        source = "launch_log_creation"
    else:
        raise RuntimeError(f"Native run has no verified start record: {directory}")
    stopped = datetime.fromisoformat(stop["time_utc"])
    if stopped < started:
        raise ValueError(f"Native monitor timestamps are out of order: {directory}")
    return dict(
        returncode=stop["returncode"],
        wall_seconds=(stopped - started).total_seconds(),
        wall_clock_source=source,
    )


def missed_selection_at_cap(study, run, transitions):
    if transitions != 100_000_000 or run["returncode"] != 1:
        return False
    stage = study / "phase1/stage00_nominal"
    choices = read_json(stage / "selection-history.json")
    if (
        not choices
        or choices[-1]["step"] != transitions
        or any(c["eligible"] for c in choices)
    ):
        return False
    process_log = study.parent / f"{study.name}-monitor/process.log"
    with process_log.open("rb") as stream:
        stream.seek(max(0, process_log.stat().st_size - 512 * 1024))
        return (
            b"RuntimeError: No independently selected eligible actor" in stream.read()
        )


def arm_result(study, run):
    stage = study / "phase1/stage00_nominal"
    progress = read_json(stage / "training/progress.json")
    gate_path = stage / "gate.json"
    gate = read_json(gate_path) if gate_path.exists() else None
    if gate is not None:
        accepted = gate["accepted"]
        if accepted and run["returncode"] != 0:
            raise RuntimeError(
                f"A passing gate was followed by an execution error: {study}"
            )
        outcome = "passed_gate" if accepted else "failed_final_gate"
    elif missed_selection_at_cap(study, run, progress["transitions"]):
        outcome = "missed_gate_at_cap"
    else:
        raise RuntimeError(
            f"The arm did not reach a verified training outcome: {study}"
        )
    return dict(run, outcome=outcome, transitions=progress["transitions"], gate=gate)


@contextmanager
def gpu_window(pid, output, *, suspend_worker=False, resumed=False):
    controller = psutil.Process(pid) if pid is not None else None
    suspended = []
    pause_started = None
    pause = output / ("pause-window-resume.json" if resumed else "pause-window.json")
    if controller is not None:
        cmd = controller.cmdline()
        if "tools.run_dlo_critic_sweep" not in cmd or "--confirmation" not in cmd:
            raise ValueError(
                "The requested PID is not the insertion critic confirmation launcher"
            )
        if controller.status() == psutil.STATUS_STOPPED:
            raise ValueError("The insertion launcher was already paused")
        pause_started = datetime.now().astimezone()
        controller.suspend()
    try:
        if suspend_worker:
            for worker in controller.children(recursive=True):
                if worker.status() == psutil.STATUS_ZOMBIE:
                    continue
                if worker.status() == psutil.STATUS_STOPPED:
                    raise ValueError(
                        f"Insertion worker {worker.pid} was already paused"
                    )
                worker.suspend()
                suspended.append(worker)
            time.sleep(5)
            if any(worker.status() != psutil.STATUS_STOPPED for worker in suspended):
                raise RuntimeError("The insertion worker did not quiesce")
            memory = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
            if int(memory) < 16 * 1024:
                raise RuntimeError(
                    f"Routing qualification needs 16 GiB free, found {memory} MiB"
                )
            write_json(
                pause,
                dict(
                    started=pause_started.isoformat(),
                    launcher=pid,
                    workers=[worker.pid for worker in suspended],
                    free_gpu_mib=int(memory),
                ),
            )
            yield "0.50"
            return

        while True:
            children = controller.children(recursive=True) if controller else []
            active = []
            for child in children:
                try:
                    if child.status() != psutil.STATUS_ZOMBIE:
                        active.append(child.pid)
                except psutil.NoSuchProcess:
                    continue
            allocations = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).splitlines()
            busy = any(int(x) >= 1024 for x in allocations if x.strip().isdigit())
            if not active and not busy:
                break
            write_json(
                output / "status.json",
                dict(
                    phase="waiting_for_gpu",
                    pid=os.getpid(),
                    insertion_launcher=pid,
                    active_insertion_workers=active,
                ),
            )
            time.sleep(20)
        yield "0.75"
    finally:
        for worker in reversed(suspended):
            if worker.is_running():
                worker.resume()
        if controller is not None and controller.is_running():
            controller.resume()
        if pause_started is not None and suspended:
            record = (
                read_json(pause)
                if pause.is_file()
                else dict(
                    started=pause_started.isoformat(),
                    launcher=pid,
                    workers=[worker.pid for worker in suspended],
                )
            )
            record["resumed"] = datetime.now().astimezone().isoformat()
            write_json(pause, record)


def check_qualification(output, plan, run):
    evidence = read_json(output / "qualification/qualification.json")
    if (
        run["returncode"] != 0
        or evidence["accepted"] is not True
        or evidence["checks"].get("replay_admission") is not True
        or evidence["measurements"]["replay_admission"]["flow_sha256"]
        != plan["flow_sha256"]
    ):
        raise RuntimeError("The physical or flow replay qualification did not pass")


def require_inactive_supervisor(output):
    status_path = output / "status.json"
    if not status_path.is_file():
        return
    pid = read_json(status_path)["pid"]
    try:
        worker = psutil.Process(pid)
        if (
            worker.status() != psutil.STATUS_ZOMBIE
            and "tools.run_otp_flow_comparison" in worker.cmdline()
        ):
            raise RuntimeError("The previous campaign supervisor is still active")
    except psutil.NoSuchProcess:
        pass


def recover_finished_arms(output, arms):
    require_inactive_supervisor(output)
    previous = read_json(output / "status.json")
    if previous["phase"] != "failed":
        raise RuntimeError(
            "Resume requires a failed supervisor with terminal native evidence"
        )

    saved_path = output / "results.json"
    saved = read_json(saved_path) if saved_path.is_file() else []
    if [r["arm"] for r in saved] != arms[: len(saved)]:
        raise ValueError("Stored arm order differs from the comparison")
    results = []
    for arm in arms:
        study = output / arm
        if not study.exists():
            break
        observed = monitor_result(output / f"{arm}-monitor")
        if len(results) < len(saved):
            prior = saved[len(results)]
            if prior["returncode"] != observed["returncode"]:
                raise ValueError(
                    f"Stored return code differs from monitor evidence: {arm}"
                )
            observed = {
                **prior,
                "wall_clock_source": prior.get(
                    "wall_clock_source", "campaign_supervisor"
                ),
            }
        results.append(dict(arm_result(study, observed), arm=arm))
    if not results or len(results) < len(saved):
        raise RuntimeError("The flow arm has no recoverable terminal outcome")
    return results


def execute(workspace, output, pid, *, suspend_worker=False, resume=False):
    plan = read_json(output / "plan.json")
    verify_source(output / "source", plan["source_commit"])
    if digest(output / "artifacts/flow.npz") != plan["flow_sha256"]:
        raise ValueError("The planned flow artifact changed")
    if (
        digest(workspace / "otp-preparation-local/frozen-cases.json")
        != plan["frozen_cases_sha256"]
    ):
        raise ValueError("The planned frozen cases changed")
    state = dict(pid=os.getpid(), insertion_launcher=pid)
    results = []
    if resume:
        check_qualification(
            output, plan, monitor_result(output / "qualification-monitor")
        )
        results = recover_finished_arms(output, plan["arms"])
        write_json(output / "results.json", results)
        if len(results) == len(plan["arms"]):
            write_json(output / "status.json", dict(state, phase="completed"))
            return

    with gpu_window(
        pid, output, suspend_worker=suspend_worker, resumed=resume
    ) as memory_fraction:
        if resume and (output / "pause-window.json").exists():
            memory_fraction = "0.50"
        state["memory_fraction"] = memory_fraction
        if not resume:
            write_json(output / "status.json", dict(state, phase="qualifying"))
            qualification = run_native(
                workspace,
                output,
                plan,
                "qualify",
                "flow",
                memory_fraction=memory_fraction,
            )
            check_qualification(output, plan, qualification)
        for arm in plan["arms"][len(results) :]:
            write_json(output / "status.json", dict(state, phase="training", arm=arm))
            run = run_native(
                workspace, output, plan, "phase1", arm, memory_fraction=memory_fraction
            )
            results.append(dict(arm_result(output / arm, run), arm=arm))
            write_json(output / "results.json", results)
    write_json(output / "status.json", dict(state, phase="completed"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "preview", "run", "resume"))
    parser.add_argument("--workspace", type=Path, default=Path("runs/over-the-peg"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pause-insertion-launcher", type=int)
    parser.add_argument("--suspend-insertion-worker", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.suspend_insertion_worker and args.pause_insertion_launcher is None:
        parser.error("--suspend-insertion-worker requires --pause-insertion-launcher")
    workspace, output = (
        path.expanduser().resolve() for path in (args.workspace, args.output)
    )
    check_output_location(output)
    if not args.execute:
        print(f"DRY RUN {args.phase}: {', '.join(ARMS)} at {output}")
        return
    if args.phase == "prepare":
        output.mkdir(parents=True, exist_ok=True)
        prepare(workspace, output)
    elif args.phase == "preview":
        plan = read_json(output / "plan.json")
        for arm in ARMS:
            run_native(workspace, output, plan, "phase1", arm, dry_run=True)
    else:
        require_inactive_supervisor(output)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        try:
            execute(
                workspace,
                output,
                args.pause_insertion_launcher,
                suspend_worker=args.suspend_insertion_worker,
                resume=args.phase == "resume",
            )
        except Exception as exc:
            write_json(
                output / "status.json",
                dict(pid=os.getpid(), phase="failed", error=repr(exc)),
            )
            raise


if __name__ == "__main__":
    main()
