"""Import and run the pinned Over-the-Peg benchmark in an isolated workspace."""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from learning.publication.io import digest, read_json
from tools.run_drlr_baseline import check_output_location

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/research/over_the_peg.json"
BUNDLE = "otp-routing-source.bundle"
INPUTS = "otp-inputs.tar.gz"
HANDOFF_SCRIPTS = ("relocate_peg_inputs.py", "run_peg.sh", "monitor_hardware.py")
CPU_TESTS = (
    "tests/test_routing_baseline.py",
    "tests/test_otp_pending_selection_recovery.py",
    "tests/test_otp_isolated_validation.py",
    "tests/test_compiled_peg_rma.py",
)


def verify_files(directory, hashes, names):
    for name in names:
        path = directory / name
        allowed = hashes[name] if isinstance(hashes[name], list) else [hashes[name]]
        if not path.is_file() or digest(path) not in allowed:
            raise ValueError(f"Missing or mismatched Over-the-Peg file: {path}")


def verify_source(source, commit):
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip()
    if head != commit:
        raise ValueError(f"Expected Over-the-Peg source {commit}, found {head}")
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=source
    )
    if changes:
        raise ValueError(f"Tracked Over-the-Peg source files have changed in {source}")


def prepare(workspace, transfer, profile):
    verify_files(transfer, profile["sha256"], (BUNDLE, INPUTS, *HANDOFF_SCRIPTS))
    workspace.mkdir(parents=True, exist_ok=False)
    source = workspace / "source"
    try:
        handoff = workspace / "handoff"
        handoff.mkdir()
        for name in HANDOFF_SCRIPTS:
            shutil.copyfile(transfer / name, handoff / name)
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--single-branch",
                "--branch",
                profile["source_branch"],
                str(transfer / BUNDLE),
                str(source),
            ],
            check=True,
        )
        verify_source(source, profile["source_commit"])
        with tarfile.open(transfer / INPUTS, "r:gz") as archive:
            archive.extractall(workspace, filter="data")
        subprocess.run(
            [sys.executable, handoff / "relocate_peg_inputs.py"], cwd=source, check=True
        )
    except (Exception, KeyboardInterrupt):
        shutil.rmtree(workspace)
        raise


def run_phase(workspace, phase, profile, *, execute):
    source = workspace / "source"
    handoff = workspace / "handoff"
    python = source / ".venv/bin/python"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    if phase == "check":
        env["JAX_PLATFORMS"] = "cpu"
        command = [str(python), "-m", "pytest", "-q", *CPU_TESTS]
    else:
        command = ["bash", str(handoff / "run_peg.sh"), phase]
        if execute:
            command.append("--execute")

    if not execute:
        print(f"DRY RUN in {source}\n{shlex.join(command)}")
        return

    if not (workspace / "otp-preparation-local/relocation-provenance.json").is_file():
        raise ValueError("Import the handoff first with prepare --execute")
    verify_source(source, profile["source_commit"])
    if not python.is_file():
        raise ValueError(
            f"Set up the locked Python environment in {source} with uv sync"
        )
    if phase != "check":
        verify_files(handoff, profile["sha256"], ("run_peg.sh", "monitor_hardware.py"))
    subprocess.run(command, cwd=source, env=env, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "check", "qualify", "train"))
    parser.add_argument(
        "--transfer", type=Path, default=ROOT / "artifacts/over-the-peg"
    )
    parser.add_argument("--workspace", type=Path, default=ROOT / "runs/over-the-peg")
    parser.add_argument("--execute", action="store_true", help="Run the selected phase")
    args = parser.parse_args(argv)
    workspace = args.workspace.expanduser().resolve()
    profile = read_json(PROFILE)
    try:
        if args.phase == "prepare":
            transfer = args.transfer.expanduser().resolve()
            if not args.execute:
                print(f"DRY RUN: import {profile['source_commit']} from {transfer}")
                print(f"Workspace: {workspace}")
                return
            check_output_location(workspace)
            prepare(workspace, transfer, profile)
            print(
                f"Prepared {workspace}. Set up dependencies in {workspace / 'source'}."
            )
        else:
            run_phase(workspace, args.phase, profile, execute=args.execute)
    except (
        OSError,
        ValueError,
        tarfile.TarError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"Over-the-Peg: {exc}\n")


if __name__ == "__main__":
    main()
