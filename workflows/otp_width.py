"""Qualify or train a wider nominal peg learner in its own source copy."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from learning.publication.io import digest, read_json, write_json
from tools.run_otp_flow_comparison import DEFAULT_OUTPUT, ROOT, native_command
from workflows.over_the_peg import verify_source

PATCH = ROOT / "configs/research/native_over_the_peg_width.patch"


def prepare(campaign, output, plan, width):
    verify_source(campaign / "source", plan["source_commit"])
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    subprocess.run(
        ["git", "clone", "--quiet", str(campaign / "source"), str(source)], check=True
    )
    for name in (
        "otp-compliant-tcp",
        "otp-preparation-local",
        "artifacts",
        "source/.venv",
    ):
        (output / name).symlink_to(
            (campaign / name).resolve(), target_is_directory=True
        )
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(PATCH)], cwd=source, check=True
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=DRL Test Lab",
            "-c",
            "user.email=research@localhost",
            "commit",
            "-am",
            "Isolate wider peg learner batches and qualify their physics",
        ],
        cwd=source,
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    )
    write_json(
        output / "width.json",
        dict(
            worlds=width,
            commit=commit.strip(),
            patch=digest(PATCH),
            campaign=digest(campaign / "plan.json"),
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "qualify", "train"))
    parser.add_argument("--worlds", type=int, required=True, choices=(256, 512))
    parser.add_argument("--campaign", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    campaign = args.campaign.resolve()
    output = (args.output or Path(f"runs/otp-wide-{args.worlds}")).resolve()
    print(
        json.dumps(
            dict(
                output=str(output),
                campaign=str(campaign),
                learner_worlds=args.worlds,
                evaluation_worlds=128,
                phase=args.phase,
                execute=args.execute,
            )
        ),
        flush=True,
    )
    if not args.execute:
        return
    plan = read_json(campaign / "plan.json")
    if args.phase == "prepare":
        prepare(campaign, output, plan, args.worlds)
        return
    record = read_json(output / "width.json")
    if (
        record["worlds"] != args.worlds
        or record["patch"] != digest(PATCH)
        or record["campaign"] != digest(campaign / "plan.json")
        or digest(output / "otp-preparation-local/frozen-cases.json")
        != plan["frozen_cases_sha256"]
    ):
        raise ValueError("Prepared learner width, patch or campaign changed")
    source = output / "source"
    verify_source(source, record["commit"])
    phase = "qualify" if args.phase == "qualify" else "phase1"
    study, command = native_command(campaign, output, plan, phase, "flow")
    if study.exists():
        raise FileExistsError(f"Preserve {study} and use a fresh output")
    command.append(f"+runtime.learner_worlds={args.worlds}")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cuda",
        MUJOCO_GL="egl",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_PYTHON_CLIENT_MEM_FRACTION="0.55",
    )
    env.pop("PYTHONPATH", None)
    subprocess.run(command, cwd=source, env=env, check=True)


if __name__ == "__main__":
    main()
