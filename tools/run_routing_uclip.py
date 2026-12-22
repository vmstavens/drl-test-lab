"""Launch the bundled U-clip experiments from a pinned routing checkout."""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

SOURCE_COMMIT = "88b04fd34c7c997727b6da329fab24d549040557"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("qualify", "study"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    head = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != SOURCE_COMMIT:
        parser.error(f"expected routing source {SOURCE_COMMIT}, found {head}")
    python = source / ".venv/bin/python"
    if not python.is_file():
        parser.error(f"create the locked routing environment first: {python}")
    if output.exists():
        parser.error(f"use a fresh output directory: {output}")
    if args.mode == "qualify":
        command = [
            str(python),
            "-m",
            "workflows.collect_primitive_scripted",
            "primitive=clip",
            "split=qualification",
            "count=100",
            "seed=2200",
            "with_wrist=true",
            f"workers={args.workers}",
            f"hydra.run.dir={output}",
        ]
    else:
        command = [
            str(python),
            "-m",
            "workflows.primitive_firm_progress",
            f"study_root={output}",
            f"workers={args.workers}",
            f"gpu_lock={output.parent}/.routing-gpu.lock",
            f"hydra.run.dir={output}/pipeline",
        ]
        print("Study runs U-clip first, then loop threading; it trains a fresh DP.")
        if args.execute and len(os.sched_getaffinity(0)) > 8:
            parser.error("study requires affinity of at most 8 CPUs; use taskset")
    command.append(f"runtime.dry_run={'false' if args.execute else 'true'}")
    print("Working directory:", source, flush=True)
    print("Command:", shlex.join(command), flush=True)
    if not args.execute:
        print("Preview only. Add --execute to run.")
        return
    subprocess.run(command, cwd=source, check=True)


if __name__ == "__main__":
    main()
