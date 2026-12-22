"""Fit and independently screen a supervised nominal Over-the-Peg policy."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/research/over_the_peg_distillation.json"
WORKER = ROOT / "learning/sweeps/otp_distillation.py"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "pilot", "screen", "run"))
    parser.add_argument(
        "--campaign", type=Path, default=Path("runs/over-the-peg-flow-20261221")
    )
    parser.add_argument("--output", type=Path, default=Path("runs/otp-distillation"))
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    source = args.campaign.resolve() / "source"
    phases = ("fit", "screen") if args.phase == "run" else (args.phase,)
    for phase in phases:
        platform = "cpu" if phase == "fit" else "cuda"
        command = [
            ".venv/bin/python",
            "-u",
            str(WORKER),
            phase,
            str(args.output.resolve()),
            str(args.profile.resolve()),
        ]
        print(
            json.dumps(
                dict(
                    cwd=str(source),
                    platform=platform,
                    command=command,
                    execute=args.execute,
                )
            ),
            flush=True,
        )
        if args.execute:
            subprocess.run(
                command,
                cwd=source,
                check=True,
                env=dict(
                    os.environ,
                    PYTHONPATH=str(source),
                    JAX_PLATFORMS=platform,
                    XLA_PYTHON_CLIENT_PREALLOCATE="false",
                    MUJOCO_GL="egl",
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                ),
            )


if __name__ == "__main__":
    main()
