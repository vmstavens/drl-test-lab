"""Probe U-clip press order with physical scripted controllers, without training."""

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/research/multi_agent_uclip.json"


def collect(job):
    from learning.collection.fast_primitive_teacher import (
        FastPrimitiveTeacher,
        firm_simulation,
    )
    from learning.collection.primitive_scripted import collect_case

    case, output, index, order, slack = job
    config = dict(with_wrist=True, teacher=dict(slack_x=slack, clip_press_order=order))
    result = collect_case(
        (case, config, output, index),
        sim_factory=firm_simulation,
        teacher_factory=FastPrimitiveTeacher,
    )
    return dict(result, order=order)


def run(profile, output, workers):
    from envs.routing_workcell.primitive_benchmark import make_cases

    pilot = profile["pilot"]
    cases = make_cases("clip", pilot["split"], pilot["families"], pilot["seed"])
    jobs = []
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(json.dumps(profile, indent=2))
    (output / "cases.json").write_text(json.dumps(cases, indent=2))
    for order in pilot["orders"]:
        (output / order).mkdir()
    for i, case in enumerate(cases):
        for order in pilot["orders"]:
            jobs.append((case, str(output / order), i, order, pilot["slack_x_m"]))
    with (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
        (output / "episodes.jsonl").open("x") as stream,
    ):
        for result in pool.map(collect, jobs):
            print(json.dumps(result), file=stream, flush=True)
            print(
                result["case"]["family"], result["order"], result["success"], flush=True
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "runs/over-the-peg/source"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "runs/uclip-press-order")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    profile = json.loads(PROFILE.read_text())
    source, output = args.source.resolve(), args.output.resolve()
    if not args.execute:
        print("DRY RUN", source, output, profile["pilot"])
        return
    if output.exists():
        parser.error("Use a fresh output directory")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    )
    if commit.strip() != profile["source_commit"] or subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=source
    ):
        parser.error("Use a clean pinned routing checkout")
    python = source / ".venv/bin/python"
    if (
        Path(sys.prefix).resolve() != python.parent.parent.resolve()
        or Path.cwd() != source
    ):
        env = dict(
            os.environ,
            PYTHONPATH=str(source),
            JAX_PLATFORMS="cpu",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        subprocess.run(
            [
                str(python),
                str(Path(__file__).resolve()),
                "--execute",
                "--source",
                str(source),
                "--output",
                str(output),
                "--workers",
                str(args.workers),
            ],
            cwd=source,
            env=env,
            check=True,
        )
        return
    run(profile, output, args.workers)


if __name__ == "__main__":
    main()
