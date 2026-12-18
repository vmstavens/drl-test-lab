"""Preview the DRLR critic study, or run it after checking its shared inputs."""

import argparse
import json
from pathlib import Path

from learning.publication.matrix import execute_matrix, job_status, plan_matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix",
        type=Path,
        default=Path("configs/research/drlr_critic_ablation.json"),
    )
    parser.add_argument("--run", action="store_true", help="Run the planned jobs")
    args = parser.parse_args(argv)
    jobs = plan_matrix(args.matrix.resolve())
    missing = sorted(
        {item["path"] for job in jobs for item in job["inputs"] if item.get("missing")}
    )
    for job in jobs:
        print(f"{job['id']} {job_status(job)} {json.dumps(job['choices'])}")
    print(f"{len(jobs)} jobs")
    if missing:
        print("Missing required inputs:")
        for path in missing:
            print(f"  {path}")
        if args.run:
            return 2
    return int(not execute_matrix(jobs)) if args.run else 0


if __name__ == "__main__":
    raise SystemExit(main())
