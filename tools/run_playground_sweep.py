"""Plan or run the gated six-task PPO/SuperMimic sweep."""

import argparse
import json
import os
from pathlib import Path

from learning.sweeps.runner import execute, plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/research/playground_difficulty_sweep.json"),
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    # Planning/config inspection must not reserve CUDA memory in the supervisor.
    os.environ["JAX_PLATFORMS"] = "cpu"
    project = Path(__file__).resolve().parents[1]
    spec = json.loads(args.config.read_text())
    if args.output_root:
        spec["output_root"] = str(args.output_root)
    jobs = list(plan(spec))
    from learning.sweeps.schedule import training_schedule
    from learning.sweeps.training import recipe

    for task in spec["tasks"]:
        ppo, model = recipe(spec, task)
        schedule = training_schedule(ppo, model, task)
        print(
            f"BUDGET {task['name']}: requested={task['transitions']:,}; "
            f"effective={schedule['effective_transitions']:,}; "
            f"validation every {schedule['evaluation_interval']:,} real transitions"
        )
    for job in jobs:
        print(f"{'PLAN' if args.run else 'DRY RUN'} {job['id']}")
    unattended = spec.get("campaign", {}).get("mode") == "unattended"
    print(
        f"{len(jobs)} jobs including pilots; "
        + (
            "unattended: all pilots first, then seeds in rounds; "
            "independent failures continue."
            if unattended
            else "each task requires passing pilots before main seeds."
        )
    )
    if spec.get("campaign", {}).get("require_paired_pilot_success", False):
        print(
            "GATE: both methods must pass a task's pilot before either main arm runs."
        )
    if args.run:
        # Asset discovery must not reserve CUDA memory in the supervisor.
        os.environ["JAX_PLATFORMS"] = "cpu"
        from tools.fetch_research_assets import ensure_assets

        robots = []
        if any(task["name"].startswith("Leap") for task in spec["tasks"]):
            robots.append("leap_hand")
        if any(task["name"].startswith("Go1") for task in spec["tasks"]):
            robots.append("unitree_go1")
        if robots:
            ensure_assets(project / spec["assets"], tuple(robots))
        root = execute(spec, project, retry_failed=args.retry_failed)
        status = json.loads((root / "status.json").read_text())["status"]
        print(f"Sweep status: {status}; results: {root}")


if __name__ == "__main__":
    main()
