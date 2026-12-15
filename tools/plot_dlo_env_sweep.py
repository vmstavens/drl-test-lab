"""Plot mean and sample standard deviation of learner success across sweep seeds."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_plans(plans):
    first = plans[0]
    arms = set()
    caps = {}
    for plan in plans:
        for key in (
            "checkpoint_sha256",
            "bootstrap_replay",
            "evaluation_interval",
            "warmup_target_transitions",
        ):
            if plan[key] != first[key]:
                raise ValueError(f"Sweep plans differ in {key}")
        for arm in plan["arms"]:
            count, seed, cap = arm["num_envs"], arm["seed"], arm["transition_cap"]
            if (count, seed) in arms:
                raise ValueError(f"Repeated environment count and seed {(count, seed)}")
            arms.add((count, seed))
            if caps.setdefault(count, cap) != cap:
                raise ValueError(f"Sweep plans differ in the {count}-environment cap")


def summarize(sweeps):
    plans = [read_json(root / "sweep_plan.json") for root in sweeps]
    validate_plans(plans)
    interval = plans[0]["evaluation_interval"]
    groups = defaultdict(list)
    protocol = None
    for root, plan in zip(sweeps, plans, strict=True):
        path = root / "sweep_results.json"
        results = {
            (row["num_envs"], row["seed"]): row
            for row in (read_json(path) if path.is_file() else [])
        }
        for arm in plan["arms"]:
            count, seed = arm["num_envs"], arm["seed"]
            result = results.get((count, seed), {})
            outcome = result.get("outcome", "pending")
            progress = {}
            if outcome in {"passed_gate", "missed_gate_at_cap"}:
                stage = read_json(Path(result["stage_summary"]))
                if (
                    stage["seed"] != seed
                    or stage["training_budget"]["num_envs"] != count
                ):
                    raise ValueError(
                        f"Stage summary has the wrong width or seed: {root}"
                    )
                gate = stage["evaluation_gate"]
                if gate["accepted"] != (outcome == "passed_gate"):
                    raise ValueError(
                        f"Gate result differs from the sweep result: {root}"
                    )
                settings = tuple(
                    gate[key]
                    for key in (
                        "interval_transitions",
                        "minimum_transitions",
                        "progress_episodes",
                        "progress_seed_start",
                        "episodes",
                        "seed_start",
                        "success_threshold",
                    )
                )
                if protocol is None:
                    protocol = settings
                if settings != protocol or settings[:2] != (interval, interval):
                    raise ValueError("Learner evaluation protocols differ between runs")
                for entry in gate["history"]:
                    if entry.get("phase") not in {"progress", "promotion"}:
                        continue
                    screen = (
                        entry["progress_evaluation"]
                        if entry["phase"] == "promotion"
                        else entry
                    )
                    step = entry["transition_step"]
                    milestone = step // interval * interval
                    score = float(screen["success_rate"])
                    if (
                        screen["episodes"] != gate["progress_episodes"]
                        or screen["evaluation_policy"] != "learner_only"
                        or not 0 <= score <= 1
                        or not interval <= milestone <= arm["transition_cap"]
                        or milestone in progress
                    ):
                        raise ValueError(
                            f"Invalid progress curve for {count} envs, seed {seed}"
                        )
                    progress[milestone] = {"transitions": step, "success_rate": score}
                if not progress or list(progress) != list(
                    range(interval, max(progress) + 1, interval)
                ):
                    raise ValueError(
                        f"Missing progress evaluations for {count} envs, seed {seed}"
                    )
            groups[count].append(
                {
                    "seed": seed,
                    "outcome": outcome,
                    "transition_cap": arm["transition_cap"],
                    "progress": progress,
                }
            )

    widths = []
    for count, runs in sorted(groups.items(), reverse=True):
        points = []
        cap = runs[0]["transition_cap"]
        for milestone in range(interval, cap + 1, interval):
            scores = []
            frozen = 0
            for run in runs:
                progress = run["progress"]
                if milestone in progress:
                    scores.append(progress[milestone]["success_rate"])
                elif run["outcome"] == "passed_gate" and milestone > max(progress):
                    # The accepted learner is the policy returned for larger budgets.
                    scores.append(progress[max(progress)]["success_rate"])
                    frozen += 1
            points.append(
                {
                    "target_transitions": milestone,
                    "n": len(scores),
                    "mean": mean(scores) if scores else None,
                    "sample_std": stdev(scores) if len(scores) >= 2 else None,
                    "frozen": frozen,
                }
            )
        widths.append({"num_envs": count, "runs": runs, "points": points})
    return {"sweeps": [str(path) for path in sweeps], "widths": widths}


def render(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    widths = report["widths"]
    columns = min(4, len(widths))
    rows = (len(widths) + columns - 1) // columns
    fig, grid = plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=(3.4 * columns, 2.65 * rows + 0.7),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, width in zip(grid.flat, widths, strict=False):
        points, runs = width["points"], width["runs"]
        completed = sum(bool(run["progress"]) for run in runs)
        errors = sum(
            run["outcome"] in {"execution_error", "invalid_summary"} for run in runs
        )
        ax.set_title(f"{width['num_envs']:,} envs · {completed}/{len(runs)} complete")
        x = [point["target_transitions"] / 1e6 for point in points]
        y = [
            100 * point["mean"] if point["mean"] is not None else float("nan")
            for point in points
        ]
        if completed:
            ax.plot(x, y, color="#216867", marker="o", markersize=3)
            lower, upper = [], []
            for average, point in zip(y, points, strict=True):
                sd = point["sample_std"]
                lower.append(
                    max(0, average - 100 * sd) if sd is not None else float("nan")
                )
                upper.append(
                    min(100, average + 100 * sd) if sd is not None else float("nan")
                )
            ax.fill_between(x, lower, upper, color="#216867", alpha=0.2)
        if errors or not completed:
            label = f"{errors} failed" if errors else "Awaiting completed seeds"
            ax.text(0.5, 0.15, label, ha="center", transform=ax.transAxes, fontsize=9)
        ax.set(xlim=(0, 1.03 * x[-1]), ylim=(-2, 102), yticks=(0, 25, 50, 75, 100))
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(alpha=0.2)
    for ax in list(grid.flat)[len(widths) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Nominal insertion learner success · mean ± sample standard deviation\n"
        "Accepted policies are held for larger budgets"
    )
    fig.supxlabel("Scheduled training transitions (millions)")
    fig.supylabel("Learner-only success (%)")
    output.mkdir(parents=True, exist_ok=True)
    name = "learner_success_mean_std"
    fig.savefig(output / f"{name}.png", dpi=180)
    plt.close(fig)
    (output / f"{name}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweeps", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    render(summarize(args.sweeps), args.output)


if __name__ == "__main__":
    main()
