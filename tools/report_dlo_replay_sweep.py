"""Recheck native DLO gate evidence and report completed replay comparisons."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from learning.publication.io import read_json
from tools.run_dlo_matched_replay import summarize

ACCEPTED = "passed_gate"
CAPPED = "missed_gate_at_cap"
VALID = {ACCEPTED, CAPPED}


def compare(control, candidate, seeds, arms):
    counts = Counter()
    times = []
    for seed in seeds:
        reference = arms[seed, control]
        changed = arms[seed, candidate]
        a, b = reference["outcome"], changed["outcome"]
        if {a, b} - VALID - {"pending"}:
            counts["invalid_or_execution_error"] += 1
        elif "pending" in (a, b):
            counts["pending"] += 1
        elif a == b == ACCEPTED:
            counts["both_passed"] += 1
            old = reference["wall_seconds_to_gate"]
            new = changed["wall_seconds_to_gate"]
            times.append(
                {
                    "seed": seed,
                    "control_seconds": old,
                    "candidate_seconds": new,
                    "candidate_seconds_saved": old - new,
                    "candidate_reduction_percent": 100 * (1 - new / old),
                }
            )
        elif a == ACCEPTED:
            counts["only_control_passed"] += 1
        elif b == ACCEPTED:
            counts["only_candidate_passed"] += 1
        else:
            counts["both_capped"] += 1

    faster = sum(row["candidate_seconds_saved"] > 0 for row in times)
    slower = sum(row["candidate_seconds_saved"] < 0 for row in times)
    non_tied = faster + slower
    probability = (
        min(
            1.0,
            sum(math.comb(non_tied, i) for i in range(min(faster, slower) + 1))
            / 2 ** (non_tied - 1),
        )
        if non_tied
        else None
    )
    return {
        "pair_outcomes": dict(counts),
        "accepted_pairs": times,
        "median_reduction_percent_among_dual_passes": (
            median(row["candidate_reduction_percent"] for row in times)
            if times
            else None
        ),
        "two_sided_sign_test_p_among_dual_passes": probability,
    }


def build_report(directory):
    plan = read_json(directory / "sweep_plan.json")
    if plan["smoke"]:
        raise ValueError("An execution smoke does not measure time to the full gate")
    results_file = directory / "sweep_results.json"
    previously_recorded = read_json(results_file) if results_file.is_file() else []
    recorded = {(row["seed"], row["name"]): row for row in previously_recorded}
    planned_keys = {(arm["seed"], arm["name"]) for arm in plan["arms"]}
    if len(planned_keys) != len(plan["arms"]):
        raise ValueError("The manifest contains duplicate arms")
    if len(recorded) != len(previously_recorded) or recorded.keys() - planned_keys:
        raise ValueError("The results contain duplicate or unplanned arms")

    arms = {}
    for arm in plan["arms"]:
        identity = (arm["seed"], arm["name"])
        row = recorded.get(identity)
        if row is None:
            arms[identity] = {
                "seed": identity[0],
                "name": identity[1],
                "outcome": "pending",
            }
            continue
        directory_for_arm = directory / arm["name"] / f"seed_{arm['seed']}"
        result = summarize(
            arm,
            directory_for_arm,
            row["returncode"],
            row["job_wall_seconds"],
            plan["profile"]["promotion_threshold"],
        )
        for field in ("outcome", "trained_transitions", "wall_seconds_to_gate"):
            if result.get(field) != row.get(field):
                raise ValueError(f"Native evidence changed for {identity} in {field}")
        gate = result.get("final_evaluation", {})
        if result["outcome"] == ACCEPTED:
            minimum = math.ceil(
                plan["profile"]["promotion_threshold"] * gate["episodes"]
            )
            seconds = result["wall_seconds_to_gate"]
            if not (
                minimum <= gate["successes"] <= gate["episodes"]
                and math.isfinite(seconds)
                and 0 < seconds <= result["job_wall_seconds"]
            ):
                raise ValueError(f"Invalid acceptance counts or time for {identity}")
        arms[identity] = {
            key: result.get(key)
            for key in (
                "seed",
                "name",
                "outcome",
                "trained_transitions",
                "wall_seconds_to_gate",
                "job_wall_seconds",
            )
        }
        arms[identity]["evaluation_episodes"] = gate.get("episodes")
        arms[identity]["evaluation_successes"] = gate.get("successes")

    control, *variants = [arm["name"] for arm in plan["profile"]["arms"]]
    seeds = sorted({seed for seed, _ in arms})
    return {
        "control": control,
        "planned_arms": len(plan["arms"]),
        "recorded_arms": len(recorded),
        "arms": list(arms.values()),
        "paired_comparisons": {
            name: compare(control, name, seeds, arms) for name in variants
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        result = build_report(args.directory.resolve())
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
