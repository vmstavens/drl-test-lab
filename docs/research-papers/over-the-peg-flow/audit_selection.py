"""Replay the nominal rejection rule on completed exhaustive selection records."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def decision(rows, *, audit=False):
    """Return vector controls required and the evidence for stopping."""
    if len(rows) != 100 or len({r["case"]["family"] for r in rows}) != 100:
        raise ValueError("Expected 100 distinct learner selection cases")
    horizon = max(row["steps"] for row in rows)
    limits = [(horizon, "full")]
    if not audit:
        guards = [
            row["steps"]
            for row in rows
            if row["guard_code"]
            and row["failure_category"] == "physics_failure"
            and not row["success"]
        ]
        if guards:
            limits.append((min(guards), "guard"))
        failures = sorted(r["steps"] for r in rows if not r["success"])
        if len(failures) >= 6:
            limits.append((failures[5], "six failures"))
    return min(limits, key=lambda x: x[0])


def measure(stage, period):
    result = []
    history = json.loads((stage / "selection-history.json").read_text())
    for i, record in enumerate(history, 1):
        step = record["step"]
        actor = stage / "training" / f"actor_{step:09d}.flax"
        if hashlib.sha256(actor.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Changed actor")
        folder = stage / f"selection_{step:09d}"
        rows = json.loads((folder / "episodes.json").read_text())
        full, _ = decision(rows, audit=True)
        minimal, reason = decision(rows)
        scheduled, _ = decision(rows, audit=i % period == 0)
        if minimal < full and (record["eligible"] or record["screen_pass"]):
            raise ValueError("Early decision contradicts exhaustive gate")
        if record["successes"] != sum(r["success"] for r in rows):
            raise ValueError("Selection log disagrees with episode results")
        result.append(
            dict(
                step=step,
                full=full,
                earliest=minimal,
                scheduled=scheduled,
                reason=reason,
                successes=record["successes"],
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        type=Path,
        default=ROOT / "runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal",
    )
    args = parser.parse_args()
    profile = json.loads(
        (ROOT / "configs/research/over_the_peg_nominal_sweep.json").read_text()
    )
    records = measure(args.stage, profile["full_screen_every"])
    if not records:
        raise ValueError("No exhaustive screens")
    totals = {
        key: sum(r[key] for r in records) for key in ("full", "earliest", "scheduled")
    }
    print(json.dumps(dict(records=records, totals=totals), indent=2))


if __name__ == "__main__":
    main()
