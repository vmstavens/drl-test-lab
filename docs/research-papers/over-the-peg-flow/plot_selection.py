"""Reconstruct the archived and replay timing comparison from local evidence."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from audit_selection import HERE, ROOT, measure


def compare(stage, replay, period):
    records = measure(stage, period)
    old, new, complete = [], [], []
    for r in records:
        step = r["step"]
        folder = stage / f"selection_{step:09d}"
        checkpoint = stage / "training" / f"actor_{step:09d}.flax"
        trial = replay / str(step // 1_000_000)
        timing = json.loads((trial / "timing.json").read_text())
        panel = json.loads((folder / "episodes.json").read_text())
        if timing["rows"] == 100:
            rows = json.loads((trial / "episodes.json").read_text())
            if [x["case"]["family"] for x in rows] != [
                x["case"]["family"] for x in panel
            ]:
                raise ValueError("Selection families changed")
        else:
            info = json.loads((trial / "rejection.json").read_text())
            rows = info["witnesses"]
            families = {r["case"]["family"] for r in rows}
            if (
                info["complete"]
                or len(rows) != len(families)
                or not families <= {x["case"]["family"] for x in panel}
            ):
                raise ValueError("Invalid partial screen")
        if not (
            any(x["failure_category"] == "physics_failure" for x in rows)
            or sum(not x["success"] for x in rows) >= 6
        ):
            raise ValueError("Rejection lacks decisive evidence")
        if len(rows) != timing["rows"] or timing["seconds"] <= 0:
            raise ValueError("Invalid replay timing")
        seconds = (folder / "summary.json").stat().st_mtime - checkpoint.stat().st_mtime
        if seconds <= 0:
            raise ValueError("Need original archive timestamps")
        old.append(seconds)
        new.append(timing["seconds"])
        complete.append(len(rows) == 100)
    return np.array(old), np.array(new), np.array(complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        type=Path,
        default=ROOT / "runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal",
    )
    parser.add_argument(
        "--replay", type=Path, default=ROOT / "runs/otp-screen-study/trial"
    )
    args = parser.parse_args()
    period = json.loads(
        (ROOT / "configs/research/over_the_peg_nominal_sweep.json").read_text()
    )["full_screen_every"]
    old, new, complete = compare(args.stage, args.replay, period)
    x = np.arange(1, len(old) + 1)
    audit = x % period == 0
    schedule = np.where(audit, old, new)
    print("seconds", old.sum(), new.sum(), schedule.sum())
    print("partial", sum(~complete), "median seconds", np.median(new[~complete]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.7), layout="constrained")
    a.plot(x, old / 60, color="#525b68", label="Archived full screen")
    for mask, color, label in [
        (~complete, "#146d77", "Early rejection"),
        (complete, "#bf562a", "Full replay"),
    ]:
        a.scatter(x[mask], new[mask] / 60, color=color, label=label, s=23, zorder=3)
    a.set(ylabel="Minutes per screen", ylim=(-0.45, 12))
    a.set_title("A   Measured screen costs", loc="left", weight="bold")
    a.legend(loc="center right", frameon=False, fontsize=8)
    for y, color, label in [
        (old, "#525b68", "Exhaustive archive"),
        (schedule, "#146d77", "With scheduled audits"),
    ]:
        b.step(x, y.cumsum() / 60, where="post", color=color, label=label, linewidth=2)
        b.text(
            x[-1] + 0.3,
            y.sum() / 60,
            f"{y.sum() / 60:.0f} min",
            va="center",
            color=color,
        )
    b.scatter(
        x[audit],
        schedule.cumsum()[audit] / 60,
        color="#bf562a",
        label="Audit",
        s=26,
        zorder=3,
    )
    b.set(ylabel="Cumulative minutes", xlim=(0.5, 21.5), ylim=(0, 205))
    b.set_title("B   Projected audit schedule", loc="left", weight="bold")
    b.legend(loc="upper left", frameon=False, fontsize=8)
    for ax in (a, b):
        ax.set_xticks([1, 3, 5, 8, 10, 12, 15, 18])
        ax.set_xlabel("Training transitions (millions)")
        ax.grid(axis="y", color="#e1e5e9")
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    for ext in ["pdf", "png", "eps"]:
        fig.savefig(HERE / f"figures/selection-cost.{ext}", dpi=200)


if __name__ == "__main__":
    main()
