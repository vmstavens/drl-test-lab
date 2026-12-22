"""Rebuild the figure from the matched timing and release audits."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "runs"


def main():
    timing = json.loads((RUNS / "otp-early-study/results.json").read_text())
    rows = json.loads((RUNS / "otp-settling/outcomes.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.85), layout="constrained")
    colors = ("#126b79", "#b65125")
    for j, (metric, label) in enumerate(
        [("steps", "Controls"), ("seconds", "Rollout time")]
    ):
        data = timing["native"]["all"][metric]
        x = np.array(data["speed"][1:])
        bounds = np.array(data["ci"][1:])
        y = np.arange(2) + (j - 0.5) * 0.23
        a.errorbar(
            x,
            y,
            xerr=abs(bounds.T - x),
            fmt="o",
            capsize=4,
            color=colors[j],
            label=label,
        )
    a.set_yticks([0, 1], ["Loss only", "Loss + early\nsuccess"])
    a.set(xlim=(0.9, 2.65), ylim=(1.68, -0.5), xlabel="Baseline cost / shortened cost")
    a.axvline(1, color="#777777", linestyle=":")
    a.set_title("A   Matched CPU rollouts", loc="left", weight="bold")
    modes = ["teacher", "guided", "free", "flow18"]
    for j, (rule, label) in enumerate(
        [("open50", "Release history"), ("stable", "With speed check")]
    ):
        for i, mode in enumerate(modes):
            group = [r for r in rows if r["mode"] == mode]
            cuts = [r for r in group if rule in r["cuts"]]
            total = sum(r["steps"] for r in group)
            ratio = total / (total - sum(r["cuts"][rule]["saved"] for r in cuts))
            failures = sum(not r["success"] for r in cuts)
            y = i + (j - 0.5) * 0.34
            b.barh(
                y,
                ratio - 1,
                left=1,
                height=0.28,
                color=colors[j],
                label=label if i == 0 else None,
            )
            b.text(ratio + 0.015, y, f"{failures}/{len(cuts)}", va="center", size=9)
    b.set_yticks(range(4), ["Teacher", "Guided", "Free after open", "Flow at 18M"])
    b.set(
        xlim=(1, 1.7), ylim=(4.35, -0.55), xlabel="Full controls / predicted controls"
    )
    b.set_title("B   Release savings and false successes", loc="left", weight="bold")
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e5e9")
        ax.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
    for ext in ["pdf", "png", "eps"]:
        fig.savefig(HERE / f"figures/termination.{ext}", dpi=200)


if __name__ == "__main__":
    main()
