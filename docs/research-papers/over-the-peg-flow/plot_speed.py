"""Audit the three full learner-only screens and show the nominal speed study."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from plot_results import SCREEN_FAILURES, check_panel, load, require, sha256


def audit(campaign, probes, guided):
    frozen = load(campaign / "otp-preparation-local/frozen-cases.json")[0]
    fit = load(guided / "fit.json")
    screen = load(guided / "screen.json")
    require(screen["manifest_sha256"] == sha256(guided / "fit.json"), "Fit changed")
    for record in fit["actors"]:
        path = guided / f"actor-{record['seed']}.flax"
        require(sha256(path) == record["sha256"], "Actor changed")
    require(
        sha256(probes / "actor-bootstrap/actor.flax") == fit["actors"][0]["sha256"],
        "Single policy differs from the first ensemble member",
    )
    paths = [
        campaign / "flow/phase1/stage00_nominal/selection_018000000",
        probes / "bootstrap-held-0.85-stock-selection/stock-0",
        guided / "selection",
    ]
    panels = []
    for path in paths:
        result = check_panel(path, frozen["selection"], SCREEN_FAILURES)
        for row in load(path / "episodes.json"):
            if row["success"]:
                require(
                    row["compiled_success"]
                    and not row["guard_code"]
                    and not row.get("padded_guard_codes")
                    and not row["supervisor_events"]
                    and row["checks"]["task_pass"]
                    and row["checks"]["local_observation_pass"],
                    "Invalid successful route",
                )
        panels.append(result)
    require(
        screen["screen_pass"]
        == (panels[-1]["successes"] >= 95 and panels[-1]["physical"] == 0),
        "Selection decision disagrees with episode records",
    )
    return panels


def plot(panels, output):
    labels = ["Flow DRLR at 18M", "Single actor at 0.85", "Guided ensemble"]
    positions = [2, 1, 0]
    fig, axis = plt.subplots(figsize=(8, 2.85))
    fig.subplots_adjust(left=0.235, right=0.96, top=0.73, bottom=0.19)
    fig.text(
        0.026,
        0.895,
        "Routing outcomes on the same 100 selection resets",
        size=14,
        weight="bold",
        color="#193142",
    )
    counts = [p["successes"] for p in panels]
    guards = [p["physical"] for p in panels]
    other = [100 - s - g for s, g in zip(counts, guards, strict=True)]
    left = [0] * 3
    for name, values, color, text_color in (
        ("Completed", counts, "#006b73", "white"),
        ("Other misses", other, "#dde5eb", "#193142"),
        ("Physical or validity failure", guards, "#b74821", "white"),
    ):
        axis.barh(positions, values, left=left, height=0.62, color=color, label=name)
        for y, start, n in zip(positions, left, values, strict=True):
            if n:
                axis.text(
                    start + n / 2,
                    y,
                    str(n),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8 if n < 6 else 10,
                    weight="bold",
                )
        left = [s + n for s, n in zip(left, values, strict=True)]
    axis.set_yticks(positions, labels)
    axis.set_xlim(0, 100)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e8edf1", linewidth=0.7)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=6, colors="#193142", labelsize=9)
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        handlelength=1.3,
        columnspacing=1.5,
    )
    fig.text(
        0.026,
        0.018,
        "Pass with 95 or more completions and zero physical or validity failures.",
        size=8.5,
        color="#455b6b",
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "probes", "guided", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plot(audit(args.campaign, args.probes, args.guided), args.output)
