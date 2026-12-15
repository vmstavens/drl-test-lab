"""Reproduce the figures for the eight-pair report snapshot."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs/supersample"
OUTPUT = HERE / "figures"
SEEDS = range(4, 12)
TEAL = "#006D6F"
BLUE = "#425B7B"
ORANGE = "#B44D26"
INK = "#152333"


def load(name, file="sweep_results.json"):
    return json.loads((RUNS / name / file).read_text(encoding="utf-8"))


def save(figure, name):
    figure.savefig(OUTPUT / f"{name}.png", dpi=360, facecolor="white")
    plt.close(figure)


def timing_by_seed(rows, variant):
    return {
        row["seed"]: row["wall_seconds_to_sustained_success"]
        for row in rows
        if row["variant"] == variant
    }


def plot_update_schedule():
    rows = {
        row["variant"]: row
        for row in load("reacher-hard-fifo-profile", "profile_results.json")
    }
    variants = ["u16-b512", "u32-b512", "u16-b512-low-utd"]
    seconds = [rows[variant]["measured_seconds"] for variant in variants]
    figure, axis = plt.subplots(figsize=(3.45, 1.65))
    figure.subplots_adjust(left=0.27, bottom=0.29, right=0.97, top=0.99)
    axis.barh(range(3), seconds, height=0.52, color=[BLUE, BLUE, TEAL])
    axis.set_yticks(range(3), ["1,024 × 16", "2,048 × 32", "2,048 × 16"])
    axis.invert_yaxis()
    axis.set_xlim(0, 62)
    axis.set_xticks(range(0, 61, 10))
    axis.set_xlabel("Fused training time (s)")
    for row, value in enumerate(seconds):
        axis.text(value + 1.1, row, f"{value:.1f}", va="center", color=INK)
    save(figure, "update-schedule")


def plot_replay_admission():
    mild = load("reacher-hard-supersample-250k")
    half = load("reacher-hard-supersample-half-flow")
    comparisons = (
        (mild, "u16-b512-flow", "u16-b512-random", "Flow vs. random"),
        (half, "u16-b512-low-utd-half-flow", "u16-b512-low-utd", "Half-flow vs. FIFO"),
    )
    figure, axes = plt.subplots(2, 1, figsize=(3.45, 2.45), sharex=True)
    figure.subplots_adjust(left=0.18, right=0.97, top=0.87, bottom=0.20, hspace=0.6)
    for axis, (rows, treatment, control, label) in zip(axes, comparisons, strict=True):
        times = timing_by_seed(rows, treatment)
        reference = timing_by_seed(rows, control)
        delta = [times[seed] - reference[seed] for seed in range(4, 7)]
        axis.axvline(0, color=INK, linewidth=0.6, zorder=2)
        axis.barh(
            range(3),
            delta,
            height=0.57,
            color=[ORANGE if value > 0 else TEAL for value in delta],
        )
        axis.set_yticks(range(3), ["Seed 4", "Seed 5", "Seed 6"])
        axis.invert_yaxis()
        axis.set_title(label, loc="left", fontsize=8.5, fontweight="bold", pad=5)
        axis.set_xlim(-49, 42)
        axis.set_xticks([-40, -20, 0, 20, 40])
    axes[-1].set_xlabel("Flow minus control time (s) · lower favors flow")
    save(figure, "replay-admission")


def plot_precision():
    rows = load("reacher-hard-precision-campaign")
    full = timing_by_seed(rows, "fp32")
    mixed = timing_by_seed(rows, "bf16")
    gains = [full[seed] - mixed[seed] for seed in SEEDS]
    figure, axis = plt.subplots(figsize=(3.45, 2.45))
    figure.subplots_adjust(left=0.18, right=0.98, top=0.94, bottom=0.21)
    axis.axvline(0, color=INK, linewidth=0.6, zorder=2)
    axis.axhline(2.5, color="#AAB6C2", linewidth=0.55, linestyle="--")
    axis.barh(
        range(len(gains)),
        gains,
        height=0.55,
        color=[TEAL if value > 0 else ORANGE for value in gains],
    )
    axis.set_yticks(range(len(gains)), [f"Seed {seed}" for seed in SEEDS])
    axis.invert_yaxis()
    axis.set_xlim(-20, 52)
    axis.set_xticks([-20, 0, 20, 40])
    axis.set_xlabel("FP32 minus BF16 time (s) · higher favors BF16")
    axis.legend(
        handles=[
            Patch(facecolor=TEAL, label="BF16 faster"),
            Patch(facecolor=ORANGE, label="FP32 faster"),
        ],
        loc="lower right",
        frameon=False,
        fontsize=6.5,
    )
    save(figure, "target-precision")


def main():
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.left": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.color": "#DEE5EA",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "text.color": INK,
        }
    )
    plot_update_schedule()
    plot_replay_admission()
    plot_precision()


if __name__ == "__main__":
    main()
