"""Plot verified SuperMimic pilot results for the DLO manuscript."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ARMS = {
    "native": ("Native", "#006b73", "o", "-"),
    "q_only": ("Critic-only", "#98501c", "s", "--"),
    "imagined": ("Imagined", "#5c4c98", "D", "-."),
}
SEEDS = {76: ("#006b73", "o"), 77: ("#5c4c98", "s")}


def plot_acceptance(ax, runs):
    for seed, (color, marker) in SEEDS.items():
        minutes = [
            (runs.get((seed, mode), {}).get("wall_seconds_to_gate") or float("nan"))
            / 60
            for mode in ARMS
        ]
        ax.plot(range(len(ARMS)), minutes, color=color, lw=1.1)
        for i, mode in enumerate(ARMS):
            run = runs.get((seed, mode))
            if run is None or run["outcome"] != "passed_gate":
                continue
            unexposed = mode == "imagined" and run["research"]["actor_updates"] == 0
            ax.plot(
                i,
                minutes[i],
                marker=marker,
                ms=5.5,
                color=color,
                markerfacecolor="white" if unexposed else color,
            )
    ax.set(title="(a) Independent acceptance", ylabel="Wall time to gate (min)")
    ax.set_xticks(range(len(ARMS)), [style[0] for style in ARMS.values()])
    ax.set_xlim(-0.2, len(ARMS) - 0.8)
    longest = max(
        (
            run["wall_seconds_to_gate"] / 60
            for run in runs.values()
            if run["outcome"] == "passed_gate"
        ),
        default=1,
    )
    ax.set_ylim(0, 1.12 * longest)
    ax.grid(axis="y", color="#e0e5e9", linewidth=0.6)


def plot_screens(ax, runs, seed, max_transitions):
    panel = "b" if seed == 76 else "c"
    for mode, (_, color, marker, linestyle) in ARMS.items():
        run = runs.get((seed, mode))
        if run is not None:
            x = [screen["transitions"] / 1e6 for screen in run["screens"]]
            y = [screen["screen_successes"] for screen in run["screens"]]
            ax.plot(
                x,
                y,
                color=color,
                marker=marker,
                ls=linestyle,
                lw=1.1,
                ms=5.5 if mode == "native" else 4,
            )
    ax.axhline(95, color="#65727d", linestyle=":", linewidth=0.9)
    ax.set(title=f"({panel}) Seed {seed} screens", xlabel="Training transitions (M)")
    ax.set_xlim(4, max_transitions + 1)
    ax.xaxis.set_major_locator(MultipleLocator(5 if max_transitions <= 25 else 20))
    ax.set_ylim(-4, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#e0e5e9", linewidth=0.6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="Verified pilot-audit.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "figures/supermimic-pilot",
    )
    args = parser.parse_args()
    rows = json.loads(args.audit.read_text(encoding="utf-8"))["arms"]
    runs = {
        (row["seed"], row["mode"]): row
        for row in rows
        if row["outcome"] in {"passed_gate", "missed_gate_at_cap"}
    }
    max_transitions = max(
        s["transitions"] / 1e6 for run in runs.values() for s in run["screens"]
    )
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(7.1, 2.45), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 0.13))
    acceptance = fig.add_subplot(grid[0, 0])
    first = fig.add_subplot(grid[0, 1])
    second = fig.add_subplot(grid[0, 2], sharey=first)
    plot_acceptance(acceptance, runs)
    plot_screens(first, runs, 76, max_transitions)
    plot_screens(second, runs, 77, max_transitions)
    first.set_ylabel("Learner-only success (%)")
    second.tick_params(labelleft=False)

    seed_key = fig.add_subplot(grid[1, 0])
    seed_key.set_axis_off()
    seed_key.legend(
        handles=[
            Line2D([], [], color=color, marker=marker, ms=5, label=f"Seed {seed}")
            for seed, (color, marker) in SEEDS.items()
        ],
        loc="center",
        ncols=2,
        frameon=False,
    )
    screen_key = fig.add_subplot(grid[1, 1:])
    screen_key.set_axis_off()
    screen_key.legend(
        handles=[
            Line2D([], [], color=color, marker=marker, ls=linestyle, ms=4, label=name)
            for name, color, marker, linestyle in ARMS.values()
        ]
        + [Line2D([], [], color="#65727d", ls=":", label="95% screen threshold")],
        loc="center",
        ncols=4,
        frameon=False,
        columnspacing=1.1,
    )
    for suffix in (".pdf", ".eps", ".png"):
        fig.savefig(args.output.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
