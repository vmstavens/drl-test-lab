"""Audit the local paired pilot and render the manuscript figure."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LABELS = ["Success", "Not seated", "Physics guard or warning", "Other failure"]
COLORS = ["#147569", "#e7a740", "#a03543", "#777a89"]


def classify(row):
    if row["success"]:
        return 0
    if "physics" in (row["error"] or "").lower():
        return 2
    if not row["error"] and not row["checks"]["seated"]:
        return 1
    return 3


def audit(folder):
    config = json.loads((folder / "protocol.json").read_text())
    pilot = config["pilot"]
    cases = json.loads((folder / "cases.json").read_text())
    orders = pilot["orders"]
    rows = [
        json.loads(line)
        for line in (folder / "episodes.jsonl").read_text().splitlines()
    ]
    pairs = {(r["order"], r["case"]["family"]): r for r in rows}
    if not (
        len(pairs) == len(rows) == len(orders) * pilot["families"]
        and len(cases) == len({c["cable_seed"] for c in cases}) == pilot["families"]
    ):
        raise ValueError("Missing or repeated pilot cases")
    grid = []
    for order in orders:
        group = [pairs[order, c["family"]] for c in cases]
        for i, row in enumerate(group):
            if row["case"] != cases[i]:
                raise ValueError("Unpaired reset")
            path = folder / order / f"episode_{i:04d}" / "trajectory.npz"
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != row["trajectory_sha256"]
            ):
                raise ValueError("Trajectory changed")
            with np.load(path, allow_pickle=False) as data:
                if data["policy_observations"].shape != (row["steps"], 129) or (
                    data["actions"].shape != (row["steps"], 14)
                ):
                    raise ValueError("Observation or action contract changed")
        grid.append([classify(r) for r in group])
        print(
            order,
            np.bincount(grid[-1], minlength=4),
            "median controls",
            np.median([r["steps"] for r in group]),
            "supervised trials",
            sum(r["supervisor_events"] > 0 for r in group),
        )
    grid = np.array(grid)
    for row in grid[1:]:
        print(
            "wins, losses vs together",
            np.sum((row == 0) & (grid[0] != 0)),
            np.sum((row != 0) & (grid[0] == 0)),
        )
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "runs/uclip-press-order")
    args = parser.parse_args()
    grid = audit(args.folder)
    fig, ax = plt.subplots(figsize=(9.4, 2.1))
    fig.subplots_adjust(left=0.12, bottom=0.39, right=0.89, top=0.89)
    ax.imshow(grid, cmap=ListedColormap(COLORS), vmin=0, vmax=3, aspect="auto")
    n = grid.shape[1]
    ax.set_xticks(range(n), [str(i + 1) for i in range(n)], fontsize=9)
    ax.set_yticks(range(3), ["Together", "A first", "B first"])
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", linewidth=2, color="white")
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    for i, group in enumerate(grid):
        ax.text(n - 0.25, i, f"{sum(group == 0)}/{n}", va="center", weight="bold")
    ax.set_title("Matched reset family", loc="left", weight="bold", fontsize=11)
    fig.legend(
        handles=[Patch(color=COLORS[i], label=LABELS[i]) for i in np.unique(grid)],
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    for ext in ("eps", "pdf", "png"):
        fig.savefig(HERE / f"press-order.{ext}", dpi=200)


if __name__ == "__main__":
    main()
