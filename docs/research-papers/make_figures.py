"""Regenerate the two descriptive figures from the cited research notes."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)

fig, ax = plt.subplots(figsize=(3.35, 2.45), layout="constrained")
x = np.array([0, 1])
for j, (name, times, color) in enumerate(
    [
        ("Scalar", [40.04992, 30.04032], "#687887"),
        ("Categorical", [15.02592, 10.02112], "#006b73"),
    ]
):
    bars = ax.bar(x + (j - 0.5) * 0.32, times, 0.32, label=name, color=color)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
ax.set_xticks(x, ["6", "7"])
ax.set_xlabel("Paired training seed")
ax.set_ylabel("Transitions to gate (millions)")
ax.set_ylim(0, 48)
ax.legend(frameon=False, loc="upper right")
for suffix in ("png", "eps"):
    fig.savefig(ROOT / f"dlo/figures/critic-gate.{suffix}", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.35, 2.45), layout="constrained")
x = np.arange(3)
bars = ax.bar(x, [51.76, 51.01, 26.69], color=["#687887", "#006b73", "#bd7f28"])
ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
ax.set_xticks(x, ["1024 / 16", "2048 / 32", "2048 / 16"])
ax.set_xlabel("Environments / updates per vector step")
ax.set_ylabel("Fused window time (s)")
ax.set_ylim(0, 63)
for suffix in ("png", "eps"):
    fig.savefig(ROOT / f"reacherhard/figures/fused-window.{suffix}", dpi=300)
plt.close(fig)
