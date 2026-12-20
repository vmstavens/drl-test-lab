"""Regenerate the descriptive figures from the cited experiment records."""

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
fig, (rate_ax, gate_ax) = plt.subplots(
    2, 1, figsize=(3.35, 3.6), sharex=True, layout="constrained"
)
x = np.arange(7)
rate_ax.plot(x[:5], [2.936, 5.271, 8.121, 13.497, 18.469], "o-", color="#006b73")
rate_ax.set_ylabel("Throughput (ktrans./s)")
rate_ax.set_ylim(0, 20)
rate_ax.grid(axis="y", color="#e1e6e9")
passed = np.array([6, 4, 2, 0, 2, 0, 0])
missed = np.array([0, 2, 4, 6, 4, 0, 0])
gate_ax.bar(x, passed, color="#006b73", label="Passed")
gate_ax.bar(x, missed, bottom=passed, color="#a8b7c1", label="Missed at cap")
gate_ax.bar(
    x, 6 - passed - missed, bottom=passed + missed, color="#bd7f28", label="OOM"
)
gate_ax.set_ylim(0, 8)
gate_ax.set_yticks([0, 2, 4, 6])
gate_ax.set_xticks(x, ["128", "256", "512", "1024", "2048", "4096", "8192"])
gate_ax.set_xlabel("Training environments")
gate_ax.set_ylabel("Seed count")
gate_ax.legend(loc="upper center", ncols=3, frameon=False, fontsize=6.5)
for suffix in ("png", "eps"):
    figure = ROOT / "dlo-gpu-capacity/figures/environment-tradeoff"
    fig.savefig(figure.with_suffix(f".{suffix}"), dpi=300)
plt.close(fig)
