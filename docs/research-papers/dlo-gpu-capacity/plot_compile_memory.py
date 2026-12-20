"""Plot the board-memory samples aligned to cold compiler and execution markers."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_figure(run, output):
    with (run / "profile-board.csv").open() as stream:
        samples = [
            (datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(row[1]))
            for row in csv.reader(stream)
        ]
    fig, panels = plt.subplots(
        2, 1, figsize=(3.35, 3.05), sharex=True, sharey=True, layout="constrained"
    )
    for axis, arm, title in zip(
        panels,
        ("default", "no-autotune"),
        ("Default autotuning", "Autotuning disabled"),
        strict=True,
    ):
        events = {
            event["phase"]: event["unix_time_ns"] / 1e9
            for line in (run / f"{arm}.log").read_text().splitlines()
            if line.startswith('{"phase"')
            for event in (json.loads(line),)
        }
        begin = events["environment_setup_begin"]
        end = events["execution_3_end"]
        x, y = zip(
            *(
                (stamp - begin, used / 1024)
                for stamp, used in samples
                if begin <= stamp <= end
            ),
            strict=True,
        )
        for start, finish, color, label in (
            ("compilation_begin", "compilation_end", "#e0e9ed", "Compile"),
            ("execution_0_begin", "execution_3_end", "#f0e2c7", "Execute"),
        ):
            lower, upper = events[start] - begin, events[finish] - begin
            axis.axvspan(lower, upper, color=color, linewidth=0)
            axis.text(
                (lower + upper) / 2,
                0.06,
                label,
                fontsize=6,
                ha="center",
                transform=axis.get_xaxis_transform(),
            )
        axis.plot(x, y, color="#006b73", linewidth=1.5)
        axis.set_title(title, fontsize=8, loc="left", pad=2)
        axis.spines[["right", "top"]].set_visible(False)
        axis.tick_params(labelsize=7)
    panels[-1].set_xlabel("Seconds from process start", fontsize=8)
    fig.supylabel("Board memory used (GiB)", fontsize=8)
    for extension in (".png", ".eps"):
        fig.savefig(output.with_suffix(extension), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    make_figure(args.run_directory, args.output)
