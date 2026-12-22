"""Audit OTP learner-only screens and render the interim or paired results."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from matplotlib.ticker import MaxNLocator

ARMS = ("flow", "uniform")
ARM_STYLE = {"flow": ("Reference flow", "#006b73"), "uniform": ("Uniform", "#914c18")}
SCREEN_FAILURES = {
    "physics_failure",
    "runtime_error",
    "initialization_failure",
    "invalid_crop",
}
FINAL_FAILURES = {
    "physics_failure",
    "intergripper_collision",
    "runtime_error",
    "initialization_failure",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_panel(directory, cases, failures, *, final=False):
    rows = load(directory / "episodes.json")
    expected = {c["family"]: c for c in cases}
    recorded = {r["case"]["family"]: r["case"] for r in rows}
    require(len(rows) == len(cases) == 100 and recorded == expected, str(directory))
    require(
        load(directory / "summary.json")["evaluation_policy"] == "learner_only",
        str(directory),
    )
    return dict(
        successes=sum(r["success"] for r in rows),
        grasp_confirmed=sum(r["final_progress_stage"] >= 1 for r in rows),
        lift_stage_reached=sum(r["final_progress_stage"] >= 2 for r in rows),
        cable_lifted=sum(r["checks"].get("lifted", False) for r in rows),
        crossed_above_flange=sum(
            r["checks"].get("crossed_above_flange", False) for r in rows
        ),
        wrist_load_failures=sum(
            r["guard_code"] == 2 or 2 in r.get("padded_guard_codes", ()) for r in rows
        ),
        physical=sum(
            r["failure_category"] in failures
            or (final and r["checks"].get("intergripper_collision", False))
            for r in rows
        ),
    )


def expected_replay_size(step):
    full_rate = min(512_000, step)
    return min(1_000_000, full_rate + (step - full_rate) // 2)


def check_training_journal(path, reference_rows, *, require_joint=True):
    """Verify live admission before the FIFO fills, as well as cumulative updates."""
    first_warmup = first_joint = last = None
    with path.open(encoding="utf-8") as journal:
        for line in journal:
            record = json.loads(line)
            scalars = record["scalars"]
            if "Replay / Online transitions" not in scalars:
                continue
            step = record["step"]
            warmup_step = min(step, 512_000)
            joint_step = step - warmup_step
            updates = scalars["System / Gradient updates"]
            online = scalars["Replay / Online transitions"]
            require(
                step > 0 and step % 128 == 0 and (last is None or step >= last["step"]),
                f"Invalid transition clock at {path}:{step}",
            )
            require(
                online == expected_replay_size(step),
                f"Replay counts differ at {path}:{step}",
            )
            require(
                updates == (warmup_step + 2 * joint_step) // 128,
                f"Update counts differ at {path}:{step}",
            )
            require(
                scalars["Replay / Successful reference transitions"] == reference_rows,
                f"Persistent reference replay changed at {path}:{step}",
            )
            last = dict(step=step, online=int(online), updates=int(updates))
            if first_warmup is None and not joint_step:
                first_warmup = last
            if first_joint is None and joint_step and online < 1_000_000:
                first_joint = last
    require(first_warmup is not None, f"Missing warmup replay evidence in {path}")
    if require_joint:
        require(
            first_joint is not None,
            f"Missing pre-saturation joint replay evidence in {path}",
        )
    return dict(first_warmup=first_warmup, first_joint=first_joint, latest=last)


def verified_screens(stage, cases):
    screens = load(stage / "selection-history.json")
    steps = [screen["step"] for screen in screens]
    require(
        bool(steps) and steps == sorted(set(steps)),
        "Selection steps are missing or unordered",
    )
    for screen in screens:
        directory = stage / f"selection_{screen['step']:09d}"
        checkpoint = Path(screen["checkpoint"])
        require(checkpoint.parent == stage / "training", str(checkpoint))
        require(
            sha256(checkpoint) == screen["sha256"], f"Checkpoint changed: {checkpoint}"
        )
        panel = check_panel(directory, cases, SCREEN_FAILURES)
        require(
            all(screen[key] == panel[key] for key in ("successes", "physical")),
            str(directory),
        )
        for key in (
            "wrist_load_failures",
            "grasp_confirmed",
            "lift_stage_reached",
            "cable_lifted",
            "crossed_above_flange",
        ):
            screen[key] = panel[key]
        require(
            screen["screen_pass"]
            == (panel["successes"] >= 95 and panel["physical"] == 0),
            str(directory),
        )
    return screens


def check_final_gate(stage, gate, eligible, families):
    require(bool(eligible), "Final panels ran without an eligible checkpoint")
    selected = min(eligible, key=lambda s: (s["physical"], -s["successes"], s["step"]))
    locked = load(stage / "locked-choice.json")
    require(
        locked["checkpoint"] == gate["checkpoint"] == selected["checkpoint"]
        and locked["sha256"] == gate["checkpoint_sha256"] == selected["sha256"],
        "Final panels are not bound to the selected checkpoint",
    )
    panels = {}
    for split, decision in zip(("test-a", "test-b"), gate["tests"], strict=True):
        panel = check_panel(stage / split, families[split], FINAL_FAILURES, final=True)
        recorded = decision["groups"]["all"]
        require(
            recorded["episodes"] == 100
            and recorded["successes"] == panel["successes"]
            and recorded["physics_or_contact_failures"] == panel["physical"],
            f"{split} outcomes differ from the raw panel",
        )
        panel["passed"] = panel["successes"] == 100 and panel["physical"] == 0
        require(decision["passed"] == panel["passed"], f"{split} decision differs")
        panels[split] = panel
    require(
        gate["accepted"] == all(panel["passed"] for panel in panels.values()),
        "Final gate decision differs",
    )
    return panels


def audit(campaign):
    require(
        load(campaign / "status.json")["phase"] == "completed", "Campaign is still open"
    )
    plan = load(campaign / "plan.json")
    qualification = load(campaign / "qualification/qualification.json")
    require(
        qualification["accepted"] and all(qualification["checks"].values()),
        "Qualification failed",
    )
    require(
        qualification["source_commit"] == plan["source_commit"],
        "Qualification source differs",
    )
    require(
        qualification["measurements"]["replay_admission"]["flow_sha256"]
        == plan["flow_sha256"],
        "Qualification flow mismatch",
    )
    frozen_path = campaign / "otp-preparation-local/frozen-cases.json"
    require(sha256(frozen_path) == plan["frozen_cases_sha256"], "Frozen cases changed")
    require(
        sha256(campaign / "artifacts/flow.npz") == plan["flow_sha256"],
        "Flow artifact changed",
    )
    families = load(frozen_path)[0]
    all_cases = [case for cases in families.values() for case in cases]
    for key in ("family", "cable_seed"):
        require(
            len({case[key] for case in all_cases}) == len(all_cases),
            f"Frozen splits reuse {key}",
        )
    reference_rows = sum(
        load(campaign / "artifacts/fit.json")["transition_counts"].values()
    )
    results = load(campaign / "results.json")
    require(tuple(r["arm"] for r in results) == ARMS, "Campaign order differs")
    configs = []
    packages = []
    for arm, result in zip(ARMS, results, strict=True):
        study = campaign / arm
        provenance = load(study / "launcher/provenance.json")
        source = provenance["source"]
        require(
            source["commit"] == plan["source_commit"] and not source["dirty"],
            "Learner source differs",
        )
        packages.append(provenance["packages"])
        cfg = yaml.safe_load((study / "launcher/resolved_config.yaml").read_text())
        require(cfg.pop("study_root") == str(study), "Study path differs")
        admission = cfg.pop("replay_admission")
        require(
            admission["count"] == 64 and admission["mode"] == arm, "Admission differs"
        )
        if arm == "flow":
            require(admission["sha256"] == plan["flow_sha256"], "Flow identity differs")
        configs.append(cfg)

        stage = study / "phase1/stage00_nominal"
        progress = load(stage / "training/progress.json")
        transitions = result["transitions"]
        require(
            progress["transitions"] == transitions, "Final transition count differs"
        )
        require(
            progress["online_replay_size"] == expected_replay_size(transitions),
            "Online replay size differs",
        )
        result["replay_evidence"] = check_training_journal(
            stage / "training/metrics.jsonl", reference_rows
        )
        require(
            result["replay_evidence"]["latest"]["step"] == transitions,
            "Final journal step differs",
        )
        screens = verified_screens(stage, families["selection"])
        expected_steps = [
            (boundary + 127) // 128 * 128
            for boundary in range(1_000_000, transitions + 1, 1_000_000)
        ]
        require(
            [screen["step"] for screen in screens] == expected_steps,
            "Screen schedule differs",
        )
        minimum = cfg["drlr"]["minimum_transitions"]
        require(
            all(
                s["eligible"] == (s["screen_pass"] and s["step"] >= minimum)
                for s in screens
            ),
            "Checkpoint eligibility differs",
        )
        eligible = [s for s in screens if s["eligible"]]
        if result["gate"] is None:
            require(
                result["outcome"] == "missed_gate_at_cap"
                and transitions == 100_000_000,
                "Unverified cap miss",
            )
            require(not eligible, "Eligible actor without final gate")
        else:
            gate = load(stage / "gate.json")
            require(
                gate == result["gate"] and gate["threshold"] == 1, "Final gate differs"
            )
            outcome = "passed_gate" if gate["accepted"] else "failed_final_gate"
            require(
                result["outcome"] == outcome,
                "Arm outcome differs from the gate",
            )
            result["final_panels"] = check_final_gate(stage, gate, eligible, families)
        result["screens"] = screens
    require(
        configs[0] == configs[1],
        "The resolved arm configs differ outside replay admission",
    )
    require(packages[0] == packages[1], "Runtime package versions differ")
    return dict(plan=plan, qualification=qualification, results=results)


def plot(results, output):
    fig, axes = plt.subplots(
        1, 4, figsize=(7.1, 2.5), sharex=True, sharey=True, layout="constrained"
    )
    for result in results:
        label, color = ARM_STYLE[result["arm"]]
        screens = result["screens"]
        transitions = [s["step"] / 1e6 for s in screens]
        for key, style in (("cable_lifted", "s--"), ("crossed_above_flange", "^:")):
            axes[1].plot(
                transitions,
                [s[key] for s in screens],
                style,
                color=color,
                markersize=3,
                linewidth=1.1,
            )
        for axis, key in zip(
            axes,
            ("successes", "grasp_confirmed", "wrist_load_failures", "physical"),
            strict=True,
        ):
            axis.plot(
                transitions,
                [s[key] for s in screens],
                "o-",
                label=label,
                color=color,
                markersize=3,
                linewidth=1.3,
            )
    axes[0].axhline(95, color="#626a73", linestyle=":", label="Selection threshold")
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axes[0].set_ylabel("Cases (of 100)")
    axes[0].set_ylim(-2, 102)
    axes[0].legend(loc="center left", fontsize=7, framealpha=1.0)
    fig.supxlabel("Real training transitions (M)", fontsize=9)
    for axis, title in zip(
        axes,
        (
            "Learner-only successes",
            "Routing progress",
            "Wrist-load guards",
            "Physical or validity failures",
        ),
        strict=True,
    ):
        axis.set_title(title, fontsize=8)
        axis.grid(axis="y", color="#e0e6ea")
    for suffix in (".pdf", ".eps", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--figure", type=Path)
    parser.add_argument(
        "--interim-flow", action="store_true", help="Audit the completed flow screens"
    )
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.interim_flow:
        cases = load(campaign / "otp-preparation-local/frozen-cases.json")[0][
            "selection"
        ]
        screens = verified_screens(campaign / "flow/phase1/stage00_nominal", cases)
        report = dict(interim=True, results=[dict(arm="flow", screens=screens)])
    else:
        report = audit(campaign)
    if args.figure:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        plot(report["results"], args.figure)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
