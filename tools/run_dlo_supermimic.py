"""Plan a matched native DLO trial of short differentiable model rollouts."""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

from learning.publication.io import digest, read_json
from tools.run_dlo_critic_sweep import (
    CRITIC,
    PATCH,
    PROFILE,
    ROOT,
    collect_result,
    comparison_budget,
    native_python,
    prepare_native_trainer,
    run_comparison,
    verified_reference,
    write_json,
)
from tools.run_dlo_env_sweep import RL, build_plan, training_command
from tools.run_drlr_baseline import check_output_location

TRIAL = ROOT / "configs/research/dlo_supermimic.json"
NATIVE_PATCH = ROOT / "configs/research/native_dlo_supermimic.patch"
MODULES = tuple(
    Path("learning/supermimic") / f for f in ("dlo.py", "networks.py", "objectives.py")
)
ARMS = ("native", "q_only", "imagined")


def build_trial(trainer_root, reference, output, *, smoke=False, seed=None):
    profile, trial = read_json(PROFILE), read_json(TRIAL)
    settings = trial["smoke" if smoke else "trial"]
    if seed is not None and seed not in trial["seeds"]:
        raise ValueError("Select one of the prepared trial seeds")
    cap, interval = comparison_budget(profile, smoke)
    checkpoint, replay, sidecar = verified_reference(reference)
    if any(
        sidecar[key] != value
        for key, value in profile["confirmation_reference"].items()
    ):
        raise ValueError("This trial requires the pinned nominal DLO reference")
    python = native_python(trainer_root, profile["native_commit"])
    if smoke and seed is None:
        seed = trial["seeds"][0]
    arms = []
    for index, value in enumerate(trial["seeds"]):
        if seed is not None and value != seed:
            continue
        (base,) = build_plan(value, [profile["num_envs"]], transition_cap=cap)
        for arm in ARMS[::-1] if index % 2 else ARMS:
            directory = output / arm / f"seed_{value}"
            command = training_command(
                base,
                checkpoint,
                directory,
                bootstrap_replay=replay,
                bootstrap_batch_size=sidecar["collection"]["batch_size"],
                evaluation_interval=interval,
                success_threshold=profile["promotion_threshold"],
            )
            command[0] = str(python)
            command.extend(
                [
                    "runtime.training_execution=fused_dp",
                    f"{RL}.batch_size={profile['batch_size']}",
                    f"+{RL}.dlo_research_q_head=categorical",
                    "+reference_refresh.enabled=false",
                ]
            )
            if arm != "native":
                values = ",".join(
                    f"{key}:{json.dumps(item)}" for key, item in settings.items()
                )
                command.append(f"+{RL}.dlo_supermimic={{mode:{arm},{values}}}")
            arms.append(
                {**base, "mode": arm, "command": command, "directory": str(directory)}
            )
    return {
        "profile": {**profile, "seeds": trial["seeds"], "dlo_supermimic": settings},
        "trainer_source": str(trainer_root),
        "checkpoint_sha256": sidecar["checkpoint_sha256"],
        "bootstrap_replay_sha256": sidecar["replay_sha256"],
        "source_sha256": {
            str(path.relative_to(ROOT)): digest(path)
            for path in (
                TRIAL,
                PATCH,
                CRITIC,
                NATIVE_PATCH,
                *(ROOT / module for module in MODULES),
            )
        },
        "smoke": smoke,
        "arms": arms,
    }


def prepare_trial(plan, destination):
    prepare_native_trainer(plan, destination)
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(NATIVE_PATCH)],
        cwd=destination,
        check=True,
    )
    for module in MODULES:
        (destination / module).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / module, destination / module)


def summarize(arm, directory, returncode, wall_seconds, threshold, *, smoke=False):
    result = collect_result(
        arm, directory, returncode, wall_seconds, threshold, smoke=smoke
    )
    if result["outcome"] not in {"passed_gate", "missed_gate_at_cap", "smoke_passed"}:
        return result
    summary = read_json(Path(result["stage_summary"]))
    research = summary.get("dlo_supermimic")
    if arm["mode"] == "native" and research is None:
        return result
    if not research or research["mode"] != arm["mode"]:
        return {
            **result,
            "outcome": "invalid_summary",
            "detail": "Unexpected research arm",
        }
    result["dlo_supermimic"] = research
    if smoke and (
        not research["actor_updates"]
        or (arm["mode"] == "imagined" and not research["probe_transitions"])
    ):
        return {
            **result,
            "outcome": "invalid_summary",
            "detail": "Smoke did not exercise refinement",
        }
    if arm["mode"] == "imagined":
        result["qualified_imagination_used"] = bool(research["qualified_blocks"])
    return result


def paired_results(rows):
    arms = {(row["seed"], row["mode"]): row for row in rows}
    results = []
    for seed in sorted({seed for seed, _ in arms}):
        candidate = arms[seed, "imagined"]
        for comparator in ("native", "q_only"):
            control = arms[seed, comparator]
            elapsed = candidate.get("wall_seconds_to_gate")
            baseline = control.get("wall_seconds_to_gate")
            interpretable = (
                candidate.get("qualified_imagination_used", False)
                and candidate["outcome"] == control["outcome"] == "passed_gate"
                and all(
                    v is not None and math.isfinite(v) and v > 0
                    for v in (elapsed, baseline)
                )
            )
            results.append(
                {
                    "seed": seed,
                    "comparator": comparator,
                    "comparator_outcome": control["outcome"],
                    "imagined_outcome": candidate["outcome"],
                    "qualified_imagination_used": candidate.get(
                        "qualified_imagination_used", False
                    ),
                    "comparator_actor_updates": control.get("dlo_supermimic", {}).get(
                        "actor_updates", 0
                    ),
                    "imagined_actor_updates": candidate.get("dlo_supermimic", {}).get(
                        "actor_updates", 0
                    ),
                    "comparison_seconds_saved": baseline - elapsed
                    if interpretable
                    else None,
                    "comparison_reduction_percent": 100 * (1 - elapsed / baseline)
                    if interpretable
                    else None,
                }
            )
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, default=Path("runs/nominal-dlo-reference-20261203")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    suffix = "-smoke" if args.smoke else ""
    if args.seed is not None:
        suffix += f"-seed-{args.seed}"
    output = (args.output or Path(f"runs/nominal-dlo-supermimic{suffix}")).resolve()
    reference = args.reference.resolve()
    try:
        plan = build_trial(
            args.trainer_root.resolve(),
            reference,
            output,
            smoke=args.smoke,
            seed=args.seed,
        )
        if not args.run:
            print(json.dumps(plan, indent=2))
            return 0
        check_output_location(output)
        status = run_comparison(
            plan,
            reference,
            output,
            prepare_trainer=prepare_trial,
            summarize=summarize,
            label_key="mode",
        )
        if not args.smoke:
            write_json(
                output / "paired_results.json",
                paired_results(read_json(output / "sweep_results.json")),
            )
        return status
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
