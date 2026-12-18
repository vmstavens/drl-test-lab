"""Compare DLO replay batch size and update rate with a matched factorial sweep."""

import argparse
import json
import subprocess
from pathlib import Path

from learning.publication.io import digest, read_json
from tools.run_dlo_critic_sweep import (
    CRITIC,
    PATCH,
    ROOT,
    collect_result,
    comparison_budget,
    native_python,
    prepare_native_trainer,
    run_comparison,
    verified_reference,
)
from tools.run_dlo_critic_sweep import (
    PROFILE as CRITIC_PROFILE,
)
from tools.run_dlo_env_sweep import RL, WARMUP_TRANSITIONS, build_plan, training_command
from tools.run_drlr_baseline import check_output_location

PROFILE = ROOT / "configs/research/dlo_batch_update_schedule.json"
OUTPUT = Path("runs/nominal-dlo-batch-update-100m")


def design(*, smoke=False, confirmation=False):
    """Produce the complete factorial design without requiring run artifacts."""
    if smoke and confirmation:
        raise ValueError("Select either the smoke run or the confirmation sweep")
    profile = read_json(CRITIC_PROFILE)
    profile.update(read_json(PROFILE))
    cap, interval = comparison_budget(profile, smoke)
    arms = profile["arms"]
    combinations = {(a["batch_size"], a["updates"], a["per_transitions"]) for a in arms}
    if (
        len(arms) != 4
        or combinations
        != {
            (512, 2, 256),
            (2048, 2, 256),
            (512, 1, 1024),
            (2048, 1, 1024),
        }
        or len({a["name"] for a in arms}) != 4
    ):
        raise ValueError("The experiment requires four distinct factorial arms")
    original = profile["original_control"]
    if (original["batch_size"], original["updates"], original["per_transitions"]) != (
        512,
        2,
        256,
    ) or original["name"] in {arm["name"] for arm in arms}:
        raise ValueError("The original fused control must retain the nominal schedule")
    schedules = [*arms, original]
    seeds = profile["confirmation_seeds"] if confirmation else profile["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be distinct")
    if confirmation and set(seeds) & set(profile["seeds"]):
        raise ValueError("Confirmation seeds must be distinct from pilot seeds")
    if smoke:
        seeds = seeds[:1]
    plan = []
    for index, seed in enumerate(seeds):
        # Reverse each pair; rotate after two pairs to distribute launch order.
        offset = (index // 2) % len(schedules)
        ordered = schedules[offset:] + schedules[:offset]
        if index % 2:
            ordered = list(reversed(ordered))
        (base,) = build_plan(seed, [profile["num_envs"]], transition_cap=cap)
        for schedule in ordered:
            plan.append(
                {
                    **base,
                    **schedule,
                    "critic_head": "categorical",
                    "actor_architecture": "mlp",
                    "execution": "fused_dp" if schedule is original else "decoupled",
                    "original_control": schedule is original,
                    "rate_scope": "post_warmup",
                    "warmup_updates": (
                        WARMUP_TRANSITIONS // profile["num_envs"]
                        if schedule is original
                        else WARMUP_TRANSITIONS
                        * schedule["updates"]
                        // schedule["per_transitions"]
                    ),
                    "updates_per_transition": schedule["updates"]
                    / schedule["per_transitions"],
                    "replay_samples_per_transition": schedule["batch_size"]
                    * schedule["updates"]
                    / schedule["per_transitions"],
                }
            )
    return {
        "profile": profile,
        "smoke": smoke,
        "confirmation": confirmation,
        "evaluation_interval_transitions": interval,
        "arms": plan,
    }


def build_comparison(
    trainer_root, reference, output, *, smoke=False, confirmation=False
):
    plan = design(smoke=smoke, confirmation=confirmation)
    checkpoint, replay, sidecar = verified_reference(reference)
    python = native_python(trainer_root, plan["profile"]["native_commit"])
    for arm in plan["arms"]:
        directory = output / arm["name"] / f"seed_{arm['seed']}"
        command = training_command(
            arm,
            checkpoint,
            directory,
            bootstrap_replay=replay,
            bootstrap_batch_size=sidecar["collection"]["batch_size"],
            evaluation_interval=plan["evaluation_interval_transitions"],
            success_threshold=plan["profile"]["promotion_threshold"],
        )
        command[0] = str(python)
        # The native fractional scheduler requires one update per invocation.
        if not arm["original_control"]:
            command = [
                f"{RL}.gradient_steps=1"
                if arg.startswith(f"{RL}.gradient_steps=")
                else arg
                for arg in command
            ]
        command.extend(
            [
                f"runtime.training_execution={arm['execution']}",
                f"{RL}.batch_size={arm['batch_size']}",
                f"+{RL}.dlo_research_q_head=categorical",
                "+reference_refresh.enabled=false",
            ]
        )
        if not arm["original_control"]:
            command.append(
                f"+{RL}.update_schedule={{updates:{arm['updates']},"
                f"per_transitions:{arm['per_transitions']}}}"
            )
        arm.update(directory=str(directory), command=command)
    plan.update(
        trainer_source=str(trainer_root),
        checkpoint_sha256=sidecar["checkpoint_sha256"],
        bootstrap_replay_sha256=sidecar["replay_sha256"],
        patch_sha256=digest(PATCH),
        critic_sha256=digest(CRITIC),
    )
    return plan


def summarize(arm, directory, returncode, wall_seconds, threshold, *, smoke=False):
    """Verify actual scheduled updates, including the critic-only warmup."""
    result = collect_result(arm, directory, returncode, wall_seconds, threshold)
    if result["outcome"] not in {"passed_gate", "missed_gate_at_cap"}:
        return result
    transitions = result["trained_transitions"]
    if arm["original_control"]:
        warmup = min(transitions, WARMUP_TRANSITIONS)
        expected = warmup // arm["num_envs"] + (
            (transitions - warmup) * arm["updates"] // arm["per_transitions"]
        )
    else:
        expected = transitions * arm["updates"] // arm["per_transitions"]
    if result["gradient_updates"] != expected:
        return {
            **result,
            "outcome": "invalid_summary",
            "detail": (
                f"Expected {expected} scheduled updates, "
                f"got {result['gradient_updates']}"
            ),
        }
    if smoke:
        warmup_updates = (
            WARMUP_TRANSITIONS // arm["num_envs"]
            if arm["original_control"]
            else WARMUP_TRANSITIONS * arm["updates"] // arm["per_transitions"]
        )
        if transitions != arm["transition_cap"] or expected <= warmup_updates:
            return {
                **result,
                "outcome": "invalid_summary",
                "detail": "Smoke did not complete post-warmup updates",
            }
        result["outcome"] = "smoke_passed"
        result.pop("wall_seconds_to_gate", None)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trainer-root", type=Path, help="Pinned native trainer checkout"
    )
    parser.add_argument(
        "--reference", type=Path, help="Verified DP and bootstrap reference"
    )
    parser.add_argument("--output", type=Path, help="Fresh output directory")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--smoke", action="store_true", help="Run all five arms briefly"
    )
    choice.add_argument(
        "--confirmation", action="store_true", help="Use six held-out seeds"
    )
    parser.add_argument("--run", action="store_true", help="Execute the planned arms")
    args = parser.parse_args(argv)
    try:
        if bool(args.trainer_root) != bool(args.reference):
            raise ValueError("Specify both --trainer-root and --reference")
        if not args.trainer_root:
            if args.run:
                raise ValueError("--run requires --trainer-root and --reference")
            print(
                json.dumps(
                    design(smoke=args.smoke, confirmation=args.confirmation), indent=2
                )
            )
            return 0
        root = args.trainer_root.expanduser().resolve()
        reference = args.reference.expanduser().resolve()
        suffix = (
            "-smoke" if args.smoke else "-confirmation" if args.confirmation else ""
        )
        default_output = OUTPUT.with_name(OUTPUT.name + suffix)
        output = (args.output or default_output).expanduser().resolve()
        plan = build_comparison(
            root, reference, output, smoke=args.smoke, confirmation=args.confirmation
        )
        if not args.run:
            print(json.dumps(plan, indent=2))
            return 0
        check_output_location(output)
        return run_comparison(
            plan,
            reference,
            output,
            prepare_trainer=prepare_native_trainer,
            summarize=summarize,
            label_key="name",
        )
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
