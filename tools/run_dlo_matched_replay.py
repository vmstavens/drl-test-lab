"""Verify DLO replay execution changes against the original learner recipe."""

import argparse
import json
import shutil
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
from tools.run_dlo_critic_sweep import PROFILE as CRITIC_PROFILE
from tools.run_dlo_env_sweep import RL, build_plan, training_command
from tools.run_drlr_baseline import check_output_location

PROFILE = ROOT / "configs/research/dlo_matched_replay.json"
WARMUP_PATCH = ROOT / "configs/research/native_dlo_warmup_batch.patch"
OUTPUT = Path("runs/nominal-dlo-matched-replay")
CIRCULAR_PROFILE = ROOT / "configs/research/dlo_replay_storage.json"
CIRCULAR_PATCH = ROOT / "configs/research/native_dlo_circular_replay.patch"
CIRCULAR_MODULE = Path("learning/reinforcement/dlo_circular_replay.py")
CIRCULAR_OUTPUT = Path("runs/nominal-dlo-replay-storage")
BOTH_OUTPUT = Path("runs/nominal-dlo-replay-variants")


def build_comparison(
    trainer_root,
    reference,
    output,
    *,
    smoke=False,
    confirmation=False,
    seed=None,
    circular_replay=False,
    both_variants=False,
):
    profile = read_json(CRITIC_PROFILE)
    profile.update(read_json(PROFILE))
    if both_variants and (circular_replay or confirmation):
        raise ValueError("Compare both variants in the fresh-seed pilot or its smoke")
    if circular_replay:
        profile.update(read_json(CIRCULAR_PROFILE))
    elif both_variants:
        control, matched = profile["arms"]
        _, circular = read_json(CIRCULAR_PROFILE)["arms"]
        profile["arms"] = [
            {**control, "replay_storage": "rolling"},
            circular,
            {**matched, "replay_storage": "rolling"},
        ]
    cap, interval = comparison_budget(profile, smoke)
    if smoke and confirmation:
        raise ValueError("Select either a smoke or confirmation sweep")
    seeds = profile["confirmation_seeds"] if confirmation else profile["seeds"]
    if len(seeds) != len(set(seeds)) or (seed is not None and seed not in seeds):
        raise ValueError("Use a distinct seed from the selected profile")
    if smoke and seed is None:
        seed = seeds[0]
    checkpoint, replay, sidecar = verified_reference(reference)
    for key in ("checkpoint_sha256", "replay_sha256"):
        if sidecar[key] != profile["confirmation_reference"][key]:
            raise ValueError("The matched replay study requires the original DP/replay")
    python = native_python(trainer_root, profile["native_commit"])

    arms = []
    for index, value in enumerate(seeds):
        if seed is not None and seed != value:
            continue
        (base,) = build_plan(value, [profile["num_envs"]], transition_cap=cap)
        settings = profile["arms"][::-1] if index % 2 else profile["arms"]
        for setting in settings:
            directory = output / setting["name"] / f"seed_{value}"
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
            command = [
                f"{RL}.gradient_steps={setting['gradient_steps']}"
                if arg.startswith(f"{RL}.gradient_steps=")
                else arg
                for arg in command
            ]
            command.extend(
                [
                    "runtime.training_execution=fused_dp",
                    f"{RL}.batch_size={setting['batch_size']}",
                    f"+{RL}.warmup_batch_size={profile['warmup_batch_size']}",
                    f"+{RL}.dlo_research_q_head=categorical",
                    "+reference_refresh.enabled=false",
                ]
            )
            if "replay_storage" in setting:
                command.append(f"+{RL}.dlo_replay_storage={setting['replay_storage']}")
            arms.append(
                {
                    **base,
                    **setting,
                    "warmup_batch_size": profile["warmup_batch_size"],
                    "critic_head": "categorical",
                    "command": command,
                    "directory": str(directory),
                }
            )
    plan = {
        "profile": profile,
        "arms": arms,
        "smoke": smoke,
        "confirmation": confirmation,
        "evaluation_interval_transitions": interval,
        "trainer_source": str(trainer_root),
        "checkpoint_sha256": sidecar["checkpoint_sha256"],
        "bootstrap_replay_sha256": sidecar["replay_sha256"],
        "critic_sha256": digest(CRITIC),
        "critic_patch_sha256": digest(PATCH),
        "warmup_patch_sha256": digest(WARMUP_PATCH),
    }
    if circular_replay or both_variants:
        plan["circular_patch_sha256"] = digest(CIRCULAR_PATCH)
        plan["circular_module_sha256"] = digest(ROOT / CIRCULAR_MODULE)
    return plan


def prepare_trainer(plan, destination):
    prepare_native_trainer(plan, destination)
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(WARMUP_PATCH)],
        cwd=destination,
        check=True,
    )
    if "circular_patch_sha256" in plan:
        subprocess.run(
            ["git", "apply", "--whitespace=error", str(CIRCULAR_PATCH)],
            cwd=destination,
            check=True,
        )
        shutil.copyfile(ROOT / CIRCULAR_MODULE, destination / CIRCULAR_MODULE)


def summarize(arm, directory, returncode, wall_seconds, threshold, *, smoke=False):
    result = collect_result(arm, directory, returncode, wall_seconds, threshold)
    if result["outcome"] not in {"passed_gate", "missed_gate_at_cap"}:
        return result
    summary_path = Path(result["stage_summary"])
    summary = read_json(summary_path)
    rl = read_json(summary_path.with_name("stage_config.json"))["rl"]
    transitions = result["trained_transitions"]
    actual_steps = transitions // arm["num_envs"]
    warmup = min(arm["warmup_vector_steps"], actual_steps)
    expected = warmup + (actual_steps - warmup) * arm["gradient_steps"]
    if (
        expected != result["gradient_updates"]
        or summary.get("warmup_batch_size") != arm["warmup_batch_size"]
        or rl["batch_size"] != arm["batch_size"]
    ):
        result.update(
            outcome="invalid_summary",
            detail="Actual replay schedule does not match plan",
        )
        return result
    storage = arm.get("replay_storage")
    if storage and (
        summary.get("replay_storage") != storage
        or rl.get("dlo_replay_storage") != storage
    ):
        result.update(
            outcome="invalid_summary",
            detail="Actual replay storage does not match plan",
        )
        return result
    if storage == "circular":
        capacity = rl["memory_size"]
        expected = {
            "capacity": capacity,
            "size": min(transitions, capacity),
            "oldest": max(0, transitions - capacity) % capacity,
        }
        if summary.get("circular_replay") != expected:
            result.update(
                outcome="invalid_summary", detail="Unexpected circular replay position"
            )
            return result
    if smoke:
        if transitions != arm["transition_cap"] or actual_steps == warmup:
            result.update(outcome="invalid_summary", detail="Incomplete smoke budget")
        else:
            result["outcome"] = "smoke_passed"
            result.pop("wall_seconds_to_gate", None)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", required=True, type=Path)
    parser.add_argument(
        "--reference", type=Path, default=Path("runs/nominal-dlo-reference-20261203")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument(
        "--circular-replay",
        action="store_true",
        help="Compare replay storage at the original batch size and update rate",
    )
    variants.add_argument(
        "--both-variants",
        action="store_true",
        help="Pilot both replay changes against one shared control per seed",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--confirmation", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    suffix = "-smoke" if args.smoke else "-confirmation" if args.confirmation else ""
    if args.seed is not None:
        suffix += f"-seed-{args.seed}"
    default_output = CIRCULAR_OUTPUT if args.circular_replay else OUTPUT
    if args.both_variants:
        default_output = BOTH_OUTPUT
    default_output = default_output.with_name(default_output.name + suffix)
    output = (args.output or default_output).resolve()
    reference = args.reference.resolve()
    try:
        plan = build_comparison(
            args.trainer_root.resolve(),
            reference,
            output,
            smoke=args.smoke,
            confirmation=args.confirmation,
            seed=args.seed,
            circular_replay=args.circular_replay,
            both_variants=args.both_variants,
        )
        if not args.run:
            print(json.dumps(plan, indent=2))
            return 0
        check_output_location(output)
        return run_comparison(
            plan,
            reference,
            output,
            prepare_trainer=prepare_trainer,
            summarize=summarize,
            label_key="name",
        )
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
