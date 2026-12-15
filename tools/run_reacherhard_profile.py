"""Profile ReacherHard FIFO training using the archived DP."""

import argparse
import json
from pathlib import Path

from learning.publication.io import read_json, write_json
from tools.run_drlr_baseline import PROFILES, check_output_location, execute_job
from tools.run_reacherhard_overnight import (
    REPLAY_VOLUME_PROFILE,
    SUPERSAMPLE_PROFILE,
    build_campaign,
    wall_time_replay_variants,
)


def build_profile(output, reference, seed, *, optimizer=False, target_precision=False):
    settings = read_json(PROFILES["reacher-hard"])
    overnight = settings.pop("overnight")
    replay = read_json(REPLAY_VOLUME_PROFILE)
    supersample = read_json(SUPERSAMPLE_PROFILE)
    profile = supersample["fifo_profile"]
    variants = wall_time_replay_variants(
        supersample["wall_time"], replay["variants"]["u16-b512"]
    )
    if optimizer or target_precision:
        variants = {"u16-b512": variants["u16-b512"]}
    if optimizer:
        profile.update(supersample["optimizer_profile"])
    elif target_precision:
        profile.update(supersample["target_precision_profile"])
    settings.update(
        seeds=[supersample["pilot"]["start_seed"] if seed is None else seed],
        num_envs=sorted(
            {width for arm in variants.values() for width in arm["num_envs"]}
        ),
        transitions=profile["measurement_start"] + profile["measurement_transitions"],
        warmup_transitions=overnight["warmup_transitions"],
        update_reference_num_envs=replay["update_reference_num_envs"],
        warmup_gradient_steps=replay["warmup_gradient_steps"],
        warmup_batch_size=replay["warmup_batch_size"],
        curve_checkpoints=1,
        profile_start_transitions=profile["measurement_start"],
        profile_probe_transitions=profile["probe_transitions"],
        replay_variants=variants,
    )
    if optimizer:
        settings["profile_optimizer"] = True
    elif target_precision:
        settings.update(
            profile_precision_repeats=profile["repeats"],
            profile_precision_batches=profile["diagnostic_batches"],
        )
    return build_campaign(settings, output, reference)


def run_profile(plan, output):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "profile_plan.json", plan)
    results = []
    for arm in plan["arms"]:
        directory = Path(arm["directory"])
        code = execute_job(arm)
        row = {key: arm[key] for key in ("seed", "num_envs", "variant", "directory")}
        if code:
            row.update(status="execution_error", returncode=code)
        else:
            report = read_json(directory / "profile.json")
            settings = plan["settings"]
            measured = settings["transitions"] - settings["profile_start_transitions"]
            schedule = arm["optimizer_schedule"]
            if (
                report["num_envs"] != arm["num_envs"]
                or report["seed"] != arm["seed"]
                or report["measured_transitions"] != measured
                or report["measured_gradient_updates"]
                != measured * schedule["update_to_data_ratio"]
                or report["training_gradient_updates"]
                != sum(arm["expected_gradient_updates"].values())
            ):
                raise ValueError(f"Profile differs from its plan: {directory}")
            row.update(report, status="completed")
        results.append(row)
        write_json(output / "profile_results.json", results)
    print(f"Profile results → {output / 'profile_results.json'}", flush=True)
    return int(any(row["status"] != "completed" for row in results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--optimizer", action="store_true", help="Trace one warmed fused training chunk"
    )
    modes.add_argument(
        "--target-precision",
        action="store_true",
        help="Compare FP32 with BF16 networks in the frozen critic target DP",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("runs/supersample/reacher-hard-reference"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true", help="Execute the planned arms")
    args = parser.parse_args(argv)
    if args.seed is not None and not 0 <= args.seed < 2**31:
        parser.error("Use a seed in [0, 2^31)")
    name = "reacher-hard-fifo-profile"
    if args.optimizer:
        name = "reacher-hard-optimizer-profile"
    elif args.target_precision:
        name = "reacher-hard-target-precision"
    output = (args.output or Path("runs/supersample") / name).expanduser().resolve()
    try:
        plan = build_profile(
            output,
            args.reference.expanduser().resolve(),
            args.seed,
            optimizer=args.optimizer,
            target_precision=args.target_precision,
        )
        if not args.run:
            print(json.dumps(plan, indent=2))
            return 0
        check_output_location(output)
        return run_profile(plan, output)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
