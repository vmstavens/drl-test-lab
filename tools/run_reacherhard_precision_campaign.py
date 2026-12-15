"""Qualify and conditionally confirm BF16 critic-target inference."""

import argparse
import fcntl
import json
import math
from pathlib import Path
from statistics import median

from learning.publication.io import read_json, write_json
from tools.run_drlr_baseline import PROFILES, check_output_location
from tools.run_reacherhard_overnight import (
    REPLAY_VOLUME_PROFILE,
    SUPERSAMPLE_PROFILE,
    arm_key,
    build_campaign,
    completed,
    run_arm,
    wall_time_replay_variants,
)


def build_precision_campaign(output, reference):
    settings = read_json(PROFILES["reacher-hard"])
    overnight = settings.pop("overnight")
    replay = read_json(REPLAY_VOLUME_PROFILE)
    supersample = read_json(SUPERSAMPLE_PROFILE)
    control = wall_time_replay_variants(
        supersample["wall_time"], replay["variants"]["u16-b512"]
    )["u16-b512"]
    campaign = supersample["target_precision_campaign"]
    stages = {
        "qualification": campaign["qualification_seeds"],
        "confirmation": campaign["confirmation_seeds"],
    }
    settings.update(
        seeds=[*stages["qualification"], *stages["confirmation"]],
        num_envs=control["num_envs"],
        warmup_transitions=overnight["warmup_transitions"],
        update_reference_num_envs=replay["update_reference_num_envs"],
        warmup_gradient_steps=replay["warmup_gradient_steps"],
        warmup_batch_size=replay["warmup_batch_size"],
        curve_checkpoint_alignment=supersample["wall_time"][
            "curve_checkpoint_alignment"
        ],
        wall_time_comparison=True,
        replay_variants={
            name: {**control, "target_dp_precision": name} for name in ("fp32", "bf16")
        },
    )
    return {**build_campaign(settings, output, reference), "stages": stages}


def eligible_time(row, threshold):
    seconds = row.get("wall_seconds_to_sustained_success")
    if (
        row["endpoint"]["success_rate"] >= threshold
        and seconds is not None
        and math.isfinite(seconds)
        and seconds > 0
    ):
        return seconds
    return None


def evaluate_pairs(rows, threshold):
    by_seed = {}
    for row in rows:
        by_seed.setdefault(row["seed"], {})[row["variant"]] = row
    pairs = []
    for seed, pair in sorted(by_seed.items()):
        full, reduced = pair["fp32"], pair["bf16"]
        full_seconds, reduced_seconds = (
            eligible_time(row, threshold) for row in (full, reduced)
        )
        pairs.append(
            {
                "seed": seed,
                "fp32_seconds": full_seconds,
                "bf16_seconds": reduced_seconds,
                "fp32_held_out": full["endpoint"]["success_rate"],
                "bf16_held_out": reduced["endpoint"]["success_rate"],
                "fp32_promoted": full["outcome"] == "passed_gate",
                "bf16_promoted": reduced["outcome"] == "passed_gate",
            }
        )
    deltas = [
        pair["bf16_seconds"] - pair["fp32_seconds"]
        for pair in pairs
        if pair["fp32_seconds"] is not None and pair["bf16_seconds"] is not None
    ]
    wins = sum(delta < 0 for delta in deltas)
    promotions = {
        name: sum(pair[f"{name}_promoted"] for pair in pairs)
        for name in ("fp32", "bf16")
    }
    reasons = []
    if len(deltas) != len(pairs):
        reasons.append("At least one arm missed sustained or held-out success.")
    if promotions["bf16"] < promotions["fp32"]:
        reasons.append("BF16 passed fewer promotion gates than FP32.")
    if wins <= len(pairs) // 2:
        reasons.append(
            "BF16 was faster on fewer than a strict majority of paired seeds."
        )
    return {
        "passed": not reasons,
        "reasons": reasons,
        "bf16_faster_pairs": wins,
        "median_paired_bf16_minus_fp32_seconds": median(deltas) if deltas else None,
        "promotions": promotions,
        "pairs": pairs,
    }


def run_precision_campaign(plan, output):
    settings = plan["settings"]
    results_path = output / "sweep_results.json"
    report_path = output / "campaign_report.json"
    saved = read_json(results_path) if results_path.is_file() else []
    results = {arm_key(row): row for row in saved}
    report = {"status": "running", "stages": {}}
    write_json(report_path, report)
    for stage in ("qualification", "confirmation"):
        seeds = plan["stages"][stage]
        arms = [arm for arm in plan["arms"] if arm["seed"] in seeds]
        print(f"{stage.capitalize()} on seeds {seeds}", flush=True)
        for arm in arms:
            key = arm_key(arm)
            if completed(results.get(key)):
                continue
            for attempt in range(2):
                row = run_arm(arm, settings)
                results[key] = row
                write_json(results_path, [results[key] for key in sorted(results)])
                print(
                    f"Seed {row['seed']} {row['variant']} → {row['outcome']}",
                    flush=True,
                )
                if completed(row) or row["outcome"] != "execution_error":
                    break
                if attempt == 0:
                    print("Retrying worker once.", flush=True)
            if not completed(row):
                report.update(
                    status="worker_failed", failed_arm=row, active_stage=stage
                )
                write_json(report_path, report)
                print(
                    f"Worker failed. See {Path(row['directory']) / 'terminal.log'}",
                    flush=True,
                )
                return 1
        stage_result = evaluate_pairs(
            [results[arm_key(arm)] for arm in arms], settings["curve_success_threshold"]
        )
        report["stages"][stage] = stage_result
        if not stage_result["passed"]:
            report["status"] = f"{stage}_did_not_pass"
        elif stage == "confirmation":
            report["status"] = "confirmed_on_reacherhard"
        write_json(report_path, report)
        for reason in stage_result["reasons"]:
            print(reason, flush=True)
        if not stage_result["passed"]:
            break
    print(f"Campaign {report['status']} → {report_path}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("runs/supersample/reacher-hard-reference"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/supersample/reacher-hard-precision-campaign"),
    )
    parser.add_argument("--run", action="store_true", help="Execute the campaign")
    parser.add_argument("--resume", action="store_true", help="Reuse completed workers")
    args = parser.parse_args(argv)
    if args.resume and not args.run:
        parser.error("--resume requires --run")
    output = args.output.expanduser().resolve()
    try:
        plan = build_precision_campaign(output, args.reference.expanduser().resolve())
        if not args.run:
            print(json.dumps(plan, indent=2))
            return 0
        check_output_location(output)
        plan_path = output / "sweep_plan.json"
        if args.resume and not plan_path.is_file():
            raise ValueError(f"No saved campaign at {output}")
        output.mkdir(parents=True, exist_ok=args.resume)
        with (output / ".campaign.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.resume:
                if read_json(plan_path) != plan:
                    raise ValueError(
                        "Resume requires the original campaign plan and reference"
                    )
            else:
                write_json(plan_path, plan)
            return run_precision_campaign(plan, output)
    except BlockingIOError:
        parser.error(f"A campaign is already running at {output}")
    except FileExistsError:
        parser.error(f"Choose a fresh output directory or use --resume for {output}")
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
