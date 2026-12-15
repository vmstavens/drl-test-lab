"""Run paired ReacherHard baseline seeds within an overnight window."""

import argparse
import fcntl
import hashlib
import json
import math
import time
from itertools import count, groupby
from pathlib import Path
from statistics import median

from learning.publication.io import digest, read_json, write_json
from tools.run_drlr_baseline import (
    PROFILES,
    ROOT,
    arm_result,
    build_plan,
    check_output_location,
    execute_job,
    path_override,
    render,
)

MATCHED_UPDATES_PROFILE = ROOT / "configs/research/reacher_hard_matched_updates.json"
REPLAY_VOLUME_PROFILE = ROOT / "configs/research/reacher_hard_replay_volume.json"
SUPERSAMPLE_PROFILE = ROOT / "configs/research/reacher_hard_supersample.json"
FLOW_VARIANT = "u16-b512-flow"
RANDOM_ADMISSION_OVERRIDE = "+drlr_baseline.random_admission_probability="


def build_campaign(settings, output, reference):
    checkpoint = reference / "dp/models/final_model.pkl"
    sidecar = checkpoint.with_suffix(".json")
    bootstrap = reference / "bootstrap"
    provenance = read_json(bootstrap / "bootstrap.json")
    fingerprint = hashlib.sha256(
        checkpoint.read_bytes() + sidecar.read_bytes()
    ).hexdigest()
    replay_hash = digest(bootstrap / "reference_replay.npz")
    if (
        provenance["dp_fingerprint"] != fingerprint
        or provenance["replay_sha256"] != replay_hash
    ):
        raise ValueError(
            "The archived DP and bootstrap replay must match their fingerprint"
        )
    if "replay_variants" in settings:
        arms = []
        for variant, optimizer in settings["replay_variants"].items():
            if "flow_artifact" in optimizer:
                from learning.sweeps.supersample import inspect_flow

                flow = Path(optimizer["flow_artifact"])
                inspect_flow(flow, provenance)
                optimizer = {**optimizer, "flow_sha256": digest(flow)}
            plan = build_plan(
                {**settings, **optimizer},
                output / variant,
                "cuda",
                checkpoint,
                supplied_bootstrap=bootstrap,
            )
            for arm in plan["arms"]:
                if "match_flow_retention" in optimizer:
                    arm["match_flow_retention"] = optimizer["match_flow_retention"]
                    arm["command"].append(RANDOM_ADMISSION_OVERRIDE + "???")
                width = arm["num_envs"]
                reference_width = settings["update_reference_num_envs"]
                utd = optimizer["gradient_steps"] / reference_width
                batch = optimizer["batch_size"]
                arms.append(
                    {
                        **arm,
                        "variant": variant,
                        "optimizer_schedule": {
                            "warmup_batch_size": settings["warmup_batch_size"],
                            "warmup_updates_per_vector_step": (
                                settings["warmup_gradient_steps"]
                                * width
                                / reference_width
                            ),
                            "batch_size": batch,
                            "updates_per_vector_step": utd * width,
                            "update_to_data_ratio": utd,
                            "batch_size_per_env": batch / width,
                            "replay_draws_per_transition": utd * batch,
                        },
                    }
                )
        plan = {**plan, "settings": settings, "arms": arms}
    else:
        plan = build_plan(
            settings, output, "cuda", checkpoint, supplied_bootstrap=bootstrap
        )
    width_order = -1 if "update_reference_num_envs" in settings else 1
    if settings.get("wall_time_comparison"):
        order = {
            variant: index for index, variant in enumerate(settings["replay_variants"])
        }
        seed_order = {
            seed: 1 - 2 * (index % 2) for index, seed in enumerate(settings["seeds"])
        }
        plan["arms"].sort(
            key=lambda arm: (
                arm["seed"],
                width_order
                * arm["num_envs"]
                * (
                    seed_order[arm["seed"]]
                    if settings.get("alternate_width_order")
                    else 1
                ),
                "match_flow_retention" in arm,
                seed_order[arm["seed"]] * order[arm["variant"]],
            )
        )
    else:
        plan["arms"].sort(key=lambda arm: (arm["seed"], width_order * arm["num_envs"]))
    plan["reference_fingerprint"] = fingerprint
    plan["bootstrap_replay_sha256"] = replay_hash
    plan["config_sha256"] = {
        name: digest(ROOT / "configs" / name)
        for name in (
            "train_recursive_drlr_rma.yaml",
            "rl/drlr2_sac.yaml",
            "task/reacher_hard_baseline.yaml",
            "contract/reacher_hard_baseline.yaml",
        )
    }
    return plan


def completed(row):
    return row is not None and row["outcome"] in {"passed_gate", "missed_gate"}


def arm_key(arm):
    key = arm["seed"], arm["num_envs"]
    return (*key, arm["variant"]) if "variant" in arm else key


def job_at(arm, directory):
    return {
        **arm,
        "directory": str(directory),
        "command": [
            path_override("hydra.run.dir", directory)
            if arg.startswith("hydra.run.dir=")
            else arg
            for arg in arm["command"]
        ],
    }


def run_arm(arm, settings):
    root = Path(arm["directory"])
    attempts = [root, *sorted(root.glob("attempt_*"))]
    for existing in reversed(attempts):
        provenance = existing / "provenance.json"
        if provenance.is_file() and read_json(provenance)["status"] == "succeeded":
            previous = arm_result(job_at(arm, existing), 0, settings)
            if completed(previous):
                return previous

    directory = root
    if root.exists():
        directory = next(
            candidate
            for index in count(2)
            if not (candidate := root / f"attempt_{index:03d}").exists()
        )
    job = job_at(arm, directory)
    started = time.monotonic()
    result = arm_result(job, execute_job(job), settings)
    result["job_seconds"] = time.monotonic() - started
    return result


def paired_results(results, arms):
    paired = []
    for _, group in groupby(arms, key=lambda arm: arm["seed"]):
        rows = [results.get(arm_key(arm)) for arm in group]
        if all(completed(row) for row in rows):
            paired.extend(rows)
    return paired


def report_time_to_success(rows, threshold):
    groups = {}
    for row in rows:
        groups.setdefault((row["num_envs"], row["variant"]), []).append(row)
    for (width, variant), group in sorted(groups.items()):
        times = [
            row["wall_seconds_to_sustained_success"]
            for row in group
            if row.get("wall_seconds_to_sustained_success") is not None
            and row["endpoint"]["success_rate"] >= threshold
        ]
        line = (
            f"{width:,} envs | {variant} | "
            f"{len(times)}/{len(group)} seeds reached and ended at ≥{threshold:.0%}"
        )
        if times:
            line += (
                f" | median time to sustained {threshold:.0%}: {median(times):.1f} s"
            )
        print(line, flush=True)


def match_random_admission(arm, flow, settings):
    admission = flow["replay_admission"]
    considered = admission["considered"]
    admitted = admission["admitted"]
    if (
        considered != settings["transitions"] - settings["warmup_transitions"]
        or not 0 <= admitted <= considered
    ):
        raise ValueError("Flow retention differs from the matched post-warmup budget")
    rate = admitted / considered
    return {
        **arm,
        "random_admission_probability": rate,
        "command": [
            f"{RANDOM_ADMISSION_OVERRIDE}{rate}"
            if arg.startswith(RANDOM_ADMISSION_OVERRIDE)
            else arg
            for arg in arm["command"]
        ],
    }


def run_campaign(plan, output, hours):
    settings = plan["settings"]
    results_path = output / "sweep_results.json"
    saved = read_json(results_path) if results_path.is_file() else []
    results = {arm_key(row): row for row in saved}
    deadline = time.monotonic() + 3600 * hours
    durations = []
    for seed, group in groupby(plan["arms"], key=lambda arm: arm["seed"]):
        arms = list(group)
        pending = [arm for arm in arms if not completed(results.get(arm_key(arm)))]
        if not pending:
            continue
        remaining = deadline - time.monotonic()
        # A seed already in progress needs fewer jobs and gets finished first.
        if remaining <= 0 or (
            len(pending) == len(arms) and remaining < max(durations, default=0)
        ):
            print(f"Overnight window ending before seed {seed}", flush=True)
            break
        started = time.monotonic()
        for arm in pending:
            if "match_flow_retention" in arm:
                source_key = (arm["seed"], arm["num_envs"], arm["match_flow_retention"])
                flow = results.get(source_key)
                if completed(flow):
                    row = run_arm(match_random_admission(arm, flow, settings), settings)
                else:
                    row = {
                        **{
                            key: arm[key]
                            for key in ("seed", "num_envs", "variant", "directory")
                        },
                        "outcome": "missing_flow_retention",
                    }
            else:
                row = run_arm(arm, settings)
            results[arm_key(arm)] = row
            write_json(results_path, [results[key] for key in sorted(results)])
            variant = f" ({row['variant']})" if "variant" in row else ""
            print(
                f"Seed {seed}, {row['num_envs']:,} envs{variant} → {row['outcome']}",
                flush=True,
            )
        if not any(completed(results[arm_key(arm)]) for arm in arms):
            print(
                f"Every arm for seed {seed} failed. See the per-arm terminal logs.",
                flush=True,
            )
            break
        if len(pending) == len(arms) and all(
            completed(results[arm_key(arm)]) for arm in arms
        ):
            durations.append(time.monotonic() - started)
        paired = paired_results(results, plan["arms"])
        if paired:
            render(paired, settings["transitions"], output, settings["task_label"])
    paired = paired_results(results, plan["arms"])
    if paired:
        render(paired, settings["transitions"], output, settings["task_label"])
        if settings.get("wall_time_comparison"):
            report_time_to_success(paired, settings["curve_success_threshold"])
    print(
        f"Completed {len({row['seed'] for row in paired})} matched seeds",
        flush=True,
    )
    return int(any(not completed(row) for row in results.values()))


def wall_time_replay_variants(profile, control, flow=None):
    variants = {}
    for name, schedule in profile["schedules"].items():
        variants[name] = {
            **control,
            "memory_size": profile["memory_size"],
            "num_envs": [schedule["num_envs"]],
            "gradient_steps": schedule["gradient_steps"],
        }
        if flow is not None and schedule.get("compare_flow"):
            variants[f"{name}-flow"] = {
                **variants[name],
                "flow_artifact": str(flow),
            }
    return variants


def main(argv=None):
    profile = read_json(PROFILES["reacher-hard"])
    defaults = profile.pop("overnight")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float)
    parser.add_argument("--start-seed", type=int)
    parser.add_argument("--max-seeds", type=int)
    parser.add_argument("--envs", type=int, nargs="+")
    parser.add_argument(
        "--transitions", type=int, help="Set the fixed training transition cap per arm"
    )
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument(
        "--match-updates",
        action="store_true",
        help="Match the 128-env optimizer updates per transition during both phases",
    )
    experiment.add_argument(
        "--replay-volume",
        action="store_true",
        help="Compare post-warmup minibatches and update counts with a shared warmup",
    )
    experiment.add_argument(
        "--wall-time",
        action="store_true",
        help="Compare large minibatches and frequent updates at equal replay volume",
    )
    experiment.add_argument(
        "--supersample-flow",
        type=Path,
        help="Compare ordinary replay and a fitted SuperSample flow using u16-b512",
    )
    experiment.add_argument(
        "--supersample-stress",
        type=Path,
        help="Compare FIFO, rate-matched random, and flow admission at 250,000 slots",
    )
    experiment.add_argument(
        "--supersample-wall-time",
        type=Path,
        help="Compare FIFO and flow at 2,048 envs against the 1,024-env FIFO baseline",
    )
    experiment.add_argument(
        "--supersample-half-flow",
        type=Path,
        help="Compare FIFO and half-admission flow at 2,048 envs with 16 updates",
    )
    parser.add_argument(
        "--variants", nargs="+", help="Select minibatch and update configurations"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("runs/supersample/reacher-hard-reference"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true", help="Execute the planned seeds")
    parser.add_argument(
        "--resume", action="store_true", help="Continue the same saved campaign"
    )
    args = parser.parse_args(argv)
    flow_artifact = (
        args.supersample_flow
        or args.supersample_stress
        or args.supersample_wall_time
        or args.supersample_half_flow
    )
    flow_pilot = flow_artifact is not None
    replay_campaign = args.replay_volume or args.wall_time or flow_pilot
    if args.match_updates:
        defaults.update(read_json(MATCHED_UPDATES_PROFILE))
    if replay_campaign:
        defaults.update(read_json(REPLAY_VOLUME_PROFILE))
    if flow_pilot:
        supersample = read_json(SUPERSAMPLE_PROFILE)
        defaults.update(supersample["pilot"])
    wide_flow_comparison = args.supersample_wall_time or args.supersample_half_flow
    if wide_flow_comparison:
        wall_time = supersample["wall_time"]
        if args.supersample_half_flow:
            half_flow = supersample["half_flow"]
            schedule = half_flow["schedule"]
            wall_time = {
                **wall_time,
                "schedules": {schedule: wall_time["schedules"][schedule]},
            }
        defaults["num_envs"] = sorted(
            {schedule["num_envs"] for schedule in wall_time["schedules"].values()}
        )
    if args.variants and not (args.replay_volume or args.wall_time):
        parser.error("--variants requires --replay-volume or --wall-time")
    hours = args.hours if args.hours is not None else defaults["hours"]
    start_seed = (
        args.start_seed if args.start_seed is not None else defaults["start_seed"]
    )
    max_seeds = args.max_seeds if args.max_seeds is not None else defaults["max_seeds"]
    envs = args.envs if args.envs is not None else defaults["num_envs"]
    warmup = defaults["warmup_transitions"]
    default_budget = profile["transitions"]
    budget = default_budget if args.transitions is None else args.transitions
    widths = sorted(set(envs))
    stop_seed = start_seed + max_seeds
    if not math.isfinite(hours) or hours <= 0:
        parser.error("The overnight window must be a positive number of hours")
    if not 0 <= start_seed < stop_seed <= 2**31:
        parser.error("Choose a positive seed count and seeds in [0, 2^31)")
    if len(widths) != len(envs) or min(widths) < 1:
        parser.error("Environment counts must be distinct and positive")
    if wide_flow_comparison and widths != defaults["num_envs"]:
        parser.error(
            f"This SuperSample comparison uses fixed widths {defaults['num_envs']}"
        )
    if budget <= warmup:
        parser.error("The training transition cap must exceed the warmup budget")
    if any(warmup % width or budget % width for width in widths):
        parser.error("The warmup and training budgets must divide evenly by each width")

    settings = {
        **profile,
        "num_envs": widths,
        "seeds": list(range(start_seed, stop_seed)),
        "warmup_transitions": warmup,
        "transitions": budget,
        "curve_checkpoints": (
            budget * profile["curve_checkpoints"] + default_budget - 1
        )
        // default_budget,
    }
    campaign = "reacher-hard-overnight"
    if args.match_updates:
        settings.update(
            update_reference_num_envs=defaults["update_reference_num_envs"],
            gradient_steps=defaults["gradient_steps"],
        )
        campaign = "reacher-hard-matched-updates"
    if replay_campaign:
        if wide_flow_comparison:
            flow_path = flow_artifact.expanduser().resolve()
            replay_variants = wall_time_replay_variants(
                wall_time,
                defaults["variants"]["u16-b512"],
                None if args.supersample_half_flow else flow_path,
            )
            if args.supersample_half_flow:
                replay_variants[f"{schedule}-half-flow"] = {
                    **replay_variants[schedule],
                    "flow_artifact": str(flow_path),
                    "flow_admission_count": half_flow["admitted_per_step"],
                }
        elif flow_pilot:
            control = defaults["variants"]["u16-b512"]
            if args.supersample_stress:
                control = {**control, **supersample["stress"]}
                if max(widths) > control["memory_size"]:
                    parser.error("The online buffer must hold at least one vector step")
            replay_variants = {
                "u16-b512": control,
                FLOW_VARIANT: {
                    **control,
                    "flow_artifact": str(flow_artifact.expanduser().resolve()),
                },
            }
            if args.supersample_stress:
                replay_variants["u16-b512-random"] = {
                    **control,
                    "match_flow_retention": FLOW_VARIANT,
                }
        else:
            variants = (
                args.variants
                or defaults[
                    "wall_time_variants" if args.wall_time else "screening_variants"
                ]
            )
            if len(set(variants)) != len(variants) or any(
                name not in defaults["variants"] for name in variants
            ):
                parser.error(
                    f"Choose distinct variants from {', '.join(defaults['variants'])}"
                )
            replay_variants = {name: defaults["variants"][name] for name in variants}
        settings.update(
            update_reference_num_envs=defaults["update_reference_num_envs"],
            warmup_gradient_steps=defaults["warmup_gradient_steps"],
            warmup_batch_size=defaults["warmup_batch_size"],
            replay_variants=replay_variants,
        )
        campaign = "reacher-hard-replay-volume"
    if args.wall_time:
        settings["wall_time_comparison"] = True
        campaign = "reacher-hard-wall-time"
    if wide_flow_comparison:
        settings.update(
            wall_time_comparison=True,
            alternate_width_order=True,
            curve_checkpoint_alignment=wall_time["curve_checkpoint_alignment"],
        )
        campaign = (
            "reacher-hard-supersample-half-flow"
            if args.supersample_half_flow
            else "reacher-hard-supersample-wall-time"
        )
    elif flow_pilot:
        settings["wall_time_comparison"] = True
        campaign = (
            "reacher-hard-supersample-stress"
            if args.supersample_stress
            else "reacher-hard-supersample-flow-pilot"
        )
    output = (args.output or Path("runs/supersample") / campaign).expanduser().resolve()
    try:
        plan = build_campaign(settings, output, args.reference.expanduser().resolve())
        if not args.run:
            print(json.dumps({"hours": hours, **plan}, indent=2))
            return 0
        check_output_location(output)
        if args.resume and not (output / "sweep_plan.json").is_file():
            raise ValueError(f"No saved campaign at {output}")
        output.mkdir(parents=True, exist_ok=args.resume)
        with (output / ".campaign.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan_path = output / "sweep_plan.json"
            if args.resume and read_json(plan_path) != plan:
                raise ValueError(
                    "Resume requires the original seeds, widths, settings and reference"
                )
            if not args.resume:
                write_json(plan_path, plan)
            return run_campaign(plan, output, hours)
    except BlockingIOError:
        parser.error(f"A campaign is already running at {output}")
    except FileExistsError:
        parser.error(f"Choose a fresh output directory or use --resume for {output}")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
