"""Preview or run a nominal DRLR(DP) environment-count sweep."""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

from omegaconf import OmegaConf

from learning.publication.io import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "pointmass": ROOT / "configs/research/pointmass_baseline.json",
    "reacher-hard": ROOT / "configs/research/reacher_hard_baseline.json",
}


def path_override(key, path):
    return f"{key}={json.dumps(str(path), ensure_ascii=False)}"


def build_plan(
    settings, output, device, supplied_checkpoint, *, supplied_bootstrap=None
):
    if supplied_bootstrap is not None and supplied_checkpoint is None:
        raise ValueError("Reusing a bootstrap requires its matching DP checkpoint")
    data = output / "data"
    dp_dir = output / "dp"
    bootstrap_dir = supplied_bootstrap or output / "bootstrap"
    checkpoint = supplied_checkpoint or dp_dir / "models/final_model.pkl"
    task = settings["task"]
    raw_dataset = f"dataset={settings['raw_dataset']}"
    processed_dataset = f"dataset={settings['processed_dataset']}"

    def job(module, directory, *overrides):
        return {
            "directory": str(directory),
            "command": [
                sys.executable,
                "-m",
                f"workflows.{module}",
                f"task={task}",
                f"contract={task}",
                "runtime.dry_run=false",
                f"runtime.device={device}",
                path_override("runtime.data_root", data),
                path_override("hydra.run.dir", directory),
                *overrides,
            ],
        }

    setup = []
    if supplied_checkpoint is None:
        setup = [
            job(
                "collect_demos",
                output / "collect",
                raw_dataset,
                f"seed={settings['expert_seed_start']}",
                f"collector.episodes={settings['expert_episodes']}",
            ),
            job(
                "prepare_dataset",
                output / "prepare",
                raw_dataset,
                path_override("transform.output_path", data / task / "processed/v1"),
                f"transform.dataset_id={task}_processed_v1",
            ),
            job(
                "train_dp",
                dp_dir,
                processed_dataset,
                f"seed={settings['dp_seed']}",
                *(
                    f"il.{key}={json.dumps(value, separators=(',', ':'))}"
                    for key, value in settings.get("dp", {}).items()
                ),
            ),
        ]
    phase_one = (
        processed_dataset,
        path_override("il.checkpoint", checkpoint),
        "recursive.levels=[0.0]",
    )
    if supplied_bootstrap is None:
        setup.append(
            job(
                "drlr_baseline_stage",
                bootstrap_dir,
                *phase_one,
                "+drlr_baseline.mode=bootstrap",
                f"rl.num_envs={settings['bootstrap_batch_size']}",
            )
        )

    budget = settings["transitions"]
    warmup_transitions = settings.get("warmup_transitions")
    update_reference_width = settings.get("update_reference_num_envs")
    update_overrides = [
        f"+rl.{name}={settings[name]}"
        for name in ("warmup_batch_size", "warmup_gradient_steps")
        if name in settings
    ]
    if "batch_size" in settings:
        update_overrides.append(f"rl.batch_size={settings['batch_size']}")
    update_overrides.extend(
        f"rl.{name}={json.dumps(settings[name], separators=(',', ':'))}"
        for name in (
            "actor_hidden_sizes",
            "critic_hidden_sizes",
            "actor_learning_rate",
            "memory_size",
        )
        if name in settings
    )
    update_overrides.extend(
        f"+rl.flash_critic.{key}={value}"
        for key, value in settings.get("flash_critic", {}).items()
    )
    learning_overrides = {
        key: settings[key]
        for key in ("actor_learning_rate", "flash_critic", "memory_size")
        if key in settings
    }
    flow_overrides = []
    if "flow_artifact" in settings:
        flow_overrides = [
            path_override("+drlr_baseline.flow_artifact", settings["flow_artifact"]),
            f"+drlr_baseline.flow_sha256={settings['flow_sha256']}",
        ]
        if "flow_admission_count" in settings:
            flow_overrides.append(
                f"+drlr_baseline.flow_admission_count={settings['flow_admission_count']}"
            )
    expected_updates = {}
    if update_reference_width is not None:
        gradient_steps = settings["gradient_steps"]
        update_overrides.extend(
            [
                f"+rl.update_reference_num_envs={update_reference_width}",
                f"rl.gradient_steps={gradient_steps}",
            ]
        )
        expected_updates = {
            "expected_gradient_updates": {
                "warmup": (
                    warmup_transitions
                    * settings.get("warmup_gradient_steps", 1)
                    // update_reference_width
                ),
                "post_warmup": (
                    (budget - warmup_transitions)
                    * gradient_steps
                    // update_reference_width
                ),
            }
        }
    arms = []
    for width in settings["num_envs"]:
        warmup = (
            [f"rl.warmup_vector_steps={warmup_transitions // width}"]
            if warmup_transitions is not None
            else []
        )
        for seed in settings["seeds"]:
            directory = output / f"envs_{width:04d}" / f"seed_{seed}"
            worker = job(
                "drlr_baseline_stage",
                directory,
                *phase_one,
                "+drlr_baseline.mode=train",
                path_override("+drlr_baseline.bootstrap_dir", bootstrap_dir),
                f"rl.num_envs={width}",
                f"seed={seed}",
                f"rl.budget.value={budget}",
                f"rl.evaluation_gate.minimum_transitions={budget}",
                *warmup,
                *update_overrides,
                *flow_overrides,
                *(
                    f"+drlr_baseline.{key}={settings[key]}"
                    for key in (
                        "evaluation_episodes",
                        "curve_seed_start",
                        "endpoint_seed_start",
                        "curve_checkpoints",
                        "curve_checkpoint_alignment",
                        "curve_success_threshold",
                        "profile_start_transitions",
                        "profile_probe_transitions",
                        "profile_optimizer",
                        "profile_precision_repeats",
                        "profile_precision_batches",
                        "target_dp_precision",
                    )
                    if key in settings
                ),
            )
            if learning_overrides:
                worker["learning_overrides"] = learning_overrides
            if "target_dp_precision" in settings:
                worker["target_dp_precision"] = settings["target_dp_precision"]
            if flow_overrides:
                worker["flow_sha256"] = settings["flow_sha256"]
                if "flow_admission_count" in settings:
                    worker["flow_admission_count"] = settings["flow_admission_count"]
            arms.append({**worker, "num_envs": width, "seed": seed, **expected_updates})
    return {
        "settings": settings,
        "device": device,
        "checkpoint": str(checkpoint),
        "setup": setup,
        "arms": arms,
    }


def execute_job(job):
    directory = Path(job["directory"])
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Running {directory}", flush=True)
    with (directory / "terminal.log").open("w", encoding="utf-8") as log:
        return subprocess.run(
            job["command"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
        ).returncode


def arm_result(arm, returncode, settings):
    row = {key: arm[key] for key in ("num_envs", "seed", "directory")}
    if "variant" in arm:
        row.update(variant=arm["variant"], optimizer_schedule=arm["optimizer_schedule"])
    row["returncode"] = returncode
    if returncode:
        return {**row, "outcome": "execution_error"}
    try:
        summary = read_json(Path(arm["directory"]) / "summary.json")
        endpoint = summary["endpoint"]
        if (
            summary["transitions"] != settings["transitions"]
            or summary["num_envs"] != arm["num_envs"]
            or summary["seed"] != arm["seed"]
            or endpoint["evaluation_policy"] != "learner_only"
            or endpoint["seed_start"] != settings["endpoint_seed_start"]
            or endpoint["episodes"] != settings["evaluation_episodes"]
            or not 0 <= endpoint["success_rate"] <= 1
        ):
            raise ValueError("Arm summary differs from the sweep plan")
        if "expected_gradient_updates" in arm:
            expected = sum(arm["expected_gradient_updates"].values())
            if (
                summary["gradient_updates"] != expected
                or endpoint["gradient_updates"] != expected
            ):
                raise ValueError("Arm did not complete the matched update budget")
        if "target_dp_precision" in arm and (
            summary["target_dp_precision"] != arm["target_dp_precision"]
        ):
            raise ValueError("Arm target DP precision differs from the sweep plan")
        if "variant" in arm:
            rl = read_json(Path(arm["directory"]) / "stage_config.json")["rl"]
            schedule = arm["optimizer_schedule"]
            update_scale = arm["num_envs"] / rl["update_reference_num_envs"]
            if (
                rl["batch_size"] != schedule["batch_size"]
                or rl["warmup_batch_size"] != schedule["warmup_batch_size"]
                or rl["gradient_steps"] * update_scale
                != schedule["updates_per_vector_step"]
                or rl["warmup_gradient_steps"] * update_scale
                != schedule["warmup_updates_per_vector_step"]
            ):
                raise ValueError("Arm optimizer schedule differs from the sweep plan")
            if any(
                rl[key] != value
                for key, value in arm.get("learning_overrides", {}).items()
            ):
                raise ValueError("Arm learning settings differ from the sweep plan")
        for key in (
            "flow_sha256",
            "flow_admission_count",
            "random_admission_probability",
        ):
            if key in arm and summary["replay_admission"][key] != arm[key]:
                raise ValueError("Arm replay admission differs from the sweep plan")
        if "flow_admission_count" in arm:
            admission = summary["replay_admission"]
            post_warmup = settings["transitions"] - settings["warmup_transitions"]
            expected = post_warmup // arm["num_envs"] * arm["flow_admission_count"]
            if (
                admission["considered"] != post_warmup
                or admission["admitted"] != expected
            ):
                raise ValueError(
                    "Flow did not fill its fixed post-warmup admission budget"
                )
        outcome = "passed_gate" if summary["accepted"] else "missed_gate"
        return {**row, **summary, "outcome": outcome}
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {**row, "outcome": "invalid_summary", "error": str(error)}


def run_sweep(plan, output):
    for job in plan["setup"]:
        if execute_job(job):
            print(f"Setup failed. See {job['directory']}/terminal.log", file=sys.stderr)
            return 1
    results = []
    settings = plan["settings"]
    for arm in plan["arms"]:
        row = arm_result(arm, execute_job(arm), settings)
        results.append(row)
        write_json(output / "sweep_results.json", results)
        print(f"{arm['directory']} → {row['outcome']}", flush=True)
    render(results, settings["transitions"], output, settings["task_label"])
    print(f"Success plot → {output / 'learner_success_vs_envs.png'}", flush=True)
    return int(
        any(row["outcome"] in {"execution_error", "invalid_summary"} for row in results)
    )


def check_output_location(output):
    if (
        output.is_relative_to(ROOT)
        and subprocess.run(
            ["git", "check-ignore", "--quiet", "--", f"{output}/"],
            cwd=ROOT,
            check=False,
        ).returncode
    ):
        raise ValueError(
            "Write sweep outputs under runs/, another ignored directory, or outside Git"
        )


def render(results, transitions, output, task_label):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compare_admission = any("replay_admission" in row for row in results)
    groups = {}
    for row in results:
        schedule = row.get("optimizer_schedule", {})
        key = (
            row["num_envs"],
            schedule.get("updates_per_vector_step", 0),
            schedule.get("batch_size", 0),
            row.get("variant", "") if compare_admission else "",
        )
        groups.setdefault(key, []).append(row)
    keys = sorted(groups)
    replay_sweep = any(batch for _, _, batch, _ in keys)
    widths = [width for width, _, _, _ in keys]
    positions = list(range(len(keys))) if replay_sweep else widths
    figure, axis = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
    points = []
    for position, key in zip(positions, keys, strict=True):
        arms = groups[key]
        values = [
            100 * row["endpoint"]["success_rate"] for row in arms if "endpoint" in row
        ]
        if values:
            axis.scatter([position] * len(values), values, color="#3a8b8b", alpha=0.55)
            points.append(
                (position, mean(values), stdev(values) if len(values) > 1 else 0)
            )
        if len(values) < len(arms):
            axis.text(
                position,
                0.02,
                f"{len(values)}/{len(arms)} complete",
                ha="center",
                transform=axis.get_xaxis_transform(),
                fontsize=8,
            )
    if points:
        counts, averages, deviations = zip(*points, strict=True)
        axis.errorbar(
            counts,
            averages,
            yerr=deviations,
            marker="o",
            linestyle="none" if replay_sweep else "-",
            color="#123f45",
            capsize=4,
            label="Mean ± sample SD",
        )
        axis.legend(loc="best")
    if compare_admission:
        labels = []
        show_schedule = len({key[:3] for key in keys}) > 1
        for key in keys:
            admission = groups[key][0].get("replay_admission", {})
            if "flow_sha256" in admission:
                label = "SuperSample flow"
            elif "random_admission_probability" in admission:
                label = "Rate-matched random"
            else:
                label = "Ordinary replay"
            if show_schedule:
                width, updates, batch, _ = key
                label = f"{width:,} envs · {updates:g} × {batch:,}\n{label}"
            labels.append(label)
        xlabel = (
            "Parallel environments, updates × minibatch size, and replay admission"
            if show_schedule
            else "Online replay admission"
        )
        filename = "learner_success_vs_schedule.png"
    elif replay_sweep:
        labels = [
            f"{width:,} envs\n{updates:g} × {batch:,}"
            for width, updates, batch, _ in keys
        ]
        xlabel = "Parallel environments and updates × minibatch size"
        filename = "learner_success_vs_schedule.png"
    else:
        axis.set_xscale("log", base=2)
        labels = [f"{width:,}" for width in widths]
        xlabel = "Parallel environments"
        filename = "learner_success_vs_envs.png"
    axis.set_xticks(positions, labels=labels)
    axis.set(
        ylim=(-3, 103),
        xlabel=xlabel,
        ylabel="Learner-only success (%)",
        title=f"{task_label} DRLR at {transitions:,} training transitions",
    )
    axis.grid(alpha=0.2)
    figure.savefig(output / filename, dpi=180)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=PROFILES, default="pointmass")
    parser.add_argument("--envs", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--transitions", type=int)
    parser.add_argument(
        "--warmup-transitions",
        type=int,
        help="Use the same critic-only transition budget at every width",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", type=Path, help="Reuse a compatible DP export")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true", help="Execute the sweep")
    args = parser.parse_args(argv)
    defaults = read_json(PROFILES[args.task])
    envs = args.envs if args.envs is not None else defaults["num_envs"]
    seeds = args.seeds if args.seeds is not None else defaults["seeds"]
    budget = (
        args.transitions if args.transitions is not None else defaults["transitions"]
    )
    widths = sorted(set(envs))
    if min(widths) < 1 or len(widths) != len(envs):
        parser.error("Environment counts must be distinct and positive")
    if min(seeds) < 0 or max(seeds) >= 2**31 or len(set(seeds)) != len(seeds):
        parser.error("Use distinct training seeds in [0, 2^31)")
    max_warmup = args.warmup_transitions
    if max_warmup is None:
        stock = OmegaConf.load(ROOT / "configs/rl/drlr2_sac.yaml").warmup_vector_steps
        max_warmup = stock * max(widths)
    elif max_warmup < 0 or any(max_warmup % width for width in widths):
        parser.error(
            "Warmup transitions must be nonnegative and divisible by each width"
        )
    if any(budget % width for width in widths):
        parser.error("The training transition budget must be divisible by each width")
    if budget <= max_warmup:
        parser.error(
            f"The training budget must exceed {max_warmup:,} warmup transitions"
        )

    output = (
        (args.output or Path(f"runs/supersample/{args.task}-baseline"))
        .expanduser()
        .resolve()
    )
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    settings = {
        **defaults,
        "num_envs": widths,
        "seeds": seeds,
        "transitions": budget,
        "warmup_transitions": args.warmup_transitions,
    }
    plan = build_plan(settings, output, args.device, checkpoint)
    if not args.run:
        print(json.dumps(plan, indent=2))
        return 0
    if importlib.util.find_spec("matplotlib") is None:
        parser.error("The success plot requires the publication extra (Matplotlib)")
    if checkpoint and not (
        checkpoint.is_file() and checkpoint.with_suffix(".json").is_file()
    ):
        parser.error("A supplied DP checkpoint requires its matching JSON sidecar")
    try:
        check_output_location(output)
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Choose a fresh output directory: {output}")
    except ValueError as error:
        parser.error(str(error))
    write_json(output / "sweep_plan.json", plan)
    return run_sweep(plan, output)


if __name__ == "__main__":
    raise SystemExit(main())
