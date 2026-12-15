"""Plan or manually run the nominal DLO insertion DRLR environment-count sweep."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

if __package__:
    from tools.plot_dlo_env_sweep import render, summarize, validate_plans
else:
    from plot_dlo_env_sweep import render, summarize, validate_plans

ENV_COUNTS = (8192, 4096, 2048, 1024, 512, 256, 128)
MAX_TRANSITIONS = 50_000_000
EVALUATION_INTERVAL = MAX_TRANSITIONS // (10 * ENV_COUNTS[0]) * ENV_COUNTS[0]
TRANSITIONS = 10 * EVALUATION_INTERVAL
WARMUP_TRANSITIONS = 512_000
RL = "sweep.drlr2"
GATE = f"{RL}.evaluation_gate"


def build_plan(seed, env_counts, *, transition_cap=TRANSITIONS):
    plan = []
    for count in ENV_COUNTS:
        if count not in env_counts:
            continue
        if transition_cap <= 0 or transition_cap % count:
            raise ValueError(
                f"Transition cap must contain full {count}-environment steps"
            )
        warmup_steps = (WARMUP_TRANSITIONS + count - 1) // count
        plan.append(
            {
                "num_envs": count,
                "seed": seed,
                "vector_steps": transition_cap // count,
                "transition_cap": transition_cap,
                "warmup_vector_steps": warmup_steps,
                "warmup_transitions": warmup_steps * count,
                "warp_collision_capacity": 128 * count,
            }
        )
    return plan


def training_command(
    arm,
    checkpoint,
    output,
    *,
    bootstrap_replay=None,
    bootstrap_batch_size=None,
    evaluation_interval=EVALUATION_INTERVAL,
    success_threshold=0.95,
):
    replay = bootstrap_replay or output.parent / "bootstrap" / "reference.npz"
    return [
        sys.executable,
        "-u",
        "-m",
        "workflows.train_recursive_drlr_rma",
        "runtime.dry_run=false",
        "runtime.device=cuda",
        "runtime.notifications.enabled=false",
        f"hydra.run.dir={json.dumps(str(output))}",
        f"il.checkpoint={json.dumps(str(checkpoint))}",
        f"dataset.path={json.dumps(str(replay))}",
        f"dataset.manifest={json.dumps(str(replay.with_suffix('.json')))}",
        f"seed={arm['seed']}",
        "sweep_mode=rma_sparse_drlr_from_scratch",
        "sweep.start_dr_level=0",
        "sweep.dr_levels=[]",
        "sweep.initial_parent_actors.rma_sparse=null",
        "sweep.bootstrap_reference.enabled=true",
        *(
            [f"sweep.bootstrap_reference.batch_size={bootstrap_batch_size}"]
            if bootstrap_batch_size is not None
            else []
        ),
        f"{RL}.num_envs={arm['num_envs']}",
        f"{RL}.budget.unit=transitions",
        f"{RL}.budget.value={arm['transition_cap']}",
        f"~{RL}.warmup_vector_steps",
        f"++{RL}.warmup.unit=transitions",
        f"++{RL}.warmup.value={WARMUP_TRANSITIONS}",
        f"{RL}.gradient_steps=2",
        f"++{RL}.naconmax={arm['warp_collision_capacity']}",
        f"{RL}.stage_reference_handoff.enabled=false",
        f"{GATE}.enabled=true",
        f"{GATE}.episodes=512",
        f"{GATE}.batch_size=64",
        f"{GATE}.progress_episodes=100",
        f"{GATE}.progress_batch_size=50",
        f"{GATE}.minimum_transitions={evaluation_interval}",
        f"{GATE}.interval_transitions={evaluation_interval}",
        f"{GATE}.success_threshold={success_threshold}",
        f"{GATE}.skip_fresh_initial_actor=true",
        f"{GATE}.accept_warmup_actor=false",
        f"{GATE}.require_acceptance=false",
        f"++{GATE}.early_stop=true",
    ]


def arm_result(arm, output, returncode):
    result = {**arm, "returncode": returncode, "directory": str(output)}
    if returncode:
        return {**result, "outcome": "execution_error"}
    summary_path = (
        output / "jobs" / f"drlr2_rma_sparse_dr000_seed{arm['seed']}" / "summary.json"
    )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        gate = summary["evaluation_gate"]
        trained = summary["trained_transitions"]
        accepted = gate["accepted"]
        if not 0 < trained <= arm["transition_cap"] or (
            not accepted and trained != arm["transition_cap"]
        ):
            raise ValueError(f"Unexpected training length of {trained} transitions")
        history = gate["history"]
        if not accepted and not any(
            item["transition_step"] == trained for item in history
        ):
            raise ValueError("Missing learner-only evaluation at the transition cap")
        progress = [
            item if item.get("phase") == "progress" else item["progress_evaluation"]
            for item in history
            if item.get("phase") == "progress" or "progress_evaluation" in item
        ]
        best = gate.get("best")
        return {
            **result,
            "outcome": "passed_gate" if accepted else "missed_gate_at_cap",
            "trained_transitions": trained,
            "gradient_updates": summary["gradient_updates"],
            "best_full_success_rate": best["success_rate"] if best else None,
            "last_progress_success_rate": progress[-1]["success_rate"]
            if progress
            else None,
            "transitions_per_second": summary["steady_state_transitions_per_second"],
            "stage_summary": str(summary_path),
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {**result, "outcome": "invalid_summary", "detail": str(error)}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trainer-root", type=Path, help="Native dlo-insertion-lab checkout"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Compatible frozen Diffusion Policy"
    )
    parser.add_argument(
        "--bootstrap-replay",
        type=Path,
        help="Existing native DP bootstrap replay with its verified JSON sidecar",
    )
    parser.add_argument(
        "--output", type=Path, help="New directory for outputs and shared replay"
    )
    seeding = parser.add_mutually_exclusive_group()
    seeding.add_argument("--seed", type=int, default=0)
    seeding.add_argument(
        "--seeds", type=int, nargs="+", help="Run several training seeds"
    )
    parser.add_argument(
        "--include-sweep",
        type=Path,
        action="append",
        default=[],
        help="Prior compatible sweep to include in the performance plot",
    )
    parser.add_argument(
        "--envs", type=int, nargs="+", choices=ENV_COUNTS, default=ENV_COUNTS
    )
    parser.add_argument(
        "--run", action="store_true", help="Execute the planned arms in order"
    )
    args = parser.parse_args(argv)
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if len(set(seeds)) != len(seeds):
        parser.error("Training seeds must be distinct")
    plan = [arm for seed in seeds for arm in build_plan(seed, args.envs)]
    multiple_seeds = len(seeds) > 1
    if not args.run:
        print(json.dumps(plan, indent=2))
        return 0

    if not args.trainer_root or not args.checkpoint or not args.output:
        parser.error("--run requires --trainer-root, --checkpoint and --output")
    root = args.trainer_root.expanduser().resolve()
    if not (root / "learning/reinforcement/compiled_drlr.py").is_file():
        parser.error("--trainer-root must point to the native DLO insertion checkout")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        parser.error(f"Missing DP checkpoint: {checkpoint}")
    with checkpoint.open("rb") as stream:
        if stream.read(43).startswith(b"version https://git-lfs.github.com/spec/v1"):
            parser.error(f"Materialize the Git LFS checkpoint first: {checkpoint}")
        stream.seek(0)
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if not (checkpoint.parent.parent / "training_metrics.json").is_file():
        parser.error("The native DP checkpoint requires its training_metrics.json")
    bootstrap_replay = None
    bootstrap_batch_size = None
    if args.bootstrap_replay:
        bootstrap_replay = args.bootstrap_replay.expanduser().resolve()
        sidecar = bootstrap_replay.with_suffix(".json")
        if not bootstrap_replay.is_file() or not sidecar.is_file():
            parser.error("--bootstrap-replay requires the replay and its JSON sidecar")
        try:
            collection = json.loads(sidecar.read_text(encoding="utf-8"))["collection"]
            bootstrap_batch_size = collection["batch_size"]
            if type(bootstrap_batch_size) is not int or bootstrap_batch_size < 1:
                raise ValueError("invalid bootstrap batch size")
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Invalid native bootstrap sidecar: {error}")
    output = args.output.expanduser().resolve()
    included = [path.expanduser().resolve() for path in args.include_sweep]
    sweep_plan = {
        "trainer_root": str(root),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "bootstrap_replay": str(bootstrap_replay) if bootstrap_replay else None,
        "evaluation_interval": EVALUATION_INTERVAL,
        "warmup_target_transitions": WARMUP_TRANSITIONS,
        "included_sweeps": [str(path) for path in included],
        "arms": plan,
    }
    if included:
        try:
            previous = [
                json.loads((path / "sweep_plan.json").read_text(encoding="utf-8"))
                for path in included
            ]
            validate_plans([*previous, sweep_plan])
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Cannot combine sweeps: {error}")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Choose a fresh output directory: {output}")

    write_json(output / "sweep_plan.json", sweep_plan)
    results = []
    for arm in plan:
        directory = output / f"envs_{arm['num_envs']:04d}"
        if multiple_seeds:
            directory /= f"seed_{arm['seed']}"
        directory.mkdir(parents=True)
        command = training_command(
            arm,
            checkpoint,
            directory,
            bootstrap_replay=bootstrap_replay or output / "bootstrap" / "reference.npz",
            bootstrap_batch_size=bootstrap_batch_size,
        )
        write_json(directory / "command.json", command)
        label = f"{arm['num_envs']:,} environments, seed {arm['seed']}"
        print(f"{label} → {directory}", flush=True)
        with (directory / "terminal.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        result = arm_result(arm, directory, process.returncode)
        results.append(result)
        write_json(output / "sweep_results.json", results)
        print(f"{label}: {result['outcome']}", flush=True)
    if multiple_seeds or included:
        render(summarize([*included, output]), output)
        print(f"Performance plot → {output / 'learner_success_mean_std.png'}")
    return int(
        any(arm["outcome"] in {"execution_error", "invalid_summary"} for arm in results)
    )


if __name__ == "__main__":
    raise SystemExit(main())
