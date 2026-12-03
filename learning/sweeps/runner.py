"""CPU-only planning, provenance, pilot gates and resumable subprocess execution."""

import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
import time

TASKS = (
    "CartpoleBalance",
    "CartpoleSwingup",
    "WalkerWalk",
    "Go1JoystickFlatTerrain",
    "LeapCubeRotateZAxis",
    "LeapCubeReorient",
)
METRICS = {
    "normalized_return",
    "survival_rate",
    "velocity_rmse",
    "mean_turns",
    "mean_success_events",
    "five_success_rate",
    "drop_rate",
}


def validate_spec(spec):
    if spec["schema_version"] != 1 or spec["methods"] != ["ppo", "supermimic"]:
        raise ValueError("Unsupported sweep schema or methods")
    campaign = spec.get("campaign", {})
    if campaign.get("mode", "strict") not in {"strict", "unattended"}:
        raise ValueError("Unknown campaign mode")
    if type(campaign.get("require_paired_pilot_success", False)) is not bool:
        raise ValueError("require_paired_pilot_success must be boolean")
    if (
        campaign.get("require_paired_pilot_success")
        and campaign.get("mode") != "unattended"
    ):
        raise ValueError(
            "Paired pilot gates require all pilots first (unattended mode)"
        )
    if campaign.get("mode") == "unattended":
        for key in (
            "wall_time_seconds",
            "worker_grace_seconds",
            "minimum_remaining_seconds",
        ):
            if type(campaign[key]) is not int or campaign[key] <= 0:
                raise ValueError(f"Invalid campaign.{key}")
    seeds = spec["seeds"]
    if len(seeds) != len(set(seeds)) or not seeds or spec["pilot_seed"] in seeds:
        raise ValueError("Use unique main seeds and a separate pilot seed")
    if any(
        type(x) is not int or not 0 <= x < 1_000_000
        for x in [*seeds, spec["pilot_seed"]]
    ):
        raise ValueError("Training seeds must be in [0, 1000000)")
    evaluation = spec["evaluation"]
    for key in ("episodes", "consecutive_passes"):
        if type(evaluation[key]) is not int or evaluation[key] < 1:
            raise ValueError(f"Invalid evaluation.{key}")
    a, b, n = (
        evaluation["validation_seed_start"],
        evaluation["test_seed_start"],
        evaluation["episodes"],
    )
    if min(a, b) < 1_000_000 or abs(a - b) < n:
        raise ValueError(
            "Validation and final testing must use disjoint held-out seeds"
        )
    names = [t["name"] for t in spec["tasks"]]
    if (
        not names
        or len(set(names)) != len(names)
        or any(name not in TASKS for name in names)
    ):
        raise ValueError("Invalid or duplicate sweep tasks")
    for task in spec["tasks"]:
        for key in ("transitions", "seconds", "evaluation_interval", "horizon"):
            if type(task[key]) is not int or task[key] <= 0:
                raise ValueError(f"Invalid task.{key}")
        target = task["target"]
        if not target or any(k not in {"min", "max"} for k in target):
            raise ValueError("Specify nonempty min/max performance targets")
        if not any(target.values()):
            raise ValueError("Empty performance target")
        for bounds in target.values():
            if any(k not in METRICS or not math.isfinite(v) for k, v in bounds.items()):
                raise ValueError("Invalid target metric or nonfinite threshold")
        model = {**spec["model"], **task.get("model_overrides", {})}
        for key in (
            "num_envs",
            "collect_steps",
            "warmup_iterations",
            "minimum_actor_updates",
            "window_steps",
            "horizon_steps",
            "replay_sequences",
            "insert_sequences",
            "model_updates",
            "model_batch_size",
            "imagination_batch_size",
            "critic_epochs",
            "critic_minibatches",
            "qualification_interval",
            "qualification_passes",
            "qualification_deadline",
            "qualification_max_failures",
        ):
            if type(model[key]) is not int or model[key] < 1:
                raise ValueError(f"Invalid model.{key}")
        if model["num_envs"] < 2 or not 0 < model["holdout_fraction"] < 0.5:
            raise ValueError("Need disjoint model fitting and holdout lanes")
        diagnostics = model.get("diagnostics", {})
        if diagnostics.get("enabled", False):
            split = min(
                model["num_envs"] - 1,
                max(1, int(model["num_envs"] * (1 - model["holdout_fraction"]))),
            )
            if (
                not task["name"].startswith("Cartpole")
                or type(diagnostics["samples"]) is not int
                or not 1 <= diagnostics["samples"] <= model["num_envs"] - split
                or not 0 < diagnostics["epsilon"] < 0.25
            ):
                raise ValueError("Invalid Cartpole derivative diagnostics")
        if max(model["window_steps"], model["horizon_steps"]) > model["collect_steps"]:
            raise ValueError("Collection must cover fitting and qualification horizons")
        if model["insert_sequences"] > model["replay_sequences"]:
            raise ValueError("Replay smaller than inserted batch")
        if (
            model["imagination_batch_size"]
            * model["horizon_steps"]
            % model["critic_minibatches"]
        ):
            raise ValueError("Invalid critic minibatches")
        for bounds in (model["qualification"], model["stability"]):
            if any(not math.isfinite(v) or v <= 0 for v in bounds.values()):
                raise ValueError("Invalid model safety threshold")


def plan(spec):
    validate_spec(spec)
    jobs = []
    for task in spec["tasks"]:
        for stage, seeds in (("pilot", [spec["pilot_seed"]]), ("main", spec["seeds"])):
            for seed in seeds:
                for method in spec["methods"]:
                    jobs.append(
                        dict(
                            task=task["name"],
                            stage=stage,
                            seed=seed,
                            method=method,
                            id=f"{task['name']}/{stage}/{method}/seed_{seed}",
                        )
                    )
    if spec.get("campaign", {}).get("mode") == "unattended":
        # Complete every pilot before main seeds; cover every task before seed 1.
        jobs.sort(key=lambda job: (job["stage"] != "pilot", job["seed"]))
    yield from jobs


def provenance(spec, project):
    files = []
    for directory in (
        "envs",
        "learning/supermimic",
        "learning/sweeps",
        "learning/baselines",
    ):
        files.extend((project / directory).rglob("*.py"))
    files.extend(
        project / p
        for p in (
            "workflows/train_playground_sweep.py",
            "tools/run_playground_sweep.py",
            "tools/fetch_research_assets.py",
            "uv.lock",
        )
    )
    hashes = {
        str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }
    packages = {
        p: importlib.metadata.version(p)
        for p in ("playground", "brax", "jax", "mujoco", "mujoco-mjx", "flax", "optax")
    }
    payload = dict(spec=spec, source_sha256=hashes, packages=packages)
    payload["fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    return payload


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def summarize(root, jobs):
    rows = []
    for job in jobs:
        state_path = root / job["id"] / "job.json"
        if not state_path.exists():
            continue
        state = json.loads(state_path.read_text())
        summary_path = (
            root / job["id"] / (state.get("attempt") or "no_attempt") / "summary.json"
        )
        row = dict(
            **job,
            status=state["status"],
            attempt=state.get("attempt"),
            reason=state.get("reason"),
            process_seconds=state.get("process_seconds"),
        )
        if state["status"] == "complete" and summary_path.exists():
            result = json.loads(summary_path.read_text())
            row.update(
                {
                    k: result[k]
                    for k in (
                        "gate_passed",
                        "target_reached",
                        "heldout_passed",
                        "time_to_target_seconds",
                        "elapsed_seconds",
                        "simulator_transitions",
                        "imagined_transitions",
                        "model_fit_transitions",
                        "stop_reason",
                    )
                }
            )
            row.update({f"heldout/{k}": v for k, v in result["heldout"].items()})
            row["diagnostics_enabled"] = result.get("diagnostics_enabled", False)
        rows.append(row)
    columns = sorted({key for row in rows for key in row})
    with (root / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    paired = []
    for task in dict.fromkeys(j["task"] for j in jobs):
        for seed in sorted({j["seed"] for j in jobs if j["stage"] == "main"}):
            pair = {
                r["method"]: r
                for r in rows
                if r["task"] == task and r["seed"] == seed and r["stage"] == "main"
            }
            if len(pair) != 2:
                continue
            ppo, sm = pair["ppo"], pair["supermimic"]
            diagnostic = any(r.get("diagnostics_enabled", False) for r in pair.values())
            valid = (
                all(r.get("gate_passed", False) for r in pair.values())
                and not diagnostic
            )
            paired.append(
                dict(
                    task=task,
                    seed=seed,
                    comparable=valid,
                    speedup=ppo["time_to_target_seconds"] / sm["time_to_target_seconds"]
                    if valid
                    else None,
                    reason=(
                        "Diagnostic campaign; rerun without probes for timing claims"
                        if diagnostic
                        else None
                        if valid
                        else "At least one run did not reach and confirm the target"
                    ),
                )
            )
    aggregates = []
    for task in dict.fromkeys(j["task"] for j in jobs):
        values = [p["speedup"] for p in paired if p["task"] == task and p["comparable"]]
        aggregates.append(
            dict(
                task=task,
                comparable_pairs=len(values),
                mean_speedup=statistics.mean(values) if values else None,
                std_speedup=statistics.stdev(values) if len(values) > 1 else None,
                all_five_seeds_comparable=len(values) == 5,
            )
        )
    atomic_json(
        root / "comparison.json",
        dict(
            pairs=paired,
            aggregates=aggregates,
            speedup_definition=(
                "PPO / SuperMimic wall time to validation target; "
                "both must pass final heldout test"
            ),
            convergence_claim=False,
        ),
    )


def execute(spec, project, *, retry_failed=False, run_process=subprocess.run):
    session_started = time.perf_counter()
    jobs = list(plan(spec))
    campaign = spec.get("campaign", {})
    unattended = campaign.get("mode") == "unattended"
    paired_pilots = campaign.get("require_paired_pilot_success", False)
    deadline = (
        session_started + campaign["wall_time_seconds"] if unattended else math.inf
    )
    task_settings = {task["name"]: task for task in spec["tasks"]}
    blocked = {}
    issues = []
    root = (project / spec["output_root"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".sweep.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another sweep owns this output directory") from error
        manifest = provenance(spec, project)
        path = root / "sweep.json"
        if path.exists():
            if json.loads(path.read_text())["fingerprint"] != manifest["fingerprint"]:
                raise ValueError(
                    "Sweep config, source or packages changed; choose a new output_root"
                )
        else:
            atomic_json(path, manifest)
            source = root / "source"
            for relative in manifest["source_sha256"]:
                dest = source / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((project / relative).read_bytes())
        # Each worker loads this immutable, absolute-path config.
        resolved = dict(spec, assets=str((project / spec["assets"]).resolve()))
        atomic_json(root / "resolved_sweep.json", resolved)

        def finish(status, **details):
            summarize(root, jobs)
            atomic_json(
                root / "status.json",
                dict(
                    status=status,
                    issues=issues,
                    session_seconds=time.perf_counter() - session_started,
                    **details,
                ),
            )
            return root

        for job in jobs:
            folder = root / job["id"]
            folder.mkdir(parents=True, exist_ok=True)
            state_file = folder / "job.json"
            cell = (job["task"], job["method"])
            if (
                unattended
                and paired_pilots
                and job["stage"] == "main"
                and any((job["task"], method) in blocked for method in spec["methods"])
            ):
                atomic_json(
                    state_file,
                    dict(
                        status="skipped",
                        attempt=None,
                        reason="paired_pilot_target_not_confirmed",
                    ),
                )
                continue
            if unattended and job["stage"] == "main" and cell in blocked:
                atomic_json(
                    state_file,
                    dict(status="skipped", attempt=None, reason=blocked[cell]),
                )
                continue
            state = json.loads(state_file.read_text()) if state_file.exists() else None
            if state and state["status"] == "complete":
                summary = json.loads(
                    (folder / state["attempt"] / "summary.json").read_text()
                )
            else:
                if state and state["status"] == "failed" and not retry_failed:
                    if unattended:
                        issues.append(
                            dict(job=job["id"], reason="previous_execution_failure")
                        )
                        if job["stage"] == "pilot":
                            blocked[cell] = "pilot_execution_failure"
                        continue
                    raise RuntimeError(
                        f"{job['id']} failed; inspect logs, then use --retry-failed"
                    )
                remaining = deadline - time.perf_counter()
                if unattended and remaining < campaign["minimum_remaining_seconds"]:
                    return finish("session_budget_exhausted", next_job=job["id"])
                number = (
                    max(
                        [int(p.name.split("_")[-1]) for p in folder.glob("attempt_*")],
                        default=0,
                    )
                    + 1
                )
                attempt = f"attempt_{number:04d}"
                output = folder / attempt
                output.mkdir()
                command = [
                    sys.executable,
                    "-m",
                    "workflows.train_playground_sweep",
                    "--config",
                    str(root / "resolved_sweep.json"),
                    "--task",
                    job["task"],
                    "--method",
                    job["method"],
                    "--seed",
                    str(job["seed"]),
                    "--output",
                    str(output),
                    "--run",
                ]
                state = dict(status="running", attempt=attempt, command=command)
                atomic_json(state_file, state)
                print(f"RUN {job['id']} → {output}", flush=True)
                started = time.perf_counter()
                worker_limit = task_settings[job["task"]]["seconds"] + campaign.get(
                    "worker_grace_seconds", 600
                )
                timeout = min(worker_limit, remaining) if unattended else None
                atomic_json(
                    root / "status.json",
                    dict(
                        status="running",
                        current_job=job,
                        issues=issues,
                        session_seconds=started - session_started,
                    ),
                )
                try:
                    with (output / "console.log").open("w") as log:
                        result = run_process(
                            command,
                            cwd=project,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=timeout,
                            env={
                                **os.environ,
                                "PYTHONUNBUFFERED": "1",
                                "JAX_PLATFORMS": "cuda",
                                "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5",
                            },
                        )
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"Worker exited {result.returncode}: "
                            f"{output / 'console.log'}"
                        )
                    summary = json.loads((output / "summary.json").read_text())
                except BaseException as error:
                    session_timeout = (
                        unattended
                        and isinstance(error, subprocess.TimeoutExpired)
                        and remaining <= worker_limit
                    )
                    state.update(
                        status="interrupted" if session_timeout else "failed",
                        process_seconds=time.perf_counter() - started,
                        reason=str(error),
                    )
                    atomic_json(state_file, state)
                    if session_timeout:
                        return finish(
                            "session_budget_exhausted", interrupted_job=job["id"]
                        )
                    summarize(root, jobs)
                    if not unattended or not isinstance(error, Exception):
                        raise
                    issues.append(
                        dict(
                            job=job["id"], reason="execution_failure", detail=str(error)
                        )
                    )
                    if job["stage"] == "pilot":
                        blocked[cell] = "pilot_execution_failure"
                    print(
                        f"FAILED {job['id']}; continuing independent jobs: {error}",
                        flush=True,
                    )
                    continue
                state.update(
                    status="complete", process_seconds=time.perf_counter() - started
                )
                atomic_json(state_file, state)
            summarize(root, jobs)
            print(f"DONE {job['id']}: gate_passed={summary['gate_passed']}", flush=True)
            if unattended:
                if not summary["gate_passed"]:
                    issues.append(dict(job=job["id"], reason=summary["stop_reason"]))
                    if paired_pilots and job["stage"] == "pilot":
                        blocked[cell] = "pilot_target_not_confirmed"
                if job["stage"] == "pilot" and not summary.get(
                    "stable", summary["gate_passed"]
                ):
                    blocked[cell] = "pilot_model_or_numerical_failure"
                # Stable target misses still receive all five seeds. A single
                # pilot's learning outcome is not a five-seed convergence result.
                continue
            if job["stage"] == "pilot" and not summary["gate_passed"]:
                atomic_json(
                    root / "status.json",
                    dict(
                        status="pilot_gate_failed",
                        job=job,
                        reason=summary["stop_reason"],
                    ),
                )
                raise RuntimeError(
                    f"Pilot gate failed: {job['id']}. Five-seed runs were not started."
                )
        finish("complete_with_issues" if issues else "complete", jobs=len(jobs))
    return root
