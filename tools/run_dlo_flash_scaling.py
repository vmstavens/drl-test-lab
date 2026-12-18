"""Plan or run monitored nominal-DLO FlashSAC-inspired scaling experiments."""

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from learning.publication.io import digest, read_json
from tools.dlo_crash_diagnostics import durable_json, inspect_run, run_monitored
from tools.run_dlo_critic_sweep import (
    CRITIC,
    ROOT,
    collect_result,
    native_python,
    prepare_native_trainer,
    verified_reference,
)
from tools.run_dlo_critic_sweep import (
    PATCH as CRITIC_PATCH,
)
from tools.run_dlo_env_sweep import RL, WARMUP_TRANSITIONS, build_plan, training_command
from tools.run_drlr_baseline import check_output_location

PROFILE = ROOT / "configs/research/dlo_flash_scaling.json"
PATCH = ROOT / "configs/research/native_dlo_scaling.patch"
CRITIC_SCALE = ROOT / "learning/sweeps/dlo_scaling_critic.py"
OUTPUT = Path("runs/nominal-dlo-flash-scaling")
INCIDENT = re.compile(
    r"CUDA_ERROR_OUT_OF_MEMORY|RESOURCE_EXHAUSTED.*out of memory|"
    r"CUDA_ERROR_ILLEGAL_ADDRESS|illegal memory access|NVRM.*Xid|"
    r"kernel panic|collision.*buffer.*overflow|contact.*buffer.*overflow",
    re.IGNORECASE,
)


def design(*, smoke=False, confirmation=False):
    if smoke and confirmation:
        raise ValueError("Select smoke or confirmation, not both")
    profile = read_json(PROFILE)
    cap = profile["smoke_transition_cap"] if smoke else profile["transition_cap"]
    interval = cap if smoke else profile["evaluation_interval_transitions"]
    arms = profile["arms"]
    if len(arms) != 6 or len({a["name"] for a in arms}) != len(arms):
        raise ValueError("Scaling experiment requires six distinct arms")
    for arm in arms:
        if any(
            type(arm[key]) is not int or arm[key] <= 0
            for key in (
                "num_envs",
                "batch_size",
                "actor_width",
                "critic_width",
                "gradient_steps",
            )
        ):
            raise ValueError("Scaling settings must be positive integers")
        if cap % arm["num_envs"] or interval % arm["num_envs"]:
            raise ValueError("Budgets must contain complete vector steps for every arm")
    if cap % interval or cap <= WARMUP_TRANSITIONS:
        raise ValueError("Budget must extend past warmup and end at an evaluation")
    seeds = profile["confirmation_seeds"] if confirmation else profile["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be nonempty and distinct")
    if confirmation and set(seeds) & set(profile["seeds"]):
        raise ValueError("Confirmation seeds must be distinct from pilot seeds")
    if smoke:
        seeds = seeds[:1]
    planned = []
    for index, seed in enumerate(seeds):
        offset = (index // 2) % len(arms)
        ordered = arms[offset:] + arms[:offset]
        if index % 2:
            ordered = list(reversed(ordered))
        for item in ordered:
            (base,) = build_plan(seed, [item["num_envs"]], transition_cap=cap)
            planned.append(
                {
                    **base,
                    **item,
                    "critic_head": "categorical",
                    "execution": "fused_dp",
                    "updates_per_transition": item["gradient_steps"] / item["num_envs"],
                    "warmup_updates": base["warmup_vector_steps"],
                    "replay_samples_per_transition": item["batch_size"]
                    * item["gradient_steps"]
                    / item["num_envs"],
                }
            )
    return {
        "profile": profile,
        "smoke": smoke,
        "confirmation": confirmation,
        "evaluation_interval_transitions": interval,
        "arms": planned,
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
        command = [
            f"{RL}.gradient_steps={arm['gradient_steps']}"
            if value.startswith(f"{RL}.gradient_steps=")
            else value
            for value in command
        ]
        command.extend(
            [
                "runtime.training_execution=fused_dp",
                f"{RL}.batch_size={arm['batch_size']}",
                f"{RL}.actor_hidden_sizes=[{arm['actor_width']},{arm['actor_width']}]",
                f"+{RL}.dlo_research_q_head=categorical",
                f"+{RL}.dlo_scaling_critic_width={arm['critic_width']}",
                "+reference_refresh.enabled=false",
            ]
        )
        arm.update(directory=str(directory), command=command)
    plan.update(
        trainer_source=str(trainer_root),
        checkpoint_sha256=sidecar["checkpoint_sha256"],
        bootstrap_replay_sha256=sidecar["replay_sha256"],
        critic_patch_sha256=digest(CRITIC_PATCH),
        critic_sha256=digest(CRITIC),
        scaling_patch_sha256=digest(PATCH),
        scaling_critic_sha256=digest(CRITIC_SCALE),
        diagnostic_supervisor_sha256=digest(ROOT / "tools/dlo_crash_diagnostics.py"),
        profile_sha256=digest(PROFILE),
    )
    return plan


def prepare_trainer(plan, destination):
    prepare_native_trainer(plan, destination)
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(PATCH)], cwd=destination, check=True
    )
    shutil.copyfile(
        CRITIC_SCALE, destination / "learning/reinforcement/dlo_scaling_critic.py"
    )


def summarize(arm, directory, returncode, wall_seconds, threshold, *, smoke=False):
    result = collect_result(arm, directory, returncode, wall_seconds, threshold)
    if result["outcome"] not in {"passed_gate", "missed_gate_at_cap"}:
        return result
    steps = result["trained_transitions"] // arm["num_envs"]
    warmup = min(steps, arm["warmup_vector_steps"])
    expected = warmup + (steps - warmup) * arm["gradient_steps"]
    if result["gradient_updates"] != expected:
        return {
            **result,
            "outcome": "invalid_summary",
            "detail": f"Expected {expected} updates, got {result['gradient_updates']}",
        }
    if smoke:
        if result["trained_transitions"] != arm["transition_cap"] or steps <= warmup:
            return {
                **result,
                "outcome": "invalid_summary",
                "detail": "Smoke did not complete post-warmup updates",
            }
        result["outcome"] = "smoke_passed"
        result.pop("wall_seconds_to_gate", None)
    return result


def require_smoke(plan, smoke_dir):
    previous = read_json(smoke_dir / "sweep_plan.json")
    results = read_json(smoke_dir / "sweep_results.json")
    keys = (
        "checkpoint_sha256",
        "bootstrap_replay_sha256",
        "critic_patch_sha256",
        "critic_sha256",
        "scaling_patch_sha256",
        "scaling_critic_sha256",
        "profile_sha256",
    )
    if not previous.get("smoke") or any(previous.get(k) != plan.get(k) for k in keys):
        raise ValueError("Smoke proof does not match this experiment and reference")
    expected = {a["name"] for a in plan["profile"]["arms"]}
    names = [result.get("name") for result in results]
    smoke_seed = plan["profile"]["seeds"][0]
    smoke_cap = plan["profile"]["smoke_transition_cap"]
    if (
        len(names) != len(expected)
        or set(names) != expected
        or any(
            r.get("outcome") != "smoke_passed"
            or r.get("seed") != smoke_seed
            or r.get("trained_transitions") != smoke_cap
            for r in results
        )
    ):
        raise ValueError("All six matching smoke arms must pass before the full sweep")


def require_idle_gpu():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"Cannot verify GPU availability: {error}") from error
    if result.stdout.strip():
        raise ValueError("GPU has active compute processes; wait for them to finish")


def incident_evidence(directory):
    """Record newly observed kernel events and high-signal worker errors."""
    before = read_json(directory / "kernel_before.json")
    after = read_json(directory / "kernel_after.json")
    previous = set(before.get("events", []))
    new_events = [event for event in after.get("events", []) if event not in previous]
    matches = []
    with (directory / "terminal.log").open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if INCIDENT.search(line):
                matches.append(line.strip()[:1000])
    durable_json(
        directory / "incident_evidence.json",
        {"new_kernel_events": new_events, "worker_errors": matches[-100:]},
    )
    return bool(new_events or matches)


def run_sweep(plan, reference, output):
    require_idle_gpu()
    output.mkdir(parents=True, exist_ok=False)
    durable_json(output / "sweep_plan.json", plan)
    native = output / "native-trainer"
    prepare_trainer(plan, native)
    cudnn = reference / "runtime/cudnn"
    library_paths = [str(cudnn)] if cudnn.is_dir() else []
    if os.environ.get("LD_LIBRARY_PATH"):
        library_paths.append(os.environ["LD_LIBRARY_PATH"])
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join(library_paths)}
    results = []
    for arm in plan["arms"]:
        directory = Path(arm["directory"])
        directory.mkdir(parents=True)
        durable_json(directory / "command.json", arm["command"])
        print(f"Seed {arm['seed']} {arm['name']} → {directory}", flush=True)
        started = time.monotonic()
        returncode = run_monitored(
            arm["command"],
            native,
            env,
            directory,
            interval=plan["profile"]["sample_interval_seconds"],
        )
        result = summarize(
            arm,
            directory,
            returncode,
            time.monotonic() - started,
            plan["profile"]["promotion_threshold"],
            smoke=plan["smoke"],
        )
        state = read_json(directory / "diagnostics_state.json")
        if incident_evidence(directory):
            result.update(outcome="incident", detail="See incident_evidence.json")
        if state.get("monitor_errors"):
            result.update(
                outcome="diagnostics_error", detail=str(state["monitor_errors"])
            )
        results.append(result)
        durable_json(output / "sweep_results.json", results)
        print(
            f"{result['outcome']} | transitions {result.get('trained_transitions')}",
            flush=True,
        )
        # Stop on execution or diagnostic failures; never launch another heavy job.
        if result["outcome"] in {
            "execution_error",
            "invalid_summary",
            "diagnostics_error",
            "incident",
        }:
            return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--smoke-proof", type=Path, help="Completed matching smoke directory"
    )
    parser.add_argument(
        "--inspect", type=Path, help="Inspect diagnostic evidence without training"
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--smoke", action="store_true")
    choice.add_argument("--confirmation", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.inspect:
            if args.run or args.smoke or args.confirmation:
                raise ValueError("--inspect cannot be combined with training options")
            if not args.inspect.is_dir():
                raise ValueError("--inspect requires an existing run directory")
            print(json.dumps(inspect_run(args.inspect), indent=2))
            return 0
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
        trainer, reference = (
            args.trainer_root.expanduser().resolve(),
            args.reference.expanduser().resolve(),
        )
        suffix = (
            "-smoke" if args.smoke else "-confirmation" if args.confirmation else ""
        )
        output = (
            (args.output or OUTPUT.with_name(OUTPUT.name + suffix))
            .expanduser()
            .resolve()
        )
        plan = build_comparison(
            trainer, reference, output, smoke=args.smoke, confirmation=args.confirmation
        )
        if not args.run:
            print(json.dumps(plan, indent=2))
            return 0
        if not args.smoke:
            if not args.smoke_proof:
                raise ValueError(
                    "Full sweeps require --smoke-proof from all six passing arms"
                )
            require_smoke(plan, args.smoke_proof.expanduser().resolve())
        check_output_location(output)
        return run_sweep(plan, reference, output)
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
