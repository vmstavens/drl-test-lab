"""Compare matched scalar and categorical critics on nominal DLO insertion."""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from learning.publication.io import digest, read_json, write_json
from tools.run_dlo_env_sweep import RL, arm_result, build_plan, training_command

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/research/dlo_distributional_critic.json"
PATCH = ROOT / "configs/research/native_dlo_distributional.patch"
CRITIC = ROOT / "learning/sweeps/dlo_distributional_critic.py"
OUTPUT = Path("runs/nominal-dlo-distributional-critic-100m")


def verified_reference(reference):
    checkpoint = reference / "dp_force_scale/models/final_model.pkl"
    replay = reference / "bootstrap/reference.npz"
    sidecar = read_json(replay.with_suffix(".json"))
    checkpoint_hash, replay_hash = digest(checkpoint), digest(replay)
    if (
        checkpoint_hash != sidecar["checkpoint_sha256"]
        or replay_hash != sidecar["replay_sha256"]
    ):
        raise ValueError(
            "The archived DP and bootstrap replay must match their sidecar"
        )
    if not (checkpoint.parent.parent / "training_metrics.json").is_file():
        raise ValueError("The archived DP needs its training_metrics.json")
    return checkpoint, replay, sidecar


def native_python(trainer_root, commit):
    python = trainer_root / ".venv/bin/python"
    if not python.is_file():
        raise ValueError(f"Missing native Python environment at {python}")
    subprocess.run(
        ["git", "-C", str(trainer_root), "cat-file", "-e", f"{commit}^{{commit}}"],
        check=True,
    )
    return python


def comparison_budget(profile, smoke):
    cap = profile["smoke_transition_cap"] if smoke else profile["transition_cap"]
    interval = cap if smoke else profile["evaluation_interval_transitions"]
    if interval < profile["num_envs"] or cap % interval:
        raise ValueError("The evaluation interval must schedule a check at the cap")
    return cap, interval


def build_comparison(
    trainer_root, reference, output, *, smoke=False, confirmation=False
):
    profile = read_json(PROFILE)
    if smoke and confirmation:
        raise ValueError("Select either the smoke run or the confirmation sweep")
    cap, interval = comparison_budget(profile, smoke)
    checkpoint, replay, sidecar = verified_reference(reference)
    python = native_python(trainer_root, profile["native_commit"])
    arms = []
    seeds = profile["seeds"]
    if confirmation:
        seeds = profile["confirmation_seeds"]
        if (
            not seeds
            or len(set(seeds)) != len(seeds)
            or set(seeds) & set(profile["seeds"])
        ):
            raise ValueError("Confirmation requires distinct seeds outside the pilot")
        if any(
            sidecar[key] != profile["confirmation_reference"][key]
            for key in ("checkpoint_sha256", "replay_sha256")
        ):
            raise ValueError("Confirmation requires the original pilot DP and replay")
    if smoke:
        seeds = seeds[:1]
    for pair_index, seed in enumerate(seeds):
        heads = ("scalar", "categorical")
        if pair_index % 2:
            heads = heads[::-1]
        (arm,) = build_plan(seed, [profile["num_envs"]], transition_cap=cap)
        if cap <= arm["warmup_transitions"]:
            raise ValueError("The transition cap must extend past critic warmup")
        for head in heads:
            directory = output / head / f"seed_{seed}"
            command = training_command(
                arm,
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
                    f"{RL}.batch_size={profile['batch_size']}",
                    f"+{RL}.dlo_research_q_head={head}",
                    f"+reference_refresh.enabled={str(profile['reference_refresh']).lower()}",
                ]
            )
            arms.append(
                {
                    **arm,
                    "critic_head": head,
                    "directory": str(directory),
                    "command": command,
                }
            )
    return {
        "profile": profile,
        "smoke": smoke,
        "confirmation": confirmation,
        "evaluation_interval_transitions": interval,
        "trainer_source": str(trainer_root),
        "checkpoint_sha256": sidecar["checkpoint_sha256"],
        "bootstrap_replay_sha256": sidecar["replay_sha256"],
        "patch_sha256": digest(PATCH),
        "critic_sha256": digest(CRITIC),
        "arms": arms,
    }


def checkout_native_trainer(plan, destination):
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
    subprocess.run(
        [
            "git",
            "clone",
            "--quiet",
            "--no-hardlinks",
            "--no-checkout",
            plan["trainer_source"],
            str(destination),
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        ["git", "checkout", "--quiet", "--detach", plan["profile"]["native_commit"]],
        cwd=destination,
        env=env,
        check=True,
    )


def prepare_native_trainer(plan, destination):
    checkout_native_trainer(plan, destination)
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(PATCH)], cwd=destination, check=True
    )
    shutil.copyfile(
        CRITIC, destination / "learning/reinforcement/dlo_distributional_critic.py"
    )


def collect_result(arm, directory, returncode, wall_seconds, threshold, *, smoke=False):
    result = arm_result(arm, directory, returncode)
    result["job_wall_seconds"] = wall_seconds
    if result["outcome"] not in {"passed_gate", "missed_gate_at_cap"}:
        return result
    try:
        gate = read_json(Path(result["stage_summary"]))["evaluation_gate"]
        last = next(
            row
            for row in reversed(gate["history"])
            if row["transition_step"] == result["trained_transitions"]
        )
        result["final_evaluation"] = last
        if result["outcome"] == "passed_gate":
            if (
                last["episodes"] != 512
                or last["success_rate"] < threshold
                or last["evaluation_policy"] != "learner_only"
                or not last["promotion_evaluated"]
            ):
                raise ValueError("Acceptance lacks the independent 512-episode gate")
            result["wall_seconds_to_gate"] = last["elapsed_seconds_from_stage_start"]
        else:
            result["wall_seconds_to_gate"] = None
        if smoke:
            if (
                result["trained_transitions"] != arm["transition_cap"]
                or result["gradient_updates"] <= arm["warmup_vector_steps"]
            ):
                raise ValueError("Smoke run did not complete post-warmup updates")
            result["outcome"] = "smoke_passed"
            result.pop("wall_seconds_to_gate")
    except StopIteration:
        return {
            **result,
            "outcome": "invalid_summary",
            "detail": "Missing final evaluation",
        }
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {**result, "outcome": "invalid_summary", "detail": str(error)}
    return result


def run_comparison(
    plan,
    reference,
    output,
    *,
    prepare_trainer=prepare_native_trainer,
    summarize=collect_result,
    label_key="critic_head",
):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "sweep_plan.json", plan)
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
        write_json(directory / "command.json", arm["command"])
        print(f"Seed {arm['seed']} {arm[label_key]} → {directory}", flush=True)
        started = time.monotonic()
        with (directory / "terminal.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(
                arm["command"],
                cwd=native,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        result = summarize(
            arm,
            directory,
            process.returncode,
            time.monotonic() - started,
            plan["profile"]["promotion_threshold"],
            smoke=plan["smoke"],
        )
        results.append(result)
        write_json(output / "sweep_results.json", results)
        print(
            f"{result['outcome']} | transitions {result.get('trained_transitions')}"
            f" | seconds to gate {result.get('wall_seconds_to_gate')}",
            flush=True,
        )
    return int(
        any(r["outcome"] in {"execution_error", "invalid_summary"} for r in results)
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, default=Path("runs/nominal-dlo-reference-20261203")
    )
    parser.add_argument("--output", type=Path, help="Fresh output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke", action="store_true", help="Check both heads past warmup on seed 6"
    )
    mode.add_argument(
        "--confirmation", action="store_true", help="Use the fresh paired seed list"
    )
    parser.add_argument("--run", action="store_true", help="Execute the selected jobs")
    args = parser.parse_args(argv)
    root = args.trainer_root.expanduser().resolve()
    reference = args.reference.expanduser().resolve()
    default_output = OUTPUT.with_name(f"{OUTPUT.name}-smoke") if args.smoke else OUTPUT
    if args.confirmation:
        default_output = OUTPUT.with_name(f"{OUTPUT.name}-confirmation")
    output = (args.output or default_output).expanduser().resolve()
    try:
        plan = build_comparison(
            root, reference, output, smoke=args.smoke, confirmation=args.confirmation
        )
        if not args.run:
            print(json.dumps(plan, indent=2))
            return 0
        if (
            output.is_relative_to(ROOT)
            and subprocess.run(
                ["git", "check-ignore", "--quiet", "--", f"{output}/"],
                cwd=ROOT,
                check=False,
            ).returncode
        ):
            raise ValueError("Place outputs under runs/ or outside this repository")
        return run_comparison(plan, reference, output)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
