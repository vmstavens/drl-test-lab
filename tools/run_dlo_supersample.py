"""Prepare paired nominal DLO DRLR runs with full or expert-similarity admission."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from learning.publication.io import digest, read_json
from tools.run_dlo_critic_sweep import (
    CRITIC,
    ROOT,
    collect_result,
    comparison_budget,
    native_python,
    run_comparison,
    verified_reference,
)
from tools.run_dlo_critic_sweep import PATCH as CRITIC_PATCH
from tools.run_dlo_critic_sweep import prepare_native_trainer as prepare_critic_trainer
from tools.run_dlo_env_sweep import RL, build_plan, training_command
from tools.run_drlr_baseline import check_output_location, path_override

PROFILE = ROOT / "configs/research/dlo_supersample.json"
PATCH = ROOT / "configs/research/native_dlo_supersample.patch"
RANDOM_PATCH = ROOT / "configs/research/native_dlo_random_admission.patch"
MODULES = (
    "learning/reinforcement/dlo_replay_admission.py",
    "learning/reinforcement/supersample.py",
    "learning/sweeps/dlo_supersample.py",
    "learning/sweeps/supersample.py",
)
OUTPUT = Path("runs/nominal-dlo-categorical-supersample-100m")
FLOW = Path("runs/nominal-dlo-supersample-flow/flow.npz")
ARMS = ("fifo", "expert_similarity")
RATE_MATCHED_ARMS = (*ARMS, "random_half")


def fit_dlo_flow(reference, output, settings):
    from learning.sweeps.dlo_supersample import (
        ACTION_DIM,
        OBSERVABLE_DIM,
        REPLAY_WIDTH,
        reference_identity,
    )
    from learning.sweeps.supersample import fit_reference_flow

    _, replay, sidecar = verified_reference(reference)
    return fit_reference_flow(
        replay,
        output,
        settings,
        reference=reference_identity(sidecar),
        successes=sidecar["retained_episodes"],
        observable_dim=OBSERVABLE_DIM,
        action_dim=ACTION_DIM,
        replay_width=REPLAY_WIDTH,
    )


def build_comparison(
    trainer_root,
    reference,
    flow,
    output,
    *,
    smoke=False,
    arm_mode=None,
    rate_matched=False,
):
    from learning.sweeps.dlo_supersample import reference_identity
    from learning.sweeps.supersample import inspect_reference_flow

    profile = read_json(PROFILE)
    modes = RATE_MATCHED_ARMS if rate_matched else ARMS
    if arm_mode is not None and arm_mode not in modes:
        raise ValueError(f"Unknown replay admission arm: {arm_mode}")
    selected_modes = modes if arm_mode is None else (arm_mode,)
    cap, interval = comparison_budget(profile, smoke)
    width = profile["num_envs"]
    count = profile["admitted_per_vector_step"]
    if not 0 < count < width:
        raise ValueError("The filtered arm must admit a subset of the vector step")
    checkpoint, replay, sidecar = verified_reference(reference)
    python = native_python(trainer_root, profile["native_commit"])
    metadata = inspect_reference_flow(flow, reference_identity(sidecar))
    flow_hash = digest(flow)
    if metadata["settings"] != profile["flow"]:
        raise ValueError("Flow fitting settings differ from the DLO sweep profile")
    arms = []
    seeds = profile["rate_matched_seeds"] if rate_matched else profile["seeds"]
    if smoke:
        seeds = seeds[:1]
    for pair_index, seed in enumerate(seeds):
        if rate_matched:
            offset = pair_index % len(selected_modes)
            modes = selected_modes[offset:] + selected_modes[:offset]
        else:
            modes = selected_modes[::-1] if pair_index % 2 else selected_modes
        (arm,) = build_plan(seed, [width], transition_cap=cap)
        if cap <= arm["warmup_transitions"]:
            raise ValueError("The transition cap must extend past critic warmup")
        for mode in modes:
            directory = output / mode / f"seed_{seed}"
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
                    f"+{RL}.dlo_research_q_head={profile['critic_head']}",
                    f"+{RL}.dlo_measure_replay_admission=true",
                    "+reference_refresh.enabled=false",
                ]
            )
            if mode == "expert_similarity":
                command.extend(
                    [
                        path_override(f"+{RL}.dlo_flow.path", flow),
                        f"+{RL}.dlo_flow.sha256={flow_hash}",
                        f"+{RL}.dlo_flow.count={count}",
                    ]
                )
            elif mode == "random_half":
                command.append(f"+{RL}.dlo_random_admission_count={count}")
            arms.append(
                {
                    **arm,
                    "mode": mode,
                    "critic_head": profile["critic_head"],
                    "admitted_per_vector_step": width if mode == "fifo" else count,
                    "rate_matched": rate_matched,
                    "directory": str(directory),
                    "command": command,
                }
            )
    return {
        "profile": profile,
        "smoke": smoke,
        "selected_arm": arm_mode,
        "evaluation_interval_transitions": interval,
        "trainer_source": str(trainer_root),
        "checkpoint_sha256": sidecar["checkpoint_sha256"],
        "bootstrap_replay_sha256": sidecar["replay_sha256"],
        "flow_sha256": flow_hash,
        "flow_fit_wall_seconds": metadata["fit_wall_seconds"],
        "critic_patch_sha256": digest(CRITIC_PATCH),
        "critic_sha256": digest(CRITIC),
        "patch_sha256": digest(PATCH),
        **({"random_patch_sha256": digest(RANDOM_PATCH)} if rate_matched else {}),
        "module_hashes": {name: digest(ROOT / name) for name in MODULES},
        "arms": arms,
    }


def prepare_native_trainer(plan, destination):
    prepare_critic_trainer(plan, destination)
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(PATCH)], cwd=destination, check=True
    )
    if "random_patch_sha256" in plan:
        subprocess.run(
            ["git", "apply", "--whitespace=error", str(RANDOM_PATCH)],
            cwd=destination,
            check=True,
        )
    for name in MODULES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)


def collect_admission_result(
    arm, directory, returncode, wall_seconds, threshold, *, smoke
):
    result = collect_result(
        arm, directory, returncode, wall_seconds, threshold, smoke=smoke
    )
    if result["outcome"] not in {"smoke_passed", "passed_gate", "missed_gate_at_cap"}:
        return result
    try:
        counts = read_json(Path(result["stage_summary"]))["replay_admission"]
        expected = result["trained_transitions"] - arm["warmup_transitions"]
        target = expected // arm["num_envs"] * arm["admitted_per_vector_step"]
        admitted = counts["admitted"]
        require_target = (
            smoke
            or arm.get("rate_matched", False)
            or arm["mode"] in {"fifo", "random_half"}
        )
        if (
            counts["considered"] != expected
            or not 0 < admitted <= target
            or (require_target and admitted != target)
            or not 0 <= counts["successful_admitted"] <= counts["successful_considered"]
            or counts["successful_admitted"] > admitted
            or counts["successful_considered"] > expected
        ):
            raise ValueError("Unexpected post-warmup replay admission counts")
        result["replay_admission"] = {
            **counts,
            "admission_shortfall": target - admitted,
        }
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {**result, "outcome": "invalid_summary", "detail": str(error)}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", type=Path)
    parser.add_argument(
        "--reference", type=Path, default=Path("runs/nominal-dlo-reference-20261203")
    )
    parser.add_argument("--flow", type=Path, default=FLOW)
    parser.add_argument("--output", type=Path, help="Fresh sweep output directory")
    parser.add_argument(
        "--rate-matched",
        action="store_true",
        help="Include a uniform half-rate control",
    )
    parser.add_argument(
        "--arm", choices=RATE_MATCHED_ARMS, help="Run only the selected arm"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run only the short first-seed comparison"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--fit-flow", action="store_true", help="Fit the flow offline on CPU"
    )
    action.add_argument(
        "--run", action="store_true", help="Execute the selected GPU jobs"
    )
    args = parser.parse_args(argv)
    reference = args.reference.expanduser().resolve()
    flow = args.flow.expanduser().resolve()
    suffix = "-rate-matched" if args.rate_matched else ""
    suffix += "-smoke" if args.smoke else ""
    default_output = OUTPUT.with_name(OUTPUT.name + suffix)
    output = (args.output or default_output).expanduser().resolve()
    try:
        if args.fit_flow:
            check_output_location(flow.parent)
            os.environ["JAX_PLATFORMS"] = "cpu"
            print(
                json.dumps(
                    fit_dlo_flow(reference, flow, read_json(PROFILE)["flow"]), indent=2
                )
            )
            return 0
        if args.trainer_root is None:
            parser.error("--trainer-root is required to plan or run the sweep")
        plan = build_comparison(
            args.trainer_root.expanduser().resolve(),
            reference,
            flow,
            output,
            smoke=args.smoke,
            arm_mode=args.arm,
            rate_matched=args.rate_matched,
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
            summarize=collect_admission_result,
            label_key="mode",
        )
    except (
        OSError,
        KeyError,
        ValueError,
        FloatingPointError,
        subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
