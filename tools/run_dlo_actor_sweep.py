"""Compare MLP and FlashSAC-style RMA actor means on nominal DLO insertion."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from learning.publication.io import digest, read_json
from tools.run_dlo_critic_sweep import (
    CRITIC,
    ROOT,
    comparison_budget,
    native_python,
    run_comparison,
    verified_reference,
)
from tools.run_dlo_critic_sweep import PATCH as CRITIC_PATCH
from tools.run_dlo_critic_sweep import PROFILE as CRITIC_PROFILE
from tools.run_dlo_critic_sweep import prepare_native_trainer as prepare_critic_trainer
from tools.run_dlo_env_sweep import RL, build_plan, training_command
from tools.run_drlr_baseline import check_output_location

PROFILE = ROOT / "configs/research/dlo_actor_architecture.json"
PATCH = ROOT / "configs/research/native_dlo_actor_architecture.patch"
ACTOR = ROOT / "learning/sweeps/dlo_actor_architecture.py"
OUTPUT = Path("runs/nominal-dlo-actor-architecture-100m")
ARCHITECTURES = ("mlp", "flashsac")


def build_comparison(trainer_root, reference, output, *, smoke=False):
    profile = read_json(CRITIC_PROFILE)
    profile.update(read_json(PROFILE))
    cap, interval = comparison_budget(profile, smoke)
    checkpoint, replay, sidecar = verified_reference(reference)
    python = native_python(trainer_root, profile["native_commit"])
    seeds = profile["seeds"][:1] if smoke else profile["seeds"]
    arms = []
    for pair_index, seed in enumerate(seeds):
        architectures = ARCHITECTURES[::-1] if pair_index % 2 else ARCHITECTURES
        (arm,) = build_plan(seed, [profile["num_envs"]], transition_cap=cap)
        for architecture in architectures:
            directory = output / architecture / f"seed_{seed}"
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
                    f"+{RL}.dlo_research_q_head=categorical",
                    "+reference_refresh.enabled=false",
                ]
            )
            if architecture == "flashsac":
                command.append(
                    f"+{RL}.dlo_research_actor_width={profile['flashsac_width']}"
                )
            arms.append(
                {
                    **arm,
                    "actor_architecture": architecture,
                    "critic_head": "categorical",
                    "replay_admission": "fifo",
                    "directory": str(directory),
                    "command": command,
                }
            )
    return {
        "profile": profile,
        "smoke": smoke,
        "evaluation_interval_transitions": interval,
        "trainer_source": str(trainer_root),
        "checkpoint_sha256": sidecar["checkpoint_sha256"],
        "bootstrap_replay_sha256": sidecar["replay_sha256"],
        "critic_patch_sha256": digest(CRITIC_PATCH),
        "critic_sha256": digest(CRITIC),
        "actor_patch_sha256": digest(PATCH),
        "actor_sha256": digest(ACTOR),
        "arms": arms,
    }


def prepare_native_trainer(plan, destination):
    prepare_critic_trainer(plan, destination)
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(PATCH)], cwd=destination, check=True
    )
    shutil.copyfile(
        ACTOR, destination / "learning/reinforcement/dlo_actor_architecture.py"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, default=Path("runs/nominal-dlo-reference-20261203")
    )
    parser.add_argument("--output", type=Path, help="Fresh output directory")
    parser.add_argument(
        "--smoke", action="store_true", help="Run the short seed-6 pair"
    )
    parser.add_argument("--run", action="store_true", help="Execute the selected jobs")
    args = parser.parse_args(argv)
    trainer = args.trainer_root.expanduser().resolve()
    reference = args.reference.expanduser().resolve()
    default_output = OUTPUT.with_name(f"{OUTPUT.name}-smoke") if args.smoke else OUTPUT
    output = (args.output or default_output).expanduser().resolve()
    try:
        plan = build_comparison(trainer, reference, output, smoke=args.smoke)
        if not args.run:
            print(json.dumps(plan, indent=2))
            return 0
        check_output_location(output)
        return run_comparison(
            plan,
            reference,
            output,
            prepare_trainer=prepare_native_trainer,
            label_key="actor_architecture",
        )
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
