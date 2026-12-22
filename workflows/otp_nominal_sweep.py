"""Run three isolated nominal flow learners on the same frozen reset families."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from learning.publication.io import digest, read_json, write_json
from tools.run_drlr_baseline import path_override
from tools.run_otp_flow_comparison import DEFAULT_OUTPUT, ROOT, native_command
from workflows import otp_width
from workflows.over_the_peg import verify_source

PROFILE = ROOT / "configs/research/over_the_peg_nominal_sweep.json"
PATCH = ROOT / "configs/research/native_over_the_peg_early.patch"
SCREEN_PATCH = ROOT / "configs/research/native_over_the_peg_screen.patch"
WORK = Path("runs/otp-nominal-fast")
FULL_WORK = Path("runs/otp-nominal-early")
REQUIRED_CHECKS = {
    "native_gpu_parity",
    "actor_authority",
    "contact_grasp_release",
    "wrist_and_guards",
    "replay_admission",
    "fused_learner",
    "reference_replay",
    "rma_separation",
}


def prepare(campaign, workspace, plan, fast=True):
    otp_width.prepare(campaign, workspace, plan, 512)
    source = workspace / "source"
    apply_patch(
        source, PATCH, "Isolate nominal loss termination and manage MJX graph lifetime"
    )
    if fast:
        apply_patch(
            source,
            SCREEN_PATCH,
            "Verify decisive learner-only failures before stopping selection",
        )


def apply_patch(source, patch, message):
    subprocess.run(
        ["git", "apply", "--index", "--whitespace=error", str(patch)],
        cwd=source,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=DRL Test Lab",
            "-c",
            "user.email=research@localhost",
            "commit",
            "-m",
            message,
        ],
        cwd=source,
        check=True,
    )


def validate_workspace(campaign, workspace, plan, fast=True):
    record = read_json(workspace / "width.json")
    source = workspace / "source"
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip()
    verify_source(source, head)
    base = head + "^" if fast else head
    if (
        fast
        and subprocess.check_output(["git", "diff", base, head], cwd=source)
        != SCREEN_PATCH.read_bytes()
    ):
        raise ValueError("Selection implementation changed")
    changes = subprocess.check_output(
        ["git", "diff", record["commit"], base], cwd=source
    )
    if (
        changes != PATCH.read_bytes()
        or record["worlds"] != 512
        or record["patch"] != digest(otp_width.PATCH)
        or record["campaign"] != digest(campaign / "plan.json")
        or digest(workspace / "otp-preparation-local/frozen-cases.json")
        != plan["frozen_cases_sha256"]
        or digest(workspace / "artifacts/flow.npz") != plan["flow_sha256"]
    ):
        raise ValueError("Nominal study sources or inputs changed")
    return head


def command_for(campaign, workspace, plan, profile, seed, *, qualify=False):
    phase = "qualify" if qualify else "phase1"
    study, command = native_command(campaign, workspace, plan, phase, "flow")
    if not qualify:
        study = workspace / "training" / f"seed_{seed}"
        command = [
            x for x in command if not x.startswith(("study_root=", "hydra.run.dir="))
        ]
        command.extend(
            [
                path_override("study_root", study),
                path_override("hydra.run.dir", study / "launcher"),
            ]
        )
    command.extend(
        [
            "+runtime.learner_worlds=512",
            f"+nominal_experiment.learner_seed={seed}",
            f"+nominal_experiment.cap={profile['transition_cap']}",
            "+nominal_experiment.loss_exit=true",
        ]
    )
    if "full_screen_every" in profile:
        command.append(
            f"+nominal_experiment.full_screen_every={profile['full_screen_every']}"
        )
    return study, command


def completed(study):
    status = study / "phase1/status.json"
    if not status.exists():
        return None
    outcome = read_json(status)["status"]
    if outcome in ("budget_exhausted", "gate_failed", "phase1_accepted"):
        return outcome
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument(
        "--full-screens",
        action="store_true",
        help="Use the original exhaustive pilot workspace",
    )
    parser.add_argument("--campaign", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    fast = not args.full_screens
    workspace = (args.workspace or (WORK if fast else FULL_WORK)).resolve()
    campaign = args.campaign.resolve()
    plan = read_json(campaign / "plan.json")
    profile = read_json(PROFILE)
    if not fast:
        profile.pop("full_screen_every")
    elif (
        type(profile["full_screen_every"]) is not int
        or profile["full_screen_every"] < 1
    ):
        parser.error("Use a positive full screen interval")
    seeds = profile["learner_seeds"]
    if profile["worlds"] != 512 or not seeds or len(set(seeds)) != len(seeds):
        parser.error("Use 512 worlds and unique learner seeds")
    jobs = [command_for(campaign, workspace, plan, profile, s) for s in seeds]
    print(
        json.dumps(
            dict(
                profile,
                workspace=str(workspace),
                execute=args.execute,
                prepare_only=args.prepare_only,
                learner_only_evaluation_worlds=128,
                training_exit="confirmed_grasp_loss",
                release_seconds=2.55,
                jobs=[str(d) for d, _ in jobs],
            ),
            indent=2,
        ),
        flush=True,
    )
    if not args.execute:
        return
    if not workspace.exists():
        prepare(campaign, workspace, plan, fast)
    commit = validate_workspace(campaign, workspace, plan, fast)
    env = dict(
        os.environ,
        JAX_PLATFORMS="cuda",
        MUJOCO_GL="egl",
        XLA_PYTHON_CLIENT_PREALLOCATE="true",
        XLA_PYTHON_CLIENT_MEM_FRACTION=str(profile["jax_memory_fraction"]),
    )
    env.pop("PYTHONPATH", None)
    qualification, cmd = command_for(
        campaign, workspace, plan, profile, seeds[0], qualify=True
    )
    if not qualification.exists():
        subprocess.run(cmd, cwd=workspace / "source", env=env, check=True)
    evidence = read_json(qualification / "qualification.json")
    expected = dict(
        learner_seed=seeds[0], cap=profile["transition_cap"], loss_exit=True
    )
    if fast:
        expected["full_screen_every"] = profile["full_screen_every"]
    if not (
        evidence["accepted"]
        and evidence["source_commit"] == commit
        and evidence["num_envs"] == 512
        and REQUIRED_CHECKS <= evidence["checks"].keys()
        and all(value is True for value in evidence["checks"].values())
        and evidence["measurements"]["replay_admission"]["flow_sha256"]
        == plan["flow_sha256"]
        and evidence["nominal_experiment"] == expected
    ):
        raise ValueError("Require successful qualification of the same sweep source")
    manifest = workspace / "nominal-sweep.json"
    settings = dict(
        profile=profile,
        commit=commit,
        qualification=digest(qualification / "qualification.json"),
        commands=[command for _, command in jobs],
    )
    if manifest.exists() and read_json(manifest) != settings:
        raise ValueError("Preserve the previous sweep and use a fresh workspace")
    write_json(manifest, settings)
    if args.prepare_only:
        return
    for study, command in jobs:
        if completed(study):
            continue
        if study.exists():
            raise FileExistsError(f"Unfinished run preserved at {study}")
        print(f"Starting {study.name}", flush=True)
        result = subprocess.run(command, cwd=workspace / "source", env=env, check=False)
        outcome = completed(study)
        if result.returncode and not (
            result.returncode == 1 and outcome == "gate_failed"
        ):
            result.check_returncode()
        if not outcome:
            raise RuntimeError(f"No terminal record in {study}")
        print(study.name, outcome, flush=True)


if __name__ == "__main__":
    main()
