"""Shared bootstrap and exact-budget nominal DRLR training for the sweep."""

import shutil
import time
from itertools import pairwise
from pathlib import Path

import jax.numpy as jp
import numpy as np
from skrl.utils.tensorboard import SummaryWriter

from learning.imitation.diffusion_policy import DPReference
from learning.publication.io import digest, read_json, write_json
from learning.reinforcement.diagnostics import write_evaluation, write_scalars
from learning.reinforcement.drlr2 import Trainer
from learning.reinforcement.recursive import (
    collect_bootstrap,
    require_success,
    run_learning,
)
from learning.reinforcement.task import Task


def run_stage(config, directory):
    # Already-running PointMass plans may still launch workers with the old key.
    settings = (
        config["drlr_baseline"]
        if "drlr_baseline" in config
        else config["pointmass_baseline"]
    )
    if config["recursive"]["levels"] != [0.0]:
        raise ValueError("The baseline sweep runs one nominal stage")
    task = Task(config, domain_level=0.0)
    try:
        reference = DPReference(
            config["il"]["checkpoint"],
            task.contract,
            inference_steps=config["rl"]["teacher_diffusion_steps"],
        )
        precision = settings.get("target_dp_precision", "fp32")
        if precision not in {"fp32", "bf16"} or (
            "target_dp_precision" in settings and settings["mode"] != "train"
        ):
            raise ValueError(
                "Target DP precision applies to training and is fp32 or bf16"
            )
        target_reference = (
            DPReference(
                config["il"]["checkpoint"],
                task.contract,
                inference_steps=config["rl"]["teacher_diffusion_steps"],
                mixed_precision=True,
            )
            if precision == "bf16"
            else None
        )
        replay_admission = None
        random_rate = settings.get("random_admission_probability")
        flow_admission_count = settings.get("flow_admission_count")
        if flow_admission_count is not None and "flow_artifact" not in settings:
            raise ValueError("A fixed flow admission count requires a flow artifact")
        if "flow_artifact" in settings:
            from learning.sweeps.supersample import load_admission

            if random_rate is not None:
                raise ValueError("An arm may use one replay admission policy")
            if settings["mode"] != "train":
                raise ValueError("SuperSample admission applies to online training")
            bootstrap = read_json(Path(settings["bootstrap_dir"]) / "bootstrap.json")
            replay_admission = load_admission(
                Path(settings["flow_artifact"]),
                sha256=settings["flow_sha256"],
                bootstrap=bootstrap,
            )
        elif random_rate is not None:
            if (
                settings["mode"] != "train"
                or type(random_rate) not in (int, float)
                or not 0 <= random_rate <= 1
            ):
                raise ValueError(
                    "Random replay admission needs a training probability in [0, 1]"
                )

            def replay_admission(transition):
                return jp.full(
                    transition["reward"].shape, random_rate, dtype=jp.float32
                )

        trainer = Trainer(
            config,
            task,
            reference,
            center=reference.center,
            scale=reference.scale,
            replay_admission=replay_admission,
            replay_admission_count=flow_admission_count,
            profile_optimizer=settings.get("profile_optimizer", False),
            target_reference=target_reference,
        )
        if settings["mode"] == "bootstrap":
            summary, replay = collect_bootstrap(trainer)
            path = directory / "reference_replay.npz"
            np.savez(path, **replay)
            write_json(
                directory / "bootstrap.json",
                {
                    "summary": summary,
                    "replay_sha256": digest(path),
                    "dp_fingerprint": reference.fingerprint,
                    "dp_inference_steps": config["rl"]["teacher_diffusion_steps"],
                    "contract": task.contract.to_dict(),
                    "gate": config["rl"]["bootstrap"],
                    "batch_size": config["rl"]["num_envs"],
                },
            )
        elif settings["mode"] == "train":
            train_arm(trainer, directory, Path(settings["bootstrap_dir"]), settings)
        else:
            raise ValueError(f"Unknown baseline sweep mode {settings['mode']!r}")
    finally:
        task.close()


def train_arm(trainer, directory, bootstrap_dir, settings):
    rl = trainer.rl
    budget = rl["budget"]["value"]
    width = rl["num_envs"]
    if (
        rl["budget"]["unit"] != "transitions"
        or budget % width
        or budget <= rl["warmup_vector_steps"] * width
        or rl["evaluation_gate"]["minimum_transitions"] != budget
    ):
        raise ValueError(
            "Use a shared, aligned transition budget and promote at its end"
        )
    validate_evaluation_seeds(rl, settings)
    alignment = settings.get("curve_checkpoint_alignment")
    if alignment is not None and (
        alignment <= 0 or alignment % (width * rl["chunk_steps"])
    ):
        raise ValueError("Sweep evaluation alignment must be a whole training chunk")

    bootstrap = read_json(bootstrap_dir / "bootstrap.json")
    source = bootstrap_dir / "reference_replay.npz"
    if (
        bootstrap["dp_fingerprint"] != trainer.reference.fingerprint
        or bootstrap["dp_inference_steps"] != rl["teacher_diffusion_steps"]
        or bootstrap["gate"] != rl["bootstrap"]
        or bootstrap["replay_sha256"] != digest(source)
    ):
        raise ValueError("Shared bootstrap differs from this arm's DP, gate, or replay")
    trainer.task.contract.require(bootstrap["contract"])
    require_success(
        bootstrap["summary"],
        count=rl["bootstrap"]["minimum_successes"],
        rate=rl["bootstrap"]["minimum_success_rate"],
    )
    shutil.copyfile(source, directory / "reference_replay.npz")
    with np.load(source, allow_pickle=False) as arrays:
        reference_replay = {key: jp.asarray(arrays[key]) for key in arrays.files}
    write_json(directory / "stage_config.json", trainer.config)
    write_json(directory / "reference.json", {"parent_stage": None})
    write_json(directory / "bootstrap.json", bootstrap)

    state = trainer.initialize()
    if "profile_start_transitions" in settings:
        from learning.sweeps.drlr_profile import profile_training

        reduced = None
        if "profile_precision_repeats" in settings:
            if trainer.replay_admission is not None:
                raise ValueError("The target precision profile uses FIFO replay")
            target_reference = DPReference(
                trainer.config["il"]["checkpoint"],
                trainer.task.contract,
                inference_steps=rl["teacher_diffusion_steps"],
                mixed_precision=True,
            )
            reduced = Trainer(
                trainer.config,
                trainer.task,
                trainer.reference,
                center=trainer.center,
                scale=trainer.scale,
                target_reference=target_reference,
            )
        profile_training(
            trainer, state, reference_replay, directory, settings, reduced=reduced
        )
        return
    writer = SummaryWriter(str(directory / "training"))
    evaluations = []
    milestones = iter(
        curve_milestones(
            budget, settings["curve_checkpoints"], alignment=alignment or 1
        )
    )
    next_evaluation = next(milestones)
    evaluation_seconds = 0.0

    def admission_report(state):
        counts = {name: int(value) for name, value in state.admission_counts.items()}
        considered = max(int(state.vector_steps) - rl["warmup_vector_steps"], 0) * width
        return dict(
            counts,
            considered=considered,
            retained_fraction=counts["admitted"] / max(considered, 1),
            successful_retained_fraction=(
                counts["successful_admitted"] / max(counts["successful"], 1)
            ),
        )

    def observe(state, transitions):
        nonlocal next_evaluation, evaluation_seconds
        if next_evaluation is None or transitions < next_evaluation:
            return
        endpoint = transitions == budget
        seed_start = settings["endpoint_seed_start" if endpoint else "curve_seed_start"]
        report, _ = trainer.rollout(
            state.policy_params,
            episodes=settings["evaluation_episodes"],
            seed_start=seed_start,
        )
        evaluations.append(
            {
                **report,
                "transitions": transitions,
                "gradient_updates": int(state.updates),
                "elapsed_wall_seconds": time.monotonic() - started,
                "seed_start": seed_start,
                "endpoint": endpoint,
            }
        )
        evaluation_seconds += report["wall_seconds"]
        write_evaluation(writer, report, transitions, prefix="Sweep evaluation")
        if (
            state.admission_counts is not None
            and transitions > rl["warmup_vector_steps"] * width
        ):
            admission = admission_report(state)
            write_scalars(
                writer,
                {
                    "SuperSample / Admitted transitions": admission["admitted"],
                    "SuperSample / Retained transition fraction": admission[
                        "retained_fraction"
                    ],
                    "SuperSample / Successful transitions": admission["successful"],
                    "SuperSample / Retained successful transition fraction": admission[
                        "successful_retained_fraction"
                    ],
                },
                transitions,
            )
        write_json(directory / "learner_evaluations.json", evaluations)
        while next_evaluation is not None and next_evaluation <= transitions:
            next_evaluation = next(milestones, None)

    started = time.monotonic()
    try:
        state, accepted = run_learning(
            trainer, state, reference_replay, directory, writer, on_chunk=observe
        )
    finally:
        writer.close()
    transitions = int(state.vector_steps) * width
    if transitions != budget or not evaluations or not evaluations[-1]["endpoint"]:
        raise RuntimeError("The arm did not reach its fixed-budget learner evaluation")
    trainer.save_actor(directory / "final_actor.flax", state)
    if accepted:
        trainer.save_actor(directory / "accepted_actor.flax", state)
    elapsed = time.monotonic() - started
    threshold = settings.get("curve_success_threshold")
    sustained = (
        {
            "curve_success_threshold": threshold,
            "transitions_to_sustained_success": sustained_success(
                evaluations, threshold
            ),
            "wall_seconds_to_sustained_success": sustained_success(
                evaluations, threshold, metric="elapsed_wall_seconds"
            ),
        }
        if threshold is not None
        else {}
    )
    write_json(
        directory / "summary.json",
        {
            "accepted": accepted,
            "num_envs": width,
            "seed": trainer.config["seed"],
            "transitions": transitions,
            "gradient_updates": int(state.updates),
            "wall_seconds": elapsed,
            "diagnostic_evaluation_seconds": evaluation_seconds,
            "transitions_per_second_including_evaluation": transitions / elapsed,
            "evaluation_policy": "learner_only",
            "endpoint": evaluations[-1],
            "evaluations": evaluations,
            **(
                {"target_dp_precision": settings["target_dp_precision"]}
                if "target_dp_precision" in settings
                else {}
            ),
            **sustained,
            **(
                {
                    "replay_admission": {
                        **{
                            key: settings[key]
                            for key in (
                                "flow_sha256",
                                "flow_admission_count",
                                "random_admission_probability",
                            )
                            if key in settings
                        },
                        **admission_report(state),
                    }
                }
                if state.admission_counts is not None
                else {}
            ),
        },
    )


def curve_milestones(budget, checkpoints, *, alignment=1):
    targets = (budget * index // checkpoints for index in range(1, checkpoints + 1))
    return sorted({min(target + (-target % alignment), budget) for target in targets})


def sustained_success(evaluations, threshold, *, metric="transitions"):
    """Return a metric at the second consecutive passing curve point."""
    curve = (report for report in evaluations if not report["endpoint"])
    return next(
        (
            last[metric]
            for first, last in pairwise(curve)
            if first["success_rate"] >= threshold and last["success_rate"] >= threshold
        ),
        None,
    )


def validate_evaluation_seeds(rl, settings):
    count = settings["evaluation_episodes"]
    if min(count, settings["curve_checkpoints"]) < 1:
        raise ValueError("Provide positive evaluation counts")
    if not 0 < settings.get("curve_success_threshold", 1.0) <= 1:
        raise ValueError("Curve success threshold must be in (0, 1]")
    gate = rl["evaluation_gate"]
    partitions = [
        (rl["bootstrap"]["seed_start"], rl["bootstrap"]["episodes"]),
        (rl["handoff"]["seed_start"], rl["handoff"]["episodes"]),
        (gate["seed_start"], gate["episodes"]),
        (gate["progress_seed_start"], gate["progress_episodes"]),
        (settings["curve_seed_start"], count),
        (settings["endpoint_seed_start"], count),
    ]
    ordered = sorted((start, start + size) for start, size in partitions)
    if any(
        left[1] > right[0] for left, right in zip(ordered, ordered[1:], strict=False)
    ):
        raise ValueError(
            "Reference, progress, promotion and sweep seeds must be disjoint"
        )
