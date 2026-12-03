"""Explicit parameter warm starts; native Brax artifacts are not full recovery."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

from brax.training.agents.ppo import checkpoint


def prepare_continuation(config, environment_config):
    options = config.get("continuation", {})
    if not options.get("run"):
        return None, dict(transitions_before_run=0, elapsed_seconds_before_run=0.0)
    source = Path(options["run"]).resolve()
    reference = json.loads((source / "reference_config.json").read_text())
    if reference["checkpoint_format"] != "native_brax_ppo":
        raise ValueError("Continuation requires native Brax PPO parameters")
    for name, version in reference["packages"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Continuation package mismatch: {name}")
    if reference["environment_config"] != environment_config:
        raise ValueError("Continuation environment contract differs")
    previous = dict(reference["ppo"])
    current = dict(config["ppo"])
    for key in ("num_timesteps", "num_evals"):
        previous.pop(key)
        current.pop(key)
    if previous != current:
        raise ValueError("Continuation PPO settings differ beyond budget/evaluations")
    candidates = sorted(
        p for p in (source / "checkpoints").iterdir() if p.name.isdigit()
    )
    path = (
        source / "checkpoints" / f"{int(options['step']):012d}"
        if options.get("step") is not None
        else candidates[-1]
    )
    local_step = int(path.name)
    prior = reference.get("continuation", {})
    offset = int(prior.get("transitions_before_run", 0)) + local_step
    if offset >= config["ppo"]["num_timesteps"]:
        raise ValueError("Total target budget must exceed the source checkpoint step")
    # Read time at this checkpoint, not a later final summary for older actors.
    records = [
        json.loads(line) for line in (source / "metrics.jsonl").read_text().splitlines()
    ]
    eligible = [r for r in records if r["simulator_transitions"] <= offset]
    elapsed = max((r.get("elapsed_seconds", 0) for r in eligible), default=0)
    elapsed += prior.get("elapsed_seconds_before_run", 0)
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(str(file.relative_to(path)).encode())
        digest.update(file.read_bytes())
    lineage = dict(
        source_run=str(source),
        checkpoint=str(path),
        checkpoint_sha256=digest.hexdigest(),
        transitions_before_run=offset,
        elapsed_seconds_before_run=elapsed,
        mode="actor_critic_normalizer_warm_start",
        optimizer_restored=False,
        simulator_restored=False,
        rng_restored=False,
    )
    return checkpoint.load(path), lineage
