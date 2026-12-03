"""Evaluate a frozen official or aligned policy on declared fresh seeds."""

import argparse
import json
from pathlib import Path

import jax.numpy as jp

from envs.playground_supermimic import PlaygroundReorientTask
from learning.baselines.playground_policy import load_reference_policy
from learning.baselines.validation import evaluate_policy
from learning.supermimic.policy import load_actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--assets", default="data/assets/mujoco_menagerie")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    seed_start = 2_000_000 if args.split == "validation" else 4_000_000
    if args.episodes < 1 or args.episodes > 1_000_000:
        raise ValueError("Invalid evaluation episode count")
    print(
        f"{args.split}: {args.episodes} episodes, "
        f"seeds from {seed_start}, 1000 controls"
    )
    if not args.run:
        print("DRY RUN: add --run to evaluate the frozen policy")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    if args.run_dir:
        if args.step is None:
            selected = json.loads(
                (args.run_dir / "selected_checkpoint.json").read_text()
            )
            if selected.get("source_checkpoint"):
                checkpoint = Path(selected["source_checkpoint"])
                run, step = checkpoint.parent.parent, int(checkpoint.name)
            else:
                run, step = args.run_dir, selected["local_step"]
        else:
            run, step = args.run_dir, args.step
        environment, policy = load_reference_policy(run, step)
        source_record = dict(run=str(run.resolve()), checkpoint_step=step)
    else:
        manifest = json.loads(args.manifest.read_text())
        actor = load_actor(
            checkpoint=args.manifest.parent / manifest["checkpoint"],
            config=manifest["config"],
        )
        task = PlaygroundReorientTask(config_overrides={"menagerie_path": args.assets})
        if (
            actor.contract != task.learning_contract
            or manifest["config"]["model_spec"] != task.model_spec
        ):
            raise ValueError("Policy is not compatible with the aligned upstream task")
        environment = task.upstream

        def policy(obs, key):
            del key
            return actor.batch_action(obs["state"][None], jp.zeros((1, 16)))[0], {}

        source_record = dict(manifest=str(args.manifest.resolve()))
    summary, rows = evaluate_policy(
        environment, policy, seed_start=seed_start, episodes=args.episodes, horizon=1000
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.output / "episodes.json").write_text(json.dumps(rows, indent=2))
    (args.output / "protocol.json").write_text(
        json.dumps(
            dict(
                source=source_record,
                split=args.split,
                seed_start=seed_start,
                episodes=args.episodes,
                horizon=1000,
                deterministic=True,
            ),
            indent=2,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
