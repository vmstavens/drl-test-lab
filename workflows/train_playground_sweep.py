"""One isolated sweep job; preview unless --run is explicitly passed."""

import argparse
import json
import os
import time
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--method", choices=("ppo", "supermimic"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--impl", choices=("warp", "jax"), default="warp")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    from learning.sweeps.runner import validate_spec

    spec = json.loads(args.config.read_text())
    validate_spec(spec)
    task = next(t for t in spec["tasks"] if t["name"] == args.task)
    if not 0 <= args.seed < 1_000_000:
        raise ValueError("Training seed overlaps heldout namespace")
    if not args.run:
        print(
            json.dumps(
                dict(dry_run=True, task=task, method=args.method, seed=args.seed),
                indent=2,
            )
        )
        return
    os.environ.setdefault("JAX_PLATFORMS", "cuda" if args.impl == "warp" else "cpu")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
    import jax

    expected = "gpu" if args.impl == "warp" else "cpu"
    if jax.default_backend() != expected:
        raise RuntimeError(f"Expected {expected}, got {jax.default_backend()}")
    from learning.sweeps.training import train

    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "metrics.jsonl").exists():
        raise FileExistsError(
            "Job output already contains training; use a fresh attempt"
        )
    train(
        spec, task, args.method, args.seed, args.output, impl=args.impl, started=started
    )


if __name__ == "__main__":
    main()
