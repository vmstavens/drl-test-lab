"""Reconstruct clip geometry immediately before opening in the scripted pilot."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    from envs.routing_workcell.primitive_checks import clip_check

    groups = {True: [], False: []}
    for path in sorted((args.folder / "together").glob("episode_*/trajectory.npz")):
        contract = json.loads(path.with_name("contract.json").read_text())
        model = mujoco.MjModel.from_binary_path(str(path.with_name("model.mjb")))
        sim = SimpleNamespace(
            model=model,
            data=mujoco.MjData(model),
            fixture=contract["fixture"],
            cable=dict(
                segments=contract["cable_segments"],
                diameter_m=contract["cable_diameter"],
            ),
            contacts=[],
        )
        with np.load(path, allow_pickle=False) as data:

            def geometry(k, sim=sim, model=model):
                sim.data.qpos[:] = data["qpos"][k]
                mujoco.mj_forward(model, sim.data)
                c = clip_check(sim)
                return c["seated"], c["hinges_closed"], c["crossing"]

            result = json.loads(str(data["metadata_json"]))
            last = geometry(-1)
            assert last[:2] == (
                result["checks"]["seated"],
                result["checks"]["hinges_closed"],
            )
            np.testing.assert_allclose(last[2], result["checks"]["crossing"], atol=1e-6)
            first = np.flatnonzero(data["phase"] == "release both")[0]
            assert first > 0 and data["actions"][first - 1, 6::7].all()
            assert not data["actions"][first, 6::7].any()
            groups[result["success"]].append(geometry(first - 1))
    for success, values in groups.items():
        z = [v[2][2] * 1000 for v in values]
        print(
            "success",
            success,
            "n",
            len(values),
            "seated",
            sum(v[0] for v in values),
            "hinges closed",
            sum(v[1] for v in values),
            "height mm",
            min(z),
            max(z),
        )


if __name__ == "__main__":
    main()
