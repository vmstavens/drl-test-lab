"""Fit and bind a routing state-action prior to the verified nominal peg data."""

from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from learning.publication.io import digest, identity, read_json
from learning.reinforcement.supersample import weighted_admission_mask
from learning.sweeps.supersample import fit_reference_flow, load_reference_admission

OBSERVATIONS = 89
ACTIONS = 7
FEATURE_MODE = "state_action"
FEATURE_CONTRACT = "otp_policy89_normalized_requested7_v1"


def reference_records(preparation):
    records = read_json(preparation / "successful-reference-records.json")
    families = {r["case"]["family"] for r in records}
    frozen = read_json(preparation / "frozen-cases.json")[0]
    if len(records) != 100 or families != {c["family"] for c in frozen["reference"]}:
        raise ValueError("Expected the 100 frozen reference families")
    if not all(
        r["success"]
        and r["guard_code"] == 0
        and r["case"]["split"] == "reference"
        and r["case"]["fixture"] == "routing_peg_2"
        for r in records
    ):
        raise ValueError("Flow fitting requires guard-free nominal reference episodes")
    return records


def reference_identity(preparation, replay_sha256):
    metadata = read_json(preparation / "preparation.json")
    fields = ("trajectory_sha256", "contract_sha256", "model_sha256")
    records = reference_records(preparation)
    episodes = {r["case"]["family"]: [r[key] for key in fields] for r in records}
    return dict(
        preparation_identity=metadata["identity"],
        checkpoint_sha256=metadata["checkpoint_sha256"],
        episode_identity=identity(episodes),
        features=FEATURE_CONTRACT,
        replay_sha256=replay_sha256,
    )


def save_reference_replay(preparation, path):
    blocks = []
    for record in reference_records(preparation):
        trajectory = Path(record["trajectory"])
        if not trajectory.resolve().is_relative_to(preparation.resolve()):
            raise ValueError("Flow replay must use the relocated frozen preparation")
        if digest(trajectory) != record["trajectory_sha256"]:
            raise ValueError(f"Reference trajectory changed: {trajectory}")
        with np.load(trajectory, allow_pickle=False) as rows:
            actions = rows["policy_requests"].astype(np.float32)
            rewards = rows["reward"].astype(np.float32)
            discount = np.ones(len(rewards), dtype=np.float32)
            discount[-1] = 0
            blocks.append(
                dict(
                    observation=rows["policy_observations"].astype(np.float32),
                    next_observation=rows["next_policy_observations"].astype(
                        np.float32
                    ),
                    action=actions,
                    reward=rewards,
                    discount=discount,
                )
            )
    with path.open("xb") as stream:
        np.savez(
            stream,
            **{key: np.concatenate([r[key] for r in blocks]) for key in blocks[0]},
        )


def fit(preparation, replay_path, artifact, settings):
    save_reference_replay(preparation, replay_path)
    return fit_reference_flow(
        replay_path,
        artifact,
        settings,
        reference=reference_identity(preparation, digest(replay_path)),
        successes=100,
        observable_dim=OBSERVATIONS,
        action_dim=ACTIONS,
        replay_width=OBSERVATIONS,
        feature_mode=FEATURE_MODE,
    )


class PegReplayAdmission:
    def __init__(self, settings, num_envs):
        self.count = int(settings["count"])
        self.minimum_weight = float(settings["minimum_weight"])
        if not 0 < self.count < num_envs or not 0 < self.minimum_weight <= 1:
            raise ValueError("Invalid peg replay admission count or weight floor")
        mode = settings["mode"]
        if mode not in ("flow", "uniform"):
            raise ValueError("Unknown peg replay admission arm")
        self.score = None
        if mode == "flow":
            self.score = load_reference_admission(
                Path(settings["path"]),
                sha256=settings["sha256"],
                reference=reference_identity(
                    Path(settings["preparation"]), settings["replay_sha256"]
                ),
                observable_dim=OBSERVATIONS,
                action_dim=ACTIONS,
                expert_similarity=True,
                feature_mode=FEATURE_MODE,
            )

    def mask(self, key, transition):
        if self.score is None:
            weights = jp.ones_like(transition.reward)
        else:
            similarity = self.score(
                dict(
                    observation=transition.observation,
                    action=transition.action,
                )
            )
            weights = self.minimum_weight + (1 - self.minimum_weight) * similarity
        return weighted_admission_mask(
            jax.random.fold_in(key, 6417), weights, self.count
        )
