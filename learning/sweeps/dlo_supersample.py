"""Bind the DLO replay admission experiment to the native bootstrap contract."""

from pathlib import Path

from learning.publication.io import read_json
from learning.sweeps.supersample import load_reference_admission

OBSERVABLE_DIM = 51
ACTION_DIM = 6
REPLAY_WIDTH = 71


def reference_identity(sidecar):
    contract = sidecar["experiment_contract"]
    observation = contract["observation"]
    action = contract["action"]
    if (
        sidecar["factor_contract"] != "force_workcell_v4"
        or sidecar["reset_partition"] != "train"
        or observation["name"] != "target_align_state51_robot_base_force"
        or observation["dimension"] != OBSERVABLE_DIM
        or action["id"] != "entry_delta_v1"
        or len(action["low"]) != ACTION_DIM
        or len(action["high"]) != ACTION_DIM
    ):
        raise ValueError("Expected the nominal force51 DLO bootstrap replay")
    return {
        "replay_sha256": sidecar["replay_sha256"],
        "checkpoint_sha256": sidecar["checkpoint_sha256"],
        "contract": contract,
        "features": "observable_executed_action_pre_reset_delta_v1",
    }


def load_expert_similarity(settings, replay_path):
    sidecar = read_json(Path(replay_path).with_suffix(".json"))
    return load_reference_admission(
        Path(settings["path"]),
        sha256=settings["sha256"],
        reference=reference_identity(sidecar),
        observable_dim=OBSERVABLE_DIM,
        action_dim=ACTION_DIM,
        expert_similarity=True,
    )
