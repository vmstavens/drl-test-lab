"""Fit, calibrate, and load the frozen SuperSample scorer for replay sweeps."""

import hashlib
import io
import json
import os
import tempfile
import time

import flax.serialization
import jax
import jax.numpy as jp
import numpy as np
import optax

from learning.publication.io import read_json
from learning.reinforcement.supersample import (
    TransitionFlow,
    admission_probability,
    state_action_features,
    transition_features,
)

FEATURES = {
    "transition": (transition_features, 2),
    "state_action": (state_action_features, 1),
}


def episode_splits(replay, successes, seed):
    """Split archived successful rollouts by episode using their terminal rows."""
    discount = replay["discount"]
    ends = np.flatnonzero(discount == 0)
    if (
        len(ends) != successes
        or successes < 3
        or ends[-1] != len(discount) - 1
        or not np.isin(discount, [0, 1]).all()
        or not np.all(replay["reward"][ends] > 0)
    ):
        raise ValueError("Flow fitting requires complete successful reference episodes")
    episodes = np.split(np.arange(len(discount)), ends[:-1] + 1)
    order = np.random.default_rng(seed).permutation(successes)
    holdout = max(1, round(0.15 * successes))
    groups = np.split(order, [successes - 2 * holdout, successes - holdout])
    return [np.concatenate([episodes[i] for i in group]) for group in groups], [
        group.tolist() for group in groups
    ]


def reference_identity(bootstrap):
    return {
        key: bootstrap[key] for key in ("replay_sha256", "dp_fingerprint", "contract")
    }


def validate_flow_metadata(archive, reference):
    metadata = json.loads(archive["metadata"].item())
    if metadata["version"] != 1 or metadata["reference"] != reference:
        raise ValueError(
            "SuperSample flow differs from the archived DP replay or contract"
        )
    return metadata


def inspect_flow(path, bootstrap):
    return inspect_reference_flow(path, reference_identity(bootstrap))


def inspect_reference_flow(path, reference):
    with np.load(path, allow_pickle=False) as archive:
        return validate_flow_metadata(archive, reference)


def fit_flow(bootstrap_dir, output, settings):
    bootstrap = read_json(bootstrap_dir / "bootstrap.json")
    contract = bootstrap["contract"]
    observable_dim = len(contract["observation_layout"])
    action_dim = len(contract["action_low"])
    return fit_reference_flow(
        bootstrap_dir / "reference_replay.npz",
        output,
        settings,
        reference=reference_identity(bootstrap),
        successes=bootstrap["summary"]["successes"],
        observable_dim=observable_dim,
        action_dim=action_dim,
        replay_width=observable_dim + action_dim + len(contract["privileged_layout"]),
    )


def fit_reference_flow(
    replay_path,
    output,
    settings,
    *,
    reference,
    successes,
    observable_dim,
    action_dim,
    replay_width,
    feature_mode="transition",
):
    if output.exists():
        raise FileExistsError(f"Choose a fresh flow artifact path: {output}")
    started = time.monotonic()
    contents = replay_path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != reference["replay_sha256"]:
        raise ValueError(
            "SuperSample reference replay content differs from its manifest"
        )
    with np.load(io.BytesIO(contents), allow_pickle=False) as archive:
        replay = dict(archive)

    count = len(replay["reward"])
    expected = {
        "observation": (count, replay_width),
        "next_observation": (count, replay_width),
        "action": (count, action_dim),
        "reward": (count,),
        "discount": (count,),
    }
    if any(
        replay[key].shape != shape or not np.isfinite(replay[key]).all()
        for key, shape in expected.items()
    ):
        raise ValueError(
            "Reference replay data differ from the transition feature contract"
        )
    splits, episodes = episode_splits(replay, successes, settings["seed"])
    feature_fn, _ = FEATURES[feature_mode]
    features = feature_fn(replay, observable_dim, array=np).astype(np.float32)
    center = features[splits[0]].mean(axis=0)
    scale = np.maximum(features[splits[0]].std(axis=0), 0.001)
    training, calibration, test = ((features[i] - center) / scale for i in splits)

    model = TransitionFlow(settings["layers"], settings["hidden_width"])
    params = model.init(jax.random.PRNGKey(settings["seed"]), jp.asarray(training[:1]))
    optimizer = optax.adam(settings["learning_rate"])
    opt_state = optimizer.init(params)

    @jax.jit
    def update(params, opt_state, batch):
        loss, grad = jax.value_and_grad(lambda p: model.apply(p, batch).mean())(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def score(params, batch):
        return model.apply(params, batch)

    rng = np.random.default_rng(settings["seed"])
    batch_size = settings["batch_size"]
    for epoch in range(settings["epochs"]):
        order = rng.permutation(len(training))
        for offset in range(0, len(order), batch_size):
            batch = training[order[offset : offset + batch_size]]
            params, opt_state, loss = update(params, opt_state, batch)
        if not np.isfinite(float(loss)):
            raise FloatingPointError(
                f"Nonfinite flow training loss at epoch {epoch + 1}"
            )

    scores = np.sort(np.asarray(score(params, calibration)))
    test_scores = np.asarray(score(params, test))
    if not np.isfinite(scores).all() or not np.isfinite(test_scores).all():
        raise FloatingPointError("Nonfinite flow scores on held-out episodes")
    probabilities = np.asarray(admission_probability(jp.asarray(scores), test_scores))
    metadata = dict(
        version=1,
        reference=reference,
        feature_mode=feature_mode,
        settings=settings,
        episode_splits=dict(zip(("fit", "calibration", "test"), episodes, strict=True)),
        transition_counts=dict(
            fit=len(training), calibration=len(calibration), test=len(test)
        ),
        last_training_batch_nll=float(loss),
        test_mean_nll=float(test_scores.mean()),
        test_mean_admission_probability=float(probabilities.mean()),
        fit_wall_seconds=time.monotonic() - started,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent) as temporary:
        np.savez(
            temporary,
            metadata=np.asarray(json.dumps(metadata, allow_nan=False)),
            params=np.frombuffer(flax.serialization.to_bytes(params), dtype=np.uint8),
            center=center,
            scale=scale,
            scores=scores,
        )
        temporary.flush()
        os.link(temporary.name, output)
    return metadata


def load_admission(path, *, sha256, bootstrap):
    contract = bootstrap["contract"]
    return load_reference_admission(
        path,
        sha256=sha256,
        reference=reference_identity(bootstrap),
        observable_dim=len(contract["observation_layout"]),
        action_dim=len(contract["action_low"]),
    )


def load_reference_admission(
    path,
    *,
    sha256,
    reference,
    observable_dim,
    action_dim,
    expert_similarity=False,
    feature_mode="transition",
):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != sha256:
        raise ValueError("SuperSample flow content differs from the sweep plan")
    with np.load(io.BytesIO(contents), allow_pickle=False) as archive:
        metadata = validate_flow_metadata(archive, reference)
        if metadata.get("feature_mode", "transition") != feature_mode:
            raise ValueError("SuperSample flow feature mode differs from the scorer")
        center, scale, scores = (archive[key] for key in ("center", "scale", "scores"))
        feature_fn, observable_copies = FEATURES[feature_mode]
        width = observable_copies * observable_dim + action_dim
        if (
            center.shape != (width,)
            or scale.shape != center.shape
            or scores.ndim != 1
            or not len(scores)
            or not all(np.isfinite(value).all() for value in (center, scale, scores))
            or np.any(scale <= 0)
            or np.any(scores[1:] < scores[:-1])
        ):
            raise ValueError(
                "SuperSample flow feature statistics or calibration are invalid"
            )
        settings = metadata["settings"]
        model = TransitionFlow(settings["layers"], settings["hidden_width"])
        template = model.init(jax.random.PRNGKey(0), jp.zeros((1, width)))
        params = flax.serialization.from_bytes(template, archive["params"].tobytes())
    center, scale, scores = map(jp.asarray, (center, scale, scores))

    def probability(transition):
        values = (feature_fn(transition, observable_dim) - center) / scale
        return admission_probability(
            scores, model.apply(params, values), expert_similarity=expert_similarity
        )

    return probability
