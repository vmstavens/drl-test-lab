"""Isolated behavior cloning experiment in the qualified peg source environment."""

import fcntl
import json
import sys
import time
from pathlib import Path

import flax.serialization
import jax
import jax.numpy as jp
import numpy as np
import optax
import yaml
from brax.training.acme import running_statistics


def load(path):
    return json.loads(path.read_text())


def validate_profile(profile):
    seeds = profile["seeds"]
    if (
        not seeds
        or not all(type(s) is int and 0 <= s < 2**32 for s in seeds)
        or len(set(seeds)) != len(seeds)
        or any(
            type(profile[k]) is not int or profile[k] < 1
            for k in ("batch_size", "epochs")
        )
        or any(
            not np.isfinite(profile[k]) or profile[k] <= 0
            for k in ("gripper_weight", "learning_rate")
        )
        or not 0 < profile["held_scale"] <= 1
    ):
        raise ValueError("Invalid distillation settings")
    guide = profile.get("guidance")
    if guide is not None:
        for axis in ("x_ramp_m", "z_ramp_m"):
            low, high = guide[axis]
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("Invalid approach interval")
        if (
            any(
                not 0 < guide[k] <= 1
                for k in ("blend", "gain", "speed_cap", "closing_xy_scale")
            )
            or type(guide["open_tail_steps"]) is not int
            or not 1 <= guide["open_tail_steps"] <= 250
        ):
            raise ValueError("Invalid approach or release settings")


def loss_value(mu, target, gripper_weight):
    """Match normalized requests and learn the sign of the gripper command."""
    motion = jp.mean((jp.tanh(mu[:, :6]) - target[:, :6]) ** 2)
    grip = jp.mean(jax.nn.softplus(-jp.where(target[:, 6] > 0, 1, -1) * mu[:, 6]))
    return motion + gripper_weight * grip


def combine(actions, obs, held_scale):
    """Average projected deterministic requests, with a majority grip vote."""
    a = jp.mean(actions, axis=0)
    scale = jp.where(obs[:, 58:59] > 0.5, held_scale, 1.0)
    a = a.at[:, :6].multiply(scale)
    return a.at[:, 6].set(jp.where(a[:, 6] >= 0, 1.0, -1.0))


def fit_guidance(replay, fit_episodes, settings):
    """Estimate grasp X and the settled open request only on fitting episodes."""
    if settings is None:
        return None
    obs, actions = np.asarray(replay.observation), np.asarray(replay.action)
    ends = np.flatnonzero(np.asarray(replay.discount) == 0) + 1
    starts = np.r_[0, ends[:-1]]
    n = settings["open_tail_steps"]
    grasp, tails = [], []
    for i in fit_episodes:
        start, end = starts[i], ends[i]
        held = np.flatnonzero(obs[start:end, 58] > 0.5)
        if not len(held) or end - start < n or np.any(actions[end - n : end, 6] >= 0):
            raise ValueError("Expected a confirmed grasp followed by an open tail")
        grasp.append(obs[start + held[0], 48])
        tails.append(actions[end - n : end])
    request = np.median(np.concatenate(tails), axis=0)
    request[6] = -1
    return dict(grasp_x_m=float(np.median(grasp)), open_request=request.tolist())


def guide_request(action, obs, settings, learned):
    """Guide the last part of the approach and hold steady after release."""
    if settings is None:
        return action
    x, z = obs[:, 48], obs[:, 50]
    initial = obs[:, 72] > 0.5
    previous_open = obs[:, 65] < 0.5
    approach = initial & previous_open & (obs[:, 58] < 0.5)
    left, right = settings["x_ramp_m"]
    low, high = settings["z_ramp_m"]
    weight = settings["blend"] * jp.clip((high - z) / (high - low), 0, 1)
    weight *= jp.clip((x - left) / (right - left), 0, 1)
    # The qualified TCP controller maps a unit translation request to 5 mm.
    desired = settings["gain"] * (learned["grasp_x_m"] - x) / 0.005
    limit = settings["speed_cap"]
    delta = jp.clip(desired, -limit, limit) - action[:, 0]
    action = action.at[:, 0].add(jp.where(approach, weight * delta, 0.0))
    closing = initial & ~previous_open
    action = action.at[:, :2].multiply(
        jp.where(closing[:, None], settings["closing_xy_scale"], 1.0)
    )
    return jp.where(
        (~initial & previous_open)[:, None], jp.asarray(learned["open_request"]), action
    )


def fit_actor(cfg, dp, replay, indices, profile, seed, output):
    from learning.experiments.compiled_peg_runtime import engine_config
    from learning.reinforcement.brax_networks import make_rma_sac_networks
    from learning.reinforcement.peg_rma import spec_for_config

    started = time.monotonic()
    settings = engine_config(cfg)["rl"]
    spec = spec_for_config(cfg)
    mean_min, mean_max = (jp.asarray(dp.normalization[k]) for k in ("min", "max"))
    scale = jp.where(mean_max > mean_min, mean_max - mean_min, 1)
    mean = jp.concatenate((mean_min + scale / 2, jp.zeros(18)))
    std = jp.maximum(
        jp.concatenate((scale / 2, jp.ones(18))),
        settings["observation_normalization_std_min"],
    )
    norm = running_statistics.init_state(jp.zeros(spec.phase1_observation_dim))
    norm = norm.replace(
        mean=mean,
        std=std,
        summed_variance=std**2,
        std_eps=jp.asarray(norm.std_eps, jp.float32),
    )
    network = make_rma_sac_networks(
        spec.phase1_observation_dim,
        7,
        running_statistics.normalize,
        actor_hidden_sizes=tuple(settings["actor_hidden_sizes"]),
        initial_std=settings["initial_action_std"],
        minimum_std=settings["minimum_action_std"],
        maximum_std=settings["maximum_action_std"],
        rma_spec=spec,
    ).policy_network
    params = network.init(jax.random.PRNGKey(seed))
    optimizer = optax.adam(profile["learning_rate"])
    state = optimizer.init(params)
    x, y = replay.observation, replay.action

    def loss(weights, obs, target):
        logits = network.apply(norm, weights, obs)
        return loss_value(logits[:, :7], target, profile["gripper_weight"])

    @jax.jit
    def update(weights, state, obs, target):
        gradient = jax.grad(loss)(weights, obs, target)
        updates, state = optimizer.update(gradient, state, weights)
        return optax.apply_updates(weights, updates), state

    score = jax.jit(loss)
    rng = np.random.default_rng(seed)
    best = float("inf")
    batch_size = profile["batch_size"]
    for epoch in range(profile["epochs"]):
        shuffled = rng.permutation(indices["fit"])
        for begin in range(0, len(shuffled), batch_size):
            batch = shuffled[begin : begin + batch_size]
            params, state = update(params, state, x[batch], y[batch])
        cal = indices["calibration"]
        observed = float(score(params, x[cal], y[cal]))
        if not np.isfinite(observed):
            raise ValueError("Nonfinite calibration loss")
        if observed < best:
            best, best_params, best_epoch = observed, params, epoch + 1
    test = indices["test"]
    output.write_bytes(flax.serialization.to_bytes((norm, best_params)))
    return dict(
        seed=seed,
        best_epoch=best_epoch,
        calibration_loss=best,
        test_loss=float(score(best_params, x[test], y[test])),
        seconds=time.monotonic() - started,
    )


def validate_cases(families, records):
    groups = [families[k] for k in ("reference", "selection", "test-a", "test-b")]
    if any(len(group) != 100 for group in groups):
        raise ValueError("Require complete 100-case panels")
    if [r["case"] for r in records] != groups[0]:
        raise ValueError("Reference families or order changed")
    for key in ("family", "cable_seed"):
        if len({case[key] for group in groups for case in group}) != 400:
            raise ValueError(f"Overlapping {key} in reference or evaluation")


def pilot_grid(seeds, selection):
    """Three individual policies and their mean on the same 16 pilot resets."""
    if len(seeds) != 3:
        raise ValueError("The matched 128-world pilot requires exactly three seeds")
    cases = [selection[i] for i in [*range(15), 79]]
    weights = np.vstack((np.eye(3), np.ones(3) / 3))
    arms = [
        dict(seed=seed, weights=w.tolist(), held_scale=scale)
        for scale in (0.85, 1.0)
        for seed, w in zip([*seeds, None], weights, strict=True)
    ]
    return cases, arms


def pilot(env, actor, actors, cases, arms, output):
    """Evaluate unassisted actors without approach or release guidance."""
    from envs.routing_workcell.compiled_peg_math import project_action

    from learning.evaluation.compiled_peg_rollouts import PreparedPegEvaluation
    from learning.persistence import durable_json

    def policy(params, obs, previous, history, keys):
        members, settings = params
        requests = jax.vmap(lambda p: actor(p, obs, previous, history, keys))(members)
        action = jp.einsum("wa,awd->wd", settings[:, :3], requests)
        scale = jp.where(obs[:, 58:59] > 0.5, settings[:, 3:4], 1.0)
        return project_action(action.at[:, :6].multiply(scale))

    settings = jp.array([a["weights"] + [a["held_scale"]] for a in arms])
    params = actors, settings.repeat(len(cases), axis=0)
    rows = PreparedPegEvaluation(env, policy)(params, output / "pilot")
    if [r["case"] for r in rows] != cases * len(arms):
        raise ValueError("Pilot cases changed")
    for i, arm in enumerate(arms):
        group = rows[i * len(cases) : (i + 1) * len(cases)]
        arm.update(
            successes=sum(r["success"] for r in group),
            guards=sum(bool(r["guard_code"]) for r in group),
            max_controls=max(r["steps"] for r in group),
        )
    durable_json(output / "pilot.json", dict(arms=arms, cases_per_arm=len(cases)))
    print(arms, flush=True)


def screen(cfg, dp, replay, families, profile, output, manifest, *, pilot_only):
    from learning.collection.primitive_dataset import sha256
    from learning.evaluation.compiled_peg_rollouts import (
        PreparedPegEvaluation,
        actor_policy,
    )
    from learning.experiments.compiled_peg_runtime import (
        engine_config,
        environment,
        progress_screen,
    )
    from learning.persistence import durable_json
    from learning.reinforcement.compiled_peg_drlr import PegCompiledTrainer
    from learning.routing_curriculum import accept_tests

    def panel(name):
        started = time.monotonic()
        env = environment(cfg, families[name])
        evaluator = PreparedPegEvaluation(env, policy)
        rows = evaluator(params, output / name)
        if [r["case"] for r in rows] != families[name]:
            raise ValueError("Incomplete or changed evaluation panel")
        summary = load(output / name / "summary.json")
        summary["seconds"] = time.monotonic() - started
        print(name, summary, flush=True)
        return rows, summary

    started = time.monotonic()
    if pilot_only:
        cases, arms = pilot_grid(profile["seeds"], families["selection"])
        env = environment(cfg, cases * len(arms))
    else:
        env = environment(cfg, families["selection"])
    trainer = PegCompiledTrainer(engine_config(cfg), env, dp, replay)
    template = (
        running_statistics.init_state(jp.zeros(trainer.obs_size)),
        trainer.networks.policy_network.init(jax.random.PRNGKey(0)),
    )
    actors = []
    for seed, record in zip(profile["seeds"], manifest["actors"], strict=True):
        path = output / f"actor-{seed}.flax"
        if record["seed"] != seed or sha256(path) != record["sha256"]:
            raise ValueError("Actor checkpoint changed")
        actors.append(flax.serialization.from_bytes(template, path.read_bytes()))
    params = jax.tree.map(lambda *arrays: jp.stack(arrays), *actors)
    actor = actor_policy(trainer)
    if pilot_only:
        return pilot(env, actor, params, cases, arms, output)

    def policy(weights, obs, previous, history, keys):
        actions = jax.vmap(lambda p: actor(p, obs, previous, history, keys))(weights)
        action = combine(actions, obs, profile["held_scale"])
        return guide_request(
            action, obs, profile.get("guidance"), manifest["identity"]["guidance"]
        )

    destination = output / "selection"
    rows = PreparedPegEvaluation(env, policy)(params, destination)
    if [r["case"] for r in rows] != families["selection"]:
        raise ValueError("Incomplete or changed selection panel")
    passed = progress_screen(rows, template=True, threshold=0.95)
    report = dict(
        selection=load(destination / "summary.json"),
        selection_seconds=time.monotonic() - started,
        screen_pass=passed,
        accepted=False,
        manifest_sha256=sha256(output / "fit.json"),
    )
    durable_json(output / "screen.json", report)
    print(report, flush=True)
    if passed:
        tests, timings = [], {}
        for name in ("test-a", "test-b"):
            rows, summary = panel(name)
            tests.append(rows)
            timings[name] = summary
        gate = accept_tests(tests, [families["test-a"], families["test-b"]], 1.0)
        report.update(gate=gate, tests=timings, accepted=gate["accepted"])
    report["evaluation_seconds"] = time.monotonic() - started
    durable_json(output / "result.json", report)
    print(report, flush=True)


def main():
    from learning.collection.primitive_dataset import sha256
    from learning.experiments.compiled_peg_runtime import (
        require_qualification,
        source,
        validate_sources,
    )
    from learning.persistence import durable_json
    from learning.sweeps.otp_flow import reference_records
    from learning.sweeps.supersample import episode_splits

    started = time.monotonic()
    phase, directory, settings = sys.argv[1:]
    output, profile = Path(directory), load(Path(settings))
    validate_profile(profile)
    campaign = Path.cwd().parent
    config_path = campaign / "flow/launcher/resolved_config.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    validate_sources(require_qualification(cfg)[2])
    prep, metadata, dp, records, replay = source(cfg)
    if cfg["drlr"]["critic_action_contract"] != "requested_v1" or (
        cfg["peg_execution"]["profile"] != "fine_control_10ms"
        or cfg["compiled"]["num_envs"] != 128
        or cfg["compiled"]["max_steps"] != 3500
    ):
        raise ValueError("Expected the pinned nominal 100 Hz request contract")
    cfg.pop("replay_admission", None)
    if reference_records(prep) != records:
        raise ValueError("Reference records changed")
    families = load(prep / "frozen-cases.json")[0]
    validate_cases(families, records)
    frozen_hash = sha256(prep / "frozen-cases.json")
    if frozen_hash != load(campaign / "plan.json")["frozen_cases_sha256"]:
        raise ValueError("Frozen reset families changed")
    groups, episodes = episode_splits(
        dict(discount=np.asarray(replay.discount), reward=np.asarray(replay.reward)),
        len(records),
        cfg["seed"],
    )
    names = ("fit", "calibration", "test")
    splits = dict(zip(names, episodes, strict=True))
    if splits != load(campaign / "artifacts/fit.json")["episode_splits"]:
        raise ValueError("Reference partition changed")
    identity = dict(
        version=1,
        guidance=fit_guidance(replay, splits["fit"], profile.get("guidance")),
        config_sha256=sha256(config_path),
        profile=profile,
        preparation=metadata["identity"],
        frozen_cases_sha256=frozen_hash,
        trajectories=[r["trajectory_sha256"] for r in records],
        episode_splits=splits,
    )
    if phase == "fit":
        output.mkdir(parents=True, exist_ok=False)
        actors = []
        for seed in profile["seeds"]:
            path = output / f"actor-{seed}.flax"
            metrics = fit_actor(
                cfg,
                dp,
                replay,
                dict(zip(names, groups, strict=True)),
                profile,
                seed,
                path,
            )
            metrics["sha256"] = sha256(path)
            actors.append(metrics)
            print(metrics, flush=True)
        durable_json(
            output / "fit.json",
            dict(identity=identity, actors=actors, seconds=time.monotonic() - started),
        )
    elif phase in ("pilot", "screen"):
        manifest = load(output / "fit.json")
        if manifest["identity"] != identity:
            raise ValueError("Training contract changed since fitting")
        lock = Path(cfg["gpu_lock"])
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            screen(
                cfg,
                dp,
                replay,
                families,
                profile,
                output,
                manifest,
                pilot_only=phase == "pilot",
            )
    else:
        raise ValueError("Use the otp_distillation workflow to fit or screen")


if __name__ == "__main__":
    main()
