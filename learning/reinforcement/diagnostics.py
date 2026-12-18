"""Default task-independent TensorBoard diagnostics; no policy or RNG mutations."""

import time
from collections import deque

import jax
import numpy as np

# These are sums over optimization updates before chunk/interval reduction.
UPDATE_KEYS = (
    "actor_loss",
    "critic_loss",
    "bellman_target_mean",
    "bellman_target_min",
    "bellman_target_max",
    "bellman_target_boundary_fraction",
    "q1_mean",
    "q2_mean",
    "td_error_rms",
    "q_below_zero_fraction",
    "rl_q_mean",
    "il_q_mean",
    "sample_reward_sum",
    "sample_positive_count",
    "sample_positive_fraction",
    "zero_positive_batch_fraction",
    "online_reward_sum",
    "online_positive_fraction",
    "online_zero_positive_fraction",
    "reference_reward_sum",
    "reference_positive_fraction",
    "reference_zero_positive_fraction",
    "reference_sample_fraction",
)

LABELS = {
    "actor_loss": "Loss / Actor",
    "critic_loss": "Loss / Critic",
    "bellman_target_mean": "Q-network / Bellman target mean",
    "bellman_target_min": "Q-network / Bellman target min",
    "bellman_target_max": "Q-network / Bellman target max",
    "bellman_target_boundary_fraction": "Q-network / Bellman target boundary fraction",
    "q1_mean": "Q-network / Q1 (mean)",
    "q2_mean": "Q-network / Q2 (mean)",
    "td_error_rms": "Q-network / TD error RMS",
    "q_below_zero_fraction": "Q-network / Fraction predictions below zero",
    "rl_q_mean": "Q-network / RL action Q (mean)",
    "il_q_mean": "Q-network / IL action Q (mean)",
    "sample_reward_sum": "Replay / Sample reward sum",
    "sample_positive_count": "Replay / Sample positive reward count",
    "sample_positive_fraction": "Replay / Sample positive reward fraction",
    "zero_positive_batch_fraction": "Replay / Zero-positive batch fraction",
    "online_reward_sum": "Replay / Online reward sum",
    "online_positive_fraction": "Replay / Online positive reward fraction",
    "online_zero_positive_fraction": "Replay / Online zero-positive batch fraction",
    "reference_reward_sum": "Replay / Reference reward sum",
    "reference_positive_fraction": "Replay / Reference positive reward fraction",
    "reference_zero_positive_fraction": (
        "Replay / Reference zero-positive batch fraction"
    ),
    "reference_sample_fraction": "Replay / Reference sample fraction",
    "teacher_fraction": "Which / Actor",
    "learner_probability": "Selection / Learner probability",
    "q1_advantage": "Selection / Q1 advantage",
    "q2_advantage": "Selection / Q2 advantage",
    "conservative_advantage": "Selection / Conservative advantage",
    "learner_disagreement": "Selection / Learner critic disagreement",
    "teacher_disagreement": "Selection / Teacher critic disagreement",
}


def write_scalars(writer, values, transitions):
    for tag, value in values.items():
        writer.add_scalar(tag=tag, value=float(value), timestep=int(transitions))


def write_evaluation(writer, result, transitions, *, prefix="Evaluation"):
    """Full promotion and disjoint progress evaluations retain separate series."""
    names = {
        "success_rate": "Success rate",
        "episodes": "Episodes",
        "successes": "Successful episodes",
        "mean_length": "Mean episode length",
        "successful_mean_length": "Successful mean episode length",
        "mean_reward": "Total reward (mean)",
        "wall_seconds": "Wall seconds",
        "vector_steps": "Vector steps",
    }
    values = {
        f"{prefix} / {label}": result[key]
        for key, label in names.items()
        if key in result
    }
    if result.get("success_rate") == 0 and "successful_mean_length" in result:
        values[f"{prefix} / Successful mean episode length"] = float("nan")
    write_scalars(writer, values, transitions)


def snapshot_metrics(trainer, state, *, per_dimension=False, full_groups=False):
    """Compute snapshots only at host logging boundaries; factors stay unscaled."""
    raw = np.asarray(state.environment.obs)
    previous = np.asarray(state.previous_action)
    center, scale = np.asarray(trainer.center), np.asarray(trainer.scale)
    observable = raw[..., : trainer.o]
    factors = raw[..., trainer.o : trainer.o + trainer.f]
    normalized = (observable - center) / scale
    groups = {
        "observable": (observable, normalized),
        "previous_action": (previous, previous),
        "privileged_factors": (factors, factors),
    }
    values = {}
    for group, (original, network) in groups.items():
        for kind, array in (("raw", original), ("network_input", network)):
            stats = {
                "mean": np.mean(array),
                "std": np.std(array),
                "min": np.min(array),
                "max": np.max(array),
                "max abs": np.max(np.abs(array)),
                "nonfinite fraction": 1 - np.mean(np.isfinite(array)),
            }
            for label, value in stats.items():
                if (
                    per_dimension
                    or full_groups
                    or (kind == "raw" and label == "max abs")
                    or (
                        kind == "network_input"
                        and label in {"std", "max abs", "nonfinite fraction"}
                    )
                ):
                    values[f"Diagnostics / Observation {group} {kind} {label}"] = value
    all_raw = np.concatenate((observable, previous, factors), axis=-1)
    all_input = np.concatenate((normalized, previous, factors), axis=-1)
    all_center = np.r_[center, np.zeros(trainer.a + trainer.f)]
    all_scale = np.r_[scale, np.ones(trainer.a + trainer.f)]
    values.update(
        {
            "Diagnostics / Normalizer floor fraction": np.mean(all_scale <= 0.00100001),
            "Diagnostics / Normalizer std min": np.min(all_scale),
            "Diagnostics / Normalizer std max": np.max(all_scale),
            "Diagnostics / Observation near-constant dimension fraction": np.mean(
                np.std(all_raw, axis=0) < 1e-5
            ),
        }
    )
    _, std = trainer.actor.apply(
        state.policy_params,
        trainer.features(state.environment.obs, state.previous_action),
    )
    std = np.mean(np.asarray(std), axis=0)
    for label, op in (("min", np.min), ("mean", np.mean), ("max", np.max)):
        values[f"Policy / Action std ({label})"] = op(std)
    values["Policy / Entropy temperature"] = np.exp(float(state.log_alpha))
    if per_dimension:
        for i in range(all_raw.shape[-1]):
            prefix = f"Diagnostics / Observation dimension {i:02d}"
            values.update(
                {
                    f"{prefix} normalizer mean": all_center[i],
                    f"{prefix} normalizer std": all_scale[i],
                    f"{prefix} current raw std": np.std(all_raw[:, i]),
                    f"{prefix} normalized max abs": np.max(np.abs(all_input[:, i])),
                }
            )
        for i in range(trainer.a):
            values[f"Policy / Action std {i}"] = std[i]
    # The task owns labels, units and aggregation. Absent signals stay absent.
    values.update(trainer.task.logging_metrics(state.environment))
    return values


class TrainingLogger:
    """Bounded host episode/accounting state, stored separately in recovery metadata.

    Chunks already synchronize in run_learning. Episode events preserve every
    completion, even several episodes in one slot within a single chunk. Other
    scalar metrics are weighted by vector steps or actual gradient updates.
    """

    def __init__(self, writer, trainer, saved=None):
        self.writer, self.trainer = writer, trainer
        options = trainer.config.get("runtime", {})
        self.detail = options.get("metric_detail", "essential")
        if self.detail not in {"off", "essential", "debug"}:
            raise ValueError("runtime.metric_detail must be off, essential or debug")
        self.interval = options.get("log_interval_transitions", 20000)
        if (
            isinstance(self.interval, bool)
            or not isinstance(self.interval, int)
            or self.interval < 1
        ):
            raise ValueError(
                "runtime.log_interval_transitions must be a positive integer"
            )
        self.per_dimension = self.detail == "debug" and options.get(
            "log_per_dimension_diagnostics", True
        )
        n = trainer.rl["num_envs"]
        self.partial_return = np.zeros(n)
        self.partial_length = np.zeros(n, dtype=np.int64)
        self.partial_teacher = np.zeros(n)
        self.valid_episode = np.ones(n, dtype=bool)
        self.outcomes = deque(maxlen=100)
        self.pending = {}
        self.steps = self.updates = 0
        self.completed = []
        self.last_transition = 0
        self.clock = time.perf_counter()
        if saved:
            if saved.get("version") != 1:
                raise ValueError("Unsupported logging recovery version")
            for name in ("partial_return", "partial_length", "partial_teacher"):
                value = np.asarray(saved[name])
                if value.shape != (n,):
                    raise ValueError("Logging recovery environment count changed")
                setattr(self, name, value)
            self.valid_episode = np.asarray(saved["valid_episode"], dtype=bool)
            self.outcomes.extend(saved["outcomes"])
            self.pending = saved["pending"]
            self.steps, self.updates = saved["steps"], saved["updates"]
            self.completed = saved["completed"]
            self.last_transition = saved["last_transition"]
        self.started_at = self.last_transition

    def start(self, state, *, restored=False):
        self.started_at = int(state.vector_steps) * self.trainer.rl["num_envs"]
        self.clock = time.perf_counter()
        if not restored and self.started_at:
            # Old checkpoints have no partial-return metadata. Discard each
            # incomplete episode once instead of reporting a truncated return.
            self.valid_episode[:] = False
            self.last_transition = self.started_at

    def state(self):
        if self.detail == "off":
            return None
        return dict(
            version=1,
            valid_episode=self.valid_episode.tolist(),
            partial_return=self.partial_return.tolist(),
            partial_length=self.partial_length.tolist(),
            partial_teacher=self.partial_teacher.tolist(),
            outcomes=list(self.outcomes),
            pending=self.pending,
            steps=self.steps,
            updates=self.updates,
            completed=self.completed,
            last_transition=self.last_transition,
        )

    def observe(self, metrics, steps):
        if self.detail == "off":
            return
        metrics = jax.device_get(metrics)
        events = metrics["_episode_events"]
        for batch in events:
            reward, done, teacher, failure = batch.T
            self.partial_return += reward
            self.partial_length += 1
            self.partial_teacher += teacher
            for i in np.flatnonzero(done):
                success = reward[i] > 0
                timeout = (
                    not success
                    and not failure[i]
                    and (
                        self.partial_length[i]
                        >= self.trainer.config["task"]["env"]["episode_length"]
                    )
                )
                code = 1 if success else (2 if timeout else 3)
                if self.valid_episode[i]:
                    self.outcomes.append(code)
                    self.completed.append(
                        [
                            float(self.partial_return[i]),
                            int(self.partial_length[i]),
                            float(self.partial_teacher[i] / self.partial_length[i]),
                            code,
                        ]
                    )
                self.valid_episode[i] = True
                self.partial_return[i] = self.partial_length[i] = self.partial_teacher[
                    i
                ] = 0
        updates = float(metrics["_updates"])
        for key in LABELS:
            if key in metrics:
                weight = updates if key in UPDATE_KEYS else steps
                self.pending[key] = (
                    self.pending.get(key, 0.0) + float(metrics[key]) * weight
                )
        for key in (
            "instant_reward_mean",
            "instant_reward_min",
            "instant_reward_max",
            "teacher_action_mse",
            "executed_saturation",
        ):
            self.pending[key] = self.pending.get(key, 0.0) + float(metrics[key]) * steps
        if self.per_dimension:
            for key in (
                "action_actor_mean",
                "action_actor_std",
                "action_executed_mean",
                "action_physical_mean",
            ):
                old = np.asarray(self.pending.get(key, np.zeros(self.trainer.a)))
                self.pending[key] = (old + np.asarray(metrics[key]) * steps).tolist()
        self.steps += steps
        self.updates += updates

    def flush(self, state, *, force=False):
        transitions = int(state.vector_steps) * self.trainer.rl["num_envs"]
        if (
            self.detail == "off"
            or not self.steps
            or (not force and transitions - self.last_transition < self.interval)
        ):
            return
        values = {}
        for key, tag in LABELS.items():
            count = self.updates if key in UPDATE_KEYS else self.steps
            if key in self.pending and count:
                values[tag] = self.pending[key] / count
        for stat in ("mean", "min", "max"):
            values[f"Reward / Instantaneous reward ({stat})"] = (
                self.pending[f"instant_reward_{stat}"] / self.steps
            )
        values["Policy / Teacher action RMSE"] = np.sqrt(
            self.pending["teacher_action_mse"] / self.steps
        )
        values["Policy / Executed saturation fraction"] = (
            self.pending["executed_saturation"] / self.steps
        )
        if self.completed:
            episodes = np.asarray(self.completed)
            for stat, op in (("mean", np.mean), ("min", np.min), ("max", np.max)):
                values[f"Episode / Sum reward ({stat})"] = op(episodes[:, 0])
                values[f"Episode / Length ({stat})"] = op(episodes[:, 1])
            values["Episode / Length seconds (mean)"] = (
                np.mean(episodes[:, 1]) * self.trainer.task.contract.control_dt
            )
            values["Episode / Success rate"] = np.mean(episodes[:, 3] == 1)
            values["Episode / Completed episodes"] = len(episodes)
            values["Training assisted / completed"] = len(episodes)
            values["Training assisted / successes"] = np.sum(episodes[:, 3] == 1)
            values["Which / Teacher fraction (episode mean)"] = np.mean(episodes[:, 2])
        if self.outcomes:
            for code, label in (
                (1, "Successful episode fraction"),
                (2, "Timeout fraction"),
                (3, "Failure termination fraction"),
            ):
                values[f"Training outcomes (mixed, last 100 episodes) / {label}"] = (
                    self.outcomes.count(code) / len(self.outcomes)
                )
        if self.per_dimension:
            for i in range(self.trainer.a):
                for name, label in (
                    ("actor_mean", "actor mean"),
                    ("actor_std", "actor std"),
                    ("executed_mean", "executed mean"),
                    ("physical_mean", "physical mean"),
                ):
                    values[f"Diagnostics / Action dimension {i} {label}"] = (
                        self.pending[f"action_{name}"][i] / self.steps
                    )
        values.update(
            snapshot_metrics(
                self.trainer,
                state,
                per_dimension=self.per_dimension,
                full_groups=self.detail == "debug",
            )
        )
        now = time.perf_counter()
        # A recovery has no meaningful prior-process wall clock. Only measure
        # transitions observed in this process; its first point starts a new clock.
        values["System / Transitions per second"] = (
            transitions - self.started_at
        ) / max(now - self.clock, 1e-9)
        write_scalars(self.writer, values, transitions)
        # Keep the template's existing dashboards working.
        write_scalars(
            self.writer,
            {
                f"Training assisted / {key}": values[tag]
                for key, tag in LABELS.items()
                if key
                in {
                    "actor_loss",
                    "critic_loss",
                    "bellman_target_mean",
                    "teacher_fraction",
                }
                and tag in values
            },
            transitions,
        )
        write_scalars(
            self.writer,
            {"Entropy / Temperature": values["Policy / Entropy temperature"]},
            transitions,
        )
        self.last_transition = self.started_at = transitions
        self.clock = now
        self.pending, self.completed = {}, []
        self.steps = self.updates = 0
