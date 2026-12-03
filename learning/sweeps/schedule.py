"""Exact common training budgets without Brax evaluation-epoch rounding."""

import math


def training_schedule(ppo, model, task):
    """Round down to complete common batches; never exceed the requested cap.

    Brax receives one optimizer batch per callback. Expensive validation is
    scheduled separately at identical real-transition counts for both methods.
    """
    if ppo["action_repeat"] != 1:
        raise ValueError("Sweep requires action_repeat=1")
    batch = ppo["batch_size"] * ppo["unroll_length"] * ppo["num_minibatches"]
    collection = model["num_envs"] * model["collect_steps"]
    quantum = math.lcm(batch, collection)
    budget = task["transitions"] // quantum * quantum
    if budget < quantum:
        raise ValueError("Transition budget cannot fit one common training batch")
    interval = max(1, task["evaluation_interval"] // quantum) * quantum
    return dict(
        version=2,
        requested_transitions=task["transitions"],
        effective_transitions=budget,
        unused_transitions=task["transitions"] - budget,
        ppo_batch_transitions=batch,
        model_collection_transitions=collection,
        common_batch_transitions=quantum,
        requested_evaluation_interval=task["evaluation_interval"],
        evaluation_interval=interval,
        ppo_callback_count=budget // batch,
    )


def evaluation_due(step, last_evaluated, schedule):
    """The final partial validation interval is evaluated once, too."""
    return step != last_evaluated and (
        step == 0
        or step == schedule["effective_transitions"]
        or step % schedule["evaluation_interval"] == 0
    )
