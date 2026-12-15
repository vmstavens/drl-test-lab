import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from learning.sweeps.dlo_actor_architecture import FlashSACMean
from tools import run_dlo_actor_sweep


def test_flashsac_mean_updates_and_restores_batch_statistics():
    model = FlashSACMean(width=70, action_size=6)
    batch = jnp.arange(8 * 65, dtype=jnp.float32).reshape(8, 65) / 100
    variables = model.init(jax.random.PRNGKey(6), batch)

    def loss(params):
        outputs, statistics = model.apply(
            {"params": params, "batch_stats": variables["batch_stats"]},
            batch,
            training=True,
            mutable=["batch_stats"],
        )
        return jnp.square(outputs).mean(), statistics

    (_, statistics), gradients = jax.jit(jax.value_and_grad(loss, has_aux=True))(
        variables["params"]
    )
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradients))
    np.testing.assert_allclose(
        statistics["batch_stats"]["input_norm"]["mean"],
        batch.mean(axis=0) * 0.01,
        atol=1e-7,
    )
    saved = {"params": variables["params"], **statistics}
    restored = serialization.from_bytes(variables, serialization.to_bytes(saved))
    single = model.apply(restored, batch[:1])
    assert single.shape == (1, 6)
    np.testing.assert_allclose(single, model.apply(saved, batch)[:1], atol=2e-6)


def test_dlo_actor_sweep_changes_only_the_policy_mean(tmp_path, monkeypatch):
    replay = tmp_path / "reference.npz"
    monkeypatch.setattr(
        run_dlo_actor_sweep,
        "verified_reference",
        lambda _: (
            tmp_path / "dp.pkl",
            replay,
            {
                "checkpoint_sha256": "dp",
                "replay_sha256": "replay",
                "collection": {"batch_size": 64},
            },
        ),
    )
    monkeypatch.setattr(
        run_dlo_actor_sweep, "native_python", lambda root, _: root / ".venv/bin/python"
    )
    output = tmp_path / "output"
    build = run_dlo_actor_sweep.build_comparison
    arms = build(tmp_path, tmp_path, output)["arms"]
    assert [(arm["seed"], arm["actor_architecture"]) for arm in arms] == [
        (6, "mlp"),
        (6, "flashsac"),
        (7, "flashsac"),
        (7, "mlp"),
    ]
    for arm in arms:
        command = arm["command"]
        assert arm["replay_admission"] == "fifo"
        assert all("dlo_flow" not in arg for arg in command)
        assert "+sweep.drlr2.dlo_research_q_head=categorical" in command
        assert "sweep.start_dr_level=0" in command
        assert "sweep.dr_levels=[]" in command
        assert "sweep.drlr2.evaluation_gate.episodes=512" in command
        assert "sweep.drlr2.evaluation_gate.success_threshold=0.95" in command
        assert arm["transition_cap"] == 100_000_000

    def learning_command(arm):
        return [arg for arg in arm["command"] if not arg.startswith("hydra.run.dir=")]

    width_override = "+sweep.drlr2.dlo_research_actor_width=70"
    assert learning_command(arms[1]) == learning_command(arms[0]) + [width_override]
    assert learning_command(arms[2]) == learning_command(arms[3]) + [width_override]
    smoke = build(tmp_path, tmp_path, output, smoke=True)["arms"]
    assert [(arm["seed"], arm["transition_cap"]) for arm in smoke] == [
        (6, 1_012_480),
        (6, 1_012_480),
    ]
    assert not output.exists()
