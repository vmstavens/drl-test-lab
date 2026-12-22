# Additional learning methods

Experiments built on the `drl-sys-lab` baseline. The baseline recipe is documented
in the [canonical learning setup](../docs/canonical-learning-setup.md).

| Method | Status | References |
| --- | --- | --- |
| SuperMimic | Implemented and piloted on Playground. The documented October campaign missed its full targets. | Liao et al. (2026), [paper](https://arxiv.org/abs/2610.28480v1), [local PDF](super-mimic.pdf), [authors' project](https://supermimic.github.io/), [method and campaign notes](../docs/methods/supermimic.md) |
| FlashSAC | ReacherHard categorical critic pilot reached 99/100 held-out on seed 1. At nominal DLO, the categorical critic passed the independent gate sooner on both paired pilot seeds. In a separate completed actor comparison, the MLP passed both seeds while the tested FlashSAC-style actor missed both at the 100M cap. | [Width pilot](supersample.md#flashsac-inspired-network-width-pilot), [Actor-rate and critic pilot](supersample.md#matched-actor-rate-and-critic-pilot), [DLO critic results](../docs/dlo-env-sweep.md#completed-100m-pilot), [DLO actor results](../docs/dlo-env-sweep.md#completed-actor-comparison-on-the-recovered-reference), Kim et al. (2026), [paper](https://arxiv.org/abs/2604.04539), [official implementation](https://github.com/Holiday-Robot/FlashSAC) |
| SuperSample | ReacherHard results are summarized in the experiment report. At nominal DLO, full-admission FIFO and expert-similarity replay reached the gate at the same transition count in both paired seeds. | [Experiment notes and report](../docs/super_sample/notes.md), [DLO replay results](../docs/dlo-env-sweep.md#completed-replay-admission-comparison), [Full lab notebook](supersample.md) |

A [four-arm DRLR critic ablation](../docs/methods/drlr-critic-ablation.md) is
prepared to separate the residual critic package from the categorical value
head on WorkbenchReach; it has not yet been run.

The [nominal DLO critic confirmation sweep](../docs/dlo-env-sweep.md#confirmation-on-fresh-seeds)
uses 20 fresh paired seeds with the original pilot checkpoint and replay.
It measures transitions to the independent learner-only gate.

[Over-the-Peg](../docs/over-the-peg.md) is a separate nominal DLO routing
benchmark using the transferred categorical DRLR recipe and a frozen 100 Hz
diffusion-policy teacher. It has its own simulator qualification and
learner-only success gates.
The [flow-admission comparison](../docs/research-papers/over-the-peg-flow/README.md)
runs the frozen flow before a matched-rate uniform control on the same seed.
The separate [nominal pilot](../docs/over-the-peg-experiments.md#nominal-sweep-with-early-grasp-loss-termination)
uses three learner seeds and training-only termination after confirmed grasp loss.

The local SuperMimic PDF is the source for this implementation's method notes,
including section 3 and appendices A–D. Preserve original attribution and any
applicable distribution terms for papers.

The nominal DLO SuperMimic trial compares short analytic policy refinement
against native DRLR and a matched allowance for critic-only actor updates.
All three use the same physical acceptance gate.
[Trial protocol](../docs/methods/supermimic.md#nominal-dlo-analytic-gradient-trial)

A [nominal DLO batch-size and update-frequency experiment](../docs/dlo-env-sweep.md#replay-batch-size-and-update-frequency-experiment)
is prepared to test FlashSAC-inspired training throughput independently of the
categorical critic and policy architecture comparisons; it has not yet been run.

A separate [nominal DLO combined scaling sweep](../docs/dlo-env-sweep.md#flashsac-inspired-combined-scaling-sweep)
tests larger networks and replay batches with more environments and fewer
updates, with durable resource and crash diagnostics. The pilot was stopped at
the user's request during its first arm; no paired pilot comparison completed.

The [research manuscript index](../docs/research-papers/README.md) groups the
DLO and ReacherHard results into separate IEEE-format draft papers. The
[DLO GPU capacity study](../docs/research-papers/dlo-gpu-capacity/paper.pdf)
investigates evaluation parallelism and replay minibatching while retaining a
small training rollout population.
The circular replay comparison tests the same uniform FIFO draws with
different storage. Circular replay used roughly 2 GiB less GPU memory and
passed the independent gate on both pilot seeds. Stage-to-gate time fell on
one seed and rose on the other. [Paired pilot](../docs/research-papers/dlo-gpu-capacity/verification.md#paired-training-to-the-independent-gate)

The [nominal peg speed experiments](../docs/over-the-peg-experiments.md#short-supervised-experiment)
compare supervised imitation of successful DP requests, a fitted grasp and
release controller, and wider online DRLR batches. They use separate run
directories and retain the independent simulator gates. The canonical
WorkbenchReach recipe is unchanged.

## Cooperative multi-agent manipulation

[U-clip](../docs/research-papers/multi-agent-uclip/README.md) is the first
case study. A native press-order pilot measures coordination sensitivity.
Joint PPO and role-conditioned MAPPO are proposed learning arms. A scripted
teacher outcome cannot qualify either learner.
