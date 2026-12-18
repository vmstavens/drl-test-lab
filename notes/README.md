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

The local SuperMimic PDF is the source for this implementation's method notes,
including section 3 and appendices A–D. Preserve original attribution and any
applicable distribution terms for papers.

A [nominal DLO batch-size and update-frequency experiment](../docs/dlo-env-sweep.md#replay-batch-size-and-update-frequency-experiment)
is prepared to test FlashSAC-inspired training throughput independently of the
categorical critic and policy architecture comparisons; it has not yet been run.

A separate [nominal DLO combined scaling sweep](../docs/dlo-env-sweep.md#flashsac-inspired-combined-scaling-sweep)
tests larger networks and replay batches with more environments and fewer
updates, with durable resource and crash diagnostics. The pilot was stopped at
the user's request during its first arm; no paired pilot comparison completed.

The [research manuscript index](../docs/research-papers/README.md) groups the
DLO and ReacherHard results into separate IEEE-format draft papers.
