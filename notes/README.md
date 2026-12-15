# Additional learning methods

Experiments built on the `drl-sys-lab` baseline. The baseline recipe is documented
in the [canonical learning setup](../docs/canonical-learning-setup.md).

| Method | Status | References |
| --- | --- | --- |
| SuperMimic | Implemented and piloted on Playground. The documented October campaign missed its full targets. | Liao et al. (2026), [paper](https://arxiv.org/abs/2610.28480v1), [local PDF](super-mimic.pdf), [authors' project](https://supermimic.github.io/), [method and campaign notes](../docs/methods/supermimic.md) |
| FlashSAC | ReacherHard categorical critic pilot reached 99/100 held-out on seed 1. At nominal DLO, the categorical critic passed the independent gate sooner on both paired pilot seeds. In the partial actor sweep, the MLP passed on seed 6 and the FlashSAC-style actor reached 32.74M transitions before exiting. | [Width pilot](supersample.md#flashsac-inspired-network-width-pilot), [Actor-rate and critic pilot](supersample.md#matched-actor-rate-and-critic-pilot), [DLO critic results](../docs/dlo-env-sweep.md#completed-100m-pilot), [DLO actor results](../docs/dlo-env-sweep.md#partial-actor-results-as-of-15-december-2026), Kim et al. (2026), [paper](https://arxiv.org/abs/2604.04539), [official implementation](https://github.com/Holiday-Robot/FlashSAC) |
| SuperSample | ReacherHard results are summarized in the experiment report. At nominal DLO, full-admission FIFO and expert-similarity replay reached the gate at the same transition count in both paired seeds. | [Experiment notes and report](../docs/super_sample/notes.md), [DLO replay results](../docs/dlo-env-sweep.md#completed-replay-admission-comparison), [Full lab notebook](supersample.md) |

The local SuperMimic PDF is the source for this implementation's method notes,
including section 3 and appendices A–D. Preserve original attribution and any
applicable distribution terms for papers.
