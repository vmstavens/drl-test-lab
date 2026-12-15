# Replay Admission and Wall-Clock Convergence in Diffusion-Policy-Assisted DRLR

DRL Test Lab · Technical report · 13 December 2026

**Abstract.** We measure time to learner-only convergence in an off-policy DRLR implementation with a frozen Diffusion Policy reference. On ReacherHard, doubling the number of environments at matched update-to-data ratio sped up a rollout probe 1.68× and reduced the full fused training time by 1.45%. At 1,024 environments with 250,000 replay slots, random admission at comparable retention reached the success target sooner than a frozen normalizing-flow filter on all three paired seeds. In a separate mixed-precision experiment, applying BF16 to the reference network’s critic-target inference reduced warmed fused-chunk time by 3.58%. Over eight completed seed pairs from an unfinished convergence campaign, BF16 reached sustained 90% sooner on seven seeds and passed eight independent promotion gates versus six for FP32. Nominal deformable linear object insertion is the next test of a matched distributional critic. Its pilot had started at the report cutoff.

**Index Terms—**off-policy reinforcement learning, experience replay, diffusion policy, distributional critic, mixed precision, wall-clock convergence.

## I. Introduction

Parallel simulation increases the rate at which an off-policy learner collects transitions. The speed of learning also depends on how often the learner updates and on the cost of each update. Replay capacity and update frequency can affect final performance [1]. FlashSAC combines high data throughput, large batches, fewer updates, and measures that stabilize the critic [2]. The same strategy may be useful for DRLR, where optimization includes calls to a frozen Diffusion Policy (DP) in addition to the actor and critic [3].

This study examines three changes on ReacherHard. We compare environment counts at fixed updates per transition, test whether an expert-density score improves online replay admission, and evaluate mixed precision inside frozen DP target inference. A nominal DLO insertion pilot extends the study to a contact-rich task with a stricter independent success gate.

## II. Methods

### A. Training and evaluation

ReacherHard uses a frozen DP for initial successful-reference collection and as a candidate during training. The critic samples 30% of each batch from successful reference replay. An online FIFO ring supplies the rest. The principal comparisons use batch size 512, 512,000 unfiltered warmup transitions with 4,000 critic updates, and a cap of 8.192 million raw training transitions. The same DP, archived reference replay, and evaluation seed partitions are reused across paired arms.

Let *E* be the number of environments, *U* the post-warmup gradient updates per vector step, and *B* the minibatch size. The update-to-data ratio is *U/E*. The number of replay draws per new transition is *BU/E*, counting both sources in a minibatch. Doubling *E* while keeping *U* fixed halves both ratios at a fixed batch size.

The primary ReacherHard endpoint is elapsed time at the second of two consecutive learner-only checkpoints at or above 90% success. Each checkpoint evaluates 100 episodes. Separately seeded held-out and promotion panels check final quality. The strict promotion panel requires 100 successes in 100 episodes. Training-success logs may include DP assistance. Raw transitions, fixed-cap time, held-out scores, and promotion accompany the primary timing.

### B. Replay admission

The frozen normalizing flow scores standardized features from the observation, executed action, and observable change. A likelihood rank calibrated on successful reference data gives higher admission weights to transitions that are less typical of that data. The original filter performs stochastic admission after common warmup. Its random control uses the logged flow retention rate for the same training seed.

The stronger filter selects 1,024 of 2,048 new transitions per vector step after warmup. It samples without replacement using the frozen ranks as weights. Both half-flow and FIFO train with the same environment count, update schedule, and 250,000-slot online ring. The 1,024-env FIFO schedule provides the practical speed benchmark.

### C. Target inference precision

GPU measurements were collected on an RTX 4090. The fused training profile times a warmed 1,048,576-transition window. Separate rollout and optimizer probes start from the fitted training state. Their elapsed times provide comparisons within a phase, while the fused measurement provides total training time.

The precision benchmark alternates four FP32 and BF16 trials from the same warmed learner state and RNG. Each trial executes the same 64-step training chunk. BF16 applies to dense and convolution operations in the frozen DP used for critic targets. Layer outputs, diffusion sampling, rollout DP, and critic and actor computations use FP32. The convergence campaign also uses FP32 during warmup in both arms. The campaign analysis is paired by seed and retains the observed outcomes at the reporting cutoff.

## III. Results

### A. Environment count and update rate

The 1,024-env FIFO reference with 16 updates and batch size 512 reached sustained 90% on all ten seeds with a 1M-slot ring. Median time was 221.0 s. The three-seed 250k rerun reached a 213.0 s median and finished at 99–100/100 held-out successes.

At matched *U/E* of 1/64, moving from 1,024 environments × 16 updates to 2,048 × 32 reduced the rollout probe from 0.450 s to 0.268 s. The probes each cover 131,072 transitions. The fused window changed from 51.76 s to 51.01 s. The two optimizer probes each performed 2,048 updates in approximately six seconds. Reducing the 2,048-env update count to 16 cut the fused window to 26.69 s. At the early profiling cutoff, the matched-rate learner scored 52/100 and the lower-rate learner scored 11/100. Those quality measurements come from one seed.

![Fig. 1. Time for 1,048,576 post-warmup transitions in the fused FIFO trainer. Labels give environments × optimizer updates per vector step. Batch size is 512.](figures/update-schedule.png)

Doubling width produced a substantial rollout improvement and a small change in total throughput when the optimizer workload was held fixed. The cheaper 16-update schedule at 2,048 environments provides a test of whether a learning change can recover the convergence lost when fewer updates are performed per transition.

### B. Normalizing-flow replay

At 1,024 environments and 250k online slots, the original flow retained approximately 89% of post-warmup transitions. Its rate-matched random control reached the success target sooner on all three paired seeds by 17.2, 0.8, and 1.3 s. Random admission passed all three promotion panels. The flow passed two. All final held-out scores were at least 99/100.

With half-admission at 2,048 environments and 16 updates per vector step, the flow took 27.2 and 5.6 s longer on seeds 4 and 5 than paired FIFO. It saved 39.5 s on seed 6 and passed that promotion panel. Seed 4 finished at 87/100 held-out despite crossing sustained 90% earlier. On every seed, 1,024-env FIFO reached the target sooner than its half-flow counterpart. Across the half-flow runs, 50% of all post-warmup transitions and approximately 45.5–45.9% of successful terminal transitions entered replay.

![Fig. 2. Flow time minus comparator time on paired seeds. The upper panel compares flow with rate-matched random admission at 1,024 environments. The lower panel compares half-flow with full-admission FIFO at 2,048 environments. All six half-admission and FIFO runs reached the curve criterion. One half-flow run finished below 90% held-out.](figures/replay-admission.png)

### C. Mixed-precision targets

An optimizer trace attributed approximately 623 ms of captured GPU activity to frozen DP target inference and 233 ms to critic work excluding the selected-action rescore. These sums use trace labels and uniquely matched compiled operations. They cover only part of the end-to-end trace. The corresponding untraced fused chunk took 3.23 s.

BF16 reduced the median warmed chunk time from 3.281 s to 3.163 s and was faster in each of four paired timing trials. Across 4,096 sampled transitions, the normalized DP action RMSE was 0.00251. The target critic picked a different action source on 33 transitions, or 0.81%. Both tests use a single warmed seed-4 state.

The convergence snapshot contains seeds 4–11, eight complete training pairs. BF16 was faster on seven pairs, with a median paired saving of 22.27 s. The arm medians were 227.61 s for FP32 and 217.61 s for BF16. Five BF16 runs reached the target at an earlier transition count, two reached it at the same count, and one reached it later. The seven pairs that finished before the DLO launch saved a median of 6.51 s at the fixed cap. The larger differences at the success threshold reflect earlier criterion crossings on several seeds. Held-out success was 98–100/100 across these jobs, with promotion on six FP32 runs and eight BF16 runs.

![Fig. 3. Paired FP32 minus BF16 time to sustained 90%. The dashed line separates the three qualification seeds from the five completed confirmation pairs. Both seed-11 threshold measurements preceded the DLO launch.](figures/target-precision.png)

### D. Categorical critics

A prior ReacherHard pilot replaced the scalar critic with a FlashSAC-style residual categorical critic and increased the actor learning rate. With two updates per step and batch size 4,096, the categorical package reached sustained 90% in 156.3 s on seed 1 versus 244.3 s for the 16-update FIFO benchmark. Across three paired seeds it was faster twice and passed promotion once. The baseline passed all three promotion panels. The changes to architecture and normalization in that pilot prevent isolating the effect of the distributional output.

The DLO pilot compares scalar Q with a categorical distribution over 101 return bins on the same residual backbone [4]. Both heads provide scalar expected Q for DRLR action selection. The pilot uses 256 environments, two paired seeds, batch size 512, two updates per vector step, and fixed archived bootstrap replay. Its primary metric is time through the independent 95% learner-only gate on 512 episodes. ReacherHard results are reported here. DLO is a follow-up with no completed comparison at the cutoff.

## IV. Limitations and Conclusions

Replay-admission comparisons used three paired seeds. The precision campaign was incomplete when the DLO sweep began. Campaign logs showed that a precision worker wrote progress after DLO started. The reported convergence snapshot excludes later precision seeds, and fixed-cap timing uses only the seven pairs that finished before the DLO launch. Concurrent work on one GPU could affect timing on either study. The small samples support paired descriptive results.

The experiments identify optimizer work as a major cost under the tested ReacherHard schedules. The tested normalizing-flow filters yielded no consistent wall-clock gain over the controls. BF16 critic-target inference improved warm chunk throughput and showed a promising convergence signal in the available pairs. A matched scalar-versus-categorical test on DLO will address whether distributional Q improves speed and acceptance on a more demanding problem.

## References

[1] W. Fedus *et al.*, “Revisiting fundamentals of experience replay,” in *Proc. ICML*, vol. 119, pp. 3061–3071, 2020. [PMLR](https://proceedings.mlr.press/v119/fedus20a.html)

[2] D. Kim *et al.*, “FlashSAC: Fast and stable off-policy reinforcement learning for high-dimensional robot control,” arXiv:2604.04539, 2026. [arXiv](https://arxiv.org/abs/2604.04539)

[3] C. Chi *et al.*, “Diffusion Policy: Visuomotor policy learning via action diffusion,” arXiv:2303.04137, 2023. [arXiv](https://arxiv.org/abs/2303.04137)

[4] M. G. Bellemare, W. Dabney, and R. Munos, “A distributional perspective on reinforcement learning,” in *Proc. ICML*, vol. 70, pp. 449–458, 2017. [PMLR](https://proceedings.mlr.press/v70/bellemare17a.html)
