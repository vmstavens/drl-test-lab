# SuperSample experiment notes

The experiments ask which training changes reduce time to reliable learner-only success under DRLR with a frozen Diffusion Policy (DP) reference. The [full lab notebook](../../notes/supersample.md) preserves the hypotheses, commands, pilot runs, and earlier decisions. The [IEEE-style technical report](paper.pdf) summarizes the evidence available on 13 December 2026. Its editable manuscript is [paper.md](paper.md).

## Findings

| Comparison | Result | Decision |
|---|---|---|
| ReacherHard FIFO baseline | At 1,024 environments with 16 updates and batch size 512, ten seeds reached sustained 90% in a median of 221.0 s with 1M replay slots. The three-seed 250k rerun reached it in 213.0 s. | Keep the 1,024-env FIFO schedule as the speed benchmark. |
| More parallel environments | With matched updates per transition, moving from 1,024 to 2,048 envs sped up the rollout probe 1.68× and cut the fused window from 51.76 s to 51.01 s. At 2,048 envs, halving updates cut it to 26.69 s and reduced early held-out success from 52/100 to 11/100 on seed 4. | Profile the optimizer and distinguish raw throughput from convergence time. |
| Admission at 250k slots | Rate-matched random admission was faster than the original flow on all three paired seeds. It passed three promotion gates and flow passed two. | The flow score showed no consistent timing advantage in this test. |
| Half-admission flow | At 2,048 envs and 16 updates, flow was slower on two paired seeds and faster on one. On its best seed, flow saved 39.5 s against paired 2,048-env FIFO and passed promotion. The 1,024-env FIFO baseline was faster on all three matched seeds. | Leave further admission tuning outside the current speed investigation. |
| BF16 in the critic-target DP | BF16 reduced median time per warmed fused chunk by 3.58%. It changed the critic choice on 33/4,096 sampled transitions. In the later ten-pair campaign, BF16 reached sustained 90% sooner on eight pairs and passed ten promotion gates; FP32 passed eight. Some jobs overlapped a DLO run. | Treat it as a promising ReacherHard result with a timing-overlap limitation. |
| FlashSAC-style critic | The ReacherHard categorical package at two updates and batch size 4,096 was faster on two of three paired seeds and passed one promotion gate. The 16-update FIFO benchmark passed all three. | Compare the heads on the same backbone before attributing any gain to distributional Q. |

[FIFO baseline](../../runs/supersample/reacher-hard-u16-baseline-10seeds/sweep_results.json) · [Width comparison](../../runs/supersample/reacher-hard-supersample-wall-time/sweep_results.json) · [Fused profile](../../runs/supersample/reacher-hard-fifo-profile/profile_results.json) · [250k admission trial](../../runs/supersample/reacher-hard-supersample-250k/sweep_results.json) · [Half-admission trial](../../runs/supersample/reacher-hard-supersample-half-flow/sweep_results.json) · [Precision profile](../../runs/supersample/reacher-hard-target-precision/profile_results.json) · [Precision campaign](../../runs/supersample/reacher-hard-precision-campaign/sweep_results.json)

## Replay admission follow-up

Reverse the frozen flow's admission ranking so online transitions that resemble successful expert replay are more likely to enter the buffer. Compare this with the original novelty weighting and uniform random admission at the same 50% retention rate. [Experiment notebook](../../notes/supersample.md#expert-similarity-admission-follow-up)

The nominal DLO sweep pairs the expert-similarity filter at 50% admission with ordinary FIFO at full admission. Both arms use the same categorical critic as the completed DLO pilot, the archived DLO bootstrap, and the independent 512-episode learner-only gate. [DLO sweep protocol](../dlo-env-sweep.md#expert-similarity-replay-admission-sweep)

Both replay methods scored 512/512 at 10,021,120 training transitions on seeds 6 and 7. Each method reached the gate sooner in wall time on one seed. [Completed DLO replay comparison](../dlo-env-sweep.md#completed-replay-admission-comparison)

## Precision snapshot

The report uses the eight complete seed pairs, 4–11, available when the DLO pilot started. Seven of the eight favored BF16. The median of the paired savings was **22.27 s**. The two arm medians were **227.61 s for FP32** and **217.61 s for BF16**. BF16 reached the threshold at a lower transition count on five seeds, the same count on two, and a higher count on one. The seven pairs ending before the DLO launch saved a median of **6.51 s** at the fixed training cap. Both seed-11 threshold timestamps precede the DLO launch, while the seed-11 FP32 endpoint came later.

### Completed precision campaign

The saved campaign finished all ten pairs (seeds 4–13). BF16 reached sustained 90% sooner on eight pairs and passed all ten independent promotion gates. FP32 passed eight. Both seed-12 jobs overlapped the initial DLO sweep on the same GPU. The seed-11 FP32 endpoint also came after DLO launched. The seed-11 sustained-90% measurements came before launch in both arms.

Across the nine pairs excluding seed 12, BF16 reached sustained 90% sooner on eight and saved a median of 30.49 s. Both seed-12 arms reached sustained 90% at 3,932,160 transitions and passed promotion. The report retains the original eight-pair snapshot. [Completed local campaign results](../../runs/supersample/reacher-hard-precision-campaign/sweep_results.json)

## DLO critic pilot

Nominal DLO insertion (DR0) starts from the same archived DP and fixed successful-reference replay. The comparison uses 256 parallel environments, seeds 6–7, two updates per vector step, batch size 512, and a shared residual twin-critic backbone. One head uses a scalar value and the other uses a 101-bin return distribution. The primary metric is time through the independent 95% learner-only gate on 512 episodes. [Native DLO protocol](../dlo-env-sweep.md#scalar-versus-categorical-critic-pilot)

The first DLO worker had started at the report cutoff. All four workers later completed the 512,000-transition warmup and ran out of CUDA memory in the first joint training chunk. Both seed-12 precision jobs overlapped the DLO pilot on the same GPU, so their timings and the four DLO runtimes reflect concurrent workloads. The 100M follow-up uses a separate output directory and starts with a two-head GPU smoke run. [Original results](../../runs/nominal-dlo-distributional-critic/sweep_results.json) · [Follow-up commands](../dlo-env-sweep.md#scalar-versus-categorical-critic-pilot)

```bash
.venv/bin/tensorboard --logdir runs/nominal-dlo-distributional-critic-100m
```

In TensorBoard, `Progress evaluation / Success rate` is the screening curve and `Evaluation / Success rate` is the independent gate. The finished sweep records `wall_seconds_to_gate` and transitions to acceptance in `sweep_results.json`.

All four runs in the 100M pilot passed the independent gate. Categorical Q used 62.5% fewer transitions and 48.9% less wall time on seed 6, and 66.6% fewer transitions and 56.9% less wall time on seed 7. The confirmation sweep is prepared for 20 fresh paired seeds using the verified original pilot reference. [Pilot results](../dlo-env-sweep.md#completed-100m-pilot) · [Confirmation protocol](../dlo-env-sweep.md#confirmation-on-fresh-seeds)

## DLO actor architecture

The earlier partial comparison stopped before both seed-7 arms. A later paired
comparison completed with a recovered DP reference and categorical Q in both
arms. The MLP passed on seeds 6 and 7 at 25.04M and 35.05M transitions; the
FlashSAC-style actor missed the gate at the 100M cap on both seeds and scored
0/100 on all progress screens. The recovered checkpoint and replay hashes
differ from those of the original critic pilot. [Completed actor results](../dlo-env-sweep.md#completed-actor-comparison-on-the-recovered-reference)

## Reproduce the report

Run this from the checkout root with the archived runs present.

```bash
.venv/bin/python docs/super_sample/build_figures.py
.venv/bin/python docs/super_sample/render_paper.py
```

The figure script fixes the precision snapshot to seeds 4–11. The source run directories contain the resolved configurations and per-seed result files.
