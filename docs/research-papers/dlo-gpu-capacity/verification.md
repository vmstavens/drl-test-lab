# End-to-end verification on nominal DLO

The original two-seed critic pilot measured end-to-end gains. The categorical
critic took 5,344.28 s versus 10,459.18 s on seed 6 and 2,887.30 s versus
6,692.10 s on seed 7. Both heads passed the independent 95% learner-only gate
on both seeds. The 20-pair confirmation is in progress.
[Critic pilot and confirmation](../../dlo-env-sweep.md#completed-100m-pilot)

The execution probes found that wider evaluation saved time on a strong
frozen actor and one 1024-row update saved time per training chunk. The
wider evaluation changed the acceptance decision on a near-threshold
checkpoint. The larger update passed on both seeds in the end-to-end
pilot and saved wall time on one of them.

## First-call GPU memory and larger training widths

The saved 256-world chunk probe recorded 1,554 MiB of live JAX allocations
after the first 512-row, two-update call, versus a 2,222 MiB cumulative live
peak and a 4,354 MiB reserved JAX pool. Device-wide memory reached 12,266 MiB
with the paused scalar worker still resident and stayed near that level
through the warmed repeats. This shows a difference between live buffers and
reserved GPU memory. The original measurements timed the first call as a
unit, so its live peak could include compilation, first execution, or both.

The archived high-width failures identify a different immediate allocation
site. All six 4,096-world jobs reached their first learner-only progress
evaluation and then failed in Warp's first evaluation chunk. The failed
staging requests were 2.0 or 3.2 MiB. All six 8,192-world jobs failed during
trainer initialization on a 528 MiB Warp staging request. Both sets were
running `warp_staged`. The sizes are the individual failed requests.
They leave the total peak and the space retained by other allocations unknown.
[MuJoCo MJX graph modes](https://mujoco.readthedocs.io/en/3.7.0/mjx.html#cuda-graphs)

The follow-up `runs/dlo-compile-memory-20261219/` marks lowering, XLA
compilation, first execution, and warmed execution separately. It logs the
JAX allocator, process peak host RSS, compiled buffer sizes, and 200 ms
device memory samples. The cold processes compare default autotuning with
`--xla_gpu_autotune_level=0` at the same 256-world fixture and JAX pool setting.
Whole-board readings include the paused scalar worker, which used part of the
6,956 MiB baseline.

| Setting | Compile time | Board peak during compilation | JAX live peak through compilation | Board peak during execution | Warmed chunk median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default autotuning | 21.13 s | 8,916 MiB | 1,252 MiB | 12,266 MiB | 1.261 s |
| Autotuning disabled | 17.16 s | 8,912 MiB | 793 MiB | 12,260 MiB | 2.239 s |

The JAX pool reserved 1,282 MiB through compilation in both cases and rose
to 4,354 MiB on the first execution. Disabling autotuning freed about 459 MiB
of transient live allocations within that pool. The sampled device-wide peak
changed by 6 MiB, and the warmed chunk took 77.5% longer. The maximum in this
fixture occurred on first execution and persisted through the warmed calls.
Autotuning can use the GPU during compilation and can change the selected
kernels and their warmed latency. The probe covers one shape and one run per
compiler setting. [Phase-aligned memory trace](figures/compile-memory.png)
[JAX memory allocation](https://docs.jax.dev/en/latest/201/gpu-memory.html) ·
[OpenXLA autotuning](https://openxla.org/xla/determinism)

The saved CUDA joint chunk reported 782,567,552 argument bytes, 782,575,376
output bytes, 700,334,312 temporary bytes, and zero input-output alias bytes.
A CPU compilation check used both replay implementations with a
1,000,000-by-157 `float32` state, a 256-row insert, and two 512-row draws.
Setting `donate_argnums=(0,)` on the queue state changed the reported alias
size from 0 to 628,000,016 bytes in both layouts. Rolling replay still planned
approximately 628 MB of temporary storage, while circular replay planned
about 12 kB. For each layout, a separate 12-call CPU execution check matched
all state fields and sampled rows against the ordinary call through wraparound.
These are queue-only CPU results. The native fused chunk passes the full
training state as one argument and initializes the online and target critics
from the same parameter buffers. A fused follow-up should donate only the
replay data, verify recovery and sampling parity, then check board memory on
first and warmed CUDA calls. [JAX buffer donation](https://docs.jax.dev/en/latest/buffer_donation.html)

In the live 1024-row, one-update arm on seed 28, a two-second sampler recorded
210 board readings across the end of critic warmup and the start of joint
training. The first 22 readings were 10,456–10,458 MiB. The next 188 readings
were all 12,774 MiB, spanning just over six minutes through warmed joint
training. This window includes the original worker's suspended allocations
and starts after the job's initial compilation. The sampler records board
occupancy with no compiler or allocator phase markers.

For the archived 4,096-world failure, compare staged and non-staged `warp`
graph capture in an isolated process through the first original 50-slot
evaluation. Reserve physical capacity for Warp and check collision-buffer
overflow, graph recapture frequency, evaluation outcomes, and warmed
throughput. Both modes passed the pinned 4,096-world configuration dry run.
A JAX pool cap applies for the life of the process. A compilation
cache can reuse an already compiled shape across seeds. A new shape still has
to fit its first compile and execution on the target device.
[JAX compilation cache](https://docs.jax.dev/en/latest/501/compilation-cache.html)

The compile probe paused scalar seed 8 from 17:58:29.676 to 18:00:16.950 CET
(107.3 s) after its 30.04M-transition progress screen finished with 86/100.
The same worker resumed between evaluation milestones.

## Evaluation acceptance near the threshold

The archived categorical seed-6 checkpoint at 10,021,120 transitions is the
original actor that achieved 486/512 on promotion. The threshold is 487/512.
The verification uses that checkpoint and the archived panel seeds. It compares
50 versus 100 progress slots and 64 versus 128 promotion slots on their
respective disjoint panels. It records per-seed success and length along with
wall time. One paired run is a boundary check. A changed decision or a high
number of discordant episodes warrants repeating the baseline width as well.
MuJoCo Warp lists contact ordering and reductions among the sources of GPU
nondeterminism. [MuJoCo Warp documentation](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html)

The paired check under `runs/dlo-width-parity-20261219/` completed both
panels on 19 December. Each comparison loaded the same verified checkpoint
and stage configuration and used the same list of seeds, with one first call
per shape in width order. The archived screen for this actor was 97/100.

| Progress slots | Successes | Decision at 95% | Time | Vector steps | Completed episode steps per slot-step |
| ---: | ---: | --- | ---: | ---: | ---: |
| 50 | 98/100 | Trigger promotion | 259.71 s | 7,500 | 28.4% |
| 100 | 90/100 | Skip promotion | 354.54 s | 7,500 | 22.8% |

The wider screen took 94.83 s longer, an increase of 36.5%. Among the paired
seeds, 89 succeeded at both widths, nine succeeded only at 50 slots, one
succeeded only at 100 slots, and one failed at both. Episode lengths differed
on 69 seeds. The wider screen failed the acceptance-parity check and the
paired training experiment keeps the original 50 slots. The single first-call
comparison includes setup and compilation and cannot distinguish a systematic
width effect from variation between GPU executions. The earlier speedup on
the short, fully successful checkpoint does not generalize to this case.

The independent promotion comparison used the 512 promotion seeds. The
archived run at 64 slots scored 486/512. This repeat at 64 slots scored 492/512,
crossing the threshold on the original shape as well.

| Promotion slots | Successes | Decision at 95% | Time | Vector steps | Completed episode steps per slot-step |
| ---: | ---: | --- | ---: | ---: | ---: |
| 64 | 492/512 | Pass | 771.15 s | 15,359 | 69.1% |
| 128 | 484/512 | Fail | 554.65 s | 10,317 | 56.7% |

The 128-slot promotion evaluation saved 216.50 s (28.1%) at first call.
Among the paired seeds, 466 succeeded at both widths, 26 only at 64 slots,
18 only at 128 slots, and two failed at both. Episode lengths differed on 398
seeds. The one paired comparison establishes that the acceptance outcomes
can differ. The original-width rerun also changed the archived accept/reject
decision, so the data leave the width effect confounded with GPU execution
variation. The end-to-end experiments retain 50 progress and 64 promotion slots.

The supervisor paused live scalar seed 8 from 17:18:27.785 to 17:51:08.868 CET
(1,961.1 s) across its in-progress learner-only screen. It restored the same
worker. The replay GPU tests recorded a separate pause. Flag the interrupted
screen and report the pause intervals with wall-time comparisons.

The four archived critic jobs spent 14.3% and 14.5% of scalar stage time and
24.1% and 21.9% of categorical stage time in learner-only evaluation, in
seed order 6 and 7. These fractions sum the recorded progress and promotion
durations through acceptance and divide by the elapsed stage time to the
passing gate. The fraction varies with the actor and how many screens trigger
promotion.

### Early rejection of progress screens

In a 100-episode screen with a 95% threshold, six observed failures make
promotion impossible regardless of the remaining outcomes. On the first
five scalar seed-8 screens, terminal logs showed at least six failures at
98, 10, 33, 16 and 137 s. Those same screens ended at 163, 10, 136, 40
and 254 s. This gives a retrospective estimate of 309 s of rollout time
after the result was already determined. The same calculation on the four
completed pilot jobs gives these estimates from the first reported rejection
point on each screen.

| Critic | Seed | Failed screens | Seconds after certain rejection | Fraction of stage time to gate |
| --- | ---: | ---: | ---: | ---: |
| Scalar | 6 | 7 | 632 | 6.0% |
| Scalar | 7 | 5 | 258 | 3.9% |
| Categorical | 6 | 1 | 18 | 0.3% |
| Categorical | 7 | 1 | 76 | 2.6% |

The paired replay pilot shows how strongly this cost varies with the actor.
The following estimate uses rounded timestamps from the terminal logs and
counts only completed screens. The seed 29 row covers its first three screens.

| Replay arm | Seed | Failed screens | Seconds after certain rejection |
| --- | ---: | ---: | ---: |
| Rolling control | 28 | 3 | 39 |
| Circular replay | 28 | 1 | 224 |
| One 1,024-row update | 28 | 3 | 310 |
| One 1,024-row update | 29 | 3 | 1,164 |

The compiled evaluator already copies completed and successful episode counts
to the host at each rollout chunk. An opt-in rejection check can use those
counts without adding device synchronization. Keep this check on progress
screens and report partial results through the upper bound.

An execution check should retain the original panel and evaluation width
and preserve the promotion decisions.
Report terminated screens with their completed episode counts and the upper
bound on the full-panel success rate. Full progress scores would become
unavailable for those screens. This estimate excludes any overhead from
checking the bound and does not measure a training speedup.

## Archived training-width comparison

In the six archived scalar-critic pairs, switching from 128 to 256 training
environments increased steady-state throughput on every seed. It shortened
the completed stage on three seeds, lengthened it on one, and missed the
gate on two where 128 passed. The table uses the native stage's total
`elapsed_seconds`, including evaluation through the last screen or gate.
Times at the cap describe stage duration and leave time to acceptance censored.

| Seed | 128 environments | 256 environments |
| ---: | --- | --- |
| 0 | Pass, 12,830 s | Pass, 10,342 s |
| 1 | Pass, 17,066 s | Pass, 7,447 s |
| 2 | Pass, 5,707 s | Cap miss, 10,262 s |
| 3 | Pass, 4,792 s | Pass, 7,039 s |
| 4 | Pass, 10,745 s | Pass, 8,192 s |
| 5 | Pass, 7,716 s | Cap miss, 6,755 s |

The recipe kept two updates per vector step, so the 256-world arm halved
joint optimizer updates per training transition and half as many updates fit
in its transition-matched warmup. This archive measures the combined effect.
[Environment sweep settings](../../dlo-env-sweep.md#budget-and-measurement)

## Paired training to the independent gate

The launcher `tools.run_dlo_matched_replay` uses the original pinned native
trainer, the original archived DP and replay hashes, the fused DP path, and
the categorical critic. It compares the following settings at 256 training
environments.

| Setting | Control | Circular replay | One larger update |
| --- | ---: | ---: | ---: |
| Warmup training transitions | 512,000 | 512,000 | 512,000 |
| Critic-only warmup updates | 2,000 | 2,000 | 2,000 |
| Warmup replay batch | 512 | 512 | 512 |
| Joint replay batch | 512 | 512 | 1024 |
| Joint updates per vector step | 2 | 2 | 1 |
| Total replay draws per vector step | 1024 | 1024 | 1024 |

The configured successful-reference fraction is 30%. Integer rounding gives
308 reference rows per joint vector step across the two control and circular
updates and 307 in the single larger update. The 1M-slot FIFO order, actor,
learning rates, task contract and evaluation settings are shared. Circular
replay changes storage. The larger update changes parameter-update frequency
and the minibatch gradient estimate. The warmup patch provides a separate
sampler on the same replay state so all arms keep the 512-row critic warmup
without resetting replay or RNG.

The GPU smoke caps at 1,012,480 transitions and verifies actual update counts
and both configured batches. It checks the circular buffer count and cursor
after the buffer fills. The paired pilot uses fresh seeds 28 and 29, sharing
one control across both contrasts. Seed 28 runs control, circular replay, and
the larger update. Seed 29 runs in reverse order. Both use a cap of 100M
transitions, the original 5M screening schedule, and the 512-episode 95%
independent promotion gate at the original 50/64 widths. An exploratory win
needs faster end-to-end time with the candidate accepting alongside the
control. The larger-update confirmation uses fresh seeds 30–49. The
standalone circular confirmation uses seeds 56–75. Report job wall time and
stage-to-gate time as well as transition count and gate pass counts. A cap
miss is a censored time to gate.

For confirmation, record how many valid pairs both pass, only the control
passes, only the candidate passes, and both reach the cap. A control pass
paired with a candidate cap miss counts against convergence preservation.
Among dual passes, report all paired stage-to-gate differences, the median
relative reduction, and the two-sided exact sign test on non-tied times. Keep
execution errors and unfinished pairs visible. Even zero cases of the control
alone passing in 20 valid pairs leaves a one-sided 95% upper bound of 13.9% on
their probability, so quantify the uncertainty when describing preserved
convergence.

A supervisor under `runs/nominal-dlo-replay-variants-20261219/` started the
three-arm GPU smoke on 19 December at 18:02:26 CET. It superseded the deferred
batch-only queue, which had been waiting for the scalar arm to finish. The
original scalar worker and sweep stayed suspended in memory throughout the
six-arm pilot. There was no GPU training overlap. The supervisor resumed both
on 20 December at 03:26:39 CET after all six arms completed. The recorded
pause lasted 33,854.20 s and is separate from the candidate timings.

All three GPU execution smokes completed at 1,012,480 transitions. The
rolling control and circular replay executed 5,910 updates each. Their job
times were 374.18 s and 373.39 s. The single larger update executed 3,955
updates in 383.92 s, preserving the original 2,000-update critic warmup.
Circular replay retained 1,000,000 rows and advanced its oldest cursor to
12,480. About 1.2% of the smoke transitions arrived after the buffer filled.
All three arms completed the 100-episode learner-only screen with 0 successes
at the short budget. The six-arm pilot started at 18:21:17 CET to measure
time to independent acceptance and acceptance within the cap.

Preview the paired pilot from the repo root.

```bash
.venv/bin/python -m tools.run_dlo_matched_replay --trainer-root ../dlo-insertion-lab \
  --both-variants
```

Read the live pilot results from the repository root.

```bash
.venv/bin/python -m tools.report_dlo_replay_sweep \
  runs/nominal-dlo-replay-variants-20261219/paired_pilot
```

The report rechecks completed arms against their native stage summaries and
evaluation counts. Relative stage-to-gate times use pairs where both arms
passed. The report also counts pending arms, cap misses, and execution errors.
The live checker writes `paired-report.json` in the campaign's top-level run
directory whenever an arm finishes.

Seed 28's rolling control completed its first screen at 5,016,320 transitions
with 7/100 successes, then continued training. The screen took 114.94 s and
15,000 vector steps. The first terminal report with at least six failures
appeared at 84 s, leaving about 31 s of rollout after the decision was fixed.
Board memory rose from 12,774 MiB over the preceding three training minutes
to a sampled maximum of 12,872 MiB during the screen. Both measurements
include the suspended original worker. This is a progress-screen result and
contributes no accepted pair to the time-to-gate comparison.

At 10,021,120 transitions, the same control scored 52/100 on its second
screen in 163.77 s and 8,870 vector steps. The first terminal report with
at least six failures appeared at 156 s. The screen stayed below the 95%
trigger and the same CUDA worker resumed training past 10.1M transitions.

At 15,025,920 transitions, the control scored 82/100 in 213.62 s and 8,006
vector steps. This was the third completed progress screen. The independent
gate remained pending and the same worker continued past 15.1M transitions.

At 20,030,720 transitions, the control scored 100/100 in 51.51 s and 1,576
vector steps. The disjoint 512-episode learner-only panel passed with
505 successes (98.63%) and took 378.96 s and 10,562 vector steps. The native
summary recorded acceptance and early stopping at 6,535.60 s from stage start.
The total launcher job took 6,550.84 s. The report checker verified the
stored gate counts and timing, and the launcher started circular replay on
seed 28 next.

After replay filled, the board held 12,774 MiB for the rolling control and
10,724 MiB for circular replay over the same seed 28 training interval from
2,814,208 to 3,314,688 transitions. All 165 rolling samples (0.5 s cadence)
and all 28 circular samples (2 s cadence) within that interval agreed with
their respective arm's memory reading. Median GPU utilization was 100% in
both arms. Both sets include the suspended original worker. CUDA attributed
3,762 MiB to the circular worker in a separate sample near 2.7M transitions.
The 2,050 MiB board-memory difference measures warmed training at 256 worlds.

Within each seed, the resolved circular and rolling stage configurations
differed only in `output_dir` and `rl.dlo_replay_storage`. The seed 28 warmup
actor checkpoint files had identical SHA-256 digests. The critic losses agreed
through the logged 15,360-transition
point and differed by about 0.0000007 at 20,480. By the first saved joint
checkpoint, at 712,192 transitions, the circular actor parameters differed
from the rolling actor by 4.96% in relative Euclidean norm. This comparison
does not identify the source of the difference in the fused training runs.

From 1,112,576 to 5,016,320 transitions, after replay filled, rolling and
circular training took 776.86 s and 773.23 s respectively according to the
TensorBoard wall timestamps at those two transition counts. At 5,016,320 the
circular actor scored 9/100 in its first learner-only screen in 483.95 s.
The rolling actor scored 7/100 in 114.94 s. Both took 15,000 evaluation vector
steps. At least six failed episodes were first reported at 260 s for circular
replay, leaving about 224 s of rollout after the rejection was certain.
The circular screen monitor began after evaluation startup and recorded a
sampled board maximum of 10,824 MiB, 100 MiB above its warmed training reading.

After the first screen, training to the second screen took 1,495.81 s with
rolling replay and 1,406.31 s with circular replay, measured between the
post-screen and next pre-screen TensorBoard entries. At 10,021,120 transitions,
circular replay scored 99/100 in 77.29 s and triggered promotion. Its full
disjoint panel scored 512/512 in 138.16 s. The control had scored 52/100
at the same transition count and reached the independent gate two screens
later. A spot sample during the circular promotion panel read 10,952 MiB
board-wide with the suspended original worker still resident.

| Seed 28 arm | Training transitions to acceptance | Independent successes | Stage to gate | Launcher job |
| --- | ---: | ---: | ---: | ---: |
| Rolling control | 20,030,720 | 505/512 | 6,535.60 s | 6,550.84 s |
| Circular replay | 10,021,120 | 512/512 | 3,247.85 s | 3,262.53 s |
| One 1,024-row update | 20,030,720 | 512/512 | 6,006.92 s | 6,021.52 s |

The saved native summaries show `learner_only` evaluation, acceptance and
early stopping in all three arms. The report revalidated the updates, replay
layout, and counts. Circular replay reached the gate 3,287.75 s earlier
(50.3%) and passed after two fewer training intervals. The larger minibatch
reached the gate 528.68 s earlier (8.1%) at the control's transition count.

The larger-minibatch arm then began on seed 28. Its resolved configuration
differed from the rolling control within each seed in `output_dir`,
`rl.batch_size` (1024 versus 512), and `rl.gradient_steps` (one versus two).
On seed 28, the interval from 1,112,576 to 5,016,320 transitions took
716.76 s, 7.7% less than the control's
776.86 s in the same interval. At 5,016,320 it scored 0/100 in 29.01 s and
1,569 vector steps, then continued training toward the next screen.

After the first screen, training to 10,021,120 transitions took 916.03 s
with the larger minibatch and 1,495.81 s in the control. The larger-minibatch
actor scored 12/100 on its second screen, which took 696.59 s and 15,000
vector steps. The control scored 52/100 in 163.77 s. The additional 532.82 s
of screening offset most of the time the larger-minibatch arm saved during
training between these screens. Its first report with six or more failures
appeared at 387 s. The arm continued training toward the third screen.

At 15,025,920 transitions the larger-minibatch arm scored 94/100 in 151.83 s
and 7,500 vector steps. The control had scored 82/100. The larger-minibatch
score was one success short of promotion, so this arm continued training.
The interval between the second and third screens took 1,450.50 s with the
larger minibatch and 1,491.08 s with the control.

At 20,030,720 transitions, the larger-minibatch arm scored 100/100 in 45.73 s
and 1,540 vector steps. The independent panel scored 512/512 in 177.71 s
and 4,025 vector steps. The native summary recorded 78,245 optimizer updates
with the original 512,000-transition, 512-row warmup. The control recorded
154,490 updates at the same transition count. The launcher advanced to seed
29 and started the larger-minibatch arm first, following the planned order.

The seed 29 larger-minibatch arm's first learner-only screen scored 0/100
at 5,016,320 transitions. It took 783.51 s and 15,000 vector steps. The first
terminal report with at least six failures appeared at 402 s. This screen
did not trigger the independent panel. The second screen scored 72/100 at
10,021,120 transitions in 161.27 s and 8,198 vector steps. On 20 December,
the third screen fell to 13/100 at 15,025,920 transitions in 800.55 s and
15,000 vector steps. At least six failed episodes were first reported at
19 s. The next screen remained scheduled for about 20.03M transitions.

In the million training transitions preceding that third screen, the median
of ten logged rolling mixed-policy success rates was 99.5%. The median of
the corresponding logged episode teacher fractions was 49.8%. Report the
13/100 learner-only result separately from the mixed training outcome.

At 20,030,720 transitions, the seed 29 larger-minibatch arm passed its fourth
screen with 99/100 successes in 69.58 s and 7,774 vector steps. The independent
learner-only panel passed with 511/512 in 166.81 s and 3,942 vector steps. The
native stage-to-gate time was 7,152.02 s, and the launcher job took 7,166.47 s.
The report revalidated the result and the launcher started circular replay
on seed 29 next.

The seed 29 circular arm scored 81/100 at its first learner-only screen,
after 5,016,320 transitions. The screen took 63.38 s and 8,007 vector steps.
It continued without promotion. A spot sample near 2.9M training transitions
read 10,724 MiB board-wide and 3,762 MiB for its CUDA worker, matching the
corresponding circular readings on seed 28. The original worker remained
suspended and resident during the sample.

At 10,021,120 transitions, the seed 29 circular arm scored 96/100 on its
second screen in 204.45 s and 8,064 vector steps. The independent panel
scored 480/512 in 718.67 s and 16,343 vector steps. It fell seven successes
short of acceptance, and the same worker continued toward the third screen.
Seed 28's circular arm passed at this transition count with 512/512.

At 15,025,920 transitions, the seed 29 circular arm scored 100/100 on its
third screen in 68.39 s and 5,624 vector steps. The independent panel passed
with 512/512 in 135.22 s and 2,700 vector steps. The native stage-to-gate time
was 5,051.21 s and the launcher job took 5,065.82 s. The report verified the
115,390 optimizer updates, the full replay buffer with oldest cursor 25,920,
and the learner-only acceptance. The launcher started the final rolling
control on seed 29 after both candidates passed on that seed.

A warmed spot sample from that rolling control near 3.3M transitions read
12,772 MiB board-wide and 5,810 MiB for its CUDA worker. Relative to the
circular arm's earlier warmed spot sample near 2.9M, CUDA attributed 2,048 MiB
more memory to the rolling worker. Both board readings include the same
5,936 MiB of suspended original-worker allocations.

The seed 29 rolling control scored 24/100 at 5,016,320 transitions. Its
first screen took 177.20 s and 15,000 vector steps. The circular and
larger-minibatch arms had scored 81/100 and 0/100 at the same transition
count. All three progressed to further training after their first screens.

The seed 29 rolling control scored 85/100 at 10,021,120 transitions in
345.31 s and 8,237 vector steps. The screen stayed below the 95/100 trigger
and the control continued toward 15.03M transitions.

At 15,025,920 transitions the rolling control scored 100/100 in 26.92 s
and 771 vector steps. The independent panel passed with 512/512 in 136.22 s
and 3,205 vector steps.

| Seed 29 arm | Training transitions to acceptance | Independent successes | Stage to gate | Launcher job |
| --- | ---: | ---: | ---: | ---: |
| Rolling control | 15,025,920 | 512/512 | 4,639.59 s | 4,653.95 s |
| Circular replay | 15,025,920 | 512/512 | 5,051.21 s | 5,065.82 s |
| One 1,024-row update | 20,030,720 | 511/512 | 7,152.02 s | 7,166.47 s |

Circular replay took 411.62 s longer (8.9%) on seed 29 at the control's
transition count. Its logged evaluation time was 1,190.11 s across all
screens and panels, 504.46 s above the control's 685.65 s. The
larger-minibatch arm passed one screen later and took 2,512.43 s longer
(54.2%). Both variants passed alongside their controls on both seeds.
Each variant won one of two paired wall-time comparisons. The two-sided exact
sign test yields $p=1$ for each contrast. Circular replay's roughly 2 GiB
memory reduction was observed on both seeds. The timing and acceptance
results cover the two-seed pilot.

## Replay filtering

The original DLO normalizing-flow arm retained 50% of online transitions but
admitted 7636/9249 and 7721/9748 successful terminals on seeds 6 and 7,
respectively. Both flow and FIFO reached 512/512 at 10,021,120 transitions
on both seeds. Flow minus FIFO was −78.71 s on seed 6 and +106.67 s on
seed 7. The completed FIFO jobs ran before the repaired flow jobs. This
observed enrichment gives a reason to test the score separately from lower
admission and replay age. It leaves wall-clock benefit inconclusive.
The saved DP, reference replay, flow and critic digests match. The resolved
settings differ only in the output path and flow configuration. The native
retry patch changed how the flow branch reads the pre-reset successor. The
FIFO insertion path was identical across the two native copies.
The saved CPU fit took 6.50 s once for the shared flow. Report that time
separately from stage time and include it when counting total campaign cost.
[Archived DLO comparison](../../dlo-env-sweep.md#completed-replay-admission-comparison)

The new opt-in flow comparison rotates all three arms across seeds 50–52.
It adds uniform half-admission alongside flow half-admission and full FIFO.
The two half-rate arms admit 128 of 256 rows in original order after the
unfiltered warmup. They share the original categorical recipe and gate.
The uniform arm uses equal positive weights and the same sampling procedure,
with no flow evaluation. Measure accepted terminal coverage and gate times.
Once full, half-admission spans roughly two million collected online
transitions in the one-million-row FIFO. Full admission spans about one
million. The two half-rate arms therefore match the retention horizon.
The full FIFO comparison measures the combined effect of lower admission and
selection. The rate-matched contrast measures scoring and selection at a fixed
admission count. The launcher flags any shortfall in a rate-matched arm as an
invalid comparison.
[Prioritized replay](https://arxiv.org/abs/1511.05952) motivates a separate
future test of stochastic sampling inside the buffer. Its importance weights
address sampling bias. Admission changes which rows remain available at all.

```bash
.venv/bin/python -m tools.run_dlo_supersample --trainer-root ../dlo-insertion-lab \
  --rate-matched --smoke
```

### Circular storage for uniform replay

The archived categorical learner stores 1,000,000 rows of 157 float32 values
in its online queue, or 628 MB. The installed Brax queue rolls the whole array
on each insertion after it fills. Circular storage can replace only the rows
being evicted and map the same random draws from chronological to physical
indices. The isolated probe verified identical logical contents, 45,824
sampled rows and replay RNG state across 64 insertions of varied size,
including wraps. Its full-size buffer test performed 16 inserts of 256 rows
and two uniform draws of 358 rows per insert, with matching sample checksums.
Across three warmed CPU trials, the queue operation took a median 892.8 ms
with rolling storage and 1.12 ms with circular storage. These are isolated
CPU buffer times. A rerun through the native transition-packing adapter
reproduced the exact draws and RNG state, including when started from a full
chronological buffer. A separate CPU check loaded the actual archived learner
replay and matched another 5,728 sampled rows and the RNG state after eight
insertions. The exact benchmark sources are saved with the run record.

A guarded comparison under `runs/dlo-replay-fifo-probe-20261219/` ran after the
promotion panel. On CUDA, the isolated 16-insertion workload returned the same
draws and RNG on the parity fixture. The three warmed full-size queue trials
had identical checksums and medians of 44.58 ms for rolling and 0.438 ms for
circular storage. These are isolated replay times.

The fused comparison used the archived categorical learner and 64 vector
steps per trial, with the original 512-row minibatch and two updates per step.
The four fresh processes ran rolling, circular, circular and rolling, with one
first and three warmed timings each.

| Storage | First call in each process | Warmed median in each process |
| --- | --- | --- |
| Rolling | 24.28, 24.10 s | 1.2664, 1.2662 s |
| Circular | 23.66, 23.70 s | 1.0918, 1.0892 s |

The pooled warmed median fell from 1.2664 to 1.0915 s (13.8%). All chunks
completed 16,384 transitions and 128 updates, had finite losses, and ended
with the same replay RNG. Warmed critic losses spanned 302.8170–302.8177 across
the two layouts and also varied within each layout. The parity tests validate
sample order for the same inserted transitions. The fused probe measures
short chunks from a saved learner in fresh simulator states. Acceptance and
wall time from a fresh training start remain to be verified.

The replay comparison paused scalar seed 8 from 17:51:08.890 to 17:54:43.766
CET (214.9 s). The native worker resumed in the same process, and the paired
batch comparison remains queued for the end of that arm.

The opt-in fresh-start comparison uses the same circular indexing code with
an explicitly serializable replay state. It holds the batch and updates at
512 and two per vector step through joint training. The standalone profile
uses seeds 54 and 55. The active shared-control pilot tests the same storage
contrast on seeds 28 and 29. Both arms keep the same DP, successful-reference
replay, 512,000-transition critic warmup, 100M cap, and 50-slot progress and
64-slot promotion evaluations. The GPU smoke reaches 1,012,480 transitions
to exercise insertion after the 1M-slot buffer fills. Checkpoints require the
same replay layout when resuming. Both pinned native dry runs and CPU checkpoint
recovery checks passed. The shared-control GPU smoke and all six pilot arms
completed. Both circular arms passed the independent gate. The paired wall
time decreased on seed 28 and increased on seed 29.

```bash
JAX_PLATFORMS=cpu ../dlo-insertion-lab/.venv/bin/python \
  docs/research-papers/dlo-gpu-capacity/replay_queue_probe.py --run

.venv/bin/python -m tools.run_dlo_matched_replay --trainer-root ../dlo-insertion-lab \
  --circular-replay --smoke
```

## SuperMimic and model-based acceleration

SuperMimic trains a shared differentiable world model alongside the humanoid
tracking policy. It backpropagates through short imagined rollouts. The authors
report surpassing the published motion-tracking baseline in three hours on
one H100 and distinguish more than 50× wall-clock savings from more than
1000× GPU-hour savings. This motivates reducing expensive simulator and
teacher work if profiling shows either dominates.
[SuperMimic paper](https://arxiv.org/abs/2610.28480) ·
[Authors' timing comparison](https://supermimic.github.io/)

The local learned-model experiments observed false long-horizon rewards and
critic values despite acceptable short prediction errors. The October campaign
also had mismatched budgets. A DLO port needs held-out force/contact and success
predictions over the optimization horizon, gradient agreement against simulator
action perturbations, bounded outcomes and independent real-simulator
acceptance. Keep history and action updates exact. Short branched imagination
from real replay is a better first diagnostic than a replacement of the
phase-one recipe. Include model fitting, imagination, real data collection
and evaluation in the wall clock.
[Local model diagnostics](../../methods/supermimic.md#failed-pure-model-pilot-diagnosis-2026-10-29) ·
[Short model rollouts](https://proceedings.neurips.cc/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html)

The prepared nominal DLO trial adds four-step analytic policy refinement
to the native training loop and compares it with both the original learner
and extra critic-only actor updates. A CPU preflight on archived DLO replay
beat persistence for force prediction after one fitting block. State
prediction and outcome calibration only beat their baselines after four
blocks. The full trial checks action sensitivity before updating the actor,
uses the original independent learner-only promotion panel, and charges
model fitting and refinement to the stage clock.
[Trial protocol and launch commands](../../methods/supermimic.md#nominal-dlo-analytic-gradient-trial)

[FlashSAC](https://arxiv.org/abs/2604.04539) combines larger batches and
fewer updates with architectural and optimization changes. Its result supports
testing those settings with matched learner-only acceptance on DLO.
[Experience replay experiments](https://proceedings.mlr.press/v119/fedus20a.html)
also treat replay capacity and optimizer updates per transition as distinct
factors. If the single-update arm loses stability, compare the two remaining
batch-by-update factorial cells before interpreting the headroom hypothesis.

### First CUDA smoke on 20 December 2026

The native control completed 1,012,480 training transitions, including
512,000 warmup transitions, and performed 5,910 native optimizer updates.
It scored 0/100 on the learner-only screen at the smoke cap. The critic-only
arm reached its first extra actor block, then exited while writing the
block's diagnostics. The pinned writer takes keyword-only arguments. The
repaired call emitted its tag, value, and transition step in an event file
with the same installed writer. The imagined arm reached its forced actor
block after fitting and the simulator probe. The block detected a nonfinite
objective or policy parameter and the stage exited. The smoke forces model
refinement for execution coverage regardless of prediction or sensitivity
scores. The follow-up CUDA diagnostic captures the replay batches, model,
actor, critic, and optimizer state at the first refinement block.
[Initial CUDA smoke record](../../../runs/nominal-dlo-supermimic-20261220/smoke/sweep_results.json)

The original scalar-critic seed-11 worker resumed in the same process after
the first smoke. Its pause ran from 11:24:33.480 to 11:39:41.588 CET
(908.11 s). The raw elapsed time of that scalar arm includes this interval.
[Initial pause record](../../../runs/nominal-dlo-supermimic-20261220/pause-window.txt)

### CUDA actor-gradient diagnosis

At 612,096 training transitions, the instrumented imagined smoke reproduced
the nonfinite actor gradient. Its fitted model, actor, critic, optimizer, and
the two sampled batches were finite. The same batches produced finite
gradients on CPU. On CUDA, the critic-only gradient stayed finite and the
imagined loss stayed finite through the first update, but its gradient
contained nonfinite values. Changing CUDA matmul precision did not resolve
the failure. The per-step replay isolated the failure to the survival-weighted
twin-critic bootstrap with the reduction form of the minimum. The elementwise
minimum of the two expected Q values kept the forward objective and yielded
finite actor updates on the captured inputs. The corrected two-update CUDA
replay changed actor parameters by an L2 norm of 0.00241 in the imagined arm
and 0.00296 in the critic-only arm.

The diagnostic fit narrowly beat persistence for state and force. Its
outcome Brier score was 0.6541 versus 0.00784 for the constant prior, with
one sampled success. The simulator sensitivity cosine was 0.0465 on all 32
probe lanes. Those scores failed the timed trial's refinement criteria.
The smoke forced the update to exercise the numerical path. Results from
this diagnostic concern execution. The corrected live runs measure
qualification frequency and wall time.
[Diagnostic execution logs](../../../runs/nominal-dlo-supermimic-20261220-diagnostic/smoke/sweep_results.json) ·
[Corrected replay](../../../runs/nominal-dlo-supermimic-20261220-comparison/verification/replayed-fixed.txt)

The critic-only diagnostic completed the 1,012,480-transition smoke and
logged both extra actor updates in one block. The supervisor restored the
same scalar seed-11 worker at 11:52:14.065 CET after a second pause of
663.46 s. The corrected two-arm smoke started at 11:52:14.131 CET. It keeps
the verified native smoke and reruns the two affected paths on the repaired
source before launching the six timed runs.
[Diagnostic pause record](../../../runs/nominal-dlo-supermimic-20261220-diagnostic/pause-window.txt) ·
[Corrected campaign](../../../runs/nominal-dlo-supermimic-20261220-comparison/supervisor.log)

### Corrected smoke and paired launch

Both corrected arms completed 1,012,480 training transitions and two extra
actor updates. The imagined smoke differentiated through 256 imagined steps
and used 512 additional simulator transitions for the sensitivity probe. Its
early model failed qualification, and the smoke exercised the actor update
by design. Both learner-only screens scored 0/100 at the smoke cap. These
checks establish execution coverage for the three paths.

The paired pilot started at 12:04:47 CET on 20 December with the seed 76
native control. The verified source and DP and replay digests match the
corrected smoke. The pilot uses the 100M cap and the qualification check
governs every imagined actor block.
[Corrected smoke results](../../../runs/nominal-dlo-supermimic-20261220-comparison/smoke/sweep_results.json) ·
[Paired pilot plan](../../../runs/nominal-dlo-supermimic-20261220-comparison/paired_pilot/sweep_plan.json)

At 5,016,320 training transitions, the seed 76 native control completed its
first learner-only screen with 20/100 successes in 184.07 s. It continued
training toward the next screen. [First native screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/native-76-5016320.json)

At 10,021,120 transitions, the native control scored 70/100 in 613.32 s.
That screen also stayed below the 95/100 promotion threshold. The next
screen is scheduled after 15M training transitions.
[Second native screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/native-76-10021120-progress.json)

At 15,025,920 transitions, the native control scored 100/100 on its screen
and passed the independent panel with 512/512. The stage reached the gate
in 4,867.15 s (81.12 min). The three screens and independent panel took
1,041.76 s in total, or 21.4% of stage time. The launcher then started the
seed 76 critic-only run. The two resolved stage configurations match after
removing the critic-only actor updates and run directory.
[Native stage result](../../../runs/nominal-dlo-supermimic-20261220-comparison/paired_pilot/native/seed_76/jobs/drlr2_rma_sparse_dr000_seed76/summary.json) ·
[Independent panel](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/native-76-15025920-promotion.json)

The critic-only run completed nine 64-update actor blocks by its first
learner-only screen, at 5,016,320 training transitions. The finite actor
updates took 3.83 s together, including the first call. Its screen scored
2/100 in 279.32 s and training continued toward the 10M screen.
[Critic-only screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/q_only-76-5016320-progress.json)

At 10,021,120 transitions, the critic-only run scored 0/100 in 543.05 s
after 1,216 extra actor updates. The native control had scored 70/100 at
that checkpoint. In the preceding million training transitions, the
critic-only run's ten logged rolling mixed-policy readings had a median
99.5% successful insertion fraction and a median teacher fraction of
49.5%. The learner-only screen stayed below the promotion threshold.
[Second critic-only screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/q_only-76-10021120-progress.json)

At 15,025,920 transitions, the critic-only run scored 100/100 on its screen
and passed the independent panel with 503/512. The stage took 4,869.45 s to
the gate, 2.30 s longer than the native control at the same transition
count. It completed 29 blocks and 1,856 extra actor updates in 4.30 s of
measured refinement time. Learner-only evaluation took 1,036.11 s across
its three screens and independent panel. The paired seed-76 comparison
showed equal transitions to acceptance and a 0.05% difference in stage
wall time. The launcher advanced to the imagined arm on the same seed.
[Critic-only stage result](../../../runs/nominal-dlo-supermimic-20261220-comparison/paired_pilot/q_only/seed_76/jobs/drlr2_rma_sparse_dr000_seed76/summary.json) ·
[Independent panel](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/q_only-76-15025920-promotion.json)

The seed 76 imagined arm fit nine model blocks through its first screen at
5,016,320 training transitions. Eight blocks missed the state-prediction
criterion and eight sampled fewer than 16 successful examples. Some blocks
missed both checks. The fitting and validation blocks took 4.24 s in
total, including the first compile. No block reached the simulator
sensitivity check or applied an imagined actor update. The learner-only
screen scored 1/100 in 411.25 s. This checkpoint measures the native
learning path with model-fitting overhead and zero imagined gradients.
[First imagined screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/imagined-76-5016320-progress.json)

At 6,517,760 transitions, the first timed model block to reach the simulator
check beat persistence on state and force and improved the outcome Brier
score from 0.002077 to 0.002061, with 32 sampled successes. Its simulator
action-sensitivity cosine was 0.0134 on 32 valid lanes, below the 0.20
threshold. The probe took 7.70 s and the actor received no imagined update.
[First timed sensitivity check](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/imagined-76-6517760-first-sensitivity.json)

At 10,021,120 transitions, the imagined arm scored 97/100 in 323.02 s and
advanced to the independent panel. Of its 19 fitted blocks, four reached
the simulator check. All four sensitivity cosines were below 0.20, ranging
from 0.0134 to 0.0715. The 19 model blocks took 13.28 s in total, including
the simulator checks. They produced zero imagined actor updates.
[Second imagined screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/imagined-76-10021120-progress.json)

The independent panel passed with 500/512 at that checkpoint. The stage
reached the gate in 4,140.50 s (69.01 min), with 1,619.16 s spent in
learner-only evaluation. The elapsed time was 726.66 s (14.93%) below the
native control, and the run used 5,004,800 fewer training transitions. The
model never qualified to change the actor. This timing compares native
learning trajectories under a configuration that added model fitting and
2,048 simulator-probe transitions. The measured difference cannot be
attributed to hypothetical imagined gradients. All three seed-76 runs
passed. The launcher then started the seed-77 imagined arm according to
the reversed execution order.
[Imagined stage result](../../../runs/nominal-dlo-supermimic-20261220-comparison/paired_pilot/imagined/seed_76/jobs/drlr2_rma_sparse_dr000_seed76/summary.json) ·
[Independent panel](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/imagined-76-10021120-promotion.json)

The seed-77 imagined arm completed its first learner-only screen at
5,016,320 training transitions with 17/100 successes in 198.17 s. All nine
fitted blocks missed the state-prediction criterion, and eight also sampled
fewer than 16 successful examples. The nine blocks took 4.23 s in total.
The actor received zero imagined updates before the screen.
[First seed-77 screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/imagined-77-5016320-progress.json)

At 8,019,200 transitions, the seed-77 model first reached the simulator
check. State and force predictions beat persistence, the outcome Brier
score improved from 0.001955 to 0.001943, and the block sampled 31
successful examples. Its sensitivity cosine was 0.0813 on 32 valid lanes,
below the 0.20 threshold. The actor received no imagined update.
[First seed-77 sensitivity check](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/imagined-77-8019200-first-sensitivity.json)

At 10,021,120 transitions, the seed-77 imagined arm scored 95/100 in
71.64 s and advanced to the independent panel. Of 19 fitted blocks,
four reached the simulator sensitivity check. Their cosines ranged from
−0.0129 to 0.0813, below the 0.20 threshold. The blocks took 13.25 s in
total and produced zero imagined actor updates.
[Second seed-77 screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/imagined-77-10021120-progress.json)

The seed-77 imagined arm passed the independent panel with 492/512 at
10,021,120 transitions in 2,899.45 s (48.32 min). Learner-only evaluation
accounted for 510.50 s. Both imagined arms reached acceptance with zero
imagined actor updates. Together they fit 38 blocks, of which eight reached
the simulator check. All eight scored below 0.20, with cosines ranging
from −0.0129 to 0.0813. Model fitting, validation and probing took 26.54 s
and the probes used 4,096 additional simulator transitions. The launcher
advanced to the seed-77 critic-only run.
[Seed-77 imagined stage result](../../../runs/nominal-dlo-supermimic-20261220-comparison/paired_pilot/imagined/seed_77/jobs/drlr2_rma_sparse_dr000_seed77/summary.json) ·
[Independent panel](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/imagined-77-10021120-promotion.json)

At 5,016,320 training transitions, the seed-77 critic-only run scored
0/100 in 46.52 s over 3,190 vector steps. The imagined configuration had
scored 17/100 at the same transition count. The critic-only arm had
completed nine finite refinement blocks with 576 extra actor updates in
3.76 s. Training continued toward the 10M screen.
[First seed-77 critic-only screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/q_only-77-5016320-progress.json)

At 10,021,120 transitions, the seed-77 critic-only arm scored 71/100 in
403.79 s after its 1,216 extra actor updates. The screen stayed below the
95/100 promotion threshold. The imagined configuration had reached the
independent panel at this transition count with zero imagined updates.
[Second seed-77 critic-only screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/q_only-77-10021120-progress.json)

At 15,025,920 transitions, the seed-77 critic-only arm returned to 0/100
on the learner-only screen. It took 296.19 s and recorded 15,000 vector
steps. At that checkpoint it had completed 1,856 extra actor updates in
4.23 s. Across ten logged readings in the preceding million transitions,
the median rolling mixed-policy insertion success was 100% and the median
teacher fraction was 37.0%. The same worker continued toward 20M.
[Third seed-77 critic-only screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/q_only-77-15025920-progress.json)

At 20,030,720 transitions, the seed-77 critic-only arm scored 100/100 on
its screen and passed the independent panel with 512/512. The stage took
6,502.20 s (108.37 min), including 1,083.74 s of learner-only evaluation.
It performed 2,496 extra actor updates in 39 blocks, with 4.46 s of recorded
refinement time. The imagined configuration had reached the gate two
screening intervals earlier, with zero imagined actor updates. The
launcher advanced to the final seed-77 native control.
[Seed-77 critic-only stage result](../../../runs/nominal-dlo-supermimic-20261220-comparison/paired_pilot/q_only/seed_77/jobs/drlr2_rma_sparse_dr000_seed77/summary.json) ·
[Independent panel](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/q_only-77-20030720-promotion.json)

The final seed-77 native control scored 1/100 on its first learner-only
screen at 5,016,320 transitions. That screen took 737.30 s over 15,000
vector steps. Training resumed toward the 10M screen. The resolved configs
of all six arms match within each seed after removing the planned actor
interventions and the run paths.
[First seed-77 native screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/native-77-5016320-progress.json)

At 10,021,120 transitions, the seed-77 native control scored 0/100 and
continued training toward the 15M screen. This second screen took 85.00 s
over 15,000 vector steps, compared with 737.30 s over the same vector-step
count for the first screen.
[Second seed-77 native screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/native-77-10021120-progress.json)

At 15,025,920 transitions the seed-77 native control scored 99/100 on its
screen and passed the independent panel with 498/512. The stage took
5,136.80 s (85.61 min), of which 1,128.10 s was learner-only evaluation.
[Final native screen](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/native-77-15025920-progress.json) ·
[Independent panel](../../../runs/nominal-dlo-supermimic-20261220-comparison/milestones/native-77-15025920-promotion.json)

#### Completed paired results

All six planned runs completed and passed the 487/512 independent gate.
The audit matched launcher outputs to the resolved per-seed configs,
stage summaries, and TensorBoard counters for extra updates and probe
transitions. Training transitions below exclude the separately logged
simulator probes. Stage wall time includes evaluation and intervention work.

| Seed | Arm | Real training transitions | Independent successes | Stage wall time (s) | Evaluation (s) | Extra actor updates |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 76 | Native | 15,025,920 | 512/512 | 4,867.15 | 1,041.76 | 0 |
| 76 | Critic-only | 15,025,920 | 503/512 | 4,869.45 | 1,036.11 | 1,856 |
| 76 | Imagined | 10,021,120 | 500/512 | 4,140.50 | 1,619.16 | 0 |
| 77 | Native | 15,025,920 | 498/512 | 5,136.80 | 1,128.10 | 0 |
| 77 | Critic-only | 20,030,720 | 512/512 | 6,502.20 | 1,083.74 | 2,496 |
| 77 | Imagined | 10,021,120 | 492/512 | 2,899.45 | 510.50 | 0 |

The extra critic-only actor updates yielded no speed gain in this pilot.
Seed 76 used the same training budget and took 2.30 s longer. Seed 77
needed another 5,004,800 transitions and took 1,365.40 s (26.58%) longer,
although its evaluation accounted for 44.37 fewer seconds than the native
control. The extra actor updates themselves took 4.30 s and 4.46 s.

The imagined configuration reached the gate one screening interval earlier
on both seeds and had raw wall times 14.93% and 43.56% lower than native.
Four of 19 fitted blocks per seed reached the simulator sensitivity check.
None of the eight cleared 0.20, so the two runs performed zero imagined
actor updates and zero imagined rollout steps. The diagnostic probes used
4,096 additional simulator transitions. The prespecified report leaves the
time contrasts for qualified imagination blank. These two seed pairs measure
the configured runs and leave the effect of imagined gradients unmeasured.
The timing also includes variable screen durations. On the seed-77 native
control two 15,000-vector-step screens took 737.30 s and 85.00 s.
[Six-arm results](../../../runs/nominal-dlo-supermimic-20261220-comparison/paired_pilot/sweep_results.json) ·
[Audited outcomes](../../../runs/nominal-dlo-supermimic-20261220-comparison/pilot-audit.json) ·
[Prespecified contrasts](../../../runs/nominal-dlo-supermimic-20261220-comparison/paired_pilot/paired_results.json)

The supervisor restored the paused scalar seed-11 worker from the separate
critic confirmation after the final run. That worker was suspended from
11:52:14.097 to 19:59:51.737 CET on 20 December (29,257.64 s). The pause is
part of its raw elapsed time in the critic confirmation.
[Pause window](../../../runs/nominal-dlo-supermimic-20261220-comparison/pause-window.txt) ·
[Supervisor record](../../../runs/nominal-dlo-supermimic-20261220-comparison/supervisor-state.json)
