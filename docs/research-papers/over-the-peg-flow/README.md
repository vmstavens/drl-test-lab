# Reference-likelihood replay admission for Over-the-Peg

The [manuscript](paper.pdf) records the nominal task, fitted density model,
same-rate control and independent success criteria. On 21 December 2026 the
CPU flow fit and both replay smoke checks passed. The routing supervisor
suspended the insertion worker in memory and all eight GPU qualification
checks passed. The frozen teacher completed five of five routes on each
backend and the fused flow-enabled learner retained the expected 12,416
replay rows. The flow arm completed the critic-only warmup. Its first joint
journal sample at 530,432 collected transitions shows 521,216 online replay
rows and 4,288 optimizer updates, matching the planned half-rate admission
and two joint updates per vector step.
[Early production evidence](../../../runs/over-the-peg-flow-20261221/artifacts/first-joint-evidence.json)

The first flow-arm learner-only screen scored 0/100 at 1,000,064 transitions.
The audit matched all 100 frozen selection cases and the saved checkpoint
hash. The evaluator counted 93 physical failures with wrist-load guard code
2, and the other seven cases ended incomplete at the episode horizon.
[First screen record](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection-history.json) ·
[Episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_001000064/episodes.json)

The second screen again scored 0/100 at 2M transitions. Physical or validity
failures fell to 19, including five wrist-load guards, 13 other compiled
guards, and one invalid crop. Across the 100 matched cases, 88 of the 93
original wrist-load guards cleared and no new wrist-load guards appeared.
The other outcomes were 79 incomplete routes at the horizon and two lost
grasps.
[Second screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_002000000/episodes.json)

At 3,000,064 transitions, all 100 cases reached the episode horizon with an
incomplete route and no physical or validity failures. The third checkpoint
was also ineligible for the final panels.
[Third screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_003000064/episodes.json)

At 4M transitions, 23 cases reached the first grasp stage and none completed
the route. The screen recorded 48 physical failures and four invalid crops.
Twenty cases carried the wrist-load guard code, and one additional case
recorded a wrist-load guard in a padded repeat.
[Fourth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_004000000/episodes.json)

At 5,000,064 transitions, all 100 cases reached the horizon without a
confirmed grasp or a physical or validity failure.
[Fifth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_005000064/episodes.json)

At 6M transitions, 65 cases confirmed a grasp and 27 of those were classified
as lost grasps. Nine cases hit a physical guard before a confirmed grasp.
[Sixth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_006000000/episodes.json)

At 7,000,064 transitions, 22 cases confirmed a grasp, 20 of which were
classified as lost grasps. The screen recorded 33 physical failures, including
six wrist-load guards. Fourteen cases confirmed a grasp at both the 6M and 7M
checkpoints. Across the first seven screens zero cases reached the tool-height
lift stage, crossed above the flange, or completed the route.
[Seventh screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_007000064/episodes.json)

At 8M transitions, two of 100 learner-only cases completed the route without
guards. Both passed the compiled and host completion checks. The screen
recorded 48 confirmed grasps, 16 cable lifts, 10 above-flange crossings, 26
wrist-load guards, and two invalid crops. The checkpoint remains ineligible
for final tests.
[Eighth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_008000000/episodes.json)

At 9,000,064 transitions, zero cases completed the route. Both previously
successful cases lost their grasps before lifting. The screen counted 56
confirmed grasps, eight cable lifts, five above-flange crossings, and 14
physical or validity failures.
[Ninth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_009000064/episodes.json)

At 10M transitions, 22 cases crossed above the flange and finished on the
far side. All 22 failed the deliberate-release and release-hold checks,
leaving zero successful routes. The crossings ended in 19 lost grasps, two
invalid crops, and one physical guard.
[Tenth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_010000000/episodes.json)

At 11,000,064 transitions, zero cases confirmed a grasp or completed the
route. Ninety-four reached the horizon and six hit physical guards, including
one case with faults in padded repeats.
[Eleventh screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_011000064/episodes.json)

At 12M transitions, 21 cases confirmed a grasp and five reached the
tool-height lift stage. Zero passed the cable-lift check, crossed above the
flange, or completed the route. The screen recorded 23 physical failures and
two invalid crops.
[Twelfth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_012000000/episodes.json)

At 13,000,064 transitions, nine of 100 learner-only cases completed the
route without guards. Four of those cases had crossed above the flange at
10M. This screen recorded 67 confirmed grasps, 60 cable lifts, 38 crossings,
and 17 physical failures, including eight wrist-load guards.
[Thirteenth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_013000064/episodes.json)

At 14M transitions, one case confirmed a grasp and then lost it. The nine
cases that succeeded at 13M all ended at stage zero. The screen recorded
zero routes and 19 physical failures, including nine wrist-load guards.
[Fourteenth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_014000000/episodes.json)

At 15M, all 100 cases confirmed a grasp, 43 lifted the cable, and 42 crossed
above the flange. Four cases crossed and completed the release hold. All four
failed the controlled-release quality check. The screen recorded zero route
completions and 27 physical failures.
[Fifteenth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_015000064/episodes.json)

The 16M screen recorded one completion and 11 physical failures. At 17M,
two cases completed the route, including one of the nine that passed at 13M.
The 17M screen also recorded five physical failures and one invalid crop.
The matched uniform arm is pending.
[Sixteenth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_016000000/episodes.json) ·
[Seventeenth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_017000064/episodes.json)

At 18M, 31 of 100 learner-only cases completed guard-free routes. All 100
confirmed a grasp, 59 lifted the cable, and 37 crossed above the flange. Four
cases hit physical guards. This was the best flow screen so far.
[Eighteenth screen episode outcomes](../../../runs/over-the-peg-flow-20261221/flow/phase1/stage00_nominal/selection_018000000/episodes.json)

The flow run ended after that screen when its GDB monitor intercepted the
signal sent to suspend the worker. The saved recovery checkpoint contains the
full 18M training state and the completed screen. The current work uses these
results as the baseline for a bounded speed sweep.

The frozen preparation and the categorical learner are shared across both
arms. After the original full-rate warmup, both retain 64 of 128 transitions
per vector step. The flow arm uses a reference-likelihood rank with a weight
floor of 0.1. The control draws uniformly. The flow runs first, per the study
order. The final interpretation is a same-retention comparison at one seed.

Reproduce the setup and compose both native configurations from the repo root.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m tools.run_otp_flow_comparison prepare --execute
.venv/bin/python -m tools.run_otp_flow_comparison preview --execute
```

The `run --execute` phase waits for the GPU, qualifies the pinned compiled
trainer with flow admission enabled, and then trains the two arms in order.
The default workspace contains the [plan](../../../runs/over-the-peg-flow-20261221/plan.json),
[flow fit record](../../../runs/over-the-peg-flow-20261221/artifacts/fit.json),
[GPU qualification](../../../runs/over-the-peg-flow-20261221/qualification/qualification.json),
[campaign status](../../../runs/over-the-peg-flow-20261221/status.json), and
[insertion pause record](../../../runs/over-the-peg-flow-20261221/pause-window.json).
The qualified learner's selection and final-panel records are produced inside
each arm under `phase1/stage00_nominal/`.

If the campaign supervisor exits after a native arm has finished, the
`resume --execute` phase verifies the native monitor stop record and the
arm's saved gate or final rejected screen before reusing its outcome. It
reads the start timestamp from the oldest retained monitor log. If rotation
has removed that entry, it uses the creation time of the launcher log,
which is opened just before the monitor starts. That fallback records wall
time at one-second start-time resolution. A 100M cap miss requires a complete
final scheduled screen and a native report of no eligible checkpoint. The
resume phase preserves the completed arm and starts only the remaining arm.
A run interrupted inside an arm requires separate checkpoint recovery.

After both arms finish, audit the raw learner-only episode records, resolved
configs, and replay counts recorded before the buffer fills. Render the
screen curves before updating the manuscript.

```bash
.venv/bin/python docs/research-papers/over-the-peg-flow/plot_results.py \
  runs/over-the-peg-flow-20261221 \
  --figure docs/research-papers/over-the-peg-flow/figures/learner-screens
```

The interim figure uses `--interim-flow` with the same command.

## Training-time measurements

The first 17 completed screens consumed 9.51 hours from the flow launcher
start. The median interval from finishing a screen to saving the next actor
was 23.04 minutes. The median interval from saving an actor to writing the
100-case episode record was 10.48 minutes. The latter accounted for 2.96 hours
in total. At this pace a 100M-transition arm takes about 56 hours. File
timestamps measure inclusive intervals with checkpoint I/O and evaluator
setup. The calculation uses the flow arm at its original 1M screen cadence.

Each policy command advances 20 physics substeps at 100 Hz. The nominal timing
and workspace limits were shared by the following native teacher probes. Only
unheld translation scale changed. The unheld rotation scale stayed at 0.5 and
the held translation and rotation scales stayed at 1.0.

| Unheld translation scale | Completed routes / 5 | Median controls among completions |
| --- | ---: | ---: |
| 0.50 | 5 | 590 |
| 0.75 | 5 | 555 |
| 1.00 | 3 | 539 |

All five cases finished in fewer steps at 0.75 than at 0.50. At 1.00, one case
lost its grasp and one ended incomplete. The reduced route length at 0.75
measures the teacher on qualification cases. The learner's wall time to the
independent gate still needs measurement.
[Per-case teacher probe](../../../runs/over-the-peg-speed-20261221/teacher-5/comparison.json)

The episode records also support an early rejection timing probe. A direct
physical guard disqualified 16 of the first 18 screens before the 3,500-control
horizon. Across the 18 screens, the first direct guard or full horizon averaged
588 controls, approximately 17% of the full horizon. This is a retrospective
step count. A shortened evaluator still needs to reproduce the guard at the
same step and preserve the full checks for checkpoints that remain eligible.
In the first live 128-world probe, the abbreviated evaluator flagged case 9
at controls 43 and 47 in two replays. The original 18M evaluation completed
that case successfully. The abbreviated evaluator failed the agreement check.
Its timings are diagnostic and the full evaluator remains the gate.

The bounded GPU sweep compares the 128-world trainer with 1 ms physics at
the same 100 Hz policy clock and with 256 worlds at the original 0.5 ms
physics clock. Timed chunks use 8,192 transitions and 128 optimizer updates
in each arm, with half-rate admission. The 1 ms measurements are diagnostic.
A training run at that timing needs compatible successful-reference replay
and a new physical qualification. The sweep also checks an actor initialized
with supervised learning on successful reference requests. Its reported fit
loss comes from held-out reference episodes. Routing performance comes from
independent learner-only simulation.

| Physics step | Warmed transitions per second | Teacher check |
| --- | ---: | --- |
| 0.5 ms | 760 | 5 of 5 in the original GPU qualification |
| 1.0 ms | 1,354 | 0 of 5 in the diagnostic GPU probe |

All five 1 ms teacher cases hit the wrist-load guard. The throughput gain
therefore remains a compute result. With five matched GPU worlds, 0.625 ms
physics completed four of five routes and triggered one wrist guard. The
0.5 ms control completed all five without a guard. The unmodified
simulator rejects more than 128 worlds. A 256-world throughput diagnostic
uses a separate source copy with an explicitly raised capacity limit.
[0.5 ms throughput](../../../runs/over-the-peg-speed-20261221/train-baseline/throughput.json) ·
[1 ms throughput](../../../runs/over-the-peg-speed-20261221/train-coarse/throughput.json) ·
[1 ms teacher episodes](../../../runs/over-the-peg-speed-20261221/train-coarse/teacher/episodes.json)

Fitting the actor took 26.1 seconds on CPU. In a separate 16-case GPU pilot,
it confirmed a grasp and lifted the cable in every case. Five completed the
route and 11 hit physical guards, including six wrist-load guards. The pilot
uses the original 0.5 ms physics, with 16 evaluation worlds and teacher-free
evaluation. On the same actor and cases, scaling held translation and rotation
requests to 0.85 gave 14 completions and two guard failures. A 0.70 scale gave
one completion and 15 guard failures. The 0.85 setting was selected for the full
100-case screen. Passing that screen is required before the disjoint tests.
[Bootstrap pilot episodes](../../../runs/over-the-peg-speed-20261221/bootstrap-eval-16/actor_only-0/episodes.json)

### Independent speed experiments

A separate 256-world prototype achieved 1,328 warmed transitions/s at
0.5 ms, up from 760 at 128 worlds. That reduces time per transition by
43% in timed learner chunks. The two measurements use the median of three
synchronized chunks after compilation. The prototype spreads 128 joint
updates over 32 vector steps, versus 64 in the control. Its single warmup
vector was for compilation. Full runs must scale critic warmup as well.
[256-world measurements](../../../runs/over-the-peg-speed-20261221/train-wide-prototype/throughput.json)

The 0.85 single-actor pilot extended to the complete 128-world selection
screen with 76/100 routes. The stock evaluator reported 22 physical failures,
including 18 wrist-load guards. One case lost its grasp and one remained
incomplete. Setup and evaluation took 27.3 and 198.9 seconds. On the same
resets, 27 routes passed both this screen and the 18M flow screen, 49 passed
only the supervised screen and four passed only the flow screen. The faster
fit also raised physical failures from four to 22. It failed selection.
[Selection episodes](../../../runs/over-the-peg-speed-20261221/bootstrap-held-0.85-stock-selection/stock-0/episodes.json)

The supervised study changes the learning method. It fits the same actor
architecture with Adam for 60 epochs on 40,972 successful-reference requests,
using motion mean squared error and 0.1 times binary gripper cross-entropy.
The split by episode and normalization come from the frozen preparation.
The three seeds (171244–171246) selected epochs 53, 58 and 60 by calibration
loss. Repeating the fit reproduced the three actor hashes. All time estimates
assume the transferred demonstrations and frozen teacher are already available.
The [workflow](../../over-the-peg-experiments.md#short-supervised-experiment) records the
ensemble, control settings and validation results separately from online DRLR.

### Sensitivity to training seed

On one 128-world GPU batch, eight groups each ran the same 16 selection
families (indices 0–14 and 79). Entries show completed routes and physical
guards. The mean policy averages the three projected motion requests and
takes the majority gripper vote. The approach and release rules were disabled.

| Trained actor | Held scale 0.85, routes / guards | Held scale 1.00, routes / guards |
| --- | ---: | ---: |
| 171244 | 13 / 2 | 7 / 9 |
| 171245 | 3 / 2 | 5 / 0 |
| 171246 | 0 / 1 | 0 / 2 |
| Three-actor mean | 4 / 12 | 14 / 2 |

The smallest held-out reference loss belonged to seed 171246, which completed
zero routes in both groups. The batch took 733 seconds including setup,
compilation and validation. Four groups reached the 3,500-control horizon.
The 128-world counts differ from the earlier 16-world exploratory run, so
comparisons use the same batch and solver within each table.
[GPU pilot results](../../../runs/over-the-peg-speed-20261221/sweep-seeds/results.json)

### Nominal grasp and release control

A separate native MuJoCo development sweep used the same 100 selection
resets and the three-actor mean at full held speed. With raw requests the
policy completed 77 routes. Holding the median settling request after release
raised that to 90. X feedback near the median grasp point (89.97 mm in the
fixture frame) raised it to 99. Four combinations of feedback and motion
scale all missed case 70, where the gripper moved laterally during closure.
Reducing XY requests to 25% during closing produced 100/100 in this native
screen and 100/100 on the separate training resets. All settings were
chosen before the held-out tests. Native rollouts used a NumPy implementation
of the actor and served as development diagnostics. The original compiled
evaluator and its independent host checks determine the reported gate.
[Native selection records](../../../runs/over-the-peg-speed-20261221/cpu-closure-selection.json) ·
[Training reset records](../../../runs/over-the-peg-speed-20261221/cpu-closure-rl-train.json)

![Full selection outcomes for the original flow learner, one supervised actor and the guided ensemble](figures/speed-selection.png)

The locked three-actor policy used the original timing, full held speed,
75% X feedback blend, gain 0.05, and 25% XY speed during closing. It passed
all 100 compiled selection cases with no physical failures or supervisor
events. The median route used 622 controls (range 571–655). The fit command
took 67.6 seconds and the cold evaluation command reached the selection
decision after 186.7 seconds. Together that is 4 min 14 s with the reference
data already prepared. The original 18M flow checkpoint took 10 h 04 min
from launch through its screen. These times compare two different learning
methods and exclude exploratory trials. The 100M flow budget remains an
extrapolation. The results cannot establish an effect of replay filtering.

[Fit manifest](../../../runs/otp-guided/fit.json) ·
[GPU selection](../../../runs/otp-guided/selection/episodes.json) ·
[Figure audit](plot_speed.py)

On the disjoint final panels, the locked ensemble completed 100/100 on A
and 99/100 on B. No physical guards or supervisor events occurred in the
300 selection and test episodes. Case 11 of B crossed, released and
completed the release hold. Its maximum sampled cable speed in the settling
window was 20.061 mm/s, above the 20 mm/s criterion. The gate rejected
this candidate. We retained its original settings and recorded the miss.
The 67.6-second fit and 495.7-second evaluation commands together took
9 min 23 s, including their startup costs. The two commands ran separately.
Queue time and exploratory trials are excluded.
[Final decision](../../../runs/otp-guided/result.json) ·
[Panel A](../../../runs/otp-guided/test-a/episodes.json) ·
[Panel B](../../../runs/otp-guided/test-b/episodes.json)

### Online learner qualification at 512 worlds

The isolated [width experiment](../../over-the-peg-experiments.md#wider-online-learner-experiment)
passed all eight checks. The teacher completed all five qualification cases
on native MuJoCo and GPU at 0.5 ms. The critic warmup used four updates per
vector step, joint training used eight, and flow admission kept 256 of 512
rows after warmup. The smoke check retained exactly 12,800 replay rows.
Each of the three measured learner chunks ran 8,192 transitions and 128
updates. Excluding the first compile, the two rates were 2,145 and 2,142
transitions/s. The mean is 2.82 times the measured 128-world rate, about
65% less time per transition. Evaluation still uses 128 worlds.
The larger batch changes update order and random draws. No full online
learning run or time to acceptance at this width has been measured.
[Qualification evidence](../../../runs/otp-wide-512/qualification/qualification.json)

### Early termination and settling study, 22 December 2026

[Section V and Figure 3](paper.pdf#page=3) compare the original endpoint,
early grasp loss, and early grasp loss plus early success. Each condition
ran the same 24 training resets at three checkpoints from one flow seed.

| Endpoint | Controls | Summed CPU rollout time | Successes |
| --- | ---: | ---: | ---: |
| Original | 193,340 | 1,639.1 s | 6/72 |
| Confirmed loss | 112,283 | 795.3 s | 6/72 |
| Loss and adaptive success | 111,753 | 777.5 s | 6/72 |

The [GPU pilot and timing audit](../../../runs/otp-early-study/README.md)
used shared replay. The apparent early success gain during teacher warmup
fell to 2.2% more completed episodes over the full pilot. The loss-only arm
had no loss events on GPU. CPU savings cannot be multiplied by the 2.82×
GPU throughput gain to predict time to acceptance.

The [release audit](../../../runs/otp-settling/outcomes.json) rescored
100 teacher demonstrations and 200 native rollouts. No early candidate
recrossed before recording stopped. Even with the speed check, 5/43
candidates with free control after opening later failed the wrist-load guard
and 1/12 candidates from the 18M flow actor failed final settling. Figure 3
uses all episodes in each cohort to estimate controls saved. The failure
fractions use only eligible early candidates. Rebuild the figure with
`.venv/bin/python docs/research-papers/over-the-peg-flow/plot_termination.py`
from the repository root with both local studies present.

The [nominal replication](../../over-the-peg-experiments.md#nominal-sweep-with-early-grasp-loss-termination)
keeps the original success rule. Its three seeds and 20M cap are pilot
choices. Track failure frequency and learner-only results alongside training
speed to detect any incentive to terminate by dropping the cable.

The [pilot qualification](../../../runs/otp-nominal-early/qualification/qualification.json)
passed all eight checks with five successful teacher routes on each backend.
The learner retained 12,800 expected replay rows. Its two warmed chunks
averaged 2,081 transitions/s, 2.74× the earlier 128-world rate. This is a
separate measurement from the width-only benchmark. The
[prepared manifest](../../../runs/otp-nominal-early/nominal-sweep.json)
records all three commands and the qualification digest.

### Early rejection during checkpoint selection, 22 December 2026

[Section VI and Figure 4](paper.pdf#page=5) measure the evaluation bottleneck.
Selection still begins with 100 learner-only cases at each million-transition
boundary. A verified physical guard or six verified failures suffice to reject
a checkpoint. The first can violate the safety gate and the second leaves at
most 94 successes. Partial records cannot grant eligibility or provide an
estimated panel success rate. The [sweep guide](../../over-the-peg-experiments.md#stopping-a-selection-screen-after-decisive-failures)
documents the exhaustive audits and output layout.

| Comparison across 18 saved checkpoints | Vector controls from archived outcomes | Time |
| --- | ---: | ---: |
| Historical exhaustive evaluation | 63,000 | 188.1 min |
| Early rejection enabled at every screen | 10,587 | 40.9 min |
| Early rejection with 5M, 10M and 15M audits | 16,287 | 49.1 min projected |

The controls column applies each rule retrospectively to the same archived
outcomes. The timing column compares historical checkpoint-to-summary file
timestamps with independent RTX 4090 replay calls, including native validation
and the first runner compilation. Actor loading, environment creation and
training checkpoint writes were outside the replay timer. The last row
substitutes archived full times at all three audit boundaries. Each campaign
represents one learner seed. All 18 checkpoints failed the original screen
and all were again rejected. Fifteen replay calls stopped early, with median
time 11.1 s. The remaining three took 633–648 s each. Individual trajectories
differed, including the case responsible for the first guard. A partial screen
can conceal additional failures. Never combine partial counts with panel rates.

The prepared three-seed configuration passed all eight qualification checks.
Its two warm learner samples reached 2,084.6 and 2,084.2 transitions/s.
A separate 96-control probe of the 4M actor found that the original loop
itself first triggered a guard at control 16 in one run and 14 in another.
The audit and early-exit variants both triggered it at 15. Initial action
requests were identical. Matching decisions do not imply identical trajectories.

Using the 2,081 transitions/s pilot and these costs gives 3.67–3.84 h per
20M seed in two illustrative scenarios. Both charge the last screen as a
full audit. They use 11.1 s and 628.65 s, respectively, for the unobserved
19M screen. These are scenario estimates. They exclude training startup,
checkpoint I/O and final tests. A policy that avoids guards but times out
can still incur the original 6.16 h estimate. Convergence remains unmeasured.

Recompute controls with
`.venv/bin/python docs/research-papers/over-the-peg-flow/audit_selection.py`.
Rebuild Figure 4 with
`.venv/bin/python docs/research-papers/over-the-peg-flow/plot_selection.py`.
The figure requires the original timestamps and
[local replay records](../../../runs/otp-screen-study/trial). No run data
or model weights are part of the manuscript.
