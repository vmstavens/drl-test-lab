# SuperSample

Opened on 2026-12-12. SuperSample studies whether selecting which online
transitions enter replay can improve data coverage and stabilize DRLR with a
Diffusion Policy (DP) bootstrap at high environment counts. The target benchmark
is nominal DLO insertion (DR0). Debug admission on the toy example first and
test RMA history adaptation in its separate phase on accepted actors after
evaluating the phase-one learner.

## Problem and hypothesis

Phase-one DRLR already samples a successful-reference buffer and an online
replay buffer. The lab recipe draws 30% of each minibatch from successful
reference data, seeded by successful DP rollouts and extended by accepted
parents. Every executed online transition currently enters the online ring.
SuperSample would reduce online capacity and preferentially admit transitions
that expand coverage beyond the reference buffer. The hypothesis is that, at a
given memory and update budget, those transitions can improve learner-only gate
pass rates across seeds. [Canonical learning setup](../docs/canonical-learning-setup.md)

In the saved DLO DR0 sweep with a roughly 512,000-transition warmup, these are
the recorded outcomes for seeds 0–5. The local summaries are under
`runs/nominal-dlo-env-sweep-warmup512k/` in `sweep_results.json` and
`seeds-1-5/sweep_results.json`. [Sweep protocol](../docs/dlo-env-sweep.md)

| Environments | Passed learner gate | Missed at cap | Execution errors |
| ---: | ---: | ---: | ---: |
| 128 | 6 | 0 | 0 |
| 256 | 4 | 2 | 0 |
| 512 | 2 | 4 | 0 |
| 1,024 | 0 | 6 | 0 |
| 2,048 | 2 | 4 | 0 |
| 4,096 | 0 | 0 | 6 |
| 8,192 | 0 | 0 | 6 |

The sweep held post-warmup updates at two per vector step, so 1,024
environments received one eighth as many updates per collected transition as
128. Matching warmup transitions also left fewer critic updates before the
actor started at larger widths. Compare matched update counts per collected
transition to test whether the learning schedule explains part of the gap.
[Sweep protocol](../docs/dlo-env-sweep.md), [Fedus et al., replay capacity and replay ratio](https://proceedings.mlr.press/v119/fedus20a.html)

## Idea 1. VAE and Mahalanobis distance

Fit a variational autoencoder (VAE) on expert transitions. At each vector step,
encode the full batch of executed transitions together. With 1,000 environments
that is 1,000 scores. The original proposal discards transitions within a
one-standard-deviation region of the expert distribution and admits more
distant transitions to online replay.

For a first implementation, take the encoder posterior mean `m(x)` as the
deterministic embedding. Fit the mean `μ` and a regularized covariance `Σ`
across expert embeddings and score with the squared Mahalanobis distance

$$
s(x) = (m(x)-\mu)^\mathsf{T}\Sigma^{-1}(m(x)-\mu).
$$

The VAE's standard-normal prior and its Gaussian posterior for an individual
transition play different roles from the distribution of embeddings across the
expert data. Use a held-out expert score quantile to set the threshold. For
example, a 95th-percentile threshold admits roughly 5% of comparable held-out
expert transitions under the score rule alone. Check admission separately in
approach, contact, and insertion, where a single Gaussian can blur distinct
modes or over-select a rare expert phase. A shrinkage Mahalanobis score on the
same features without the VAE is a cheap baseline for the encoder's value.
[Kingma and Welling, VAE](https://arxiv.org/abs/1312.6114), [Lee et al., Mahalanobis OOD scoring](https://papers.neurips.cc/paper_files/paper/2018/hash/abdeb6f575ac5c6676b747bca8d09cc2-Abstract.html)

## Idea 2. Stochastic admission from an expert probability

Use the complement of an expert probability as the admission probability.
If the estimate is 90%, draw an independent uniform random number for that
transition and admit it when the draw is below 10%. This gives a gradual
change in admission across the feature space without a hard score cutoff.

A practical estimate is a small binary classifier trained to distinguish
the reference transitions from an unfiltered sample of online transitions.
If `D(x)` is the calibrated expert-class probability under balanced source
sampling, Bayes' rule gives

$$
D(x) = \frac{p_{\mathrm{ref}}(x)}{p_{\mathrm{ref}}(x)+p_{\mathrm{online}}(x)},
\qquad
\frac{D(x)}{1-D(x)} = \frac{p_{\mathrm{ref}}(x)}{p_{\mathrm{online}}(x)}.
$$

These are relative to the chosen online snapshot and source mixture. Equal
densities yield `D(x) = 0.5` and a 50% initial admission probability. Calibrate
on held-out episodes and measure calibration as the behavior policy changes.
A first pilot can freeze a classifier fit to an unfiltered baseline collection
from independent training seeds. Any subsequent refit needs unfiltered online
examples to avoid learning the admission rule's own selection bias.
[Menon and Ong, class probabilities and density ratios](https://proceedings.mlr.press/v48/menon16.html), [Guo et al., probability calibration](https://proceedings.mlr.press/v70/guo17a.html)

With only expert data, a held-out expert score percentile can drive stochastic
admission too. If higher scores mean more unusual, use the fraction of
calibration scores at or below the candidate score as a starting admission
probability. This percentile ranks atypicality relative to the expert data.
Calibrate on whole held-out episodes and interpret transition ranks empirically
when neighboring time steps are correlated.
[Bates et al., conformal outlier scores](https://arxiv.org/abs/2104.08279)

## Toy examples for debugging Idea 2

**Start with two transition types.** In each batch of 1,000, the expert data
have 900 examples of type A and 100 of type B. The online data have 600 of A
and 400 of B. With balanced sources, the expert probability for a type is its
expert count divided by its count across both sources. These are the expected
results before buffer eviction.

| Type | Expert count | Online count | Expert probability | Admission probability | Expected admissions |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 900 | 600 | 60% | 40% | 240 |
| B | 100 | 400 | 20% | 80% | 320 |

Expect 560 admissions per online batch on average. Type B should make up about
57% of admitted transitions. Uniform admission at the same 56% rate would
retain the original 40% share of B. This fixture gives a known answer for the
probability estimate and the direction of admission before adding a classifier
or any simulation. This Python example averages 100 batches.

```python
from collections import Counter
from random import Random

expert_counts = {"A": 900, "B": 100}
online_batch = ["A"] * 600 + ["B"] * 400
online_counts = Counter(online_batch)
expert_probability = {
    kind: expert_count / (expert_count + online_counts[kind])
    for kind, expert_count in expert_counts.items()
}

rng = Random(42)
admitted = Counter()
num_batches = 100
for _ in range(num_batches):
    rng.shuffle(online_batch)
    for kind in online_batch:
        if rng.random() < 1 - expert_probability[kind]:
            admitted[kind] += 1

mean_admissions = {kind: admitted[kind] / num_batches for kind in expert_counts}
b_fraction = admitted["B"] / admitted.total()
print("Expert probabilities", expert_probability)
print("Mean admissions per batch", mean_admissions)
print("Fraction of admitted transitions that are type B", b_fraction)
```

The seeded example admitted an average of 240.8 A and 320.1 B transitions per
batch. B made up 57.1% of the admitted transitions.

**Use MuJoCo Playground `PointMass` for the first simulation.** The lab's
locked Playground 0.2.0 includes this task. A point moves toward the origin
with two actions and four observations (`x`, `y`, `vx`, `vy`). The environment
uses 20 ms physics and control steps. On CPU with `impl=jax`, the scripted
command `clip(-24 * position - 2 * velocity, -1, 1)` reached the 15 mm target
radius from all 128 sampled resets within 157 steps.
[Playground 0.2.0 PointMass](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/_src/dm_control_suite/point_mass.py)

For the first admission check, use expert episodes starting on the left and
unfiltered online examples starting on both sides. Use the same scripted
controller in both collections so the known shift comes from starting
positions. On held-out episodes, compare score and admission rate by current
position against uniform admission with the same overall retention. Then use
learner rollouts to see how the admissions change with the policy.

**A one-dimensional reach task is an option for a hand-checkable policy loop.**
Move a point on `[-1, 1]` toward zero. Clip the scalar action `a` to `[-1, 1]`,
move by `0.1 * a` and clip the position to the same interval. An episode
succeeds when `abs(x) <= 0.05` and times out after 20 steps. Give a reward of 1 on
success and 0 otherwise. Generate expert examples from starts in
`[-0.9, -0.6]` with the scripted command `clip(-10 * x, -1, 1)`. Start online
episodes from both sides with equal probability, using `[0.6, 0.9]` on the
right. Track admission and learner-only success by starting side. The right
side supplies a known gap in expert coverage and the action needed to return
to the goal is easy to inspect.

**Use nominal WorkbenchReach for the DRLR integration check.** The existing
task reaches the origin from random starts in two dimensions and includes a
scripted expert. As a diagnostic, build the scorer's expert sample from
episodes that start on one side of the origin and use ordinary online rollouts
from both sides. Keep the DP bootstrap and reference replay intact for this
check. For the actual admission comparison, use the reference replay as the
scorer's expert source and evaluate on independent learner-only episodes.
[WorkbenchReach task](../envs/workbench_reach.py), [canonical learning setup](../docs/canonical-learning-setup.md)

## PointMass baseline before SuperSample

Run the pilot from the repository root with the locked environment. Omit
`--run` to print the plan without starting jobs.

```bash
uv run --no-sync python -m tools.run_pointmass_baseline --run --device cuda \
  --envs 128 1024 --seeds 0 --output runs/supersample/pointmass-pilot
```

Run the matched-warmup comparison with the same DP and training budget. A
512,000-transition warmup is 4,000 vector steps at 128 environments and 500 at
1,024 environments. This matches the amount of data collected before actor
updates begin. The critic update count and the post-warmup update rate still
vary with width under the stock per-vector-step cadence.

```bash
uv run --no-sync python -m tools.run_pointmass_baseline --run --device cuda \
  --envs 128 1024 --seeds 0 --warmup-transitions 512000 \
  --checkpoint runs/supersample/pointmass-pilot/dp/models/final_model.pkl \
  --output runs/supersample/pointmass-matched-warmup
```

The full comparison defaults to 64, 128, 256, 512, and 1,024 environments
with seeds 0–2. Use the matched warmup and reuse the pilot's DP export.

```bash
uv run --no-sync python -m tools.run_pointmass_baseline --run --device cuda \
  --warmup-transitions 512000 \
  --checkpoint runs/supersample/pointmass-pilot/dp/models/final_model.pkl \
  --output runs/supersample/pointmass-baseline
```

Use `--device cpu` for CPU execution. Plotting uses Matplotlib from the
publication extra. Each invocation uses a fresh directory under `runs/` or
another ignored location and validates one shared bootstrap from the selected
DP. The output includes
`learner_success_vs_envs.png`, `sweep_results.json`, and each arm's
`learner_evaluations.json`, logs, and endpoint actor. A promotion miss still
produces an endpoint score. Execution errors are recorded separately.

Measure whether the stock DRLR recipe with a DP bootstrap loses learner-only
success as the number of parallel environments grows. Use nominal PointMass
with the ordinary expert and online replay buffers, admitting all online
transitions. Train one DP and use the same validated successful bootstrap
replay, task distribution, network settings, and buffer settings in every arm.

- Start with a pilot at 128 and 1,024 environments to choose a common training
  budget `N`. A provisional 8,192,000 transitions leaves 4,096,000 after warmup
  at 1,024 environments. Then sweep 64, 128, 256, 512, and 1,024 on matched
  training seeds. Use at least three seeds for the first sweep. Add 2,048 if it
  fits and the budget leaves enough training after warmup. Choose `N` divisible
  by the largest tested width. Count learner training transitions, excluding
  DP data collection, bootstrap rollouts, and evaluation.
- The stock pilot warms up for 4,000
  vector steps and then performs two gradient updates per vector step. That
  means 512,000 warmup transitions at 128 environments and 4,096,000 at 1,024,
  plus an eightfold difference in post-warmup updates per transition. For an
  exact-budget comparison, schedule the first live promotion check at `N`
  so early success cannot shorten an arm. Save each endpoint and evaluate it
  learner-only on the same held-out episodes, including arms that miss
  promotion. Preserve the bootstrap and promotion thresholds.
- Plot number of parallel environments on a base-2 x-axis and held-out
  learner-only success at `N` on the y-axis. Show each training seed and the
  mean with spread across seeds. Retain intermediate learner-only curves,
  realized update counts, throughput, and execution outcomes so a flat final
  curve can be distinguished from differing rates of learning.
- Repeat representative widths with matched warmup transitions to test the
  effect of the longer stock warmup. A subsequent matched-update control
  should also equalize critic updates during warmup and updates per collected
  transition afterward. These comparisons help determine how much of the
  observed effect comes from scheduling before attributing it to replay or
  adding SuperSample.
- Report phase-one DRLR first. Keep RMA as the existing separate history
  adaptation phase on accepted actors and report student-only success in a
  separate series. Nominal PointMass has no varying hidden dynamics. Use a
  specified hidden gain or damping distribution for an informative RMA
  comparison. Record a missing phase-two result when phase one misses its gate.

The versioned `PointMassBaselineV1` task uses Playground's 20 ms PointMass
physics and the lab's sparse terminal reward. Success requires reaching within
15 mm of the goal while moving no faster than 0.03 m/s. The scripted controller
met that criterion in all 128 sampled starts within 170 control steps. The
adapter exposes the executed clipped motor command and fixed nominal factors.
The sweep retains the canonical replay, warmup, and optimizer settings while
running one nominal stage and scheduling its promotion gate at the common
transition cap. Learned actors that pass promotion retain the ordinary
phase-one export format. [PointMass adapter](../envs/pointmass_baseline.py),
[Playground 0.2.0 PointMass](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/_src/dm_control_suite/point_mass.py), [canonical learning setup](../docs/canonical-learning-setup.md)

An RTX 4090 smoke test used a smaller DP and 2,048 training transitions per
arm. The DP passed 100 of 100 bootstrap episodes. The 64- and
1,024-environment arms completed their learner-only evaluations and produced
the success plot. The [full-budget matched-warmup pilot](#pointmass-pilot-seed-0)
subsequently reached 100% at both widths.

## ReacherHard baseline

Run the matched-warmup pilot from the repository root.

```bash
uv run --no-sync python -m tools.run_drlr_baseline --task reacher-hard \
  --run --device cuda --envs 128 1024 --seeds 0 --warmup-transitions 512000 \
  --output runs/supersample/reacher-hard-pilot
```

The profile defaults to 8,192,000 training transitions per arm. To cover all
five widths from 64 to 1,024 and all three seeds, omit `--envs` and `--seeds`,
choose a fresh output directory, and pass the pilot's DP export with
`--checkpoint runs/supersample/reacher-hard-pilot/dp/models/final_model.pkl`.
Omit `--run` to preview either plan.

`ReacherHardBaselineV1` uses the pinned Playground arm, random targets, 5 ms
physics and 20 ms controls. The adapter loads the model with the MuJoCo 3.11
spec API and encodes the shoulder angle as sine and cosine. It uses the sampled
mocap goal from the first observation. Success terminates the rollout when
the fingertip is within 15 mm and moving at most 0.03 m/s. The step cost is
−0.01 and success adds 100. [Task adapter](../envs/reacher_hard_baseline.py),
[Playground task registry](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/_src/dm_control_suite/__init__.py)

The profile collects up to 512 successful demonstrations with a smooth
inverse-kinematics controller and trains a four-action prediction horizon on
that data, so DP conditioning includes observations closer to the end of
the approach. The sweep shares the resulting frozen DP and one successful
bootstrap buffer across widths. The stock DRLR recipe still executes one
command per control step and tests the learner at the full budget. The
[ReacherHard sweep profile](../configs/research/reacher_hard_baseline.json)
records the DP settings and evaluation budget.

The profile passed 96 of 100 DP bootstrap episodes on the RTX 4090. This
checkout has a copy of the validated DP at
`runs/supersample/reacher-hard-reference/dp/models/final_model.pkl`. Pass it
with `--checkpoint` to reuse it when starting the pilot. The smaller
exploratory DPs with 256 faster demonstrations passed 2 of 100 episodes with
a 16-action horizon and 34 of 100 with a four-action horizon. The validated
profile also changed the controller, data volume, and DP training settings.

The independent learner-only curves sample 100 episodes roughly every
256,000 transitions, at the next compiled chunk boundary. In `sweep_results.json`,
`transitions_to_sustained_success` is the transition count at the second
consecutive curve point at or above 90%. The held-out endpoint panel supplies
the marker for `learner_success_vs_envs.png`. Use `Sweep evaluation / Success rate`
in TensorBoard to inspect the full curves.

### Overnight ReacherHard baseline

Run the overnight launcher from the repository root once the GPU is available.
It reuses the validated DP and its exact successful bootstrap replay.

```bash
nohup uv run --no-sync python -u -m tools.run_reacherhard_overnight \
  --run --hours 10 > runs/supersample/reacher-hard-overnight.log 2>&1 &
```

The campaign completes 128 and 1,024 environments for each seed before
starting the next one. It uses seeds starting at 1, with up to 32 pairs,
8,192,000 transitions per arm, and 512,000 matched warmup transitions. The
time window limits the start of new pairs. An active pair finishes, and the
runner uses observed pair durations to avoid starting a pair near the cutoff.
Set `--envs 64 128 256 512 1024` before the first launch to compare all five
widths. Omit `--run` to preview the jobs.

The campaign writes `sweep_results.json` after each arm and refreshes
`learner_success_vs_envs.png` with seeds that have a learner-only endpoint at
every selected width. Its TensorBoard root is
`runs/supersample/reacher-hard-overnight`. Add `--resume` to the launch command
to skip completed arms after interruption. A partial arm restarts in a new
attempt directory alongside the earlier logs.

### ReacherHard follow-up with matched optimizer updates

After the stock baseline sweep, preview the follow-up from the repository root.

```bash
uv run --no-sync python -u -m tools.run_reacherhard_overnight --match-updates
```

The follow-up runs 1,024 environments for seeds 1–10 and uses the stock
128-environment runs on those seeds as the reference. It reuses the same DP,
bootstrap replay, evaluation sets and transition budgets. This is a deliberate
departure from the source schedule of one critic update per vector step during
warmup and two updates per vector step afterward. At width `N`, the follow-up
uses `N / 128` critic updates per warmup step and `N / 64` updates per step
afterward. The 512,000-transition warmup receives 4,000 critic updates, and the
remaining 7,680,000 transitions receive 120,000 updates. Fractional rates use
cumulative integer counts within each phase, so the 64-environment warmup
updates every second vector step. The actor remains frozen during warmup.

Add `--run` to execute. The default output is
`runs/supersample/reacher-hard-matched-updates`. Use that directory as the
TensorBoard `--logdir` and compare `Sweep evaluation / Success rate` at the
held-out endpoint. Add `--resume` to continue the same campaign. For the
full five-width extension, pass `--envs 1024 512 256 128 64` and choose a
fresh `--output` directory. Each seed starts with the largest width.

### ReacherHard ablation of minibatch size and update rate

After the stock sweep finishes, preview the 15-arm screening campaign with
three paired seeds at 1,024 environments.

```bash
uv run --no-sync python -u -m tools.run_reacherhard_overnight --replay-volume
```

Add `--run` to execute. The arms use the archived DP and bootstrap replay,
ordinary online replay, the same learner-only evaluation panels, and 8,192,000
training transitions. Each arm spends its first 512,000 transitions on a
critic-only warmup with 4,000 updates and minibatches of 512. The common warmup
differs from the stock 1,024-environment schedule, which uses 500 critic
updates during this period. After warmup, these are the screening conditions.

| Variant | Updates per vector step | Minibatch size | Replay draws per new transition |
| --- | ---: | ---: | ---: |
| `u2-b512` | 2 | 512 | 1 |
| `u2-b4096` | 2 | 4,096 | 8 |
| `u4-b2048` | 4 | 2,048 | 8 |
| `u8-b1024` | 8 | 1,024 | 8 |
| `u16-b512` | 16 | 512 | 8 |

The campaign writes `sweep_results.json`, `learner_success_vs_schedule.png`,
and TensorBoard events under `runs/supersample/reacher-hard-replay-volume`.
Results record the environment count, updates and minibatch size, as well as
updates per collected transition, batch size per environment and replay draws
per collected transition. Compare the number of seeds reaching two consecutive
learner-only curve evaluations at 90%, held-out endpoint success at the cap,
and `wall_seconds_to_sustained_success` among runs that reach the target.
Elapsed time includes compilation and evaluations from the start of training.
For saved runs without that field, use the wall times of the TensorBoard
curve points relative to the start of the training event file.

Compare the fastest reliable schedule with the seed-matched stock 128-env
baseline and other stock widths that reach the target. Bracket the minimum
update rate at batch size 512 with `--variants u4-b512 u8-b512`, or the minimum
batch at two updates with `--variants u2-b1024 u2-b2048`. Use a fresh `--output`
for each campaign. Confirm selected conditions and the `u2-b512` control on
seeds 4–10 with `--start-seed 4 --max-seeds 7 --variants` followed by the chosen
variant names. Use `--resume` to continue an interrupted campaign.

#### Focused comparison for time to success

The focused follow-up to the completed stock runs compares `u2-b4096` with
`u16-b512` at 1,024 environments on seeds 1–3. Each condition processes 8,192
replay samples per vector step after the common critic warmup. The launcher
alternates which condition runs first across seeds. Preview with:

```bash
uv run --no-sync python -u -m tools.run_reacherhard_overnight --wall-time
```

Add `--run` to execute. The TensorBoard and JSON root is
`runs/supersample/reacher-hard-wall-time`. For each condition the launcher
reports how many paired seeds sustain 90% on the curve and end at or above 90%
on the held-out panel, plus the median time to sustained 90% among those seeds.

For a width transfer check, use `--wall-time --envs 2048 --variants` followed by
the selected variant and write to a fresh `--output` directory. The launcher
doubles the updates per vector step and uses the same minibatch size,
preserving the UTD and replay draws per collected transition. A schedule that
is faster on ReacherHard is a candidate for `drl-sys-lab`. Validate it on a
second task before proposing a shared default.

### First SuperSample comparison on ReacherHard

The later [categorical critic pilot](#qualifying-the-categorical-critic-as-the-ordinary-replay-baseline)
provides a faster candidate for baseline qualification. The following
`u8-b512` plan records the earlier proposed schedule.

Validate ordinary replay at 1,024 environments with `u8-b512` on the same
training seeds as the wall-time comparison. Use this schedule for the first
admission comparison if it reliably sustains 90% and offers room to improve
time or success at the transition cap. Keep `u16-b512` as the tuned ordinary
replay reference for wall time. The ordinary and SuperSample arms must share
the same post-warmup update rate and minibatch size.

Start with the [probability estimator](#idea-2-stochastic-admission-from-an-expert-probability).
Freeze a small classifier trained to distinguish successful-reference
transitions from unfiltered online transitions on independent learner
training seeds. Calibrate on disjoint episodes, and admit transitions with
probability `1 - D(x)`, where `D(x)` is the estimated reference-class
probability. Keep [VAE distance scoring](#idea-1-vae-and-mahalanobis-distance)
as a follow-up ablation of the scorer.

Compare three arms at a fixed online replay capacity. Ordinary replay admits
every transition, random admission retains a comparable fraction, and
SuperSample uses the classifier to decide admission. Use a common unfiltered
warmup, fixed DP and successful-reference replay, the same raw transition
budget and optimizer schedule, and matching training seeds and held-out
learner-only episodes. If a smaller replay capacity is part of the treatment,
also retain the stock-capacity ordinary replay result.

Report held-out success and transitions and wall time to sustained 90%,
including the classifier's inference time. Record actual retention and replay
age to interpret the random-admission comparison. Screen with three paired
seeds and confirm promising results on fresh paired seeds before making a
cross-task claim.

#### Extended ordinary-replay baseline

Check the `u8-b512` schedule at 1,024 environments with a **15,872,000**-transition
cap. Keep the 512,000-transition warmup with 4,000 critic updates, then run
120,000 updates with minibatch size 512. This matches the post-warmup update
count of `u16-b512` at its old 8,192,000-transition cap. The longer budget
preserves the task's episode horizon and evaluates the learner at the same
nominal 256,000-transition spacing. It gives slower seeds time to reach
sustained 90% and preserves time to target as the speed measure.

Use seeds 1–3 to check the longer budget before locking the ten-seed baseline.
Preview from the repository root and add `--run` to execute.

```bash
uv run --no-sync python -u -m tools.run_reacherhard_overnight \
  --wall-time --envs 1024 --variants u8-b512 --transitions 15872000 \
  --start-seed 1 --max-seeds 3 --output runs/supersample/reacher-hard-u8-long-pilot
```

If the pilot supports this schedule, use the same command with `--start-seed 4
--max-seeds 10` and `--output runs/supersample/reacher-hard-u8-baseline-10seeds`.
Pair the later admission arms on those ten seeds using the same fixed cap,
learner-only evaluation panels and warmup. Keep seed-level time to sustained 90%,
success at the common cap, and misses at the cap in the comparison.

### FlashSAC-inspired network-width pilot

FlashSAC combines large minibatches and low UTD with increased model capacity,
norm controls and a distributional critic. To test the capacity change in our
DRLR setup, compare a wider network with the recorded `u2-b4096` arm on seed 1.
Keep 1,024 environments, two post-warmup updates per vector step, minibatches
of 4,096, and the same 8,192,000-transition budget and critic warmup. Change
the actor widths from `[256, 256]` to `[512, 512]` and the critic widths from
`[512, 512, 256, 256, 128]` to `[768, 768, 768, 768, 192]`.
[FlashSAC, §§4 and 6](https://arxiv.org/html/2604.04539v2)

```bash
uv run --no-sync python -u -m tools.run_reacherhard_overnight \
  --wall-time --envs 1024 --variants u2-b4096-wide --start-seed 1 --max-seeds 1 \
  --output runs/supersample/reacher-hard-flashsac-width-pilot --run
```

Compare the learner-only curve and held-out endpoint against `u2-b4096` at
the same environment count and seed, and compare time to sustained 90% against
`u16-b512`. This pilot uses the existing DRLR loss, reference replay and
training schedule with wider networks. It tests whether extra capacity can
make the low-update setting competitive before adding admission scoring.

On 2026-12-12, the wider arm on seed 1 peaked at **66/100** on the learner-only
curve and finished at **39/100** held-out in 328.3 seconds. The standard-width
`u2-b4096` arm peaked at **38/100** and finished at **22/100** in 251.6 seconds.
The tuned `u16-b512` arm on the same seed reached sustained 90% in 244.3
seconds and finished at **99/100**. [Wider-arm results](../runs/supersample/reacher-hard-flashsac-width-pilot/sweep_results.json),
[Matched controls](../runs/supersample/reacher-hard-wall-time/sweep_results.json)

The rerun used the same seed 1, resolved learning settings, and reference
replay. It peaked at **53/100** on the learner-only curve and finished at
**19/100** held-out in 329.0 seconds. Both wide runs completed 15,000
post-warmup updates and missed sustained 90%. The rerun logged 82% success
over its last 100 mixed training episodes, with the learner selected about
29% of the time at the last log. The `u16-b512` control sustained 90% on all
three recorded seeds and finished at 99, 100, and 100 out of 100.
[Rerun results](../runs/supersample/reacher-hard-flashsac-width-rerun/sweep_results.json),
[Matched controls](../runs/supersample/reacher-hard-wall-time/sweep_results.json)

#### FlashSAC components outside the width pilot

- The released GPU launchers use 1,024 environments, two updates per vector
  step, 2,048 samples per update, and a 10M-transition replay buffer. The
  pilot uses the same update rate with 4,096 samples per update and a 1M
  online buffer plus separate successful-reference replay. Paper §4.1 and
  the launchers agree on `2/1024` updates per transition. Table 9 lists
  `2/2048`. [Paper §4.1](https://arxiv.org/html/2604.04539v2#S4.SS1),
  [GPU launcher](https://github.com/Holiday-Robot/FlashSAC/blob/main/scripts/run_mujoco_playground.sh#L18-L38)
- The paper's cumulative critic ablation adds inverted residual blocks,
  pre-activation BatchNorm with current and next inputs in the same batch,
  post-RMSNorm, a categorical critic with adaptive reward scaling, and
  weight projection after updates. The wide pilot keeps the DRLR scalar
  squared-error critic with LayerNorm. Reusing the categorical support
  `[-5, 5]` would require scaling ReacherHard's `+100` success reward
  consistently with the learner and reference backups.
  [Paper §4.2](https://arxiv.org/html/2604.04539v2#S4.SS2),
  [Architecture ablation](https://arxiv.org/html/2604.04539v2#S6.SS3)
- FlashSAC's optimizer uses a `3e-4` to `1.5e-4` cosine schedule and updates
  the actor every second critic update. The pilot uses a constant `1e-5`
  actor rate, `3e-4` critic rate, and an actor update at each post-warmup
  critic update. FlashSAC also learns its entropy temperature and repeats
  sampled action noise across steps. The pilot uses a fixed temperature and
  frozen DP assistance. [Agent config](https://github.com/Holiday-Robot/FlashSAC/blob/main/configs/agent/flashSAC.yaml),
  [Exploration ablation](https://arxiv.org/html/2604.04539v2#S6.SS4)
- The paper estimates benchmark wall time from measured interaction and
  separately profiled inference and update costs, and reports a 5–10%
  wall-time reduction from mixed precision. The local timer includes
  learner evaluation. [Paper §4.1](https://arxiv.org/html/2604.04539v2#S4.SS1),
  [Paper §8](https://arxiv.org/html/2604.04539v2#S8),
  [Local timer](../learning/sweeps/drlr_baseline.py)

#### Matched actor-rate and critic pilot

| Arm | Actor rate | Critic |
| --- | ---: | --- |
| `u2-b4096-wide` | 0.00001 | Wide scalar DRLR |
| `u2-b4096-wide-lr1e4` | 0.0001 | Wide scalar DRLR |
| `u2-b4096-flash-critic-lr1e4` | 0.0001 | FlashSAC-style twin categorical |

The paired pilot uses seed 1, the wide actor, 1,024 environments, two
post-warmup updates per vector step, batch size 4,096, and the original
8,192,000-transition cap. Each arm uses the existing DP, successful-reference
replay, warmup and disjoint learner-only evaluation panels. The first pair
isolates the actor-rate change. The second pair measures the critic as a
package, including the network architecture and loss. Use the recorded
`u16-b512` time to sustained 90% as the speed reference.

The categorical critic has two 256-wide residual blocks per twin head, joint
current/next BatchNorm during critic updates, post-RMSNorm, and weight
projection after optimizer steps. It projects the Bellman distribution to 101
bins over the DRLR return bounds `[-15, 100]`. The fixed grid keeps the `+100`
terminal success reward and entropy bonus in the original task units. DRLR
scores candidate and reference actions with the target critics' expected
values and running BatchNorm statistics. The experiment retains the DRLR
actor, target update rate, optimizer cadence and action exploration. Loss
curves use squared error for the scalar critic and cross-entropy for the
categorical critic. Evaluate both with the learner-only success curves and
the held-out endpoint. [FlashSAC critic](https://arxiv.org/html/2604.04539v2#S4.SS2)

```bash
.venv/bin/python -u -m tools.run_reacherhard_overnight \
  --wall-time --envs 1024 --start-seed 1 --max-seeds 1 \
  --variants u2-b4096-wide u2-b4096-wide-lr1e4 u2-b4096-flash-critic-lr1e4 \
  --output runs/supersample/reacher-hard-flashsac-critic-pilot --run

.venv/bin/tensorboard \
  --logdir runs/supersample/reacher-hard-flashsac-critic-pilot
```

On 2026-12-13, all three arms completed seed 1. The archived `u16-b512`
result on the same seed provides the speed reference. All four runs used
the same DP and reference replay, 4,000 critic warmup updates, evaluation
panels, and transition cap.

| Arm | Peak curve (of 100) | Held-out endpoint (of 100) | Transitions to sustained 90% | Seconds to sustained 90% | Seconds at cap | Promotion (of 100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide scalar, `1e-5` | 67 | 12 | — | — | 327.8 | — |
| Wide scalar, `1e-4` | 100 | 35 | 4,915,200 | 210.6 | 329.3 | — |
| FlashSAC-style critic, `1e-4` | 100 | 99 | 3,604,480 | 156.3 | 305.1 | 100 |
| `u16-b512` speed reference | 100 | 99 | 4,128,768 | 244.3 | 466.8 | 100 |

The higher actor rate reached four consecutive learner-only checkpoints at
or above 90%, then the scalar arm fell to 35/100 at the held-out endpoint.
The categorical arm reached 98/100 and 99/100 at consecutive checkpoints and
had one subsequent dip below 90% before finishing at 99/100 held-out and
100/100 on the separate promotion panel. It reached sustained 90% in 36%
less time than `u16-b512` on seed 1, with 10,040 total gradient updates at the
milestone versus 60,512. The tested critic change combines architecture,
normalization and the categorical loss. The low-rate categorical arm and
additional training seeds remain open comparisons.
[Matched pilot results](../runs/supersample/reacher-hard-flashsac-critic-pilot/sweep_results.json),
[Speed reference results](../runs/supersample/reacher-hard-wall-time/sweep_results.json)

#### Qualifying the categorical critic as the ordinary-replay baseline

The categorical pilot is a candidate for the SuperSample control. Compare it
with `u16-b512` on fresh paired seeds 2 and 3, at 1,024 environments and the
same 8,192,000 raw-transition cap. The launcher alternates arm order between
seeds. Qualify the categorical schedule if both runs record two consecutive
learner-only curve checkpoints at or above 90%, finish at or above 90% on the
held-out panel, and the paired wall times favor it. Keep the existing separate
promotion gate. [Pilot results](../runs/supersample/reacher-hard-flashsac-critic-pilot/sweep_results.json)

```bash
.venv/bin/python -u -m tools.run_reacherhard_overnight \
  --wall-time --envs 1024 --transitions 8192000 --start-seed 2 --max-seeds 2 \
  --variants u16-b512 u2-b4096-flash-critic-lr1e4 \
  --output runs/supersample/reacher-hard-supersample-baseline-check --run

.venv/bin/tensorboard \
  --logdir runs/supersample/reacher-hard-supersample-baseline-check
```

The completed qualification runs gave the following results.

| Seed | Arm | Seconds to sustained 90% | Held-out successes | Promotion |
| ---: | --- | ---: | ---: | --- |
| 2 | `u16-b512` | 229.3 | 99/100 | 100/100 |
| 2 | Categorical critic | 199.9 | 98/100 | 99/100 |
| 3 | `u16-b512` | 212.7 | 99/100 | 100/100 |
| 3 | Categorical critic | 216.2 | 92/100 | Progress screen 93/100 |

Both categorical runs reached sustained 90%. The scalar control passed both
promotion gates and reached sustained 90% sooner on seed 3. Use `u16-b512`
as the ordinary-replay baseline for SuperSample. The categorical schedule
remains a research comparison for a lower update rate.
[Qualification results](../runs/supersample/reacher-hard-supersample-baseline-check/sweep_results.json)

Collect the `u16-b512` baseline on ten fresh training seeds, 4–13, with
1,024 environments and the 8,192,000 raw-transition cap. The launcher defaults
to dry-run when `--run` is omitted.

```bash
.venv/bin/python -u -m tools.run_reacherhard_overnight \
  --wall-time --envs 1024 --transitions 8192000 --start-seed 4 --max-seeds 10 \
  --variants u16-b512 --output runs/supersample/reacher-hard-u16-baseline-10seeds --run

.venv/bin/tensorboard --logdir runs/supersample/reacher-hard-u16-baseline-10seeds
```

Use the same ten seeds for the subsequent admission arms. Use the
same critic, actor rate, environment count, warmup, online capacity, fixed DP
and reference replay, minibatch, and update rate in the ordinary and
SuperSample arms. Both budgets and update rates count raw collected
transitions. The admission policy is the treatment. A random-admission arm
with comparable retention measures the effect of scoring relative to thinning
replay. Count scoring in elapsed training time and record retention separately.
Report time and raw transitions to sustained 90%, held-out success at the
shared cap, and misses. If both arms approach the endpoint ceiling, time and
transitions to target remain the differentiating measurements.

#### Completed 10-seed ordinary-replay baseline

On 2026-12-13, `u16-b512` completed all ten seeds at 1,024 environments and
the 8,192,000-transition cap. All ten reached sustained 90% learner-only
success. Median time to the threshold was **221.0 seconds** (198.1–273.9),
with a median of **3,735,552 raw transitions**. Held-out endpoints ranged
from **97/100 to 100/100**, with a median of **99/100**. Seven seeds passed
the separate promotion gate. Seed 4 scored 93/100 on the progress screen.
Seeds 6 and 13 reached promotion and scored 98/100 and 99/100 respectively.
[Ten-seed results](../runs/supersample/reacher-hard-u16-baseline-10seeds/sweep_results.json)

The first normalizing-flow admission check will use three paired ReacherHard
seeds at the existing online replay capacity. Compare time and transitions
to sustained 90%, held-out success, and promotion. After this parity check,
repeat at a smaller shared online capacity with the same reference replay.
Include random admission at comparable retention to measure the value of the
flow scores under a tighter online replay budget.

#### Normalizing-flow parity pilot

Fit an affine-coupling flow on the archived successful DP trajectories. The
fitting, calibration, and test sets use disjoint whole episodes. Features are
the normalized observable state, the normalized command actually executed,
and the change in normalized observable state through the transition. A frozen
scorer ranks negative log likelihood against the calibration set. If `k` of
`m` calibration scores are strictly lower, admit with probability
`(k + 1) / (m + 1)`. This is a relative novelty rank among reference examples.
The artifact binds the scorer and feature scaling to the archived DP replay
and reports the mean admission probability on the untouched test episodes.

The paired pilot runs both `u16-b512` and `u16-b512-flow` on seeds 4–6. Both
use 1,024 environments, 512-sized minibatches, 16 updates per vector step
after warmup, a 1M-slot online ring, and the 8.192M raw-transition cap. The
first 512,000 transitions enter both rings unfiltered and retain the same
4,000 critic updates. Flow inference counts toward training wall time. The
offline fitting time is reported separately. The `SuperSample / ...` scalars
record post-warmup retention overall and for successful transitions.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -u -m tools.fit_supersample_flow \
  --output runs/supersample/reacher-hard-flow-v1.npz --run

.venv/bin/python -u -m tools.run_reacherhard_overnight \
  --supersample-flow runs/supersample/reacher-hard-flow-v1.npz \
  --output runs/supersample/reacher-hard-supersample-flow-pilot --run

.venv/bin/tensorboard \
  --logdir runs/supersample/reacher-hard-supersample-flow-pilot
```

Omit `--run` to preview either command. Use the same artifact when resuming
the sweep. Read `Sweep evaluation / Success rate` for learner-only success
and inspect the separate promotion panel. The first comparison checks
whether the flow preserves the strong ordinary-replay baseline before testing
selective admission under a tighter memory budget.

#### Frozen scorer check

Scored the sweep's exact flow artifact on CPU using 2,757 transitions from
14 held-out successful DP episodes. Each synthetic perturbation used those
same transitions. Higher negative log likelihood (NLL) means lower density
in the flow's standardized feature space. Admission probabilities come
from the production scorer.

| Input | Median NLL | Median admission probability | Admission probability ≥95% |
| --- | ---: | ---: | ---: |
| Held-out expert | −11.07 | 51.5% | 1.6% |
| Command `[3, -3]` | 1,017.75 | 100% | 100% |
| Tip-to-target offset shifted by 1 m | 1,104.83 | 100% | 98.8% |
| Added 20 cm displacement in one control step | 2,159.25 | 100% | 100% |
| Impossible shoulder encoding `cos = sin = 0` | 17.98 | 81.1% | 10.0% |
| Next observation from an unrelated episode | 95,914.64 | 100% | 100% |
| Uniform commands within `[-1, 1]` | 3,631.90 | 100% | 91.8% |
| Sign-reversed expert commands | 188.81 | 98.0% | 64.3% |

The impossible shoulder encoding raised NLL on 95% of the paired examples
and gave weaker separation than the large perturbations. The 14 held-out
success terminal transitions averaged **38.4%** admission probability.
Check live successful-transition retention once the flow arm starts.

#### Completed flow parity pilot

All three pairs completed the 8.192M-transition budget on 2026-12-13.

| Seed | Admission | Transitions to sustained 90% | Seconds to sustained 90% | Held-out successes | Promotion |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Ordinary | 4,128,768 | 244.3 | 100/100 | 100/100 |
| 4 | Flow | 3,080,192 | 196.7 | 96/100 | 97/100 |
| 5 | Ordinary | 4,653,056 | 274.6 | 96/100 | 99/100 |
| 5 | Flow | 4,653,056 | 282.1 | 100/100 | 100/100 |
| 6 | Ordinary | 3,604,480 | 215.6 | 99/100 | 100/100 |
| 6 | Flow | 3,604,480 | 225.3 | 98/100 | 97/100 |

All six learners reached sustained 90%. Flow reached the target 47.6 seconds
sooner on seed 4 and 7.5 and 9.7 seconds later on seeds 5 and 6. The latter
two pairs reached the target at the same transition counts. Promotion passed
on two ordinary runs and one flow run. Flow retained 88.3–90.0% of online
transitions overall and 86.0–88.1% of successful terminal transitions after
warmup. The control remains `u16-b512`. [Paired results](../runs/supersample/reacher-hard-supersample-flow-pilot/sweep_results.json)

The next comparison should start with 250,000 online replay slots per arm,
one quarter of the pilot capacity. Compare ordinary FIFO, random admission
at the flow's observed retention rate for that capacity, and the same frozen
flow. Match training seeds, the 8.192M raw-transition cap, the unfiltered
warmup, fixed DP replay, and the optimization schedule. Use the existing
1M-slot results as the full-capacity reference. Record held-out success and
promotion alongside time and transitions to sustained 90%.

#### 250,000-slot replay sweep

Run the three admission policies on each of seeds 4–6. After the shared
unfiltered warmup, the random arm admits each transition with a constant
probability equal to the completed flow arm's observed retention on that seed.
This matches retention over the post-warmup budget in expectation. FIFO and
flow alternate order across seeds, and the random arm follows its flow-arm
measurement. If a flow arm fails to produce a result, resume the sweep to
retry that arm and then obtain its random control.

```bash
.venv/bin/python -u -m tools.run_reacherhard_overnight \
  --supersample-stress runs/supersample/reacher-hard-flow-v1.npz \
  --output runs/supersample/reacher-hard-supersample-250k --run

.venv/bin/tensorboard \
  --logdir runs/supersample/reacher-hard-supersample-250k
```

Omit `--run` to preview all nine arms. Add `--resume` to the launch command
to continue the same output directory. Both selective arms write
`SuperSample / Retained transition fraction`, and the random arm's configured
probability is recorded with its realized retention in `sweep_results.json`.

At eight of nine completed arms, held-out success was 99–100/100. FIFO
passed all three promotion panels. Flow passed two of three, and random
passed the first two. Flow reached sustained 90% 17.2 seconds later than
its random control on seed 4 and 0.8 seconds later on seed 5. Their realized
retention fractions differed by at most 0.014 percentage points in the
first two pairs. The final random arm passed promotion on seed 6 and
reached sustained 90% 1.3 seconds earlier than flow. Both finished with
100/100 held-out successes. [Sweep results](../runs/supersample/reacher-hard-supersample-250k/sweep_results.json)

Scoring 20,000 transitions sampled from each final FIFO replay ring on CPU
gave mean admission probabilities of 94.9–95.1%. About 55% of transitions
had probabilities of at least 95%. Flow retained 89.2–89.5% of the total
online stream in the sweep. The current rank-to-probability rule leaves
most online transitions in replay, especially late in learning. A follow-up
can test the flow ranking under a fixed lower admission budget shared by the
flow and random controls at the same capacity.

#### Wall-clock sweep at 2,048 environments

Test whether the frozen SuperSample flow helps ReacherHard reach sustained
90% learner-only success sooner at a larger environment count. Run all five
arms on seeds 4–6. The 1,024-env FIFO arm repeats the optimizer schedule used
by the strong baseline. At 2,048 envs, compare the flow against FIFO at each
update rate and compare the fastest reliable flow arm with the fastest
reliable FIFO arm across both widths.

| Environments | Updates per vector step after warmup | Updates per new transition | Online replay admission |
|---|---:|---:|---|
| 1,024 | 16 | 1/64 | FIFO |
| 2,048 | 32 | 1/64 | FIFO |
| 2,048 | 32 | 1/64 | Frozen flow |
| 2,048 | 16 | 1/128 | FIFO |
| 2,048 | 16 | 1/128 | Frozen flow |

Every arm uses batch 512, 250,000 online replay slots, the archived DP and
successful reference replay, 512,000 unfiltered warmup transitions with 4,000
critic-only updates, and an 8,192,000 raw-transition cap. The 32 learner-only
checks use the same raw-transition checkpoints across widths. The schedule
rounds intermediate checks up to a shared 131,072-transition boundary and
keeps the fixed endpoint. Seed 5 reverses the order used by seeds 4 and 6.

```bash
.venv/bin/python -u -m tools.run_reacherhard_overnight \
  --supersample-wall-time runs/supersample/reacher-hard-flow-v1.npz \
  --output runs/supersample/reacher-hard-supersample-wall-time --run

.venv/bin/tensorboard \
  --logdir runs/supersample/reacher-hard-supersample-wall-time
```

In `sweep_results.json`, use `wall_seconds_to_sustained_success` for the
second consecutive intermediate score of at least 90%. It includes on-run
flow inference, compilation, and evaluation. The flow is already fitted.
Report how many seeds reached that mark and finished at or above 90%, the
paired timings, held-out success, and promotion outcomes. TensorBoard shows
the learner-only curve under `Sweep evaluation / Success rate`.

All 15 runs completed on 2026-12-13. The time column includes only seeds that
reached sustained 90% on the curve and finished at or above 90% on the held-out
panel.

| Environments | Updates per vector step | Admission | Seeds meeting both 90% criteria | Median time | Held-out successes | Promoted |
|---|---:|---|---:|---:|---:|---:|
| 1,024 | 16 | FIFO | 3/3 | 213.0 s | 99–100/100 | 2/3 |
| 2,048 | 32 | FIFO | 3/3 | 234.1 s | 97–100/100 | 2/3 |
| 2,048 | 32 | Flow | 3/3 | 227.3 s | 98–100/100 | 1/3 |
| 2,048 | 16 | FIFO | 2/3 | 232.9 s | 88–96/100 | 0/3 |
| 2,048 | 16 | Flow | 2/3 | 237.9 s | 95–98/100 | 0/3 |

At 32 updates, flow was 10.5 seconds slower on seed 4 and 7.0 and 4.1 seconds
faster on seeds 5 and 6 than FIFO at the same width. Its median was 14.3
seconds slower than the 1,024-env FIFO benchmark. At 16 updates, flow improved
held-out success on two seeds and missed the sustained curve criterion on one.
The 16-update flow retained 83.2–83.9% of post-warmup transitions, and the
32-update flow retained 90.0–90.7%.
[Sweep results](../runs/supersample/reacher-hard-supersample-wall-time/sweep_results.json)

The primary SuperSample comparison is ordinary DRLR with full-admission
FIFO against DRLR with flow-filtered replay. Use the same 2,048 environments,
16 post-warmup updates per vector step, batch size 512, and 250,000 replay
slots in both arms. FIFO inserts every new transition and evicts old
transitions when capacity is reached. The flow arm uses the same ring and
selects which transitions to insert after the common unfiltered warmup.

The completed sweep tested this pair with the original admission rule.
For a stronger-selectivity follow-up, use the same frozen flow to select
1,024 of 2,048 new transitions per step, and compare paired seeds against
full-admission FIFO. Compare time and raw transitions to sustained 90%,
held-out success, and promotion. Use the 1,024-env FIFO run as the overall
wall-clock benchmark. If selective admission improves convergence, a
rate-matched random arm can test how much of the gain comes from the flow's
ranking.

#### FIFO throughput and memory profile

Run seed 4 at 1,024 environments with 16 post-warmup updates and at 2,048
environments with 32 and 16 updates. Use the same batch size of 512, 250,000
FIFO slots, archived DP, successful reference replay, and 512,000-transition
unfiltered warmup. Each arm times fused training from transition 1,048,576 to
2,097,152, with compilation and a disjoint learner-only endpoint evaluation
recorded separately.

```bash
.venv/bin/python -u -m tools.run_reacherhard_profile --run
.venv/bin/tensorboard --logdir runs/supersample/reacher-hard-fifo-profile
```

Omit `--run` to preview the three jobs. Read `profile_results.json` for
steady-state throughput, peak live device memory when reported by JAX, and
rollout and optimizer probe timings. The probes start from the final training
state and run in isolation, each at the workload for 131,072 raw transitions
under its own arm's schedule. Their timings estimate component costs and
need not add up to the fused runtime. The short endpoint evaluation measures
learner-only success for context at the profiling cutoff.

All three seed-4 arms completed on an RTX 4090 on 2026-12-13. Each fused
measurement covers 1,048,576 raw transitions. The rollout and optimizer
probes each correspond to 131,072 raw transitions at the arm's update rate.

| Environments | Updates per step | Fused window | Rollout probe | Optimizer probe | Peak live device memory | Held-out successes at cutoff |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 | 16 | 51.76 s | 0.450 s | 5.911 s | 405 MiB | 43/100 |
| 2,048 | 32 | 51.01 s | 0.268 s | 5.991 s | 698 MiB | 52/100 |
| 2,048 | 16 | 26.69 s | 0.270 s | 2.996 s | 698 MiB | 11/100 |

At matched UTD, doubling the width sped up the rollout probe by 1.68×.
The optimizer probes each performed 2,048 updates in about six seconds,
and fused throughput increased by 1.5%. Halving the updates at 2,048
environments improved fused throughput by 1.91×. At the short cutoff,
held-out success fell from 52/100 to 11/100. Online and successful reference
replay held 26.0 MB and 2.2 MB of raw arrays, respectively.
[Profile results](../runs/supersample/reacher-hard-fifo-profile/profile_results.json)

The next convergence comparison should keep both replay sizes fixed and run
full-admission FIFO versus stronger flow selection at 2,048 environments
with 16 updates and batch size 512. Test whether selecting half of the new
transitions after warmup closes the learning gap enough to beat the 213-second
1,024-env FIFO benchmark. Use paired seeds, sustained 90%, held-out success,
and promotion as in the main wall-clock sweep.

#### Half-admission flow convergence sweep

Run full-admission FIFO and flow-filtered replay on seeds 4–6 at 2,048
environments, 16 updates per vector step after warmup, and batch size 512.
Use the shared archived DP and successful reference replay, 250,000 online
slots, and 512,000 unfiltered warmup transitions with 4,000 critic updates.
Each arm has an 8,192,000 raw-transition cap and the same learner-only
evaluation checkpoints as the 2,048-env wall-clock sweep.

The flow uses the frozen calibrated novelty ranks as weights for sampling
1,024 transitions without replacement from each post-warmup vector step.
Zero-weight transitions are ineligible. A completed flow arm must account
for 3,840,000 admissions from 7,680,000 post-warmup transitions.

```bash
.venv/bin/python -u -m tools.run_reacherhard_overnight \
  --supersample-half-flow runs/supersample/reacher-hard-flow-v1.npz --run

.venv/bin/tensorboard \
  --logdir runs/supersample/reacher-hard-supersample-half-flow
```

In `sweep_results.json`, compare paired wall-clock seconds and raw
transitions to sustained 90% learner-only success. Wall-clock time includes
filter scoring and selection. Check held-out success and promotion at the
common cap. A practical speed win beats both the paired 2,048-env FIFO arm
and the 213-second median of the 1,024-env FIFO benchmark while preserving
learner-only quality.

All six arms completed. Every arm reached 90% on two consecutive curve
checks. The flow seed 4 arm later finished at 87/100 on the held-out panel.

| Seed | 2,048-env FIFO time to 90% | Half-flow time to 90% | Flow minus FIFO | Held-out FIFO / flow | Promotion FIFO / flow |
|---|---:|---:|---:|---:|---|
| 4 | 212.1 s | 239.3 s | +27.2 s | 93/100 / 87/100 | Missed / missed |
| 5 | 250.4 s | 256.0 s | +5.6 s | 99/100 / 98/100 | Missed / missed |
| 6 | 254.2 s | 214.7 s | −39.5 s | 93/100 / 99/100 | Missed / passed |

Flow admitted exactly 50% of all post-warmup transitions in every run and
45.5–45.9% of successful terminal transitions. On seed 6 it took 1.57M fewer
transitions to reach sustained 90% than its 2,048-env FIFO control. The
median paired time difference was 5.6 seconds in favor of FIFO. Flow took
5.3–14.5 seconds longer to complete the fixed transition cap and missed the
paired 1,024-env FIFO time on all three seeds. Keep 1,024-env FIFO with 16
updates as the speed benchmark. The next speed investigation should time
the work inside a DRLR optimizer update, including frozen DP target-action
inference and the critic and actor updates, at that benchmark schedule.
[Sweep results](../runs/supersample/reacher-hard-supersample-half-flow/sweep_results.json)

#### Expert-similarity admission follow-up

Test whether online replay learns faster when it preferentially admits
transitions that resemble successful expert transitions. Reuse the frozen flow
and reverse its ranking so lower negative log likelihood gives a higher chance
of admission. If `k` of `m` calibration scores are strictly lower, use the
weight `(m - k + 1) / (m + 1)` for finite scores and zero for nonfinite scores.
The smoothing gives every finite transition a chance to enter replay.

Compare expert-similarity weighting, the original novelty weighting, and uniform
random admission on the same ReacherHard seeds. Keep the 250,000-slot online
ring, unfiltered warmup, fixed successful-reference replay, and training schedule.
In each arm, sample 1,024 of 2,048 online transitions without replacement per
post-warmup vector step. Measure wall time and transitions to sustained 90%
learner-only success, independent promotion, and the retention of successful
terminal transitions.

#### Fused optimizer profile at 1,024 environments

Profile seed 4 at the 1,024-env FIFO benchmark with 16 post-warmup updates,
batch size 512, and 250,000 replay slots. The worker uses the archived DP and
successful reference replay. It trains to 1,048,576 raw transitions, times
one warmed 64-step fused chunk without tracing, then captures a device trace
of that same chunk from the same input state. Compilation and the disjoint
learner-only evaluation have separate timings.

```bash
.venv/bin/python -u -m tools.run_reacherhard_profile --optimizer --run
.venv/bin/tensorboard --logdir runs/supersample/reacher-hard-optimizer-profile
```

Omit `--run` to preview the worker. The output's `profile_results.json`
records the untraced time for 65,536 transitions and 1,024 updates. Its
`optimizer_trace` entry points to the trace and the compiled HLO inside the
worker directory. In the GPU profile, look for replay sampling, target DP
inference, target-critic scoring, the selected-action rescore, and the critic
and actor updates. Open the saved `perfetto_trace.json.gz` in Perfetto, or
use XProf's GPU Kernel Stats if the plugin is installed. Use the untraced
measurement when comparing overall throughput.
[JAX profiling guide](https://docs.jax.dev/en/latest/201/profiling.html)

The RTX 4090 run completed on seed 4. The untraced chunk took 3.23 seconds
for 65,536 transitions and 1,024 optimizer updates. Summing captured GPU
kernel and copy durations gave roughly 1.14 seconds of device activity.
Direct trace labels and unambiguous matches to optimized HLO attributed
about 623 ms to frozen DP target inference, 233 ms to critic updates
excluding the selected-action rescore, 45 ms to actor updates, and 9 ms
to the rescore. About 88 ms had no unambiguous label. The captured device
activity is a partial breakdown of the traced run. Use the untraced chunk
for elapsed time. [Profile results](../runs/supersample/reacher-hard-optimizer-profile/profile_results.json)

#### Target DP mixed-precision benchmark

Use the 1,024-env FIFO schedule with batch size 512, 16 updates per vector
step after warmup, and 250,000 replay slots. Train seed 4 in FP32 to
1,048,576 raw transitions. From that same state and RNG, time four paired
64-step chunks, alternating which precision runs first. Compile and warm
both chunks before timing.

The BF16 arm changes the dense and convolution layers inside the frozen
DP used for critic targets. It uses the same archived weights and casts
layer outputs back to FP32. Diffusion sampling, rollout DP, and critic
and actor computations use FP32. The diagnostic compares 4,096 sampled
replay transitions using the same learner actions and diffusion noise to
measure normalized DP action error and the fraction of target-critic
choices that flip.

```bash
.venv/bin/python -u -m tools.run_reacherhard_profile --target-precision --run
.venv/bin/tensorboard --logdir runs/supersample/reacher-hard-target-precision
```

In `profile_results.json`, use the `target_precision` entry for the raw
paired timings, median speedup, action errors, and choice flips. If the
timings consistently favor BF16, qualify the change on three paired
convergence seeds using wall-clock time to sustained 90%, held-out
success, and promotion. The 213-second FIFO median is the current
ReacherHard speed reference.

The seed-4 benchmark completed on the RTX 4090. BF16 was faster in all
four pairs, saving 0.114–0.125 seconds per 64-step chunk. Median time
fell from 3.281 to 3.163 seconds, a 3.58% reduction, with throughput
rising from 19,975 to 20,717 transitions per second. Normalized DP action
RMSE was 0.00251, with a 95th-percentile absolute error of 0.00555 and a
maximum of 0.02088. All compared actions were finite. The critic selected
a different target action source on 33 of 4,096 sampled transitions
(0.81%). Both sets of measurements come from one early warmed state.
This qualifies BF16 for the paired convergence sweep, with FP32 warmup
and FP32 rollout DP in both arms. Measure end-to-end time and the existing
held-out and promotion outcomes.
[Benchmark results](../runs/supersample/reacher-hard-target-precision/profile_results.json)

#### Automated target-precision convergence campaign

Launch one process for the FP32-versus-BF16 convergence comparison. Both
arms use 1,024 environments, 16 post-warmup updates per vector step, batch
size 512, 250,000 FIFO slots, the archived DP and successful reference
replay, 512,000 FP32 warmup transitions, and the 8,192,000 raw-transition
cap. BF16 applies only to the frozen target DP after warmup. The launcher
alternates arm order between seeds.

The campaign starts with seeds 4–6. It launches the fresh confirmation
pairs on seeds 7–13 only if both arms reach sustained 90% and finish at
or above 90% held-out on every qualification seed, BF16 is faster on a
strict majority of pairs, and BF16 has at least as many promotion passes
as FP32. Apply the same rule to the seven confirmation pairs for the final
decision. A worker execution failure gets one retry, then the campaign
saves its state for resume if the worker still fails.

```bash
nohup .venv/bin/python -u -m tools.run_reacherhard_precision_campaign --run \
  > runs/supersample/reacher-hard-precision-campaign.log 2>&1 &

.venv/bin/tensorboard --logdir runs/supersample/reacher-hard-precision-campaign
```

Omit `--run` to preview both stages. Add `--resume` to the launch command
after an interruption to reuse the saved plan and completed arms. The
launcher saves `sweep_results.json` as workers finish and uses
`campaign_report.json` for the decision, paired times, held-out success,
and promotion results. Use the paired FP32 arm as the speed control.

Qualification completed successfully for seeds 4–6 and automatically started
confirmation. Both arms passed all three promotion panels. Time to sustained
90% fell from a median of 228.3 seconds in FP32 to 196.9 seconds in BF16.
The median of the paired savings was 30.5 seconds.

The first confirmation pair, seed 7, also favored BF16 at 224.5 versus
256.0 seconds, and both arms passed promotion. Across the four completed
pairs, BF16 reached the threshold 524,288–786,432 raw transitions sooner
on three seeds and at the same transition count on seed 6. None of those
eight runs dropped below 90% on a later curve evaluation. At the BF16
threshold transition count, BF16 saved a median of 2.5 seconds versus
FP32. Over the full transition cap it saved a median of 6.3 seconds. The
larger early gains therefore mostly reflect earlier learner success in
these pairs. Confirmation remains in progress.
[Campaign results](../runs/supersample/reacher-hard-precision-campaign/sweep_results.json)

## First DLO comparison

The prepared DLO sweep compares full-admission FIFO with the frozen
expert-similarity flow at 50% post-warmup admission on seeds 6 and 7. Both arms
use the categorical twin critic from the completed pilot, 256 nominal
environments, 100M raw-transition caps, and the independent 95% gate on 512
learner-only episodes. [DLO sweep protocol](../docs/dlo-env-sweep.md#expert-similarity-replay-admission-sweep)

### Earlier design notes

- Start at DR0 with the same successful DP rollouts supplying the fixed
  reference replay and the expert examples for the scorer. This directly tests
  overlap with the data the critic sees. The original demonstration dataset is
  another scoring source if it differs from those DP rollouts. Split scorer
  fit, calibration and testing by episode or reset seed, disjoint from learner
  evaluation. For later domains, decide explicitly whether to score against
  the carried reference replay or a domain-matched source. Those choices can
  treat domain changes differently.
- Score the same contract-aligned transition features in both proposals.
  Start with normalized observations, the normalized command actually
  executed, and continuous observation changes where meaningful. Use
  post-step, pre-reset data for the successor. Compare score distributions
  by task phase, action source, and terminal outcome. Track whether the
  sampler discards rare successes or fills the ring with repeated failures.
  Inspect these scores and the cost of batched inference on recorded rollouts
  before using them to decide what enters replay.
- At 1,024 environments, compare ordinary replay, a smaller ring with all
  online transitions admitted, a smaller ring with random admission at a
  comparable retention rate, and the two proposed selectors at the same
  small capacity. Applying both hard and stochastic admission to the same
  Mahalanobis score can isolate the effect of the admission rule. Use a common
  warmup admission policy during the first comparison. A small random admission
  floor and a shared rule for retaining finite success transitions are candidate
  safeguards to evaluate if useful coverage drops. The lab currently uses
  `rl.memory_size` for both the online ring and the carry-forward reference cap.
  Vary online capacity independently in this experiment.
- Match training seeds, DP initialization, reference data and minibatch
  fraction, raw transition budget, realized update counts, and learner-only
  evaluation across admission arms. Separately compare the high-width replay
  baseline at its stock cadence and at the 128-environment update-to-transition
  ratio, including critic-only warmup. Keep DP bootstrap, accepted-parent
  recursion and disjoint learner-only promotion gates for later stages.
- Report gate pass rate and learner-only success curves across seeds, plus
  transitions and wall time to acceptance. Log raw versus admitted transition
  counts, replay age, score distributions, expert overlap, and coverage within
  online replay. Log completed training outcomes, critic disagreement, and
  learner selection separately from evaluation. OOD admissions can shift
  critic training toward repeated unfamiliar states, so check both learning
  stability and diversity among the retained samples.

## Run log

### PointMass pilot, seed 0

On 2026-12-12 the ordinary-replay matched-warmup pilot used 512,000 warmup
transitions and 8,192,000 training transitions per arm. Both arms scored
100/100 at the held-out endpoint and passed promotion. The 128-env arm first
scored 100/100 at 2,048,000 transitions, and the 1,024-env arm first scored
100/100 at 4,128,768. [PointMass results](../runs/supersample/pointmass-matched-warmup/sweep_results.json)

### ReacherHard pilot, seed 0

On 2026-12-12 both ordinary-replay arms completed 8,192,000 transitions with
512,000 warmup transitions. The 128-env arm scored 100/100 at the held-out
endpoint and 99/100 on the separate promotion panel, which required 100/100.
The 1,024-env arm scored 8/100 at the endpoint and peaked at 38/100 on the
curve. [128-env pilot](../runs/supersample/reacher-hard-pilot/width-128/sweep_results.json),
[1,024-env pilot](../runs/supersample/reacher-hard-pilot/width-1024/sweep_results.json)

### ReacherHard stock baseline, seed 1

On 2026-12-12 the first five-width block completed **5 of the planned 50
arms**. The project moved to the wall-time comparison with seeds 2–10 of the
stock sweep deferred. The arms reused the same archived DP and
successful bootstrap replay, with ordinary online replay, minibatches of
512, a 512,000-transition critic warmup, and a cap of 8,192,000 training
transitions. The stock schedule performs one update per vector step during
warmup and two afterward. [Seed 1 run directory](../runs/supersample/reacher-hard-baseline-10seeds/seed-01)

| Envs | Held-out endpoint (of 100) | Peak curve (of 100) | Transitions to sustained 90% | Seconds to sustained 90% | Seconds at cap | Updates | Promotion (of 100) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 97 | 100 | 3,072,000 | 421.7 | 1,125.3 | 248,000 | 99 |
| 128 | 100 | 100 | 5,636,096 | 434.3 | 619.3 | 124,000 | 100 |
| 256 | 48 | 69 | — | — | 355.3 | 62,000 | — |
| 512 | 23 | 53 | — | — | 219.0 | 31,000 | — |
| 1,024 | 15 | 31 | — | — | 151.0 | 15,500 | — |

Sustained 90% uses two consecutive learner-only curve points at or above 90%.
The time to that point is measured from the first TensorBoard event timestamp.
The reported wall time at the cap includes training and evaluations. A dash
marks an unreached milestone or an untriggered promotion panel. Promotion is
learner-only on its own episode seeds and requires 100/100 at this stage.

### ReacherHard wall-time comparison, first pair

On 2026-12-12, seed 1 completed both arms at 1,024 environments. Both used the
same 4,000-update critic warmup, DP, replay, transition budget and evaluation
panels. After warmup, each arm drew eight replay samples per new transition.
[Wall-time sweep plan](../runs/supersample/reacher-hard-wall-time/sweep_plan.json),
[Wall-time results](../runs/supersample/reacher-hard-wall-time/sweep_results.json)

| Variant | Post-warmup updates | Peak curve (of 100) | Held-out endpoint (of 100) | Transitions to sustained 90% | Seconds to sustained 90% | Seconds at cap | Promotion (of 100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u16-b512` | 120,000 | 100 | 99 | 4,128,768 | 244.3 | 466.8 | 100 |
| `u2-b4096` | 15,000 | 38 | 22 | — | — | 251.6 | — |

The 16-update arm reached sustained 90% about 190 seconds sooner than the
stock 128-env arm on seed 1. At the final training log, learner selection
was 82.8% with `u16-b512` and 32.8% with `u2-b4096`. The `u2-b4096` arm still
logged 96% success over the last 100 mixed training episodes, alongside
22% on its learner-only endpoint. The `u16-b512` arm on seed 2 also passed
promotion. It reached sustained 90% at 3,604,480 transitions in 212.2 seconds
and scored 100/100 at the held-out endpoint. On that same seed, `u2-b4096`
peaked at 40/100 and scored 26/100 at the held-out endpoint. It reached the
transition cap in 248.5 seconds. On seed 3, `u2-b4096` peaked at 53/100,
scored 22/100 at the held-out endpoint, and reached the cap in 249.2 seconds.
The `u16-b512` arm on seed 3 reached sustained 90% at 3,866,624 transitions
in 227.5 seconds, scored 100/100 at the held-out endpoint, and passed promotion.

### Prepared follow-ups

- [Matched optimizer updates](#reacherhard-follow-up-with-matched-optimizer-updates),
  1,024 environments with the 128-env update rate, seeds 1–10.
- [Minibatch and update-rate ablation](#reacherhard-ablation-of-minibatch-size-and-update-rate),
  five conditions at 1,024 environments on seeds 1–3, with seeds 4–10 reserved
  for confirmation. Rank reliable schedules by wall time to sustained
  success before a wider transfer check. Research training is pending.

## Findings

- The [experiment notes](../docs/super_sample/notes.md) record the completed
  precision campaign and the latest nominal DLO critic, replay, and actor results.
- PointMass reached the final success ceiling at both tested widths.
  ReacherHard showed endpoint headroom at 1,024 in the pilot and first stock
  baseline seed. [PointMass pilot](#pointmass-pilot-seed-0), [ReacherHard pilot](#reacherhard-pilot-seed-0)
- In the first complete ReacherHard seed, 64 and 128 were the only widths to
  sustain 90%. The 64-env arm used about 45% fewer transitions to reach it, and
  the two arms reached it within about 13 seconds of one another. The larger
  widths reached the cap sooner and received fewer updates per transition.
  [Stock baseline](#reacherhard-stock-baseline-seed-1)
