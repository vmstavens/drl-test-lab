# Nominal DLO insertion DRLR environment-count sweep

The sweep uses the native `dlo-insertion-lab` recursive phase-one launcher and
its canonical base-frame force insertion task at DR0. Each arm starts from a
fresh random learner with the same frozen Diffusion Policy and successful
bootstrap replay. The first arm collects and validates the replay, and the
others reuse it. This experiment ends at DR0, before any domain handoff or
phase-two history adaptation.

## Preview and launch

Set `DLO_REPO` to your insertion checkout, `SWEEP_SCRIPT` to the absolute path
of `tools/run_dlo_env_sweep.py` in this checkout, and `DP_CHECKPOINT` to the
matching nominal DP checkpoint. Keep the checkpoint in its `models/` directory
with the original `training_metrics.json` in the parent run directory. The DP
contract uses 51 observable values with tip force in the robot A base frame,
20 Hz force filtering, 2 ms controls and pipe-entry Cartesian action deltas.
The native bootstrap checks the checkpoint and requires at least 80% success
in 64 rollouts with its fixed training reset partition.

Use the insertion checkout's locked Python 3.11 environment with JAX CUDA
already installed. The preview prints the plan.

```bash
cd "$DLO_REPO"
uv run --no-sync python "$SWEEP_SCRIPT"
```

To start the sweep yourself, choose a fresh output directory.

```bash
uv run --no-sync python "$SWEEP_SCRIPT" \
  --trainer-root . --checkpoint "$DP_CHECKPOINT" \
  --output runs/nominal-dlo-env-sweep-seed0 --run
```

The launcher runs 8,192, 4,096, 2,048, 1,024, 512, 256 and 128 environments
sequentially. `--seed` selects a matched seed across all arms. `--envs` selects
a subset and retains descending order. Use a fresh output directory for each
invocation, including retries. If the same DP already passed the native
bootstrap, pass its `.npz` with `--bootstrap-replay` and keep its JSON sidecar
beside it. The native launcher checks the task and controller contract, the
checkpoint hash and the replay hash before reuse.

## Budget and measurement

- Every arm caps training at **49,971,200 transitions**. This gives ten equal
  4,997,120-transition evaluation intervals aligned with every environment
  count, including an evaluation at the cap when the learner has yet to pass.
  Bootstrap and evaluation transitions are outside the training cap.
- Progress uses 100 learner-only episodes. A passing screen triggers a
  disjoint 512-episode learner-only evaluation. The arm stops early when the
  full evaluation reaches 95% success.
- The critic-only warmup targets **512,000 transitions**, matching the stock
  128-environment schedule. The trainer rounds up to full vector steps. The
  4,096-environment arm uses 125 warmup steps, and the 8,192-environment arm
  uses 63 steps (516,096 transitions). The original stock-schedule run used
  4,000 warmup vector steps at every width.
- The optimizer performs one critic update per vector step during warmup
  and two updates per vector step afterward. Warmup collects comparable
  amounts of online data across widths before actor updates begin, with fewer
  critic updates per transition at larger widths. Warp's global collision
  buffer is scaled from 16,384 entries at 128 environments to preserve
  capacity per world.

`sweep_plan.json` records the inputs and checkpoint hash.
`sweep_results.json` records gate outcomes, transitions, updates, learner
success rates and throughput as arms finish. Each arm has a `terminal.log`
and the native stage summary and TensorBoard files. The launcher continues
after an execution error and reports it separately from a completed arm that
misses the gate. Inspect the terminal log for GPU allocation and contact
overflow messages, particularly at the largest environment count.

To view every arm together, point TensorBoard at the directory you passed to
`--output`. For example, from `drl-test-lab` with that checkout's environment:

```bash
uv run --no-sync tensorboard --logdir runs/nominal-dlo-env-sweep-warmup512k --host 127.0.0.1 --port 6006
```

Open `http://127.0.0.1:6006` after launching TensorBoard. The first curves appear
once the trainer writes event files.

## Five additional seeds

From `drl-test-lab`, launch training seeds 1–5 with the validated reference
and include the existing seed 0 in the comparison.

```bash
bash runs/nominal-dlo-reference-20261203/launch_sweep.sh --run \
  --seeds 1 2 3 4 5 \
  --include-sweep runs/nominal-dlo-env-sweep-warmup512k \
  --output runs/nominal-dlo-env-sweep-warmup512k/seeds-1-5
```

TensorBoard discovers the new event files under the existing sweep log
directory. The launcher writes `learner_success_mean_std.png` and its source
JSON in `seeds-1-5` when the batch finishes. Each curve uses the 100-episode
learner-only screen, including the screen that triggered a full evaluation.
The band shows one sample standard deviation across training seeds. After
early acceptance, subsequent budgets return the same accepted policy and
its final screen score. The source data records how many seeds used that
score at each milestone. Execution failures contribute to the displayed
run counts, with sample standard deviation reported when at least two
seeds contribute scores.

To render from results available so far, run:

```bash
uv run --no-sync python -m tools.plot_dlo_env_sweep \
  runs/nominal-dlo-env-sweep-warmup512k \
  runs/nominal-dlo-env-sweep-warmup512k/seeds-1-5 \
  --output runs/nominal-dlo-env-sweep-warmup512k/seeds-1-5/preview
```

## Follow-up benchmark with Mahalanobis distance

Use the trained environment-count sweep as the baseline for a follow-up
comparison. If inference speed matters, benchmark a Mahalanobis score on the
latent embedding against the baseline. The proposed score replaces checks of
individual latent standard deviations and accounts for both variance and
correlation across embedding dimensions.

$$
D_M(z) = \sqrt{(z-\mu)^T\Sigma^{-1}(z-\mu)}
$$

Here $z$ is the embedding of a new datapoint, $\mu$ is the mean embedding
of the training data, and $\Sigma$ is the covariance of the training embeddings.
Candidate encoders include a VAE, a standard autoencoder, a pretrained encoder
or an intermediate layer from an existing network. Choose the encoder, decision
rule and comparison protocol after the baseline has been trained.

## Scalar versus categorical critic pilot

The pilot runs seeds 6 and 7 at 256 nominal DR0 environments. Each seed
has a scalar twin critic and a 101-bin categorical twin critic. Both use
the same two-block width-256 residual backbone, LayerNorm, matched seeds,
and zero initial expected Q. The scalar head fits a clipped Bellman target
with squared error. The categorical head fits a projected Bellman return
distribution with cross-entropy, over the native `[-15, 100]` bounds.
The actor and reference selection use the expected Q from either head.

Both arms keep the native actor and optimizer schedule, batch size 512,
two updates per vector step after the 512,000-transition critic warmup,
ordinary FIFO replay, the archived force-scale DP and its successful replay.
Reference refresh is disabled. The follow-up caps each run at **100,000,000
training transitions**, including warmup. It schedules a 100-episode
learner-only screen every 5M transitions and at the cap. A passing screen
triggers the disjoint 512-episode learner-only evaluation. The run stops
early if that evaluation reaches 95% success. Compare both wall time and
training transitions to acceptance.

The original pilot inherited a 49,971,200-transition cap. All four runs
completed warmup and then hit CUDA out-of-memory in the first joint training
chunk while the ReacherHard precision campaign was active on the same GPU.
The result file records four execution errors. The workers exited before
learner-only evaluation. [Original results](../runs/nominal-dlo-distributional-critic/sweep_results.json)

On an idle GPU, start with the smoke run. It uses both heads on seed 6 and
caps each at 1,012,480 transitions, covering five full joint training chunks
after warmup and a learner-only screen at the cap.

```bash
.venv/bin/python -u -m tools.run_dlo_critic_sweep \
  --trainer-root ../dlo-insertion-lab --smoke --run
```

After both arms report `smoke_passed`, start the full comparison.

```bash
.venv/bin/python -u -m tools.run_dlo_critic_sweep \
  --trainer-root ../dlo-insertion-lab --run
```

Open TensorBoard for the full comparison in a separate terminal.

```bash
.venv/bin/tensorboard --logdir runs/nominal-dlo-distributional-critic-100m
```

Omit `--run` to preview the selected jobs. The launcher checks the archived
artifact hashes and creates an isolated native trainer at the pinned
commit in the experiment output directory. It uses the native checkout's
existing Python environment. Smoke logs go to
`runs/nominal-dlo-distributional-critic-100m-smoke`. Use `--output` with a
fresh path for additional attempts. The full sweep writes per-arm logs and
`sweep_results.json`, with `wall_seconds_to_gate` measured from native stage
startup through the successful evaluation and `job_wall_seconds` measured
over the worker's full lifetime.

### Completed 100M pilot

All four runs passed the independent 95% learner-only gate on 14 December
2026. Wall time starts at native stage startup and includes training and
evaluation through the passing gate. The resolved stage configurations for
each pair differed only in critic head and output directory.

| Seed | Critic | Training transitions to gate | Wall time to gate | Gate successes |
| ---: | --- | ---: | ---: | ---: |
| 6 | Scalar | 40,049,920 | 10,459.18 s | 512/512 |
| 6 | Categorical | 15,025,920 | 5,344.28 s | 512/512 |
| 7 | Scalar | 30,040,320 | 6,692.10 s | 509/512 |
| 7 | Categorical | 10,021,120 | 2,887.30 s | 507/512 |

Categorical Q used 62.5% fewer transitions and 48.9% less wall time on seed 6,
and 66.6% fewer transitions and 56.9% less wall time on seed 7. On seed 6,
the categorical learner's first independent evaluation scored 486/512 at
10.02M transitions, one success short of the gate. The gains were observed on
two paired training seeds at DR0. [Sweep results](../runs/nominal-dlo-distributional-critic-100m/sweep_results.json)

### Confirmation on fresh seeds

The confirmation sweep started with 20 fresh paired training seeds,
8–27, for 40 sequential jobs. Each pair runs both heads, with the head that
runs first alternating across seeds. Both heads retain the pilot settings,
including the 100M cap, 5M screening schedule, and independent 512-episode
95% learner-only gate. The launcher checks both input hashes against the
[confirmation profile](../configs/research/dlo_distributional_critic.json),
which pins the archived pilot DP and successful-reference replay. The
completed pilot logs and the original reference are separate from the
recovered-reference handoff. The archived and current plans also match on
the native commit, critic and trainer patch digests.

The primary outcome is training transitions to the gate. If both heads pass,
the one that passes sooner in transitions wins. If only one passes and the
other completes at the cap, the passing head wins. Equal passing transition
counts and pairs in which both complete at the cap without passing are ties.
Report wins, losses, ties, and incomplete or invalid pairs separately. Keep
execution failures visible in the per-arm results and in each head's
pass-count denominator across the 20 planned seeds.

Use a two-sided exact sign test at 5% on the wins and losses, keeping the
two pilot seeds out of the test. With 20 non-tied pairs, 15 wins give
a p-value of 0.0414. If the true win probability among non-tied pairs is 80%, that
sample size gives about 80% power. Ties and incomplete pairs reduce the
effective sample size. Report per-head pass counts and the median paired
percentage reduction in transitions among pairs where both pass. Report
wall time to the gate as secondary, with capped arms recorded separately.
[NIST sign test](https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm)

The scalar seed-8 worker was suspended for 309.9 seconds on 19 December for
the [GPU capacity probes](research-papers/dlo-gpu-capacity/README.md). It
resumed in the same process with the same settings. Flag the pause in both
job and time-to-gate wall-clock comparisons for that arm. Its exact interval
is recorded in `runs/dlo-gpu-capacity-20261219/pause-window.txt`.

The [evaluation-width verification](research-papers/dlo-gpu-capacity/verification.md#evaluation-acceptance-near-the-threshold)
paused the same scalar worker for another 1,961.1 seconds, from 17:18:27.785
to 17:51:08.868 CET. The subsequent replay probes paused it for 214.9 seconds
from 17:51:08.890 to 17:54:43.766 CET. Both pauses span the 30.04M-transition
progress screen. The same worker resumed. Keep these interruptions visible
in the raw wall time for this arm.

The [compilation memory probe](research-papers/dlo-gpu-capacity/verification.md#first-call-gpu-memory-and-larger-training-widths)
paused the same worker for 107.3 seconds from 17:58:29.676 to 18:00:16.950 CET.
This pause began after the 30.04M-transition screen completed with 86/100.

The [fresh replay validation](research-papers/dlo-gpu-capacity/verification.md#paired-training-to-the-independent-gate)
suspended the same scalar worker and sweep from 18:02:25 CET on 19 December
to 03:26:39 CET on 20 December (33,854.20 s). Its supervisor restored both
after the three-arm GPU smoke and six-arm paired pilot. This pause affects
the scalar arm's raw elapsed time. The exact window is recorded in
`runs/nominal-dlo-replay-variants-20261219/pause-window.txt`.

The archived pilot averaged 3.53 worker hours per pair, or about 71 hours
for 20 pairs at the same pace on one GPU. More jobs reaching the cap would
increase that time. Preview the command without `--run`, then use an idle GPU
for the sweep. The default reference is `runs/nominal-dlo-reference-20261203`.

```bash
.venv/bin/python -u -m tools.run_dlo_critic_sweep \
  --trainer-root ../dlo-insertion-lab --confirmation --run
```

```bash
.venv/bin/tensorboard --logdir runs/nominal-dlo-distributional-critic-100m-confirmation
```

#### Interim results on 20 December 2026

Both heads passed on each of the first three completed pairs. The categorical
head reached acceptance in fewer transitions on all three. The first three
pairs are 3 of the 20 planned pairs, and the formal sign test is pending.

| Seed | Scalar transitions to gate | Categorical transitions to gate | Categorical reduction |
| ---: | ---: | ---: | ---: |
| 8 | 35,045,120 | 10,021,120 | 71.4% |
| 9 | 25,035,520 | 10,021,120 | 60.0% |
| 10 | 30,040,320 | 15,025,920 | 50.0% |

The categorical arm also passed seed 11 at 10,021,120 transitions with
507/512 successes. Its scalar counterpart was still pending at this readout.
The raw seed-8 scalar timing includes the recorded GPU pauses. The
[SuperMimic CUDA smoke](research-papers/dlo-gpu-capacity/verification.md#first-cuda-smoke-on-20-december-2026)
paused the scalar seed-11 worker at 11:24:33.480 CET on 20 December and
restored the same worker at 11:39:41.588 CET (908.11 s).
A diagnostic paused it again from 11:41:10.607 to 11:52:14.065 CET
(663.46 s). The same worker resumed between the diagnostic and the corrected
SuperMimic campaign. The corrected campaign paused that worker from
11:52:14.097 to 19:59:51.737 CET (29,257.64 s) and restored it after the
six-arm pilot. Those pauses are included in its raw elapsed time.
[Confirmation results](../runs/nominal-dlo-distributional-critic-100m-confirmation/sweep_results.json) ·
[Corrected campaign pause](../runs/nominal-dlo-supermimic-20261220-comparison/pause-window.txt)

## Expert-similarity replay admission sweep

Compare replay admission at nominal DLO insertion (DR0) using the pilot's
101-bin categorical twin critic in both arms. The **FIFO** arm adds all 256
online transitions per vector step. The **expert-similarity** arm samples
128 without replacement after warmup.
The frozen normalizing flow gives higher weight to transitions with higher
likelihood under successful DP replay. It scores the observable state,
the normalized command actually executed, and the change in observation
before reset. The online buffer stores the selected transitions in their
original order.

Both arms use paired seeds 6 and 7, 256 environments, a 1M-slot online ring,
batch size 512, and two updates per vector step after the shared 512,000
unfiltered warmup transitions. They reuse the same frozen DP and fixed
successful-reference replay. Each arm has a 100M raw-transition cap. A
100-episode learner-only screen every 5M transitions can trigger the separate
512-episode gate. A score of at least 95% on that gate ends the run early.
Compare wall time, including online flow scoring, and raw transitions to the
gate. The treatment combines scoring and retaining half the online transitions.
Both arms start fresh with the same categorical critic structure, DP and replay
settings used by the categorical critic pilot.

The flow is fitted offline on CPU from the 40 complete successful episodes
in the archived DLO bootstrap, split by episode into 28 fit, 6 calibration,
and 6 test episodes. The launcher checks the replay and DP hashes and records
the flow hash. To regenerate the flow in a fresh checkout with the archive
present, run the fit once from the repo root.

```bash
.venv/bin/python -u -m tools.run_dlo_supersample --fit-flow
```

Start the short paired smoke run with the GPU available for the experiment.
It reaches 1,012,480 transitions per arm and checks both replay paths beyond
warmup.

```bash
.venv/bin/python -u -m tools.run_dlo_supersample \
  --trainer-root ../dlo-insertion-lab --smoke --run
```

After both arms report `smoke_passed`, launch the full comparison. Omit
`--run` to print the launch plan. Use `--output` with a fresh path for a
retry so the previous smoke and full-run logs remain available.

```bash
.venv/bin/python -u -m tools.run_dlo_supersample \
  --trainer-root ../dlo-insertion-lab --run
```

```bash
.venv/bin/tensorboard --logdir runs/nominal-dlo-categorical-supersample-100m
```

The `SuperSample / Online admission fraction` and `SuperSample / Successful
terminal admission fraction` tags track actual post-warmup replay insertion.
Use `Progress evaluation / Success rate` for learner curves and `Evaluation /
Success rate` for the independent gate. The results file records admissions,
raw training transitions, and wall time to acceptance. Offline fitting time
is recorded separately in the sweep plan.

The first categorical replay smoke passed in the FIFO arm. The filtered arm
failed during warmup because Brax tried to accumulate the vector-valued
successor observation as a scalar episode metric. The scorer now reads the
successor from state info that survives auto-reset. [Original smoke results](../runs/nominal-dlo-categorical-supersample-100m-smoke/sweep_results.json)

Both filtered jobs from the first full launch used the earlier trainer copy
and failed before writing scalars. Keep the FIFO results from that launch.
Once its last FIFO job finishes, retry just the filtered smoke and the two
filtered full runs on the idle GPU. Record that the FIFO arms ran first when
reporting the paired wall times. [Original sweep results](../runs/nominal-dlo-categorical-supersample-100m/sweep_results.json)

```bash
.venv/bin/python -u -m tools.run_dlo_supersample \
  --trainer-root ../dlo-insertion-lab --arm expert_similarity --smoke --run \
  --output runs/nominal-dlo-categorical-supersample-100m-flow-smoke-retry &&
.venv/bin/python -u -m tools.run_dlo_supersample \
  --trainer-root ../dlo-insertion-lab --arm expert_similarity --run \
  --output runs/nominal-dlo-categorical-supersample-100m-flow-retry
```

```bash
.venv/bin/tensorboard --port 6007 --load_fast=false \
  --logdir_spec='fifo:runs/nominal-dlo-categorical-supersample-100m/fifo,flow:runs/nominal-dlo-categorical-supersample-100m-flow-retry/expert_similarity'
```

### Completed replay admission comparison

Both pairs passed the 95% independent learner-only gate on 14 December 2026.
All four runs scored 512/512 at 10,021,120 training transitions. The flow arm
admitted 4,754,560 of 9,509,120 post-warmup online transitions in each run.
FIFO admitted all 9,509,120.

| Seed | FIFO wall time to gate | Expert-similarity wall time to gate |
| ---: | ---: | ---: |
| 6 | 3,083.68 s | 3,004.97 s |
| 7 | 2,797.05 s | 2,903.71 s |

Both methods reached the same scheduled gate checkpoint. Flow reached it sooner
in wall time on seed 6 and later on seed 7. Both successful FIFO jobs ran before
the repaired flow jobs, so launch order was fixed across the pairs.
[Local FIFO results](../runs/nominal-dlo-categorical-supersample-100m/sweep_results.json) · [Local flow results](../runs/nominal-dlo-categorical-supersample-100m-flow-retry/sweep_results.json)

## Actor architecture sweep

The paired nominal DLO comparison runs the current two-layer, 256-unit ELU RMA
policy mean against a FlashSAC-style mean. Both arms use the archived DP and
successful-reference replay, full-admission FIFO, the 101-bin categorical twin
critic, and the same RMA inputs, Gaussian scale head, and optimizer schedule.

The variant uses an input projection, two inverted residual blocks with 4×
expansion and BatchNorm, and a final RMSNorm. Width 70 gives the policy mean a
comparable parameter count to the baseline on the native DLO observation layout.
It updates BatchNorm statistics during actor optimization and saves them with
the policy for rollout, independent evaluation, and recovery. The structural
comparison uses the native DRLR update rule and bounded action distribution.
[FlashSAC actor](https://github.com/Holiday-Robot/FlashSAC/blob/main/flash_rl/agents/flashSAC/network.py)

Preview the launcher by omitting `--run`. On an idle GPU, smoke-test both arms
on seed 6 through 1,012,480 transitions, including post-warmup training.

```bash
.venv/bin/python -u -m tools.run_dlo_actor_sweep \
  --trainer-root ../dlo-insertion-lab --smoke --run
```

After both arms report `smoke_passed`, run seeds 6 and 7. The launcher alternates
the order between seeds. Each run has a 100M-transition cap and stops early if
the independent 512-episode learner-only evaluation reaches 95% success.

```bash
.venv/bin/python -u -m tools.run_dlo_actor_sweep \
  --trainer-root ../dlo-insertion-lab --run
```

```bash
.venv/bin/tensorboard --logdir_spec='mlp:runs/nominal-dlo-actor-architecture-100m/mlp,flashsac:runs/nominal-dlo-actor-architecture-100m/flashsac'
```

Use the learner progress and independent evaluation success rates to compare
the curves. The sweep writes transitions and stage wall time to the gate in
`runs/nominal-dlo-actor-architecture-100m/sweep_results.json`. Use `--output`
with a fresh directory for a rerun.

### Partial actor results as of 15 December 2026

The paired smoke attempt logged 87,040 transitions in the MLP arm and ended
before it recorded an outcome. The FlashSAC-style smoke arm did not start.
The full comparison produced the following results.

| Seed | Actor | Last recorded transitions | Learner-only evaluation | Outcome |
| ---: | --- | ---: | --- | --- |
| 6 | RMA MLP | 10,021,120 | 497/512 on the independent gate | Passed in 3,392.58 s |
| 6 | FlashSAC-style RMA | 32,742,912 | 0/100 on all six progress screens through 30,040,320 transitions | Interrupted before the cap |
| 7 | FlashSAC-style RMA | — | — | Unstarted |
| 7 | RMA MLP | — | — | Unstarted |

The latest FlashSAC-style checkpoint and TensorBoard sample were written at
02:23 Copenhagen time on 15 December. The stage and sweep logs contain no
termination reason. The completed evidence favors the MLP on seed 6 through
the observed checkpoints. The sweep has no completed comparison across seeds.
[Local sweep results](../runs/nominal-dlo-actor-architecture-100m/sweep_results.json) · [Last FlashSAC-style evaluation](../runs/nominal-dlo-actor-architecture-100m/flashsac/seed_6/jobs/drlr2_rma_sparse_dr000_seed6/evaluation_progress.json)

### Completed actor comparison on the recovered reference

The later paired comparison finished on 17 December 2026 using a recovered DP
reference and its verified successful replay. Both arms within each pair used
that reference. Its documented checkpoint and replay hashes differ from the
verified archive used for the earlier critic and replay pilots.

| Seed | Actor | Transitions | Learner-only gate | Time to gate |
| ---: | --- | ---: | --- | ---: |
| 6 | 256×2 MLP | 25,035,520 | 512/512, passed | 5,870.93 s |
| 6 | FlashSAC-style | 100,000,000 | Not reached; 0/100 on all 20 progress screens | — |
| 7 | FlashSAC-style | 100,000,000 | Not reached; 0/100 on all 20 progress screens | — |
| 7 | 256×2 MLP | 35,045,120 | 509/512, passed | 9,022.81 s |

All four workers exited normally. This two-seed comparison favors the MLP
against the tested actor package, which changes residual blocks, BatchNorm and
RMSNorm together. It does not isolate those components. The unsuccessful
approximately seven-hour jobs report time to the cap, not time to success.
[Local comparison results](../runs/nominal-dlo-refined-reference-20261216/comparison/sweep_results.json)

## Replay batch size and update-frequency experiment

This **prepared, not yet run** nominal DLO factorial experiment tests whether
larger replay minibatches and fewer gradient updates improve the existing
categorical-critic DRLR learner. Both factors are varied independently so that
an improvement in the combined arm does not automatically get attributed to
one of them.

| Factorial arm | Replay batch | Updates per new transitions | Updates / transition | Replay samples / transition |
| --- | ---: | ---: | ---: | ---: |
| `batch512_standard` | 512 | 2 / 256 | 1 / 128 | 4 |
| `batch2048_standard` | 2048 | 2 / 256 | 1 / 128 | 16 |
| `batch512_few` | 512 | 1 / 1024 | 1 / 1024 | 0.5 |
| `batch2048_few` | 2048 | 1 / 1024 | 1 / 1024 | 2 |

A fifth arm, `original_fused`, repeats the conventional 512-batch, two
post-warmup-updates-per-vector-step schedule using the original `fused_dp`
execution mode and one critic update per vector step during warmup. The table
shows rates after warmup. This control enables a direct comparison to the
conventional schedule, while the four-arm factorial isolates the two factors
within a common execution mode.

The few-updates setting has the same *average* update rate as the GPU
hyperparameter table's 2 / 2048 in the [FlashSAC paper](https://arxiv.org/html/2604.04539).
The paper's main text instead states 2 / 1024. This experiment schedules one
update every 1024 transitions, so its update spacing also differs from a
schedule that applies two updates together. It is FlashSAC-inspired, not a
full reproduction of FlashSAC.

Each arm uses 256 environments, the same native 256×2 ELU MLP actor, the same
LayerNorm residual 101-bin categorical twin critic, frozen DP checkpoint and
successful-reference replay, learning rates, replay fractions, domain, seeds,
training budget and learner-only evaluation gates as the categorical pilot. The
batch size applies to the whole replay minibatch, including the configured
successful-reference share. The current [experiment profile](../configs/research/dlo_batch_update_schedule.json)
uses paired pilot seeds 6 and 7; confirmation uses fresh seeds 8–13. Arm order
is reversed within each pair and rotated across pairs. The pilot has 10 jobs;
the optional confirmation has 30. Each arm has a 100M
transition cap and stops early after the same 95% independent 512-episode gate;
100-episode learner-only progress screens run at the same intervals.

The factorial arms apply the rate and batch changes during the **512,000-transition
critic-only warmup**. Thus warmup performs 4,000 critic updates at the standard
rate and 500 at the low rate, with the assigned batch size; the original fused
control performs 2,000 warmup updates. Actor and target
network update counts after warmup also change with update frequency. The
experiment compares these complete schedules; it does not isolate a
post-warmup-only effect or hold total replay sampling and optimizer steps fixed.

The four factorial arms use the native `decoupled` execution mode because the
fractional scheduler does not support `fused_dp`. This gives them a shared
execution mode for wall-clock comparisons. The additional `original_fused`
control uses the previous pilot's fused execution and original warmup cadence;
its differences from factorial arms include execution mode as well as schedule.
Record both
transitions and wall time to the independent gate, the progress curves, actual
gradient-update counts, and outcomes censored at the cap. A missed gate is not
a time-to-gate observation. The paired two-seed pilot alone cannot establish a
general improvement.

Preview the design without any artifacts or execution:

```bash
.venv/bin/python -m tools.run_dlo_batch_update_sweep
```

Once an independently verified nominal DP reference is available and the GPU
is free, set `TRAINER_ROOT` to a checkout containing pinned native commit
`2a2ec02424dfc9d639fe3f122a6f10447c04c609` with its Python environment, and
`REFERENCE` to the verified DP/bootstrap directory. Supply both flags without
`--run` to validate the input hashes and preview exact commands. First run all
five arms through the 1,012,480-transition smoke budget, including post-warmup
updates:

```bash
.venv/bin/python -u -m tools.run_dlo_batch_update_sweep \
  --trainer-root "$TRAINER_ROOT" --reference "$REFERENCE" --smoke --run
```

Only after all five arms report `smoke_passed`, run the paired pilot. After
reviewing the pilot, the optional confirmation uses fresh seeds:

```bash
.venv/bin/python -u -m tools.run_dlo_batch_update_sweep \
  --trainer-root "$TRAINER_ROOT" --reference "$REFERENCE" --run
.venv/bin/python -u -m tools.run_dlo_batch_update_sweep \
  --trainer-root "$TRAINER_ROOT" --reference "$REFERENCE" --confirmation --run
```

Use a fresh `--output` directory for a rerun. Plans record source and patch
hashes, DP and replay hashes, arm settings and commands. The runner verifies
actual scheduled update counts, including warmup, and saves each arm's log,
learner-only gate and outcome in its run directory. The native DP bootstrap
success gate remains mandatory; assisted training successes do not count as
learner evaluation.

## FlashSAC-inspired combined scaling sweep

For moving this work to another machine, see the
[DLO handoff](dlo-machine-handoff.md), including the separate source bundle,
reference artifacts and checksum instructions.

This sweep tests whether a larger categorical critic
and actor, a larger replay batch, more parallel environments and fewer updates
can reach the nominal DLO learner-only gate in less wall time. It keeps the
existing 101-bin categorical critic, DP bootstrap, successful-reference replay,
task and evaluation protocol. The six arms are:

As of 18 December 2026, all six smoke arms passed and the paired pilot is
stopped at the user's request during its first arm. No pilot comparison is
complete at the reporting cutoff.

The interrupted seed-6 baseline used the 101-bin categorical critic. It
recorded 0/100 learner-only progress successes at 5,016,320, 10,021,120 and
15,025,920 transitions; its last logged training step was 18,228,992. The
supervisor recorded SIGTERM on 18 December in response to the user request;
its `execution_error` outcome is a cancellation, not evidence of a machine
crash or a learner that failed at the cap.

The stopped baseline and the completed seed-6 MLP actor run used identical
checkpoint, bootstrap replay, critic-module and critic-patch hashes, the same
native commit, package versions and recorded hardware. Their resolved stage
configurations differ in output directory, transition cap (100,000,000 versus
100,003,840), evaluation interval and minimum (5,000,000 versus 5,000,192),
and the added explicit scaling-critic width of 256. At that width the scaling
patch selects the original residual critic. Their native source snapshots are
not identical: the earlier actor experiment applied an additional research
actor patch, while the scaling run used the scaling patch. Both runs scored
0/100 through 15.03M, but their training metrics already differed: at 1,012,480
transitions, the logged learner-selection probabilities were approximately
0.444 and 0.520, respectively. These
checks do not prove numerical equivalence or a cause for any difference.
The earlier MLP run passed its learner-only gate at 25.04M. Other GPU compute
processes overlapped the interrupted baseline, so its timing is not an isolated
benchmark. [Stopped run](../runs/nominal-dlo-flash-scaling/sweep_results.json) ·
[Recorded diagnostic state](../runs/nominal-dlo-flash-scaling/baseline/seed_6/diagnostics_state.json)

The archived categorical-critic pilot reached acceptance at 15.03M on seed 6
and 10.02M on seed 7. The local pilot plan and stage summaries verify those
outcomes and record the original critic-module and patch hashes, which match
the current critic implementation. The actual original DP checkpoint and
replay match the pilot plan, and both hashes differ from those documented for
the recovered reference used in the stopped scaling run. The two references
and scheduling differences prevent a controlled comparison of those runs.
The reason for the earlier acceptance remains unresolved.
[Original pilot plan](../runs/nominal-dlo-distributional-critic-100m/sweep_plan.json)

| Arm | Environments | Actor / critic width | Replay batch | Updates / new transitions after warmup |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 256 | 256 / 256 | 512 | 2 / 256 |
| `parallel_matched_rate` | 1024 | 256 / 256 | 512 | 8 / 1024 |
| `parallel_fewer` | 1024 | 256 / 256 | 512 | 2 / 1024 |
| `parallel_large_batch` | 1024 | 256 / 256 | 2048 | 2 / 1024 |
| `scaling_text_rate` | 1024 | 512 / 512 | 2048 | 2 / 1024 |
| `scaling_table_rate` | 1024 | 512 / 512 | 2048 | 1 / 1024 |

The matched-rate arm checks the change in parallelism at the same post-warmup
update rate. The next two arms add fewer updates and a larger batch. Comparing
`parallel_large_batch` with `scaling_text_rate` changes both network widths;
the last two compare update rates for the combined configuration. The paper's
main text reports 2 updates per 1024 transitions, while its GPU hyperparameter
table reports 2 per 2048. The latter is represented here by one update per
1024 transitions, the same average rate but different spacing.

This is a FlashSAC-inspired scaling test, not a full FlashSAC reproduction.
The actor is the existing two-layer ELU MLP at the specified width; the critic
uses the existing inverted residual blocks and LayerNorm at the specified width.
FlashSAC's BatchNorm and cross-batch normalization, RMSNorm, weight projection
and reward adaptation are not included. The two network widths change together,
so a positive result cannot identify which network caused it. More
parallelism also changes collection and update timing. During the shared
512,000-transition critic-only warmup, the fused trainer performs one update
per vector step: 2,000 updates with 256 environments and 500 with 1024. Thus
`parallel_matched_rate` only matches the baseline's update rate *after* warmup.

The [profile](../configs/research/dlo_flash_scaling.json) specifies paired pilot
seeds 6 and 7 (12 jobs) and fresh confirmation seeds 8–13 (36 jobs). Arm order
is reversed within each pair and rotated across pairs. Each job has a
100,003,840-transition cap, and progress screens at intervals of 5,000,192
transitions; it stops early after passing the independent 512-episode,
95%-success learner-only gate. Compare success curves, actual update counts,
transitions and wall time to the gate, including compilation and evaluations.
Report jobs that miss the gate at the cap as censored, not as times to success.
Two pilot seeds cannot establish reliable superiority. All arms in a comparison
must use the same verified checkpoint and reference replay. The locally recovered
DP reference passed its bootstrap gate, but is not established to be identical
to the reference used in the original archived comparison.

The runner is dry-run by default. It runs one job at a time, requires an idle
NVIDIA compute GPU at launch, records the input and implementation hashes, and
stops the sweep on execution failure, invalid results, diagnostic failure, or
recognized GPU/kernel incidents. This availability check is a snapshot, not an
exclusive GPU reservation. The actor comparison already running on this machine
must finish before starting a new GPU sweep. Large settings can exhaust device
or host memory; the smoke run checks execution, not long-term stability.

Preview without creating artifacts:

```bash
.venv/bin/python -m tools.run_dlo_flash_scaling
```

Set `TRAINER_ROOT` to a local checkout containing native commit
`2a2ec02424dfc9d639fe3f122a6f10447c04c609` and its Python environment, and
`REFERENCE` to a verified DP and successful-reference replay directory. First
preview the exact commands by omitting `--run`; then run all six arms through
1,012,736 transitions, including post-warmup updates:

```bash
.venv/bin/python -m tools.run_dlo_flash_scaling \
  --trainer-root "$TRAINER_ROOT" --reference "$REFERENCE" --smoke
.venv/bin/python -u -m tools.run_dlo_flash_scaling \
  --trainer-root "$TRAINER_ROOT" --reference "$REFERENCE" --smoke --run
```

Only after all six smoke jobs pass can a matching full pilot or confirmation
use that smoke directory as proof. Review the pilot before confirmation:

```bash
.venv/bin/python -u -m tools.run_dlo_flash_scaling \
  --trainer-root "$TRAINER_ROOT" --reference "$REFERENCE" --run \
  --smoke-proof runs/nominal-dlo-flash-scaling-smoke
.venv/bin/python -u -m tools.run_dlo_flash_scaling \
  --trainer-root "$TRAINER_ROOT" --reference "$REFERENCE" --confirmation --run \
  --smoke-proof runs/nominal-dlo-flash-scaling-smoke
```

Use a fresh `--output` directory for any rerun. In each job,
`diagnostics_state.json` is written durably before launch and after exit;
`resource_samples.jsonl` is flushed about every five seconds with host memory,
pressure, disk, process and GPU readings, including visible GPU compute
processes so other workloads can be identified. `terminal.log`, kernel snapshots and
incident evidence are also saved. After a reboot, inspect an existing run with:

```bash
.venv/bin/python -m tools.run_dlo_flash_scaling \
  --inspect runs/nominal-dlo-flash-scaling-smoke
```

Inspection reports changed boot IDs, incomplete worker markers and whatever
current/previous kernel journal and pstore records are accessible; it does not
infer a crash cause from a missing process or a SIGKILL. A sudden power loss or
system hang can lose the last samples and prevent a final report. This account
currently lacks access to the kernel journal and `/sys/fs/pstore`, so the report
will explicitly indicate that those sources are unavailable. If an administrator
has access and the system preserved the evidence, they can inspect it after a
reboot using `sudo journalctl -k -b -1 --no-pager -n 1000` and
`sudo ls /sys/fs/pstore`. No automatic reboot, privilege change or resume is
performed.
