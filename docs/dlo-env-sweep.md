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
evaluation through the passing gate.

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

The confirmation sweep uses six fresh paired training seeds, 8–13. Each
pair runs both heads and alternates the order across seeds. Both heads
retain the pilot settings, including the 100M cap, 5M screening schedule,
and independent 512-episode 95% gate. Report gate pass counts across all
seeds and paired transitions and wall time to the gate for pairs in which
both heads pass. Keep the pilot results visible alongside the fresh pairs.

Preview the confirmation command without `--run`. Execute it after the
pilot finishes and the GPU is available for the confirmation sweep.

```bash
.venv/bin/python -u -m tools.run_dlo_critic_sweep \
  --trainer-root ../dlo-insertion-lab --confirmation --run
```

```bash
.venv/bin/tensorboard --logdir runs/nominal-dlo-distributional-critic-100m-confirmation
```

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
