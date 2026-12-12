# Canonical research learning setup

The sole phase-one recipe is `configs/train_recursive_drlr_rma.yaml`.
`configs/train_drlr2.yaml` is an alias. History adaptation is a separate recipe
in `configs/train_recursive_rma_phase2.yaml`. All launchers default to dry-run.

## Source evidence and retained settings

The shared research baseline follows `drl-sys-lab` at `4213ce9`. The gates
below describe this checkout's current recipe. The saved insertion evidence
records the earlier settings used to produce those results.

The implementation was extracted and re-expressed from `dlo-insertion-lab`'s
corrected learning path, whose upstream source is `dlo-manipulation-lab` commit
`d739e9360280618ba34825dd03e9dcbbb3dfc0b5`. The saved successful stage configuration
and lineage evidence are preserved in `canonical-learning-provenance.json`.
Transfer file hashes are in `template-transfer.json`.

The source recorded 490/512 phase-one successes and 471/512 after history
adaptation in its insertion lineage. Those are **not template results**. They
also do not demonstrate one unchanged fresh-DP-to-full-domain training run.
The worked example and newly expressed implementation require their own
learning validation; passing regression tests is not convergence evidence.

The default preserves these source learning settings, checked automatically:

| Setting | Value |
|---|---|
| Environments / online replay capacity | 128 / 1,000,000 |
| Minibatch / post-warmup updates per vector step | 512 / 2 |
| Critic-only warmup | 4,000 vector steps, one critic update per vector step |
| Successful reference replay | 30%, online replay 70% |
| Actor / critic learning rate | 1e-5 / 3e-4 |
| Actor / critic hidden widths | [256,256] / [512,512,256,256,128] |
| Critic layer normalization | enabled |
| Discount / Polyak / Bellman target clipping | 0.9995 / 0.005 / [-15,100] |
| Policy std initial / minimum / maximum | 0.02 / 0.005 / 0.04 |
| Entropy temperature | fixed 0.001; policy mean/std still learn |
| Action EMA | disabled; previous executed command remains observable |
| Stage budget | 100M transitions |

During critic-only warmup, Bellman backup always uses the frozen reference
and actor/entropy-temperature updates remain frozen. After warmup, both target
critics must strictly prefer the learner to select it; ties select the reference. Bellman backup uses the selected action and applies entropy
only when the learner is selected. SAC actor loss, twin-Q MSE and Polyak target
updates remain. No BC anchor, trust region or experimental actor objective is
included. Observation normalization is frozen from the DP's training-only
statistics, with scale floor 0.001. Privileged factors have fixed task-defined
coordinates; previous commands stay in normalized action space.

## Explicit differences and supported scope

- **Task:** a small MuJoCo XY reaching task replaces insertion for the worked
  example: four observable position/velocity values, two force commands and two
  hidden actuator/load factors. Physics is 0.5 ms, control is 2 ms. Sparse reward
  remains -0.01 per step and +100 success bonus. This is not a force-sensing DLO
  port or a claim that the source's hyperparameters are optimal for reaching.
- **Expert collection:** the scripted collector defaults to a batch of 256
  environments, capped at the requested episode count (64 by default). This
  parallelism is a template runtime choice, not evidence of throughput or GPU
  capacity for the upstream insertion task. The compiled runner also caches
  reset states for all requested episodes.
- **Structure:** the active algorithm is expressed as small Flax/JAX modules,
  with one `Task` boundary. Historical RMA layouts, cross-frame conversions,
  checkpoint transplantation, skrl/Brax backend dispatch and unrelated learning
  experiments are deliberately excluded. Unused scaffold trainer/transform
  controls are removed rather than silently ignored. Old insertion checkpoint formats are
  not compatible with the new semantic contract. Network parameter names and
  numerical execution differ, even where the equations/settings match.
- **Controller correctness:** previous action is the actual executed normalized
  command for learner/reference inputs and replay; it is zero on terminal/reset
  boundaries. This intentionally fixes the upstream candidate-history bug.
  Deployment receives executed-action feedback instead of assuming requested
  actions were executed. No action EMA or motion limiter is added.
- **DP:** temporal U-Net, two-observation history, 16-step prediction, four
  inference diffusion steps and one receding-horizon command per control step.
  Training uses the upstream policy optimizer and training-only min/max
  observation statistics. An explicit per-update weight EMA (0.995 default) is
  used for exported inference parameters. No force-specific preprocessing or
  historical checkpoint adaptation is included.
- **Domain curriculum:** normalized gain/load envelopes widen from nominal
  through the configured 0-to-1 levels. Physical distributions and reset geometry
  differ from the insertion lineage. Only an accepted parent initializes the
  next stage and supplies its frozen reference. Critics and optimizers start
  fresh for a new domain. Recovery restores in-flight state. The [shifting
  Gaussian sampler](curriculum-sampling.md) is available for tasks that opt in.
- **Evaluation scheduling.** Training schedules 100 progress episodes every
  5M transitions, starting at 5M. A 95% progress screen triggers a disjoint
  100-episode learner-only evaluation. Intermediate levels require at least
  95 successes. The last configured level requires all 100. An inherited parent
  receives the same level-specific learner-only gate before training.
  The intermediate gate reads the numeric `success_threshold` from the recipe,
  correcting the key lookup in `drl-sys-lab` at `4213ce9`.
  The saved insertion run used a 500k-transition evaluation interval.
  Evaluations and collection use rolling slots. Training successes are labeled
  assisted and never used as acceptance evidence.
- **Reference replay.** Bootstrap requires at least 80 successes in 100 fresh
  DP attempts and retains a floor of 40 successful reference trajectories.
  Accepted actors collect on separate training seeds: 512 attempts,
  >=400 successes. Successful replay carries forward, capped to the most recent
  1M transitions to keep memory bounded. Validation/promotion seeds are rejected
  if they overlap reference-collection seed ranges.
- **Logging:** the default TensorBoard diagnostics follow `drl-sys-lab` main
  at `292b225`. Actor checkpoints and recovery are requested every 100k
  transitions. Chunk boundaries can overshoot scheduling thresholds.
- **Execution:** both split and fused execution use the same core step/update
  functions. Fused is the template default, including DP; it is configurable for
  benchmarking. This differs from insertion's opt-in DP fusion default and can
  change floating-point results. First compilation is reported separately from
  warmed throughput; no speedup is assumed on a different task or device.
- **RMA:** the actor and privileged encoder freeze. The upstream adaptation
  encoder, 25-round DAgger schedule, 64 environments, batch 512, 2,000 updates per
  round, 1e-4 learning rate, 10 history entries and 0.1 s spacing remain. At 2 ms
  control the spacing is 50 controls. History clocks reset per episode. Only
  student history conditioning is evaluated; failed bundles refuse deployment.
  Unlike the saved final-stage adaptation evidence, the separate phase-two
  workflow can also select any accepted intermediate stage by path or by its
  zero-based index within a recursive run; it uses that stage's domain and
  still applies the independent student-only gate.
  An opt-in recursive runtime flag also launches this separate recipe after
  each newly completed accepted stage. A failed student gate marks that phase-two
  artifact unaccepted without changing phase-one recursion; other errors stop the
  run. Its settings and results are saved within that stage's `phase2` directory.
  The student-only gate requires 100 successes in 100 episodes. Previously
  accepted phase-one actors with matching learning contracts can start this
  adaptation under the current student gate.
- **Recovery:** phase-one archives include simulator, replay, RNG, learner,
  target critics and optimizer state, plus evaluation/checkpoint scheduling and
  reference hashes. Resume requires the original resolved learning configuration
  and writes a new run.
  RMA round state is not currently recoverable; restart phase two from the
  accepted phase-one artifact.

The baseline dependency stack is Python 3.11, JAX 0.10.2, MuJoCo/MJX 3.11 and
pinned `mjxsim`/`mjsim` revisions from the tested insertion stack. CUDA JAX extras
are selected manually. Package locks, configs and run provenance record actual
versions; the template does not load code from another checkout.

## Logging semantics

Phase-one logs are written near each `runtime.log_interval_transitions`
(20,000 by default) at existing training chunk boundaries and flushed at
evaluation and at the end of training. This interval controls reporting.

| Metric | Definition |
|---|---|
| Episode reward, length and success | Completed training episodes in the reporting interval, including episodes with teacher intervention. Partial episodes carry across chunks. |
| Recent training outcomes | Success, timeout and failure fractions over up to 100 completed training episodes. Simultaneous completions are ordered by environment index. |
| Policy selection | Actual teacher and learner selection rates, including critic-only warmup. The conservative advantage is the smaller of the two target critics' learner-minus-teacher Q differences. |
| Loss, Q and replay | Averages weighted by the number of optimizer updates. Replay statistics describe sample sources and positive rewards. |
| Policy and observations | Executed normalized action saturation, learner-to-teacher action RMSE, Gaussian scale and raw or normalized observation statistics. |
| Evaluation | Separate series for progress screening and full learner-only evaluation. Mean successful episode length is undefined with zero successes. |
| Throughput | Training transitions observed in the current process divided by wall time since the preceding report. This can include compilation, evaluation and checkpoint time. |

An optional pure `logging_metrics(state)` environment hook receives native task
observations and returns scalar metrics with their units in the labels.
WorkbenchReach reports distance to target in meters. An optional
per-world `info["logging_failure"]` flags a physical failure at a timeout.

Recovery metadata carries partial episode statistics, pending aggregates and
the recent outcome window. If that metadata is absent, logging resumes complete
episode accounting after each slot's first reset and starts a fresh throughput
clock. The logging fields are optional metadata in the existing recovery schema.

Phase-two `Phase2/…` charts use cumulative collection transitions. Collection
can include teacher control. The final `Evaluation / …` reports the history
student alone.
