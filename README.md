# DRL test lab

A MuJoCo/MJX workbench for testing learning ideas on top of `drl-sys-lab`. Its
shared baseline tracks `drl-sys-lab` revision `4213ce9` and provides demonstration
collection, temporal Diffusion Policy training, recursive DRLR with successful
reference replay, and separate RMA history adaptation. `WorkbenchReach` exercises
the complete pipeline without external assets or an existing dataset. The DLO
simulation example uses [Bernstein rest-curvature resets](envs/README.md#dlo-rest-curvature).

The learning recipe comes from the saved successful upstream insertion run,
with explicit task and implementation differences documented in
[the canonical learning setup](docs/canonical-learning-setup.md).
Implementation checks are recorded in [the validation report](docs/template-validation.md).
Passing implementation tests does **not** establish learning convergence or
reproduce the upstream success rates on this new task.

## Setup

Use Python 3.11 and the committed lockfile:

```bash
uv sync --frozen --inexact
JAX_PLATFORMS=cpu uv run --no-sync pytest -q
```

JAX GPU support is selected manually for the installed driver. The default
lock selects base JAX; install the matching JAX CUDA extra explicitly if needed.
Use `uv sync --frozen --inexact` to preserve manually installed GPU packages and
`uv run --no-sync` for subsequent commands. Learning workflows default to CPU;
set `runtime.device=cuda` to select the GPU. No dependency on a sibling checkout
or the repository that supplied this implementation remains.

## Run the worked example

Every workflow defaults to dry-run. Preview the sole phase-one recipe:

```bash
uv run --no-sync python -m workflows.train_recursive_drlr_rma
```

Collect successful scripted demonstrations, prepare immutable transitions and
train DP. These commands use fresh default dataset paths; an existing dataset
is never silently overwritten:

```bash
uv run --no-sync python -m workflows.collect_demos runtime.dry_run=false
uv run --no-sync python -m workflows.prepare_dataset runtime.dry_run=false
uv run --no-sync python -m workflows.train_dp \
  runtime.dry_run=false hydra.run.dir=runs/dp
```

Expert collection defaults to `collector.batch_size=256` parallel environments.
The actual number is capped at `collector.episodes`, which defaults to 64. For
a larger collection on a CUDA device, for example:

```bash
uv run --no-sync python -m workflows.collect_demos \
  runtime.dry_run=false runtime.device=cuda \
  collector.episodes=1024 collector.batch_size=256
```

Choose a fresh dataset path when the default already exists. GPU memory use
depends on the task and episode count as well as the batch size: the compiled
runner caches reset states for all requested episodes. Benchmark on the target
device and reduce `collector.batch_size` or collect fewer episodes per run if
memory is exhausted.

Start recursive phase-one training from the resulting DP:

```bash
uv run --no-sync python -m workflows.train_recursive_drlr_rma \
  runtime.dry_run=false il.checkpoint=runs/dp/models/final_model.pkl \
  hydra.run.dir=runs/recursive
```

The launcher first requires at least 80 successful DP rollouts in 100 attempts.
A separate 100-episode progress screen at 95% triggers learner-only promotion
evaluation. Promotion requires at least 95 successes in 100 episodes at
intermediate levels and all 100 at the final level. An accepted actor initializes
the next domain level and supplies its frozen reference. Successful replay is
retained. Recursion stops if the stage exhausts its training budget before
passing promotion.

To train a separate history policy after each accepted stage, enable the
optional recursive-run flag:

```bash
uv run --no-sync python -m workflows.train_recursive_drlr_rma \
  runtime.dry_run=false il.checkpoint=runs/dp/models/final_model.pkl \
  runtime.phase2_after_each_stage=true hydra.run.dir=runs/recursive
```

Each adaptation uses the settings in `configs/train_recursive_rma_phase2.yaml`
and writes to the accepted stage's `phase2/` directory. Its independent
student-only evaluation can fail without stopping phase-one recursion; the failed
policy cannot be deployed. Other errors stop the run. When resuming, automatic
adaptation applies to stages processed in the new run; earlier stages can be
adapted separately as shown below.

History adaptation is a separate workflow. Point it at any accepted stage,
including an intermediate stage of a run that has not reached its last level:

```bash
uv run --no-sync python -m workflows.train_recursive_rma_phase2 \
  runtime.dry_run=false phase1_job=runs/recursive/stage_020 \
  hydra.run.dir=runs/history
```

Alternatively, specify the recursive run directory and a zero-based stage index:

```bash
uv run --no-sync python -m workflows.train_recursive_rma_phase2 \
  runtime.dry_run=false phase1_job=runs/recursive rma.phase1_stage=10 \
  hydra.run.dir=runs/history-stage-010
```

This selects `stage_010`, with the actor and domain from that stage. It can run
after the stage has been accepted, even while later stages are unfinished. The
phase-two workflow rejects stages that did not pass the phase-one learner gate.
Only the history encoder learns in phase two. Its final evaluation requires 100
successes in 100 student-only episodes. Deployment requires a passing bundle.
`workflows.train_drlr2` is an alias for the canonical phase-one recipe.

## Inspect, evaluate and record

```bash
uv run --no-sync python -m workflows.view_env
uv run --no-sync python -m tools.inspect_checkpoint runs/dp/policy.json
uv run --no-sync python -m workflows.evaluate runtime.dry_run=false \
  evaluation.policy_manifest=runs/history/policy.json
MUJOCO_GL=egl uv run --no-sync python -m workflows.render_rollout \
  runtime.dry_run=false evaluation.policy_manifest=runs/history/policy.json
```

The viewer/recorder and evaluation share the same episode runner. DP and RMA
exports include manifests with frames, action bounds and units, timing,
preprocessing and executed-history semantics. Equal dimensions alone do not
establish compatibility.

## Research infrastructure

- Explicit transition/vector-step budgets and control/physics timing.
- Episode-level dataset splits, training-only normalization and file hashes.
- Executed-action history, including reference-selected and clipped commands.
- Compiled rolling evaluation with immediate slot refills.
- Atomic recovery of simulation, replay, RNG, networks and optimizer state.
- TensorBoard, optional ntfy notifications, experiment matrices, statistical
  analysis, publication figures and reproduction bundles.

See [the tools guide](tools/README.md) for throughput benchmarking and recovery,
[the publication guide](docs/publication.md) for reproducible comparisons, and
[TEMPLATE.md](TEMPLATE.md) for adapting the task boundary to a new project.

## Default TensorBoard diagnostics

Recursive training writes reward, completed-episode, replay, policy selection,
actor/critic and throughput metrics to each stage's `training/` directory.
View them with `uv run --no-sync tensorboard --logdir runs/recursive`.

- `Evaluation / …` reports full learner-only evaluation, including the initial
  check of an inherited parent. `Progress evaluation / …` reports the screening
  episodes. `Training outcomes (mixed, last 100 episodes) / …` includes
  reference-assisted episodes.
- `Which / Actor` records how often the trainer selected the teacher.
  `Selection / Learner probability` records how often it selected the learner.
- `runtime.metric_detail=debug` enables detailed input and action statistics.
  `runtime.log_per_dimension_diagnostics=false` hides the per-channel plots.
  `runtime.metric_detail=off` suppresses phase-one training diagnostics.

History adaptation logs collection and optimizer statistics under `Phase2/…`
and the final student-only evaluation under `Evaluation / …`. See the
[logging definitions and recovery behavior](docs/canonical-learning-setup.md#logging-semantics).

## Repository layout

`envs/` owns simulation; `learning/` owns algorithms and data; `workflows/` has
thin Hydra launchers; `configs/` contains the versioned experiment recipe.
`data/` and `runs/` hold ignored generated artifacts. See
[CONTRIBUTING.md](CONTRIBUTING.md) for verification commands.

## Additional learning methods

The [Over-the-Peg experiments](docs/over-the-peg-experiments.md) test nominal DLO routing
with the transferred 100 Hz controller, frozen diffusion-policy teacher, and
categorical DRLR recipe. The launcher installs the pinned source and inputs
in a separate local workspace for CPU checks and qualified GPU training.

The [additional methods index](notes/README.md) tracks SuperMimic, a prepared
[DRLR critic ablation](docs/methods/drlr-critic-ablation.md), and SuperSample.
The experiments share the baseline simulation contracts and evaluation tools.
The separate [over-the-peg routing handoff](docs/over-the-peg.md) documents
the task and how to fetch and qualify its pinned experiment on another machine.
The [U-clip routing guide](docs/u-clip.md) covers the separate physical two-gripper
task and its diffusion-policy study. The [multi-agent experiment track](docs/research-papers/multi-agent-uclip/README.md)
compares scripted pressing strategies and proposes a first joint PPO versus
MAPPO study.

Another implemented track is
[SuperMimic-style learned dynamics and analytic policy gradients](docs/methods/supermimic.md),
including simulator/model PPO comparisons, LEAP hand benchmarks, and separate
visual DAgger and direct RGB experiments. Preview it with:

```bash
uv run --no-sync python -m workflows.train_supermimic
```

For the unmodified Playground LEAP reorientation reference, a separate launcher
uses official Brax PPO and Playground's 200M-step recipe:

```bash
uv run --no-sync python -m workflows.train_playground_ppo
```

Add `runtime.device=cuda runtime.dry_run=false` to train. See the
[official PPO reference notes](docs/methods/supermimic.md#official-playground-ppo-reference)
for live metrics and native checkpoint details.

The gated six-task PPO/SuperMimic comparison is available with:

```bash
uv run --no-sync python -m tools.run_playground_sweep --run
```

It checks two pilots per task before launching five seeds per method, records
live TensorBoard curves and matched time-to-target comparisons, and resumes at
job boundaries. See the [sweep settings and gates](docs/methods/supermimic.md#gated-playground-difficulty-sweep).

For unattended operation with a 24-hour session limit, broader learning budgets
and isolated failures, use the
[unattended campaign](docs/methods/supermimic.md#unattended-24-hour-campaign).

Following the first campaign's budget-scheduling defect and unsuccessful
SuperMimic pilots, the recommended next run is the
[corrected Cartpole diagnostic campaign](docs/methods/supermimic.md#corrected-budgets-and-cartpole-diagnostic-rerun):

```bash
uv run --no-sync python -u -m tools.run_playground_sweep \
  --config configs/research/playground_cartpole_diagnostic.json --run
```

It runs Balance/Swingup pilots with enforced common budgets and derivative
diagnostics, proceeding to five seeds only when both methods pass a task's pilot.
