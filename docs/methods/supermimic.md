# SuperMimic research track

The [nominal DLO trial](#nominal-dlo-analytic-gradient-trial) tests the analytic
rollout mechanism inside the existing insertion learner.

This is an independent, from-scratch implementation of the learning mechanism in
[SuperMimic](../../notes/super-mimic.pdf), sections 3 and appendices A–D. It is a
research adaptation to reaching and dexterous manipulation. It does not reproduce
the humanoid experiment, its scaling law, GPU-hour reduction or physical transfer.
No convergence or performance advantage has been established by the CPU checks.

## Method isolation

The canonical DP → recursive DRLR → RMA path and its sparse WorkbenchReach task
are unchanged. The new `learning/supermimic/` package implements model fitting,
analytic actor updates, matched PPO comparisons, visual extensions and exports.
Physics and observation definitions live in `envs/supermimic_*.py`. All training
uses the existing `learning/reinforcement/task.py` boundary. Workflows use the
existing configuration, provenance, notifications and evaluation infrastructure.
There is no sibling checkout dependency. Generated assets, data and actors stay
in ignored directories.

| Mode (`supermimic.method`) | Experience and optimization |
| --- | --- |
| `supermimic` | Current-policy simulator data; autoregressive dynamics fitting; BPTT through a frozen learned model; soft survival and a terminal critic |
| `ppo_sim` | Squashed Gaussian PPO on simulator rollouts, with time-limit bootstrapping and episode-safe GAE |
| `ppo_wm` | Same model-fitting procedure; squashed Gaussian PPO on imagined rollouts, weighted by predicted survival |
| `visual_dagger` | A state teacher labels student-visited simulator states; teacher intervention decays to zero; a visual actor fits those labels |

The actor and critic are distinct. The model and critic may see privileged state
and physical context; the state actor sees the declared observation, and the RGB
actor sees only RGB, joint proprioception, the goal and previous executed command.
The RGB actor never receives object pose/velocity or physical context as numeric
features. Model fitting cannot update the actor; actor fitting freezes model
weights while retaining derivatives with respect to model inputs. Critic targets
are computed once per rollout, then frozen across critic epochs.

Replay keeps contiguous windows, never crosses an episode/reset, and partitions
whole environment lanes into training and holdout sets. Holdout states never seed
policy updates or fit models. Collection stores the executed action for dynamics
learning and separately stores the sampled pre-tanh action and likelihood for PPO.
Terminal and reset actor histories are zero. Physical termination labels are
separate from time limits: a timeout ends a replay window and GAE recursion, but
still bootstraps its final physical state.

## Benchmark contracts

| Task/contract configuration | State and task | Timing |
| --- | --- | --- |
| `supermimic_reach` | Dense, fixed-duration variant of WorkbenchReach. Position/velocity state; hidden gain/load context; origin goal. The original sparse task is untouched. | 0.5 ms physics, 2 ms control |
| `supermimic_hand_rotate` | Playground LEAP hand/model/reset distribution; commanded z angular velocity. Success requires one net revolution in the commanded direction. | 10 ms physics, 50 ms control |
| `supermimic_hand_reorient` | Same hand; a fixed quaternion goal per episode. Success means orientation error below 0.2 rad for 0.25 s. | 10 ms physics, 50 ms control |

The hand uses 16 incremental joint commands. Each requested physical increment
is clipped to ±0.5 rad, then the accumulated target is clipped to the actuator
position limits. Feedback is the realized increment in radians; normalized
history is that increment divided by 0.5. Imagined actuator processing uses the
same limits and updates accumulated targets analytically. The world state is:
23 qpos (16 joint angles, object xyz, object wxyz quaternion), 22 qvel (16 joint
velocities and the object's six free-joint velocities), and 16 actuator targets.
Quaternion predictions are projected onto the unit sphere. The state actor sees
qpos/qvel and the goal; previous executed action is appended by the learner.

Hand context is the per-episode cube mass and friction scale. Mass and inertia
scale together. Dense reward combines exponential orientation/velocity tracking,
object-position retention, command/velocity penalties, and a drop penalty; there
is no sparse success bonus. A drop below world z = −0.05 m ends the episode;
success is an evaluation event rather than a reset. Success and subsequent drop
are reported separately. The moving reference goal, rewards, action semantics
and success counters of upstream `LeapCubeReorient` are not reused unchanged.
These are versioned research variants, not scores on an unmodified Playground task.

Each actor export records the physical contract, ordered world-state layout,
frozen declared scales, architecture, observation mode, image dimensions/camera,
asset digest and actor digest. Loading rejects incompatible contracts/assets;
there is no legacy checkpoint conversion. A deployment actor uses
`observe_transition()` feedback and never advances command history in `act()`.

## Running the stages

Use the locked Python 3.11 environment. Preserve manually selected JAX CUDA
packages with `uv sync --frozen --inexact` and `uv run --no-sync`. All commands
below are previews until `runtime.dry_run=false` or an explicit `--run` is added.
Choose a fresh `hydra.run.dir` for every execution.

```bash
# Reaching implementation check; add runtime.dry_run=false to train.
uv run --no-sync python -m workflows.train_supermimic

# Fetch only the pinned Menagerie LEAP assets, into ignored data/.
uv run --no-sync python -m tools.fetch_research_assets
uv run --no-sync python -m tools.fetch_research_assets --run

# Contact check; use runtime.device=cuda with a matching JAX CUDA installation.
uv run --no-sync python -m workflows.train_supermimic \
  task=supermimic_hand_rotate contract=supermimic_hand_rotate supermimic=hand \
  task.env.menagerie_path=data/assets/mujoco_menagerie

# Main state-based benchmark.
uv run --no-sync python -m workflows.train_supermimic \
  task=supermimic_hand_reorient contract=supermimic_hand_reorient supermimic=hand \
  task.env.menagerie_path=data/assets/mujoco_menagerie

# Select either controlled baseline without changing task/observations/reward.
# Append supermimic.method=ppo_sim or supermimic.method=ppo_wm to that command.

# Visual deployment experiment: supply an exported state teacher when executing.
MUJOCO_GL=egl uv run --no-sync python -m workflows.train_supermimic \
  task=supermimic_hand_reorient contract=supermimic_hand_reorient \
  supermimic=visual_dagger \
  task.env.menagerie_path=data/assets/mujoco_menagerie \
  supermimic.teacher_manifest=runs/state_teacher/final/policy.json

# Direct RGB extension, through a learned differentiable image head.
MUJOCO_GL=egl uv run --no-sync python -m workflows.train_supermimic \
  task=supermimic_hand_reorient contract=supermimic_hand_reorient \
  supermimic=visual task.env.menagerie_path=data/assets/mujoco_menagerie
```

`supermimic=hand` fits 4 steps (0.20 s) and imagines 12 (0.60 s), rather than
blindly copying a step count from another control rate. The default reaching
configuration uses the paper's k=8, H=32 step counts, which at 2 ms correspond to
0.016 s and 0.064 s. It is a correctness exercise, not a tuned reaching recipe.
For the no-critic ablation set `supermimic.use_critic=false` on analytic training.
Sweep `window_steps` and `horizon_steps` explicitly, recording their seconds.

For quick CPU checks, reduce environment count, widths, batch and update counts.
A useful finite execution check (not a learning experiment) is:

```bash
JAX_PLATFORMS=cpu uv run --no-sync python -m workflows.train_supermimic \
  runtime.dry_run=false hydra.run.dir=runs/supermimic_smoke \
  supermimic.iterations=2 supermimic.num_envs=3 supermimic.holdout_envs=1 \
  supermimic.window_steps=2 supermimic.horizon_steps=3 \
  supermimic.warmup_steps=3 supermimic.collect_steps=2 \
  supermimic.batch_size=4 supermimic.model_updates=1 supermimic.critic_epochs=1 \
  supermimic.actor_widths=[8] supermimic.model_widths=[8] \
  supermimic.critic_widths=[8] supermimic.evaluation.episodes=2 \
  task.env.episode_length=6
```

## Vision experiments

DAgger is a visual deployment experiment, not proof of end-to-end visual
SuperMimic learning. Train a useful state teacher first, count its training cost,
then train the visual student. Both teacher manifest and actor bytes are hashed
in run provenance. Student evaluation always uses the student alone.

The direct RGB path fits an additional deterministic state/context/goal-to-image
network from rendered replay frames. The actor receives the predicted image
during imagination; return gradients pass through the frozen image network to
predicted physical state. Real simulator rendering supplies supervision and does
not need to be differentiable. Pixel reconstruction loss is logged separately.
This is a research extension of the paper and may fail on occlusion or produce
misleading visual derivatives even when reconstruction error is low.

Both visual paths use the marked Playground cube and remove the goal ghost from
images. Rendering currently uses a host MuJoCo renderer, including readback, so
rendering cost is included in collection/evaluation time. It is intentionally
simple and is not a claim of a GPU-rendering speedup. RGB observations and replay
can be expensive; the visual preset uses a smaller buffer/batch. Training assumes
an undelayed deterministic image head; sensor delay is an explicit evaluation
condition. Image queues and command history reset between episodes.

## Comparisons and diagnostics

Preview the supplied five-seed × three-method matrices:

```bash
uv run --no-sync python -m tools.run_matrix configs/research/supermimic_reach_matrix.json
uv run --no-sync python -m tools.run_matrix configs/research/supermimic_hand_reorient_matrix.json
```

Add `--run` to execute. The hand matrix selects CUDA explicitly and samples mass
in [0.8,1.2] and friction scale in [0.7,1.3] for every method. These are development
budgets and hyperparameters; tune each baseline reasonably before interpreting
performance. Equal iteration counts do not imply equal simulator or imagination
budgets. Compare both elapsed time and explicit transition budgets.

Training writes `metrics.jsonl`, periodic simulator episode files, `summary.json`
and `final/policy.json`. Logs distinguish collected simulator transitions,
model-fitting transitions, policy imagination transitions and simulator evaluation
transitions. Setup, explicit kernel compilation, first iteration, warmed iteration
average, total time and evaluation/diagnostic time are reported separately.
Time-to-target is total elapsed time at a passing evaluation, including evaluation
and diagnostic cost; `null` means the target was not reached. It is not a promise
of convergence. Model-only inference throughput is not end-to-end training speed.

Periodic progress episodes use seeds starting at 1,000,000 and never contribute
training data. For checkpoint selection and final claims, use the supplied
`configs/research/supermimic_hand_protocol.json`, with disjoint validation seeds
starting at 2,000,000 and test seeds starting at 3,000,000. It defines nominal,
held-out physical combinations, impulse, camera shift, dim lighting, occlusion
and two-frame image-delay conditions. Camera/image conditions affect visual
policies; they are controls for state actors. For example:

```bash
MUJOCO_GL=egl uv run --no-sync python -m workflows.evaluate \
  task=supermimic_hand_reorient \
  task.env.menagerie_path=data/assets/mujoco_menagerie \
  evaluation.policy_manifest=runs/hand/final/policy.json \
  evaluation.method=supermimic evaluation.training_seed=0 \
  evaluation.protocol=configs/research/supermimic_hand_protocol.json \
  evaluation.split=validation evaluation.condition=nominal
```

Select by validation success then return, freeze the actor, and run test once.
Use existing publication analysis on independent training seeds; do not bootstrap
individual evaluation episodes as though they were independent training runs.
Report drop rates, orientation/velocity error, time to success and return alongside
success. A zero-failure or scaling claim would require separate evidence.

Held-out replay diagnostics measure normalized open-loop state error at 1, k and H
steps, reward error and termination BCE. Missing episode-safe long windows are
reported as unavailable, not padded across resets. A separate fresh-reset probe
compares a short model-return gradient direction with simulator finite differences
and logs a model/simulator return gap. This probe is diagnostic: contact gradients
are nonsmooth, and one positive direction does not establish globally useful
Jacobians. The same errors are stratified by contact-activity changes, a slip proxy (object
linear speed above 0.05 m/s with a nonzero cube constraint wrench), and drops. These are
observable diagnostics, not ground-truth contact modes; inspect videos before
interpreting them as regrasp/slip classification.

## Intentional differences and remaining research work

The paper uses humanoid motion libraries, return-based reference reset sampling,
a 10-observation history, large 2048-wide networks, a cosine learning-rate schedule,
4096 environments, k=8 and H=32 at 20 ms control. This track uses goal-conditioned
manipulation/reaching, uniform task resets, current observation plus previous
executed command, smaller configurable networks, a constant learning rate, frozen
declared physical scales, and task-specific horizons/rewards. Reward and physical
termination are learned heads; physical observations are analytic. The hand's
known actuator accumulation is analytic and quaternions are projected. There is
no motion encoder/skill decoder or claim to reproduce motion-library amortization.

PPO uses full-rollout epochs and a Gaussian entropy regularizer before the tanh
transform. Baselines share the task and actor/value widths but need tuning before
a performance comparison. A shared frozen-model optimizer study is supported separately from the online
PPO-WM arm: point both `supermimic` and `ppo_wm` at the same exported
`supermimic.model_manifest=runs/source/final/world_model.json` and set
`supermimic.freeze_model=true`. Both start fresh actors/critics and preserve the
same model bytes. The architecture, outcome scaling, physical state, image and
asset contracts must match. Count the shared model's source training cost when
reporting total cost; no result for this study has been measured. The
existing benchmark protocol is configurable infrastructure, not measured results.

Actor exports are deployable; `training.msgpack` retains dynamics/value/image
parameters for inspection. It is not a crash-resumable trainer snapshot: replay,
simulator state and optimizer state are not exported. The existing recursive
learner's recovery remains intact. Full-budget learning campaigns, contact-regime
analysis, shared frozen-model comparisons, richer observation history, motion-data
scaling and real hardware transfer remain experiments to perform after these
implementation checks. Do not infer their outcomes from passing tests.

## Live training curves

New runs write TensorBoard scalars under their run's `tensorboard/` directory.
Start a separate server to keep the dashboard available after training ends:

```bash
uv run --no-sync tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

Open http://localhost:6006. Scalars use collected simulator transitions as the
step axis. Evaluation success and return appear only at evaluation intervals;
losses and budget/timing counters update every iteration. Nested model diagnostics
are included when available. Enable automatic reload in TensorBoard settings.

For runs started before TensorBoard logging was added, import their JSON metrics
and follow subsequent writes in another terminal:

```bash
uv run --no-sync python -m tools.watch_training runs/YOUR_RUN --follow
```

This backfills existing records, then tails complete JSON lines without restarting
training. Ctrl-C stops the watcher; imported curves remain available. Omit
`--follow` for a finished run. Imports require a fresh output directory to avoid
duplicate points; use `--output` to choose another directory if reimporting.
Imported events have import timestamps; use the logged `elapsed_seconds` scalar
for original training duration rather than TensorBoard's wall-time axis.

## Official Playground PPO reference

`workflows.train_playground_ppo` is a separate upstream reference experiment. It
calls installed Brax PPO with Playground's `wrap_for_brax_training` and unchanged
`LeapCubeReorient`, using the installed official 200M-step preset. This is the
training path used by the [official manipulation notebook](https://github.com/google-deepmind/mujoco_playground/blob/main/learning/notebooks/manipulation.ipynb).
It does not use the custom `ppo_sim` implementation or the fixed-goal hand variant.

```bash
# Preview; no simulation/training or downloads.
uv run --no-sync python -m workflows.train_playground_ppo

# Train the official reference on GPU, with seed 1 as in the notebook.
JAX_DEFAULT_MATMUL_PRECISION=highest uv run --no-sync python \
  -m workflows.train_playground_ppo \
  runtime.device=cuda runtime.dry_run=false
```

Fetch assets first with `tools.fetch_research_assets --run` if needed. The loader
only redirects the upstream asset lookup to the existing local meshes during
construction. It does not change rewards, observations, actuator logic, goal
updates, success counters, or randomization. The default uses Warp; select
`task.impl=jax` for the MJX JAX implementation. No additional domain randomization
is enabled, matching the notebook's training call. Brax chooses device placement;
the launcher rejects a backend inconsistent with `runtime.device`.

The explicit recipe is in `configs/train_playground_ppo.yaml`: 8192 environments,
40-step unrolls, 32 minibatches, four update passes, normalized observations,
512/256/128 actor and critic layers, and a privileged critic. Tests compare the
preset with the installed Playground version. `reference_config.json` records
upstream environment settings, package versions and source hashes. Brax may round
the requested transition budget up to complete training batches. Logging occurs
approximately every million transitions and evaluations at the upstream schedule.

TensorBoard reads `runs/` as before. Track `eval/episode_reward` and upstream
success-related episode metrics, plus training losses. These are upstream metrics,
not the fixed-goal task's binary success rate. Finishing the budget is not a
success gate; `summary.json` records budget completion without claiming convergence.

Native Brax checkpoints (including network configuration and normalization) are
saved under `checkpoints/` at training evaluation epochs. Reload with
`learning.baselines.playground_policy.load_reference_policy(run_directory, step)`,
which returns the upstream environment and inference function. It verifies package
versions and environment settings, rebuilds the network from the recorded recipe,
and loads native Brax arrays. This avoids Brax 0.14.2 convenience-loader bugs with
null initializers and serialized observation shapes. It does not convert weights.
Use `envs.playground_baseline.upstream_clip_keyword()` around upstream environment
stepping with the locked JAX version. These checkpoints are
not project `policy.json` bundles and cannot be used with the project's generic
policy viewer/evaluator. They are also not full simulator/optimizer crash recovery.

This reference intentionally preserves upstream requested-action history and
wrapper/reset behavior rather than imposing the project's executed-action
contract. It is isolated from the project's Task-based learning and deployment
paths; no project contract is claimed for these artifacts. The canonical
DP/DRLR/RMA and SuperMimic contracts remain unchanged. Comparing SuperMimic to this
reference still requires a subsequent task-alignment experiment; reward or success
numbers from the existing fixed-goal variant are not directly comparable.

The locked Brax 0.14.2 still calls `jax.device_put_replicated`, removed in locked
JAX 0.10.2. A scoped adapter supplies JAX's documented `device_put`/`NamedSharding`
replacement only to Brax's trainer module during training. It preserves the
leading replica axis, restores the module binding on exit, and does not modify
installed packages or PPO equations. This implementation compatibility adjustment
is recorded in `reference_config.json` and regression-tested.
The installed Playground orientation-error code also uses the removed JAX
`clip(a_max=...)` spelling. A scoped environment-module adapter translates it to
`clip(max=...)` with the same numerical operation. Both adapters are API-only;
the upstream task and training equations are retained.

Validation on 2026-10-29: the RTX 5090 completed a bounded 327,680-transition run
with the full 8192-environment preset, full network sizes, 1000-step evaluation
horizon, official optimizer settings and native checkpoint export. Only total
training steps and evaluation count were reduced. It finished in approximately
49 seconds including setup/compilation and evaluations. This establishes execution
and capacity, not convergence or a full-run timing prediction. Checkpoint reload
produced a finite 16-command policy output. A separate tiny 16-transition run
exercised the same training/export path.

## Convergence pilot and matched-task campaign

Continue the completed PPO actor toward a **cumulative** one-billion-transition
budget (the directory below is an example; select the source run explicitly):

```bash
JAX_DEFAULT_MATMUL_PRECISION=highest uv run --no-sync python \
  -m workflows.train_playground_ppo --config-name train_playground_ppo_pilot \
  runtime.device=cuda runtime.dry_run=false \
  continuation.run=runs/playground_ppo/2026-10-29/11-19-07
```

Without `continuation.run`, this recipe trains a fresh seed for one billion
transitions. Continuation restores actor, critic and observation-normalizer
parameters from the latest numeric checkpoint, or `continuation.step=<local step>`.
**Optimizer, simulator and RNG state restart. This is a warm start, not exact
training recovery.** Package versions, upstream environment settings and PPO
settings (except budgets/evaluation counts) must match. Source weights remain
unchanged; their hash and cumulative prior transitions/time enter the new run's
provenance. All native checkpoint directory names remain local training steps;
metrics and selection metadata also record cumulative steps. Never mix warm-start
pilots into independent-seed results without accounting for their source cost.

The official PPO launcher defaults `XLA_PYTHON_CLIENT_MEM_FRACTION=0.5`
before importing JAX, leaving headroom for Warp collision buffers on the 32 GiB
GPU. An explicit environment setting takes precedence. Unlike the initial pilot
implementation, validation reuses one compiled evaluator with policy parameters
as dynamic inputs; it does not create another Warp-backed executable at each
checkpoint. This changes resource management, not PPO or evaluation settings.
After an allocation failure, use `continuation.run=<failed run directory>` to
recover its latest saved weights toward the same cumulative target. Do not reuse
the failed output directory. Validation selection and plateau history start anew
in the continuation run; retain earlier run artifacts when reviewing the pilot.

The pilot evaluates the deterministic policy on 128 fixed validation seeds starting
at 2,000,000, for up to 1000 controls, about every 10M simulator transitions.
Brax rounds intervals/budgets to complete batches. Its normal stochastic evaluation
is also retained, with separate tags. `validation/mean_success_events`,
`validation/five_success_rate`, `validation/drop_rate`, `validation/mean_return`
and `validation/mean_duration_seconds` are computed before the first physical
termination, without autoreset. Evaluation uses the actual per-step success event,
never a sum of the cumulative success counter. Each validation saves episode rows.

`plateau.json` flags less than 0.1 improvement in the best mean success-event count
across a 100M-transition window. It is descriptive evidence for investigation,
not a significance test, automatic stop or success certificate. A flat failed
policy also produces a plateau. The pilot runs to its budget. Selection prioritizes
fraction achieving five successes, then mean success events, lower drop rate and
return. `selected_checkpoint.json` records the winning validation checkpoint;
it may retain the source checkpoint if continuation does not improve it.

After checkpoint selection is frozen, evaluate it on untouched test seeds starting
at 4,000,000 (the earlier exploratory audit used 3,000,000):

```bash
uv run --no-sync python -m tools.evaluate_playground_checkpoint \
  --run-dir runs/YOUR_PILOT_RUN --split test \
  --output runs/YOUR_PILOT_RUN/frozen_test --run
```

This tool defaults to preview without `--run`, refuses to overwrite results, and
also accepts `--manifest runs/YOUR_ALIGNED_RUN/final/policy.json` for aligned
SuperMimic policies. `--step` explicitly selects a native local checkpoint instead
of the saved validation selection. Do not use test results to select checkpoints.

The new `task=playground_reorient contract=playground_reorient supermimic=playground`
configuration delegates reset/step physics, observation noise, rewards, moving
goals and controller logic to unchanged upstream `LeapCubeReorient`. Its state
actor receives exactly the 57 upstream observation values, without an additional
previous-action feature; the critic receives the same 128 privileged values as
Brax. Policy outputs are bounded normalized commands delivered to the upstream
controller. Executed-command feedback is the realized motor-target increment
divided by 0.5; it is never assumed equal to a request at actuator limits.
Replay keeps both values. This task's dynamics/outcome model conditions on the
requested command because upstream rewards and command-memory features depend on
it, while execution history uses realized feedback. Upstream delayed observation
features are retained, while separate learner execution history resets normally.
The original fixed-goal task and its action contracts are unchanged.

The world state includes qpos/qvel, motor targets, dynamic target quaternion and
velocity, two command-memory vectors, and the actual privileged observation
(which includes the noisy actor observation). Dynamic goals are part of the
predicted state, never frozen over imagined rollouts. Motor accumulation,
command-memory updates and quaternion projection are analytic. Observation noise
and random goal progression are approximated by the deterministic model's
conditional mean; this is a research limitation, not an exact stochastic simulator.
All aligned methods use the same raw actor/critic inputs and fresh evaluation.

The **official Brax PPO reference** remains distinct from the **matched custom
PPO-Sim/PPO-WM/SuperMimic optimizer comparison**. Official PPO uses running
normalization and Brax minibatching; the three custom arms share their fixed
input scales and implementation. Including the custom PPO-Sim control prevents
attributing all official-versus-custom implementation differences to the world
model. World-model settings are development presets and need tuning before final
claims; task alignment does not establish that these methods learn.

Preview five fresh seeds of official PPO and the 15 matched-method runs:

```bash
uv run --no-sync python -m tools.run_matrix configs/research/playground_ppo_five_seeds.json
uv run --no-sync python -m tools.run_matrix configs/research/playground_matched_methods_five_seeds.json
```

Add `--run` only after the pilot/tuning stage. The matrices never warm-start one
training seed from another. Report every seed, simulator/model transition counts,
validation-selected test outcomes and total elapsed cost. The matched development
budget is approximately one billion collected simulator transitions (including
held-out model lanes); learner-only transitions are reported separately.

## Brax PPO + SuperMIMIC pilot

The comparable augmented pilot now uses the same Brax PPO policy/value networks,
real rollouts, normalization, minibatches, PPO loss, Adam optimizer, evaluation
and 1B real-transition budget as `train_playground_ppo_pilot`. Launch a fresh run:

```bash
JAX_DEFAULT_MATMUL_PRECISION=highest uv run --no-sync python \
  -m workflows.train_playground_ppo \
  --config-name train_playground_ppo_supermimic \
  runtime.device=cuda runtime.dry_run=false
```

The default remains dry-run without `runtime.dry_run=false`. This is a development
pilot, not a validated improvement or a paper-exact reproduction. Do not start the
five-seed augmented campaign until validation performance and model diagnostics
justify freezing these auxiliary settings. No baseline checkpoint is loaded; a
warm-start from the trained baseline would invalidate the from-scratch budget
comparison. Recovery from an interrupted augmented run is supported as an
explicit warm start (see below).

The installed Brax module is untouched. `learning/baselines/vendor/brax_ppo_train.py`
is the Apache-2.0 Brax 0.14.2 training loop with optional hooks for augmentation
state initialization, rollout extras, a post-PPO update and model sidecar saving.
Its original source SHA256 is in the file header. With augmentation disabled,
a regression compares its trained policy, critic and normalizer arrays exactly
against the installed trainer. The baseline launcher still calls installed Brax.
The auxiliary state is not mixed into native policy checkpoint arrays.

After every real PPO batch, the extension inserts 512 sampled four-step windows
into an 8192-window replay, then performs ten model updates of 256 windows. The
model learns scaled 228-dimensional state dynamics, reward and physical terminal
probability. Targets are captured before the outer autoreset; losses stop after
a terminal or timeout. The last 12.5% of rollout trajectories are reserved for
model diagnostics and excluded from model replay. These trajectories still
participate in ordinary PPO; policy validation/test episodes remain separate.
Requested commands drive the model because upstream control memory/reward depend
on them; actual executed increments are recorded separately. Physics, upstream
observations, reward, moving goals and action semantics are unchanged.

After 5M real transitions, each batch also applies one auxiliary actor update
through twelve learned steps from 256 replay starts. This maximizes discounted
predicted rewards plus the Brax critic bootstrap with soft terminal survival.
Model/critic parameters are frozen for that derivative, but their input
Jacobians are retained. A separate clipped Adam optimizer updates the same actor
at 3e-5; the ordinary Brax PPO optimizer remains at 3e-4. The auxiliary objective
weight is 0.1. The critic is trained only by real PPO data. Imagined policy/value
inputs are bounded to the real normalizer mean plus/minus five standard
deviations, including fixed zero-variance channels. This prevents extreme critic
extrapolation observed in the initial capacity check; it does not alter actual
policy inputs or real-data normalization. Observation noise and goal evolution
are approximated by the learned deterministic model. These are intentional
pilot design choices, not claims of fidelity to the paper's humanoid settings.

Runs are written under `runs/playground_ppo_supermimic/`. TensorBoard monitoring:

```bash
uv run --no-sync tensorboard --logdir runs/playground_ppo_supermimic \
  --host 127.0.0.1 --port 6009 --reload_interval 5
```

Use the same `validation/*` performance tags as the baseline, and inspect
`training/supermimic/holdout_state_loss`, `holdout_reward_loss`,
`holdout_terminal_loss`, `actor_grad_norm`, and `rejected_actor_update` under the
same prefix. Nonfinite augmentation metrics fail the run explicitly. The root
`supermimic/imagined_transitions` and `supermimic/model_fit_transitions` tags give
exact cumulative counts at each checkpoint; the analogous `training/` tags are
epoch averages. Model-fit counts are sampled training slots, including replay
reuse and masked sequence tails, not additional simulator transitions.
`simulator_transitions` counts real training transitions only, as in the baseline;
fixed validation/evaluation transitions are excluded in both methods. Total
elapsed time and Brax training wall time include model fitting and analytic
updates; separate stage timings are not instrumented. Final counters are also
saved in `summary.json`.

Native actor/critic/normalizer checkpoints and `selected_checkpoint.json` retain
the existing evaluation format. `world_models/<step>.msgpack` stores learned
model parameters, auxiliary optimizers and counters for auditing; it omits
transient replay and is not an exact-resume artifact. Evaluate the frozen chosen
policy with `tools.evaluate_playground_checkpoint --run-dir <run> --split test
--episodes 128 --output <run>/held_out_test --run`, just as for PPO.

### Recovering an interrupted augmented pilot

Pass `continuation.run=<interrupted augmented run>` to the same launcher. It
restores the latest native actor/critic/normalizer checkpoint plus the matching
world-model sidecar, auxiliary optimizer states and cumulative augmentation
counters. Model settings and versioned state/asset contracts must match exactly.
PPO optimizer, simulator, RNG and replay restart; this is not exact resumption.
The first 5M additional real transitions refill replay and refit the model before
auxiliary actor updates resume. All additional real transitions count toward the
same cumulative budget. Keep this interrupted pilot separate from fresh seed
campaigns, and review validation selections across the source and continuation.

The augmented launcher synchronizes and clears the pinned MJX Warp FFI CUDA graph
cache before and after validation. These graphs are keyed by device buffer
addresses and can retain collision workspaces across epochs. Clearing at host
boundaries limits retention without changing the task or PPO equations; graphs
are recaptured when needed. This addresses a long-run allocation failure during
evaluation at 640M transitions, which the earlier short capacity check missed.

## Active compute-efficiency pilot: learned-simulator actor–critic

The earlier `train_playground_ppo_supermimic` campaign is a **hybrid ablation**:
it retains every real-data PPO update and adds model work. It is not the
paper-style compute-reduction experiment and should not be used to claim that
SuperMimic's principal efficiency mechanism has been tested.

The corrected entry point is:

```bash
JAX_DEFAULT_MATMUL_PRECISION=highest uv run --no-sync python \
  -m workflows.train_supermimic_playground \
  runtime.device=cuda runtime.dry_run=false
```

This is one fresh, bounded pilot, not a five-seed campaign. It stops at 30 minutes
of total elapsed time (checked at iteration boundaries), or 20,000 iterations.
The final validation, checkpoint and gradient probe can extend the time limit. Initialization,
compilation, model fitting and diagnostics all count against that limit. It does
not inherit the hybrid's one-billion-transition stopping rule. No convergence or
wall-clock improvement is assumed. The default remains dry-run without the
execution override.

`learning/supermimic/playground.py` reuses the existing analytic survival-return
and lambda-target objectives and the validated world-model/replay utilities. It
never calls a PPO loss or the hybrid update. Every iteration collects eight
controls from 1024 upstream environments (8192 real transitions), inserts 1024
four-step windows into GPU replay, and fits ten batches of 512 windows. Following
50 model-only warmup iterations, it differentiates one 1024-by-16 imagined rollout
batch to update the actor. The critic is fitted exclusively to stopped-gradient
lambda targets from those same imagined rollouts, with survival weighting, five
epochs and four shuffled minibatches per epoch. Real data trains the dynamics and
observation normalizer; it supplies no PPO actor/critic loss. Model diagnostics
reserve the same disjoint environment lanes as the hybrid model fitter.

The task physics, observations, rewards, timing, native Brax network factory,
policy/value layer sizes and normalization, and upstream episode/autoreset
wrappers remain the baseline's. Simulator exploration is deterministic policy
plus external Gaussian action noise, as in the paper-style algorithm. The actor
uses clipped Adam with beta=(0.9,0.95); the critic uses clipped Adam. Both learn at
2e-4. The single-interface hand model, four-step fitting window, sixteen-step
imagination, learned reward/terminal heads, deterministic approximation to noisy
observations, and bounded imagined network inputs are explicit adaptations, not
a reproduction of the paper's humanoid settings. World-model parameters are held
fixed during policy differentiation; input Jacobians remain live.

The first warmup produces `rollout_benchmark.json`: model and MuJoCo forward
rollouts use identical starting states, batch sizes, horizons, zero command
sequences and matmul precision. Cold/compile time is separated from repeated
synchronized forward timings. This **does not include policy backward or model
fitting**, so a rollout speedup alone is not a training speedup. Separate
`gradient_probe.json` and `final_gradient_probe.json` files check a learned action-gradient direction against short
physical rollouts from training states; contact-sensitive finite differences are
a diagnostic, not a guarantee of useful policy gradients. Benchmark/probe
simulator transitions are counted separately and their full costs enter elapsed
time. Checkpoints retain the native evaluation-loader format.

TensorBoard:

```bash
uv run --no-sync tensorboard --logdir runs/supermimic_model_based \
  --host 127.0.0.1 --port 6011 --reload_interval 5
```

Inspect `time/collection_seconds`, `time/model_fit_seconds`,
`time/actor_critic_seconds`, `model_based/holdout_state_mse`,
`model_based/holdout_reward_mse`, `model_based/actor_grad_norm`,
`model_based/critic_loss`, and the unchanged `validation/*` tags. Phase times are
synchronized cumulative measurements including first-call compilation; explicit
kernel compile times are also saved. Validation is every 250 iterations on the
same 128 seeds and 1000-control horizon. Never hide model fitting or compilation
when comparing total cost. Also compare training-only time because the original
PPO runs include additional stochastic evaluations and different checkpoint
cadence; a saving in evaluation overhead is not an algorithmic training speedup.

The pilot records a prospective target of >=6 mean reorientations, >=90% of
episodes with five successes, and <=10% drops, sustained for three validations.
These are diagnostic comparison thresholds, not a universal task-solved claim.
Check the baseline with the same criterion before claiming a time-to-target win;
threshold crossing is only resolved at the evaluation cadence. Use validation
for pilot decisions and freeze the recipe before held-out evaluation. Do not
start five seeds until a pilot reaches comparable performance sooner with full
compute accounting. Pure-loop training continuation is intentionally unsupported;
native policy checkpoints can still be evaluated independently.

### Failed pure-model pilot: diagnosis, 2026-10-29

The `23-25-56` pilot was stopped at approximately 17.8 minutes, 10,220
iterations and 83.7M simulator transitions. It did not solve reorientation.
The selected checkpoint at iteration 4500 achieved one success in 128 validation
episodes, zero episodes with five successes, and a 4.7% drop rate: retaining the
cube was learned before useful alignment. The last completed validation had a
95.3% drop rate and no successes. The first logged critic loss above 1,000 was at
iteration 5270 (587 seconds); above 1,000,000 at 5700; above 1e12 at 7050.
This is an unstable training run, not evidence that more budget is needed.

An audit against [SuperMimic, sections 3.2–3.3 and Appendix D](https://arxiv.org/pdf/2610.28480)
found that the survival return, fixed lambda targets, actor/critic learning
rates and gradient clipping follow the stated method. The paper explicitly has
**no EMA target critic**. Adding one would be an experimental stabilization,
not a correction of a missing paper component. There are consequential departures:

- The paper separates noise-free observation prediction from sampled sensor
  noise. Our state includes noisy observations and learns their conditional
  mean as another residual state component, with no noise sampled in imagination.
  Redundant quantities such as joint angles, controller errors and physical
  joint positions are predicted independently and can become inconsistent.
- Paper equation 3 fits an unweighted squared-error critic objective. Our pure
  loop additionally weights that loss by cumulative survival. Correcting this
  discrepancy needs an isolated test; it is not established as the sole cause.
- Model fitting and holdout diagnostics cover four steps, while policy updates
  use sixteen. The paper uses eight and thirty-two respectively; longer
  imagination itself is intentional, but it requires demonstrated rollout
  stability. Our four-step holdout score did not establish that property.
- The replay holds only 8192 four-step windows rather than the paper's 1000
  steps per environment. Network sizes, model batch sizes and model learning
  rate also differ. Their individual causal contributions remain untested.

Frozen-checkpoint diagnostics replayed the same sixteen-step action sequence
through the learned model and MuJoCo from the same physical starts, and separated
the actor objective into reward and critic-bootstrap contributions. The probe
also recomputed the actor gradient with its bootstrap removed, without updating
any parameters. Imagined states violated exact observation identities and could
produce enormous reward/value predictions despite modest short-window error.
Clipping imagined network inputs to five standard deviations did not prevent
the critic from assigning implausible values to those inputs. Removing the
bootstrap substantially reduced the gradient norm at a failing checkpoint.
These findings support a feedback loop between inaccurate imagined states and
critic extrapolation; they do not isolate one hyperparameter as the root cause.

In the archived probe with `JAX_DEFAULT_MATMUL_PRECISION=highest`:

| Checkpoint iteration | Diagnostic finding |
|---|---|
| 4500 | Reward return -0.94, bootstrap contribution -0.69; no comparable value explosion in this sample. |
| 7500 | Actor-gradient norm 1370.6 with bootstrap versus 10.56 without it; maximum final imagined value 124.8M. |
| 10000 | Mean reward-only sixteen-step return 23,270.5; maximum final imagined value 453.1M. |

The native task has per-step reward at most `100 + (5 + 0.5) * 0.05 = 100.275`:
the other configured reward terms are nonpositive. With discount 0.99, even
success on every step gives a sixteen-step return below 1,490 and an
infinite-horizon return at most 10,027.5. The late predictions violate these
loose upper bounds, independently of any interpretation of task convergence.
At iteration 10000, removing the bootstrap does not remove the large gradient:
the learned reward itself is already invalid. Fixing only critic optimization
would therefore leave a demonstrated model failure. These sampled diagnostics
are not an exact replay of the recorded training-gradient values.

The diagnostic uses 128 fresh simulator lanes, a 64-control collection prefix,
and separate diagnostic seeds starting at 8,000,000. It does not reconstruct
the original training replay, which was not checkpointed. No policy is selected
from these probes, and no held-out test episodes are used. Raw measurements and
the standalone probe are saved under this run's `diagnosis/` directory. Outlier
values on imagined trajectories must be interpreted together with survival
weights; a maximum alone is not an actor's expected return.

Before another training pilot:

1. Introduce a versioned model contract that separates sensor noise and enforces
   known state/observation identities, while preserving the native task used by
   PPO and evaluation. Compute known outcome terms analytically where practical
   and constrain learned outcome heads to physically admissible ranges.
2. Correct the critic-loss discrepancy and expose reward returns, bootstrap
   contributions, value/target distributions, and per-horizon model error.
   A bootstrap-disabled run is a diagnostic ablation, not a proposed permanent
   substitute for the critic.
3. Qualify held-out rollouts and local gradient directions at the actual
   imagination horizon before enabling unrestricted actor updates. Add early
   stopping on clearly invalid model/value predictions; checking only NaN/Inf
   lets enormous finite losses continue.
4. Run a bounded stability ablation, then one performance pilot. Only return to
   the five-seed time-to-target comparison after comparable task performance.

These are proposed repairs, not implemented or validated remedies. Existing
training code and checkpoints remain unchanged by this diagnosis.

### Corrected V2 model and bounded stability run, 2026-10-30

The repairs proposed above are now implemented for the pure model-based
launcher. Start the next **ten-minute stability experiment** with:

```bash
JAX_DEFAULT_MATMUL_PRECISION=highest uv run --no-sync python \
  -m workflows.train_supermimic_playground \
  --config-name train_supermimic_playground_stability \
  runtime.device=cuda runtime.dry_run=false
```

The default remains a dry-run without `runtime.dry_run=false`. This is a fresh
run, with no policy or model inherited from the failed pilot. It stops at 600
seconds, 10,000 iterations, or a stability failure. Compilation counts toward
the limit; final evaluation/checkpointing can extend it. This command does not
start a convergence or five-seed campaign.

`envs/playground_model_v2.py` owns a version-two model contract. It extracts
noise-free targets from native privileged observations, while collection and
evaluation keep the original noisy observations. The imagined policy receives
fresh joint, position and quaternion noise with the native distributions. Joint
angle and joint-error noise share the same sample. The noisy actor observation
also fills the first 57 entries of the critic observation, as in Playground.

Controller targets and histories, normalized quaternions, finger forward
kinematics, palm/cube relative pose, velocity transforms, and inactive
perturbation channels are reconstructed from the model's predicted physical
state. Known sensor identities no longer depend on independent learned
outputs. Goal progression follows the native observation-before-goal-update
order, with external uniform goal-velocity draws during imagination. Model fits
condition on logged goal-velocity draws. These are surrogate predictions, not
an assertion that an approximate learned physical state exactly reproduces
every native sensor at every integration phase. The native simulator, deployed
policy interface, reward, termination and baseline PPO remain unchanged.

The model still learns its reward and terminal heads. Its reward is smoothly
upper-bounded at the native maximum, 100.275, with no artificial lower bound.
The task constructor checks the reward assumptions. Model fitting now uses
eight-step windows at learning rate 2e-4. The critic loss is unweighted mean
squared error against fixed lambda targets, matching paper equation 3; there
is still no target critic. Actor gradients include sampled sensor noise and
the frozen critic's input Jacobian.

Every 25 iterations the model is tested on sixteen-step logged-action rollouts
from collection lanes excluded from model replay. The collection length is
therefore sixteen controls. Policy updates require three consecutive passing
checks and at least 100 warmup iterations. Checks require normalized physical
RMSE <=0.25, clean observation RMSE <=0.25, reward RMSE <=2, terminal BCE <=0.2,
and maximum absolute scaled state <=100. These are declared engineering gates,
not paper thresholds or proof of useful policy gradients. Errors at steps
1, 4, 8 and 16 are logged separately. The finite-difference gradient probe now
uses the full sixteen-step horizon; its sign remains a diagnostic rather than
a reliable pass/fail statistic for contact-sensitive physics.

Failure to qualify by iteration 1000 ends the run. A failed check suspends actor
updates immediately; three consecutive failures after actor training has begun
end it. Candidate actor/critic updates are rejected **before parameters or
optimizer states are committed** if diagnostics are nonfinite or exceed the
configured state, reward, value, target, loss or gradient limits. Negative-value
and gradient/loss limits are conservative engineering limits, not mathematical
task bounds. A rejection saves `stability_failure.json`, evaluates the retained
policy, and records the reason in `summary.json`. Rejected imagined computation
still counts toward timing and transition accounting.

`summary.json` distinguishes passing numerical checks from having enough
training to assess stability. `stability_passed` requires at least 100 accepted
actor updates, current model qualification and no rejection. A budget exhausted
mostly in model warmup is therefore not reported as a passed stability run.

Inspect `model_based/qualified`, `model_based/actor_updates`,
`model_based/rollout_*`, `model_based/reward_return`,
`model_based/bootstrap_return`, `model_based/value_abs_max`,
`model_based/target_abs_max`, and `model_based/updated_value_abs_max` alongside
the native policy validation metrics. Model-only warmup is not policy learning.

```bash
uv run --no-sync tensorboard --logdir runs/supermimic_stability \
  --host 127.0.0.1 --port 6011 --reload_interval 5
```

V1 world models are incompatible with this representation despite equal array
dimensions. Pure-loop continuation remains unsupported; V1 native deployment
policies can still be evaluated using their original metadata. A completed
bounded check establishes neither convergence nor a training-time advantage.

Verification: the full CPU suite passed (134 tests), followed by seven targeted
tests including two additional regressions for V1 rejection and late-horizon
drift. Native wrapper parity is checked for both V1 and V2. The bounded GPU
check `runs/supermimic_v2_qualification` qualified at iteration 925 and executed
one actor/critic update before its 300-second training limit. Its measured
elapsed time including final checks was 316 seconds. This exercises the actual
1024-environment, 512-wide model path but does not establish sustained stability.
The local sixteen-step action-gradient probe still gave a negative simulator
directional slope; gradient fidelity and task improvement remain open
experimental questions. Do not infer learning success from the model gate.

## Gated Playground difficulty sweep

The implemented runner compares native Brax PPO with the learned-simulator
analytic actor/critic on six tasks. **The SuperMimic arm performs zero PPO
updates:** simulator collection fits the model; imagined trajectories train
actor and critic. This replaces the earlier hybrid arm that retained all PPO
work. The research question is total wall time to comparable real-simulator
performance, including model fitting, compilation and validation. No speedup or
convergence has been established for this new sweep.

Run the complete gated campaign from the repository root:

```bash
uv run --no-sync python -m tools.run_playground_sweep --run
```

Omit `--run` for a side-effect-free plan. The default specification is
`configs/research/playground_difficulty_sweep.json`. It contains all budgets,
thresholds, seeds and model settings. The runner fetches any missing LEAP/Go1
meshes from Playground's pinned Menagerie commit. CUDA dependencies are preserved
with `--no-sync`.

| Task | Real-transition ceiling, each method | Wall-time ceiling | Validation target |
|---|---:|---:|---|
| CartpoleBalance | 60M | 30 min | Mean return / 1000 >= 0.90 |
| CartpoleSwingup | 60M | 30 min | Mean return / 1000 >= 0.85 |
| WalkerWalk | 60M | 60 min | Mean return / 1000 >= 0.80 |
| Go1JoystickFlatTerrain | 200M | 120 min | Survival >= 90%, planar speed RMSE <= 0.25 m/s |
| LeapCubeRotateZAxis | 200M | 120 min | Survival >= 90%, mean signed z rotation >= 1 turn |
| LeapCubeReorient | 1B | 120 min | Mean events >= 6, five-event rate >= 90%, drops <= 10% |

These are declared experiment targets, not upstream certificates of convergence.
Episodes last 1000 controls, except RotateZ (500). Rotation integrates signed
native z angular velocity; it is not a count of completed orientation goals.
Go1 commands are fixed at `[0.5, 0, 0]` m/s, m/s, rad/s, with nominal physics and
no pushes. These tasks form a capability progression; increasing measured
simulation cost or learning difficulty is not assumed.

Each task first runs both methods on pilot seed 100. **Both pilots must meet the
target at three consecutive validation checkpoints and pass the final test**
before its main seeds 0–4 start. A failed pilot stops the campaign with a nonzero
exit status and records `status.json`. Main runs that exhaust their budget are
retained as censored outcomes; they do not acquire a speedup ratio. A complete
campaign contains 12 pilots plus 60 main runs, executed sequentially on one GPU.
The wall-time limits are checked at training/evaluation boundaries; an in-flight
compilation, training epoch or final test can extend elapsed time past the limit.
The corrected scheduler rounds transition ceilings down to a complete common
batch and never intentionally exceeds them. Evaluation checkpoints use the same
common-batch alignment for both methods; the resolved counts are printed before
launch and saved in each job's `contract.json` and `summary.json`.

Validation uses 128 fixed seeds starting at 2,000,000; final testing uses 128
seeds starting at 4,000,000. The final test loads the selected serialized policy
and never selects checkpoints. Both methods use the same task, horizon, reward,
network architecture, evaluation targets and seed sets. PPO settings come from
the installed Playground presets, with explicit sweep budget/evaluation overrides.
Model-based training uses that task's discount and reward scaling, 1024 real
lanes, 256-wide model layers (512 for reorientation), an 8-step fitting window
and 16-step imagination/qualification horizon. Model holdout lanes never enter
replay. Full-horizon model checks gate analytic updates; nonfinite or unstable
updates are rejected before committing parameters.

Intentional task/implementation differences from the prior hand runs and native
examples are recorded in each job's `contract.json`:

- Go1 and RotateZ sensor noise is disabled identically for both arms. The first
  five tasks use a clean observation-space model with explicit task memory.
  Cartpole reward is analytic; its sine/cosine pair is projected to unit length.
  Go1 includes current contact memory, feet timers/peaks and base height; repeated
  observation channels, commands and action histories are tied analytically.
  Walker includes root/joint positions in model state. These are approximate
  surrogate representations, not exact physical simulators or a reproduction of
  all paper settings. They still require pilot qualification and learning results.
- Reorientation retains the tested V2 physical/geometry model and external native
  observation noise, including separate full-horizon physics and observation
  RMSE gates at 0.25. Earlier V1 world models and historical baseline runs are not
  silently reused or treated as matched results for this campaign.
- Both arms pass normalized **executed** commands to native history, accounting
  for actuator clipping. Cached resets restore task memory as well as physics and
  observations. Native reward/control timing otherwise remains unchanged. Model
  targets preserve the physical terminal transition before reset; horizon
  truncation is not learned as physical termination.
- The comparison is PPO versus SuperMimic-style analytic actor/critic. It does not
  isolate only the simulator: the policy optimization rule also differs. A PPO
  trained entirely in the world model would be an additional ablation.

Live curves are grouped by task, stage, method, seed and attempt:

```bash
uv run --no-sync tensorboard --logdir runs/research/playground_difficulty_v1 --port 6006
```

Use TensorBoard's **Relative** horizontal axis to inspect wall-clock progress.
`elapsed_seconds`, `simulator_transitions`, `imagined_transitions`, model fitting
counts and validation metrics are also in each `metrics.jsonl`. The sweep updates
`results.csv` and `comparison.json` after each completed job. Ratios are PPO time
to target divided by SuperMimic time to target, only for matching main seeds where
both arms reach and independently confirm their target. Per-run total time and
evaluation transitions are reported separately. A forward-model throughput gain
alone is never labeled an end-to-end training speedup.

Re-running the same command skips completed jobs. Interrupted jobs restart from
scratch in a new `attempt_NNNN` directory; this is job-level recovery, not restoration
of in-flight replay/optimizer state. Execution failures require `--retry-failed`.
A completed failed pilot stays failed; diagnose it and use a new configuration
and `--output-root` for the next experiment. Config/source/package changes are
rejected in an existing output root. Source snapshots and fingerprints prevent
mixing settings across seeds. Old attempts, checkpoints and logs are preserved.

### Unattended 24-hour campaign

For a machine available for approximately one day, use
`configs/research/playground_difficulty_unattended.json`. This is a separate
experiment/output root; it does not mix revised budgets with prior results.

```bash
uv run --no-sync python -u -m tools.run_playground_sweep \
  --config configs/research/playground_difficulty_unattended.json --run
```

Run this foreground command inside your own tmux session to survive terminal
disconnection. The machine must remain running; it does not restart after reboot.

The per-run real-transition ceilings are 120M for each Cartpole task and
WalkerWalk, 400M for Go1, 200M for RotateZ, and 1B for reorientation. These are
at least twice the installed Playground PPO defaults; the hand reorientation
budget also has prior local learning evidence. Both arms receive a one-hour
training wall-time allowance per job and stop early on the declared repeated
validation target. These are research training budgets. The short GPU smoke
runs used to verify implementation were not convergence experiments.

Model qualification gets up to 5000 iterations (81.92M collected transitions at
1024 lanes × 16 steps), versus 1000 in the original pilot recipe. All error and
stability thresholds remain unchanged. Increasing this deadline gives fitting
more opportunity; it does not establish model accuracy or successful policy
learning. In particular, the SuperMimic arm remains an unproven method on these
tasks. Neither additional budget nor passing execution tests guarantees learning.

The unattended scheduling policy differs intentionally from the strict campaign:

- Run every task/method pilot first, then run main seeds in rounds across tasks.
  This provides coverage before spending the remaining window on extra seeds.
- A stable pilot that misses the performance target still receives five main
  seeds. Its miss remains a censored result, and performance thresholds do not
  change. One pilot alone is insufficient evidence to reject learning.
- A numerically unstable/unqualified model pilot, or a crashed pilot worker,
  skips only that task/method's main jobs. Its counterpart and other tasks
  continue. A main-worker failure also allows remaining seeds/tasks to continue.
- Worker watchdogs allow ten minutes beyond each job's one-hour soft limit for
  an in-flight epoch, compilation and final testing. The supervisor enforces
  the remaining 24-hour session deadline, whichever is shorter. It stops
  launching jobs during the final minute. Asset setup precedes this timer.
- At the session deadline, an unfinished worker is terminated and its attempt
  retained as `interrupted`. Re-running the same command starts a new 24-hour
  window, skips completed jobs and restarts that interrupted job in a fresh
  attempt. This remains job-level recovery; optimizer/replay state is not resumed.

The total experiment can exceed 24 hours; completion of all 72 jobs within one
session is not promised. A deadline-interrupted run has no completed evaluation
summary and is not counted as convergence or used in a speedup ratio.
`status.json` records the active job, failures, skips and session-budget stop.
`results.csv` retains those outcomes; it does not silently remove failed seeds.
Use `--retry-failed` only when intentionally retrying execution failures; stable
completed target misses are not retrained by that option.

Monitor this campaign with:

```bash
uv run --no-sync tensorboard --logdir runs/research/playground_difficulty_24h --port 6006
```

### Corrected budgets and Cartpole diagnostic rerun

The completed October campaign exposed a scheduling defect: deriving Brax's
`num_evals` from the requested interval while retaining its native reset count
made the full DMC schedule 589,824,000 transitions despite a 120M request. This
was larger than a single-batch overshoot. The saved campaign is retained as
evidence, but is not a matched-budget result. No SuperMimic run passed its full
target, so that campaign provides no end-to-end speedup evidence.

The corrected scheduler supplies exactly one PPO optimizer batch per callback,
preserving optimizer state throughout a single Brax training call. It sets
`num_resets_per_eval` to one when native explicit resets were enabled, or zero
otherwise. This intentionally changes the native epoch/reset schedule, without
changing PPO losses, architectures, batch sizes or learning rates. Expensive
validation is dispatched separately. Both methods use a common quantum equal
to the least common multiple of PPO's batch and SuperMimic's collection size.
The ceiling is rounded down to that quantum; the evaluation interval is rounded
down, with one quantum as its minimum. The final budget endpoint is evaluated
once even if it is not an interval boundary. Wall-time stops and failed model
guards can still end a job earlier. Evaluation and diagnostic simulator calls
are counted separately from the capped training transitions.

The recommended next experiment isolates Balance and Swingup:

```bash
uv run --no-sync python -u -m tools.run_playground_sweep \
  --config configs/research/playground_cartpole_diagnostic.json --run
```

This runs in the foreground and writes a fresh
`runs/research/playground_cartpole_diagnostic_v2` directory. It does not resume
or alter the old campaign. Omit `--run` to preview the schedule. The requested
ceilings are 120M for Balance and 600M for Swingup, equal for both methods.
The larger Swingup allowance accommodates the previous PPO runs that needed
approximately 590M transitions. Actual ceilings are 119,930,880 and 599,654,400;
validation occurs every 1,966,080 transitions, plus the initial/final checks.
The original targets, 128-episode validation/test sets, three consecutive
passes, model qualification and stability bounds remain unchanged.

All four pilots run before main seeds. A task gets its five-seed comparison only
if **both** pilots pass the full acceptance rule; a stable target miss also
blocks that task's main jobs. The other task's pilots still run. Each job has a
one-hour soft allowance and the campaign retains a 24-hour session limit.
Completion is not a promise of convergence; a blocked task is recorded as such.

At validation boundaries the SuperMimic arm probes 32 current states from the
excluded model-fitting lanes. It compares the model's one-step action derivative
against native MuJoCo central differences at epsilon 0.01 and 0.005, including
state-derivative cosine/RMSE, reward-derivative RMSE and finite-difference
sensitivity. Perturbations stay inside action bounds. It also records the
separate reward and critic-bootstrap actor-gradient norms and their cosine.
These measurements diagnose whether accurate predictions imply useful action
derivatives and whether the bootstrap dominates or opposes the reward gradient.
They do not establish long-horizon gradient accuracy or identify a cause alone.

Probes never enter replay, update parameters, change qualification decisions,
or use validation/test seed sets. They use a separate RNG key and record their
time and simulator calls under `time/diagnostics_seconds` and
`diagnostic_simulator_transitions`. They leave the actor objective unchanged;
this is a diagnostic rerun, not an asserted fix for SuperMimic learning.
`comparison.json` suppresses speedup ratios for diagnostic runs even if both
policies succeed. After the diagnostics establish a working configuration,
repeat with probes disabled in a fresh output root for timing comparisons.

```bash
uv run --no-sync tensorboard \
  --logdir runs/research/playground_cartpole_diagnostic_v2 --port 6006
```

Inspect `validation/normalized_return`, `validation/target_streak`,
`model/qualified`, `model/reward_return`, `model/bootstrap_return` and
`diagnostics/*`. `status.json` and `results.csv` retain pilot failures and skipped
seeds rather than presenting them as successful comparisons.
## Nominal DLO analytic-gradient trial

SuperMimic's revised manuscript reports reaching the released SONIC motion
tracker's return in three hours on one H100. The authors report separate
advantages from cheaper imagined steps and first-order policy gradients.
Their benchmark uses humanoid motion tracking on a motion library. The DLO
test measures its own physical transition count and stage wall time at the
independent insertion gate. [SuperMimic v3](https://arxiv.org/abs/2610.28480v3) ·
[Authors' timing comparison](https://supermimic.github.io/)

The trial pins the same nominal DR0 trainer revision, DP checkpoint and
successful-reference replay used by the categorical critic pilot. All arms
start fresh and retain 256 worlds, one 512-row critic update per warmup step,
two 512-row updates per joint step, a 100M real-training-transition cap and
the original real-simulator progress and promotion panels. A 95/100 screen
at the 5M-transition cadence triggers the disjoint 512-episode evaluation,
with at least 487 successes required. The evaluator uses 50 progress slots
and 64 promotion slots, with seed ranges starting at 2,027,090,900 and
2,026,090,900, respectively. All arms use these same ranges. Seed 76 runs
the arms in table order. Seed 77 reverses it.

| Arm | Additional actor updates after the native chunk |
| --- | --- |
| `native` | Original categorical DRLR learner |
| `q_only` | Deterministic actor gradients through the frozen twin critic on real replay observations |
| `imagined` | Gradients through four learned steps (8 ms), soft survival, and the same frozen twin critic at the final imagined observation |

The two refinement arms schedule opportunities at 1M then every 500k real
training transitions. Both allow 64 actor-only updates per opportunity and
reuse the native policy optimizer. The imagined arm fits a small residual
model on real executed commands and adjacent same-lane replay windows. The
model predicts the 51 observable fields, including force, and maintains the
previous executed action and fixed factor fields explicitly. A terminal or
reset successor cannot train dynamics, and time limits cannot label physical
failures. Sparse rewards use the task's living cost and bounded success bonus.
Imagined data stays outside both online and successful-reference replay.

The last 32 collection lanes are held out of model fitting. At each model
opportunity, held-out state and force errors must beat persistence, the
outcome Brier score must beat a constant-prior prediction, and at least 16
sampled success events must be present. Physical failure coverage is logged.
The real-simulator sensitivity check compares the model's one-step action
derivative with a central difference of normalized simulator observations
on live held-out lanes. At least eight probes must stay nonterminal and the
cosine must reach 0.2. Real DRLR uses all collection lanes and its own RNG.
Qualification probes use extra
physical steps, which are counted separately from the training budget.

An unqualified model skips the extra actor block. Report the actual number
of completed and qualified blocks, additional optimizer updates, imagined
steps, probe transitions and stage-to-gate elapsed time. The native wall clock
includes fitting, probe and refinement time, compilation, physical collection
and evaluation. An imagined arm that reaches acceptance without a qualified
actor block provides no timing evidence for SuperMimic. The `q_only` arm
measures whether the added actor optimization itself accounts for the benefit.
Real simulator collection remains part of every arm. This trial can establish
whether the analytic gradients help a DLO learner reach the gate sooner.

A CPU preflight fit the four-step model on the saved 1M-row rolling replay of
categorical seed 6. The final model initializes state predictions at
persistence. After one 256-update block it improved held-out force RMSE
(1.244 versus 1.309). State RMSE (0.332 versus 0.318) and outcome Brier score
(0.00679 versus 0.00661 for the class prior) remained above their baselines.
After four blocks, force RMSE was 1.250, state RMSE was 0.317, and the outcome
Brier score was 0.00656. The same 8,192 held-out windows contained 108 sampled
success events and zero physical failures. The four-block preflight narrowly
met the prediction criteria. Action sensitivity on live states remains a
separate check before analytic actor updates.

A separate CPU checkpoint rehearsal ran both refinement objectives on the
native categorical actor, twin critic and archived replay. Two optimizer
updates in each arm produced finite, nonzero actor parameter changes and
preserved the critic. The CUDA smoke checks the complete live path.

Preview and run from the test lab root. The launcher exports an isolated
source snapshot and defaults to dry-run. Use a free CUDA device for the
performance comparison. The smoke exercises fitting, a simulator derivative
check and actor updates even when the candidate fails qualification. Its
results apply to execution only.

```bash
uv run --no-sync python -m tools.run_dlo_supermimic --trainer-root ../dlo-insertion-lab --smoke
uv run --no-sync python -m tools.run_dlo_supermimic --trainer-root ../dlo-insertion-lab --smoke --run
uv run --no-sync python -m tools.run_dlo_supermimic --trainer-root ../dlo-insertion-lab --run
uv run --no-sync tensorboard --logdir runs/nominal-dlo-supermimic --port 6006
```

Stage and launcher elapsed times go to `sweep_results.json` under
`runs/nominal-dlo-supermimic/`. The `paired_results.json` report lists time
deltas only when both arms passed and the candidate used qualified
imagination. TensorBoard logs separate block timings for fitting, holdout,
simulator probes and actor refinement. Use `--seed 76` for one complete paired
seed and `--output` for a fresh run directory. The original replay and
GPU-memory results remain in the verification record.
[DLO verification record](../research-papers/dlo-gpu-capacity/verification.md)

The paired nominal DLO pilot completed on 20 December 2026. All six runs
passed the independent gate. The critic-only arm used the same transition
count on seed 76 and one more screening interval on seed 77. The imagined
configuration passed one screening interval earlier on both seeds, but
none of its eight probed blocks cleared the 0.20 sensitivity threshold.
It performed zero imagined actor updates, leaving the effect of those
updates unmeasured.
[Audited results](../research-papers/dlo-gpu-capacity/verification.md#completed-paired-results) ·
[Paper and plots](../research-papers/dlo-gpu-capacity/paper.pdf)
