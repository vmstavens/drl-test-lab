# Over-the-Peg DLO routing benchmark

One active gripper grasps a cable, carries it above the flange of
`routing_peg_2`, and releases it on the far side. Success checks the route,
loaded grasp, lift, release, and settling. The nominal cases vary the cable
rest shape, gripper start, and sensor seed. The simulator uses 0.5 ms physics
steps and a 10 ms control period, with up to 3,500 controls per episode. The
policy sees 89 task values, including the previous executed action, and outputs
seven requested action channels. The observation includes jaw opening at
zero-based index 57 and the binary `B_holding` flag at index 58. The flag sets
after 50 ms of qualifying contact between both gripper pads and the cable, and
clears after 50 ms without that contact. The critic uses the requested-action
contract.

The [pinned profile](../configs/research/over_the_peg.json) identifies the
transferred `dlo-routing-lab` revision and input hashes. The launcher imports
the bundle into `runs/over-the-peg/source` with its original lockfile. The
checkpoint, dataset, 100 successful reference trajectories, and frozen case
families live under the same ignored workspace. Setup verifies the handoff,
relocates paths, and retains the original inputs. WorkbenchReach and the
template's insertion workflows use their own environment and checkpoints.

## Set up and check on CPU

From the repository root with its Python 3.11 environment available, preview
and import the [pinned handoff](over-the-peg.md). Fetch the two LFS
objects first. All launcher phases default to a preview.

```bash
git lfs pull --include="artifacts/over-the-peg/*"
.venv/bin/python -m workflows.over_the_peg prepare
.venv/bin/python -m workflows.over_the_peg prepare --execute
uv sync --project runs/over-the-peg/source --frozen --inexact --python 3.11
.venv/bin/python -m workflows.over_the_peg check --execute
```

`prepare` defaults to `artifacts/over-the-peg`. Pass `--transfer ~/otp-transfer` to use another
copy of the same handoff. For an independent repetition, use a fresh
`--workspace runs/over-the-peg-repeat` with each launcher command and set up
its own `source/.venv`. Keep the prepared workspace in place because the
relocated metadata records local paths. The original host's live actor,
optimizer, and RNG state were outside the transfer. Each training launch
starts a new learner from the frozen reference and successful replay.

## Qualify and train on an idle GPU

Select the JAX CUDA packages for the machine in the isolated source virtual
environment. For example, on a machine that supports CUDA 13, use the
transferred JAX and cuDNN versions.

```bash
uv pip install --python runs/over-the-peg/source/.venv/bin/python \
  'jax[cuda13]==0.10.2' 'nvidia-cudnn-cu13==9.26.0.51'
```

The handoff launcher uses GDB and an opt-in hardware monitor. Qualification
checks the receiving simulator, frozen replay, and learner before training.
Run the phases in order and check that `qualification.json` reports
`accepted: true` before launching training. The native workflow also validates
that the qualification matches the local preparation and its required checks.

```bash
.venv/bin/python -m workflows.over_the_peg qualify --execute
cat runs/over-the-peg/source/runs/otp-target-qualification/qualification.json
.venv/bin/python -m workflows.over_the_peg train --execute
```

The nominal recipe uses seed 171244, 128 worlds, 512,000 critic-only warmup
transitions, and a 100M-transition cap. It uses a twin 101-bin categorical
critic and 30% successful-reference replay. A passing 100-case learner-only
selection screen triggers separate final evaluations. Assisted training
metrics describe teacher-assisted performance. Phase-two history adaptation
is a separate native experiment.

```bash
runs/over-the-peg/source/.venv/bin/tensorboard \
  --logdir runs/over-the-peg/source/runs/otp-target-training/phase1/stage00_nominal/training/tensorboard \
  --host 127.0.0.1 --port 6007
```

The full source handoff, including the task and controller contract, is
documented in the [transfer notes](../artifacts/over-the-peg/README.md).

## Short supervised experiment

The locked run took **9 min 23 s** to fit three actors and evaluate them on
300 frozen resets. It completed 100/100 selection cases and 100/100 and
99/100 on the held-out panels. There were zero physical guard failures.
One cable exceeded the settling limit, so the strict final gate rejected
the policy. [Results and figure](research-papers/over-the-peg-flow/README.md#nominal-grasp-and-release-control)

The [distillation workflow](../workflows/otp_distillation.py) uses the already
qualified flow campaign's source, frozen reference replay, and episode split.
It trains three nominal actors on CPU and averages their deterministic actions.
Only reference requests from the 70 fitting episodes train the actors.
Calibration selects each checkpoint. The remaining 15 reference episodes
measure open-loop error. No online critic or replay filter is trained here.

The [profile](../configs/research/over_the_peg_distillation.json) also enables
three explicit control rules. As the open gripper approaches the table, it
blends its X request with feedback toward the median first-grasp X in the
fitting episodes. During closing, before the grasp is confirmed, the policy
scales X and Y motion to 25%. After the first executed open command following a grasp,
it uses the median settling request from the final 240 steps of those episodes.
The other motion channels during approach, the initial release decision,
the TCP limits and all simulation checks remain in force. Results apply
to the combined policy, including these rules. A single actor file omits
the other ensemble members and the fitted guidance in `fit.json`.

From the repository root, use a fresh output directory and an idle GPU.
The default campaign is `runs/over-the-peg-flow-20261221`. It must already
contain the qualified source, fitted reference split and resolved flow config.

```bash
.venv/bin/python -m workflows.otp_distillation run --output runs/otp-repeat
.venv/bin/python -m workflows.otp_distillation run --output runs/otp-repeat --execute
```

Use `fit` and `screen` separately to schedule CPU and GPU work independently.
An optional `pilot` phase after `fit` compares the three actors and their mean
at held-motion scales 0.85 and 1.0, with approach and release guidance off.
It repeats the same 16 selection families in eight groups and writes
`pilot.json`. These 128 lanes provide 16 distinct cases per setting. A
single slow case can keep the entire batch active for 3,500 controls.
The pilot cannot open the final panels.

The screen verifies all three actor hashes, the training settings and frozen
reset families. It runs the original 128-world learner-only evaluator.
At least 95 successes and zero physical or validity failures on selection
unlock two disjoint tests, each requiring 100/100. Check `result.json` for
`accepted`. Completion of the command alone does not establish acceptance.
This experiment has no online transition minimum and cannot promote a DRLR
parent. It leaves recovery checkpoints and the flow comparison untouched.

## Wider online learner experiment

The 512-world variant passed all eight qualification checks. Short, warmed
learner chunks measured 2,143 transitions/s versus 760 at 128 worlds.
The 2.82× throughput gain excludes evaluation and checkpoint I/O. Long-run
convergence and memory use with a full replay buffer remain unmeasured.

The [width experiment](../workflows/otp_width.py) prepares a separate clone
of the qualified flow campaign. It keeps reference data, control timing,
contact capacity per world and evaluation at their original settings.
Only training and its qualification use the larger world count. Each 8,192
transitions still get 128 joint updates and retain 4,096 rows after warmup.
The 512,000-transition warmup still has 4,000 critic updates. Larger batches
change the order of collection, optimization and random draws, so learning
outcomes need a new run. An old recovery or qualification cannot be used.

```bash
.venv/bin/python -m workflows.otp_width prepare --worlds 512 --execute
.venv/bin/python -m workflows.otp_width qualify --worlds 512 --execute
```

After successful qualification, the separate `train` phase starts a fresh
flow arm with the original 100M cap. It does not resume the 18M learner.
Omit `--execute` for a preview. The [experiment log](research-papers/over-the-peg-flow/README.md)
separates throughput, teacher qualification and learner-only results.

## Nominal sweep with early grasp-loss termination

The [sweep profile](../configs/research/over_the_peg_nominal_sweep.json)
runs three fresh categorical DRLR learners sequentially with frozen flow
admission. Seeds 171244, 171245 and 171246 vary the learner RNG. The prepared
teacher, flow, reference replay and reset families retain their original
identity. This is a replication pilot. It has no matched uniform or original
termination arm.

After setting up the pinned CPU and GPU environment, prepare the frozen
[flow campaign](research-papers/over-the-peg-flow/README.md) once with
`JAX_PLATFORMS=cpu .venv/bin/python -m tools.run_otp_flow_comparison prepare --execute`.
Reuse it if already prepared. The first command below previews the jobs.
The second creates an isolated clone and qualifies it on the GPU if needed.
The third starts training. Use an idle GPU. This launcher leaves other jobs
alone.

```bash
.venv/bin/python -m workflows.otp_nominal_sweep
.venv/bin/python -m workflows.otp_nominal_sweep --prepare-only --execute
.venv/bin/python -m workflows.otp_nominal_sweep --execute
.venv/bin/tensorboard --logdir runs/otp-nominal-fast/training --port 6007
```

The [isolated patch](../configs/research/native_over_the_peg_early.patch)
ends a training episode after 15 consecutive missing grasp samples while
commanded closed following an established grasp. The original 2.55 s release
window, 100 Hz control, 0.5 ms physics, motion limits and all learner-only
evaluation guards remain active. Training uses 512 worlds, evaluation uses
128. JAX preallocates 28% of device memory. The runtime periodically clears
MJX's Warp graph cache to limit growth across batches and evaluation.

Selection runs at million-transition boundaries. The 20M pilot cap rounds
up to 20,000,256 transitions per seed. Only eligible actors enter the two
frozen final panels. Inspect each seed's `phase1/status.json` for
`phase1_accepted`, `gate_failed` or `budget_exhausted`. The latter two
are negative results. Rerunning skips terminal jobs and stops at unfinished
directories to preserve recovery data. Use a fresh `--workspace` for a new
experiment. The [paper](research-papers/over-the-peg-flow/paper.pdf) reports
the measured rollout savings and the limitations of early success.


### Stopping a selection screen after decisive failures

The [screening patch](../configs/research/native_over_the_peg_screen.patch)
keeps the original 100 learner-only resets at each million-transition boundary.
All 100 run together. The GPU stops the batch if a real, finished case hits
a physical guard or six real cases finish unsuccessfully. With six failures,
at most 94/100 can succeed. The 28 padding lanes never count toward this
decision. The native host verifier independently checks the decisive
trajectories. A disagreement aborts evaluation.

A partial result writes `rejection.json` and an ineligible checkpoint entry.
TensorBoard shows `Selection / Early rejection` and `Selection / Seconds`.
Partial screens have no panel success rate. Every fifth screen, the budget
boundary and every potentially eligible panel run to completion. Both final
test panels still use the exhaustive evaluator. Use `--full-screens` on the
same launcher for the original exhaustive pilot in `runs/otp-nominal-early`.
The two workspaces have separate source commits, qualification records and
manifests. Neither mode resumes a checkpoint from the other.
