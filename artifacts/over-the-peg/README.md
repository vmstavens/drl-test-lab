# Over-the-peg routing: task and machine handoff

This describes the nominal over-the-peg experiment running in
`dlo-routing-lab`, and how to start a **fresh run of the same recipe** on
another machine. The implementation is provided as a pinned, standalone routing
source bundle. It is not implemented by changing the WorkbenchReach task, and
the bundle is not a runtime dependency of the `drl-test-lab` baseline.

The handoff includes the exact frozen DP and its original successful reference
trajectories and case families. It does **not** contain the live run's optimizer,
replay, actor or RNG state; starting on the other machine is a new run, not a
continuation from the current transition count. GPU physics and training can
still vary across devices and software versions. Do not equate equal seeds with
bitwise-identical trajectories or treat the original GPU qualification as a
qualification of the receiving machine.

## Task and design

- **Goal:** one active robot-B gripper picks up a deformable cable on one side
  of peg fixture `routing_peg_2`, lifts and carries a material section across
  the peg above its flange, places it on the other side, releases it and lets
  it settle. This is a physical gripper/cable scene, not an ideal attachment;
  it does not simulate full-arm collision qualification.
- **Initial distribution:** the current study is *nominal* in physical domain
  parameters, while cable shapes, sensor seeds, and tool starts vary across
  frozen case families. The cable is reset to a seeded, stress-free rest shape.
  The gripper starts open and is settled before control; there is no scripted
  approach or pre-grasp at reset. TCP starts are sampled in the peg reference
  frame from x [-0.093, 0.101], y [0.040, 0.162], z [0.040, 0.180] metres,
  with tilt <= 30 degrees and absolute twist <= 40 degrees relative to the
  downward grasp orientation. Candidates undergo collision/physics checks and
  the final settled pose must still meet the limits. See the pinned source's
  `envs/routing_workcell/curriculum.py` and `configs/tcp_control/peg_nominal_selected.yaml`.
- **Motion and sensing:** at 100 Hz, the requested action has translation,
  rotation and binary gripper command: seven channels, up to 5 mm and 0.05 rad
  per step, with translation and rotation separately norm-projected. The
  peg-frame TCP workspace is x [-0.113, 0.120], y [-0.195, 0.170], z
  [0, 0.180] m, with the same tilt/twist limits. The controller adds bounded
  force/torque-dependent compliance and applies safety guards. The observation
  has 89 task values, including local cable geometry, robot-B pose/gripper,
  previous *executed* action, wrench and task-progress features. The phase-one
  actor encodes 11 privileged factors into eight values; the critic receives the
  raw factors. Phase two is a separate history-adaptation task. Values, frames,
  units, clipping, executed-action history and the requested-action critic
  contract are compatibility requirements, not interchangeable with insertion.
- **Timing:** 0.0005 s physics, 0.01 s control and policy step, up to 3,500
  steps (35 s). The 50-entry adaptation history samples at 10 Hz for five
  seconds. Peg settling is checked at 20 Hz. Do not silently change the
  simulation timestep, action scale, history clock, penetration guard or
  wrist-load limits to gain speed.
- **Success is more than reaching a point:** the verified trajectory must start
  on the expected side, cross inside the flange footprint above it, end on the
  other side, establish a loaded grasp, lift by more than 25 mm, execute a
  controlled release and remain released for 2.5 s, with open and unloaded
  jaws and settled cable. Invalid cable crops, physics/guard events and grasp
  losses are tracked separately. `learning/collection/routing_peg_checks.py`,
  `learning/collection/routing_curriculum.py` and
  `envs/routing_workcell/compiled_peg.py` define the complete checks.
- **Reward:** -0.002 per 10 ms control step and a +100 terminal success bonus.
  A successful reference is not proof that the learner succeeds, and errors,
  invalid crops and guard events must not be reclassified as successes.

## Current phase-one recipe

The exact source commit is `88b04fd34c7c997727b6da329fab24d549040557`
(`experiment/otp-eval-recovery`). Its parent was the qualified nominal peg
experiment; the child adds pending-selection recovery and opt-in subprocess
isolation for CPU trajectory checks. The current task uses 128 GPU worlds,
seed 171244, 512,000 critic-only warmup transitions, a 100M-transition cap,
two optimizer updates per vector step, batch 512, a 1M-slot online buffer and
30% successful-reference replay. The 256×256 ELU actor uses learning rate
1e-5; the twin residual 101-bin categorical critic uses 3e-4 and support
[-15, 100]. Discount is 0.9998999799939979, entropy temperature is frozen at
0.001, and no action EMA is enabled. During assisted training the critic selects
between the actor and a frozen four-step diffusion-policy teacher. The teacher
uses two observations, predicts 16 steps, executes one per control interval,
and scales translation/rotation by 0.5 only while unheld.

Every ~1M transitions, a 100-case **learner-only** selection screen applies a
95% threshold and rejects physical failures. A successful screen triggers the
separate final gates; accepted-parent recursion and the optional phase-two
student have their own checks. Preserve frozen reference, selection and final
test families as separate splits. `Which / Actor` is a historical TensorBoard
tag meaning **teacher** selection. Assisted training success is not a
learner-only success rate.

## Artifacts and source identity

The originating machine has the ignored transfer directory
`~/git/drl-test-lab/runs/transfer-otp-20261220/`. It is not part of Git and
must be copied separately. It contains:

| File | Purpose |
| --- | --- |
| `otp-routing-source.bundle` | Complete Git history necessary to check out the pinned experimental source, even if its branch is not pushed. |
| `otp-inputs.tar.gz` | DP model, processed training dataset and training metadata; original preparation, 100 reference trajectories, contracts, frozen case families and source manifests. |
| `relocate_peg_inputs.py` | Verifies the pinned checkpoint, dataset manifest, and each trajectory/model/contract hash; creates a local preparation with relocated paths and a relocation provenance record. |
| `run_peg.sh` | Previews by default; explicitly runs qualification or fresh phase-one training under the supplied hardware monitor and GDB. |
| `monitor_hardware.py` | Standalone snapshot of the opt-in durable crash logger used for the current run. It records errors but cannot prevent a whole-machine reset. |
| `README.md` | A copy of this guide, so the transfer directory is usable even before the documentation is committed and shared. |
| `origin-environment.json`, `SHA256SUMS` | Original selected Python package versions and integrity hashes of the transfer files. |

Checkpoint SHA-256:
`cd8e5131ba9188635626eaa47f8c9c772238f5a29ad83e2c51c39e2e3298a652`.
Dataset **manifest file** SHA-256:
`b0962cbda45dfd8e89f8bb4a6aa6d9f37180acc2a54eac788b0c26176dc79578`.
The input archive checksum covers the transferred dataset files as a whole;
the trainer also checks the dataset/action/normalization/controller contract.
The transferred preparation and teacher training metadata contain paths from
the source machine. The relocation script preserves the original preparation,
saves the original teacher metrics, changes only the necessary local paths, and
records pre/post file hashes. It does not change model weights, trajectory
arrays or frozen cases. Its new preparation hash requires a **new target GPU
qualification**, which the next steps perform.

## On the originating machine

Copy the handoff to a transfer directory on the receiving machine, using the
actual host and location available to you:

```bash
rsync -av ~/git/drl-test-lab/runs/transfer-otp-20261220/ USER@HOST:~/otp-transfer/
```

Transfer files contain datasets, model weights and experiment metadata. They
remain outside version control. The original source branch is local at the time
of this handoff; `git pull` of `drl-test-lab` alone cannot supply its code or
the ignored artifacts.

## On the receiving machine

The commands below assume Linux, an NVIDIA GPU and driver compatible with the
manually selected JAX CUDA build, Python 3.11, `uv`, `git`, `tar` and `gdb`.
Choose a GPU with sufficient memory; this experiment used an RTX 5080 with
16 GiB and reserves capacity for the display and simulator. Hardware and
driver differences require fresh qualification, and may require a different
manual CUDA package choice. The archived source uses JAX 0.10.2. The commands
use a fresh directory and do not overwrite existing outputs.

```bash
export OTP_TRANSFER="$HOME/otp-transfer"
export OTP_WORK="$HOME/otp-experiment"
(cd "$OTP_TRANSFER" && sha256sum -c SHA256SUMS)
mkdir -p "$OTP_WORK"
tar -xzf "$OTP_TRANSFER/otp-inputs.tar.gz" -C "$OTP_WORK"
git clone -b experiment/otp-eval-recovery \
  "$OTP_TRANSFER/otp-routing-source.bundle" "$OTP_WORK/otp-eval-recovery"
cd "$OTP_WORK/otp-eval-recovery"
git rev-parse HEAD
python3 "$OTP_TRANSFER/relocate_peg_inputs.py"
```

The clone must print the commit hash above. Keep the extracted directory names
unchanged: the scheme identity includes the original relative checkpoint and
dataset paths. The relocation script refuses to overwrite an existing local
preparation; preserve it and use a fresh working directory when repeating.

Prepare the separate source checkout's locked environment:

```bash
uv sync --frozen --inexact
# Example for a compatible CUDA 13 machine; choose manually for your driver.
uv pip install --python .venv/bin/python 'jax[cuda13]==0.10.2'
JAX_PLATFORMS=cuda .venv/bin/python -c 'import jax; print(jax.devices())'
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q \
  tests/test_routing_baseline.py tests/test_otp_pending_selection_recovery.py \
  tests/test_otp_isolated_validation.py tests/test_compiled_peg_rma.py
```

Use the routing checkout's README for machine-specific CUDA library setup.
Keep its environment independent from `drl-test-lab`; use `uv sync --frozen
--inexact` and `uv run --no-sync` after installing the GPU packages. The
supplied launcher uses `.venv/bin/python` directly and does not sync packages.

Preview and run a **new physical and learning qualification**:

```bash
bash "$OTP_TRANSFER/run_peg.sh" qualify
bash "$OTP_TRANSFER/run_peg.sh" qualify --execute
```

Check `runs/otp-target-qualification/qualification.json`: `accepted` must be
true and all required physical/method checks must pass. Failure is a stop, not
permission to copy the other machine's qualification or alter its evidence.
The monitor writes `runs/otp-target-qualification-monitor/`.

Only after qualification, preview and start the independent training run:

```bash
bash "$OTP_TRANSFER/run_peg.sh" train
bash "$OTP_TRANSFER/run_peg.sh" train --execute
```

This is a fresh phase-one learner with the transferred teacher, cases and
successful-reference replay; it does not overwrite or resume the original
machine's process. Output is `runs/otp-target-training/`, with hardware/native
crash logs under `runs/otp-target-training-monitor/`. Run the long command in
`tmux` or another session manager if needed. The script refuses to reuse
existing qualification/training or monitor output. It does not automatically
restart a crashed process. GDB must be installed for its supervised execution.

```bash
.venv/bin/tensorboard \
  --logdir runs/otp-target-training/phase1/stage00_nominal/training/tensorboard \
  --host 127.0.0.1 --port 6007
```

## Scope and next experiments

The 100 saved reference trajectories were collected on the original GPU and
are checked against their recorded hashes. The local qualification checks the
receiving backend against the native environment; it is not proof of learning
or perfect long-horizon reproducibility. Keep each experiment in its own branch
and output directory, requalify changes affecting physical or learning
contracts, and compare paired seeds with unmodified learner-only gates. If the
goal is to continue the *existing* live training instead, a separately captured
recovery archive, checkpoint ancestry and path-safe relocation need to be
verified; the fresh-run handoff above intentionally does not claim that result.
