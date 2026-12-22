# U-clip routing task

The Git LFS routing bundle used by [the over-the-peg handoff](over-the-peg.md)
contains a separate, physical **two-gripper U-clip task** and its diffusion
policy study. It is an isolated routing-source checkout, not a new task in the
WorkbenchReach trainer. The historical U-clip checkpoint and datasets were not
found and are **not included**; the peg teacher is incompatible with U-clip.
This task does not yet have an over-the-peg-style DRLR/RMA implementation.

## Task contract and evidence

Two independently controlled grippers acquire a cable section, lift and press it
into a U-shaped clip, release it and wait for it to settle. The native success
check requires seating, physical acquisition and retention, open unloaded jaws,
controlled release and settling. Grasping uses native cable/finger contacts,
not the ideal pinch used by the earlier full-robot illustration. It is a
simulation with gripper geometry; it does not simulate full arms or prove
collision-free arms or cable entanglement. Preserve the penetration, motion,
intergripper and contact checks; do not describe them as a collision guarantee.

The firm-progress experiment uses 129 observations (ordered cable samples,
gripper states, wrist wrenches and physical progress features) and 14 actions
(two XYZ translations, two rotations and two jaw commands). Per-gripper
translation and rotation norms are limited to 5 mm and 0.025 rad per 50 ms
policy step; control runs at 2 ms and physics at 0.5 ms. The force supervisor
is part of the measured deployment. The exact units, normalization, observer,
reset distributions and safety semantics are defined by the pinned source.

Historically its trained DP achieved 88/100 and 91/100 on two held-out sets;
those outcomes did not meet the original 95% per-set gate. They are results
for that model and experiment, not evidence that a fresh run or DRLR succeeds.
See `reports/primitive-firm-progress-2026-11-17/README.md` in the routing
checkout for training details, failure categories and collision limitations.

## Setup and execution

First follow [the over-the-peg guide](over-the-peg.md) through cloning the
bundled routing source and setting up its Python 3.11 environment. The peg
input extraction and relocation are not needed for U-clip alone. The following
commands assume `OTP_WORK` is set as in that guide and are run from this
repository. Both launchers preview by default; add `--execute` to start.

```bash
# Physical scripted teacher qualification; no policy training.
python3 tools/run_routing_uclip.py qualify \
  --source "$OTP_WORK/otp-eval-recovery" --output "$OTP_WORK/uclip-qualification"
python3 tools/run_routing_uclip.py qualify \
  --source "$OTP_WORK/otp-eval-recovery" --output "$OTP_WORK/uclip-qualification" --execute

# Preview the historical firm-progress study; U-clip is trained first.
python3 tools/run_routing_uclip.py study \
  --source "$OTP_WORK/otp-eval-recovery" --output "$OTP_WORK/uclip-study"
```

The historical study orchestrator **also runs loop threading after U-clip**.
It collects new U-clip demonstrations, trains a new DP, selects a checkpoint on
a separate set and runs the two held-out evaluations. It uses CUDA and EGL,
requires a clean pinned source checkout, at most eight CPUs in its affinity,
and a fresh output directory. Review available GPU resources and choose eight
allowed CPUs on the receiving machine before executing, for example:

```bash
taskset -c 0-7 python3 tools/run_routing_uclip.py study \
  --source "$OTP_WORK/otp-eval-recovery" --output "$OTP_WORK/uclip-study" --execute
```

Replace `0-7` with up to eight CPUs from the machine's allowed CPU set
(`taskset -pc $$`). This can take substantial
time and produces new outputs; it does not recreate the missing historical
checkpoint. Verify physical qualification and inspect both evaluation gates
before using the resulting model. The isolated U-clip qualification uses the
source's scripted-collection protocol; it is not the firm-progress policy test.

## Cooperative multi-agent RL

The [U-clip paper and pilot](research-papers/multi-agent-uclip/README.md)
introduce the multi-agent experiment track. The first scripted study compares
coordinated and sequential pressing on 24 matched resets. Its launcher runs
only U-clip. The paper proposes a paired joint PPO and MAPPO comparison and
ranks alternatives for asymmetric loading, sample cost and release timing.
