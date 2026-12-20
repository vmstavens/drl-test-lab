# DLO experiment handoff — 18 December 2026

The experiment code, configurations and notes are in this repository. Read
[the DLO sweep notes](dlo-env-sweep.md) and the [research drafts](research-papers/README.md)
for the results, limitations and the full scaling protocol. The six scaling
smoke arms passed, but the pilot was deliberately stopped during its first
baseline job; there is no completed scaling comparison. The recovered reference
in this transfer has different checkpoint and replay hashes from the original
categorical critic pilot. The [critic confirmation sweep](dlo-env-sweep.md#confirmation-on-fresh-seeds)
uses the original archive under `runs/nominal-dlo-reference-20261203/`.
To run that sweep on another machine, transfer the original archive separately.

## Transfer the local artifacts

Run data and checkpoints are intentionally not committed. On the originating
machine, `runs/transfer-dlo-20261218/` contains these separately transferable
files:

| File | SHA-256 |
| --- | --- |
| `native-trainer.bundle` | `b13b9211564d6682ed7ecb7c0e48e2cb016c783d05be32b0516d5cc5533393b2` |
| `dlo-artifacts.tar.gz` | `62ede11658daa99b6cb60fb2b64130dd6b9f83409100bf3c621c5c0cd798e775` |

Copy that directory to the other machine by a method available to both
machines, for example `rsync -av runs/transfer-dlo-20261218/ USER@HOST:PATH/`.
The bundle contains the clean, pinned native DLO source commit
`2a2ec02424dfc9d639fe3f122a6f10447c04c609`; it is source for a separate
experiment checkout, not a dependency of the WorkbenchReach baseline. The
archive contains the recovered DP checkpoint, successful-reference replay and
sidecar, actor-comparison summaries and TensorBoard events, and the stopped
scaling run's diagnostics and artifacts. It is a selected handoff, not a copy
of every original run or every model checkpoint. Saved plans contain historical
machine paths and are evidence, not portable commands. Transfer complete run
directories separately if all raw outputs are needed.

After copying, verify the checksums above, then from the new `drl-test-lab`
checkout extract the archive and clone the native source (replace
`TRANSFER_DIR` with the directory holding the copied files):

```bash
sha256sum "$TRANSFER_DIR/native-trainer.bundle" "$TRANSFER_DIR/dlo-artifacts.tar.gz"
tar -xzf "$TRANSFER_DIR/dlo-artifacts.tar.gz"
GIT_LFS_SKIP_SMUDGE=1 git clone "$TRANSFER_DIR/native-trainer.bundle" runs/dlo-native-trainer
git -C runs/dlo-native-trainer rev-parse HEAD
```

Skipping LFS smudging is intentional: this comparison uses the separately
transferred DP and replay rather than unrelated LFS exports. Set up locked
Python 3.11 environments for both checkouts using their README instructions;
select compatible JAX CUDA packages manually, and preserve them with
`--inexact` and `--no-sync`. The receiving machine's GPU and installed package
versions may differ, so measure its results separately.

Set these paths from the repository root:

```bash
export TRAINER_ROOT="$PWD/runs/dlo-native-trainer"
export REFERENCE="$PWD/runs/nominal-dlo-refined-reference-20261216/reference"
sha256sum "$REFERENCE/dp_force_scale/models/final_model.pkl" "$REFERENCE/bootstrap/reference.npz"
```

The expected checkpoint hash is
`7913dd12c7630802b22da288f4da8d638a59ddfec65b1f5d8848f317bd596f33`
and the replay hash is
`099ed14881a1ed69033063ab8b72937e232eb087b242328237d1d6ddcd606eea`.
The launcher independently checks these against the sidecar.

Follow the [combined scaling instructions](dlo-env-sweep.md#flashsac-inspired-combined-scaling-sweep)
to preview, run all six smoke arms on the receiving machine, and only then
start a fresh pilot using its smoke proof. Use fresh output directories to
preserve the transferred stopped run. Do not treat the interrupted job as
failure at the training cap or as a completed speed comparison. Update the
research drafts and compile them when new findings are available.
