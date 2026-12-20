# DLO GPU memory and time to acceptance

[Paper PDF](paper.pdf) · [Browser preview](paper.html) · [LaTeX source](paper.tex) · [End-to-end verification](verification.md)

The study uses nominal DR0 DLO and the pinned native trainer from the critic
comparison. The execution probes use the completed categorical arm of seed 6.
The archived actor passed the learner-only gate after 15,025,920 transitions.
The probe compares evaluation widths on the same actor and evaluation seeds,
and training chunk times from the same saved learner state and replay. The
training snapshot restores the networks, optimizer, RNG and replay into a new
simulator state. It serves as an execution fixture.

On the RTX 4090, increasing evaluation width from 50 to 100 reduced the
warmed median screen from 19.24 to 13.15 seconds on the frozen actor.
The same 100 seeds succeeded in every trial, with some variation in episode
lengths. At 256 training environments, the warmed chunk took 1.265 seconds
at two 512-row updates, 1.416 seconds at two 1024-row updates, and 1.107
seconds at one 1024-row update. The paper describes how to validate both
promising changes against the full learner-only gate before adopting them.

All six arms in the paired pilot passed the independent learner-only gate.
Circular replay used about 2 GiB less GPU memory on both seeds. It reduced
time to acceptance by 50.3% on seed 28 and increased it by 8.9% on seed 29.
One 1,024-row update reduced time to acceptance by 8.1% on seed 28 and
increased it by 54.2% on seed 29.
[Pilot results](verification.md#paired-training-to-the-independent-gate)

The [19 December follow-up](verification.md#evaluation-acceptance-near-the-threshold)
found that the near-threshold checkpoint took 36.5% longer at 100 progress
slots, and the promotion decision flipped from 98/100 (trigger) to 90/100
(skip). The 128-slot promotion evaluation was 28.1% faster and scored
484/512, below the 487 required. The 64-slot run scored 492/512. The matched
training study keeps 50 progress and 64 promotion slots.

All six runs in the SuperMimic-inspired pilot passed the independent gate.
Extra critic-only actor updates yielded no speed gain on either seed. The
imagined configuration reached acceptance earlier on both seeds, with zero
imagined updates because no model passed the simulator sensitivity check.
Figure 3 shows paired wall times and learner-only screens.
[Protocol](../../methods/supermimic.md#nominal-dlo-analytic-gradient-trial) ·
[Paired results](verification.md#completed-paired-results)

Regenerate the paired timing and learner-only screen plots from the audited
completed arms, using the repository root as the working directory.

```bash
.venv/bin/python docs/research-papers/dlo-gpu-capacity/plot_supermimic.py \
  runs/nominal-dlo-supermimic-20261220-comparison/pilot-audit.json
```

## Evidence

- Historical environment counts and throughput come from `sweep_results.json`
  under `runs/nominal-dlo-env-sweep-warmup512k` and its `seeds-1-5` subdirectory.
  The plotted rates are medians across completed arms, including capped misses.
  Each result's terminal log identifies the allocation failures at 4096 and
  8192 worlds. The figure builder uses these aggregated values.
- The 19 December live snapshot uses the scalar seed-8 worker's TensorBoard
  scalars under `runs/nominal-dlo-distributional-critic-100m-confirmation`.
  Five screen durations are measured against elapsed time since the worker's
  provenance start. The 25 samples of device activity were taken during
  joint training before the subsequent benchmark pause.
- Local benchmark outputs, including first and warmed trial durations,
  allocator counters, board samples and the pause interval, are under
  `runs/dlo-gpu-capacity-20261219/`. The board reading includes the
  memory retained by the suspended confirmation worker. Its pause window
  was 17:01:09.954–17:06:19.855 CET on 19 December. The same worker resumed
  after 309.9 seconds. The transition count and gate outcomes are still usable
  for the original comparison. Flag the interruption in raw wall-time analyses.

## Reproduce the bounded probes

Use the pinned native trainer snapshot with the critic patch applied and its
locked Python 3.11 CUDA environment. From the repository root, the following
runs probes sequentially using a fresh ignored output folder. Run on a GPU
available for benchmarking. Each script invocation defaults to a plan
preview if you omit `--run`.

```bash
LAB="$PWD"
NATIVE="$LAB/runs/nominal-dlo-distributional-critic-100m-confirmation/native-trainer"
STAGE="$LAB/runs/nominal-dlo-distributional-critic-100m/categorical/seed_6/jobs/drlr2_rma_sparse_dr000_seed6"
PYTHON="$LAB/../dlo-insertion-lab/.venv/bin/python"
BENCH="$LAB/docs/research-papers/dlo-gpu-capacity/benchmark.py"
OUTPUT="$LAB/runs/dlo-gpu-capacity-repeat"
mkdir "$OUTPUT" || exit

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.48
export JAX_PLATFORMS=cuda
export PYTHONPATH="$NATIVE"
export LD_LIBRARY_PATH="$LAB/runs/nominal-dlo-reference-20261203/runtime/cudnn${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$NATIVE" || exit

"$PYTHON" "$BENCH" --run --stage-config "$STAGE/stage_config.json" \
  --actor "$STAGE/best_evaluated_actor.flax" --repeats 2 \
  --output "$OUTPUT/evaluation.json"

for pair in 512:2 1024:2 1024:1; do
  "$PYTHON" "$BENCH" --run --stage-config "$STAGE/stage_config.json" \
    --snapshot "$STAGE/best_training_state.flax" --initial-step 58695 \
    --batch-size "${pair%:*}" --updates "${pair#*:}" \
    --output "$OUTPUT/train-${pair/:/x}.json"
done
```

The training probe runs 64 vector steps per trial and records its first chunk
and three warmed repeats. Each repeat begins at the same state. Benchmark
files capture the SHA-256 digests of the stage config and snapshot. For
comparable whole-device measurements, sample board memory separately at one
second intervals and record whether a paused worker still holds memory.

For a separate native training run, a wider progress screen uses
`sweep.drlr2.evaluation_gate.progress_batch_size=100`. A separate full-gate
test uses `sweep.drlr2.evaluation_gate.batch_size=128`. Keep the original
episode totals, seeds, collision capacity and 95% threshold when studying
either change. The near-threshold result supports keeping the original
progress width in comparisons that use time to the independent gate.

To compare replay layouts through the same fused training chunk, run the
snapshot probe with `--replay-storage rolling` and `--replay-storage circular`
in separate processes. Keep both at `--batch-size 512 --updates 2`. The circular
variant requires a full chronological Brax replay in the archived snapshot.
It cut warmed fused chunk time by 13.8% in four counterbalanced GPU processes.
See the [verification record](verification.md#circular-storage-for-uniform-replay)
for the parity tests, timings, and remaining time-to-gate check.

The [phase-aligned memory trace](figures/compile-memory.png) separates
compilation and execution at 256 training worlds. Add `--profile-compilation`
to the snapshot command to emit phase timestamps and allocator counters.
Capture board samples with `nvidia-smi` every 200 ms. The raw comparison used
default tuning and `XLA_FLAGS=--xla_gpu_autotune_level=0` in separate fresh
processes and disabled the persistent compilation cache in both.

```bash
TZ=Europe/Copenhagen .venv/bin/python \
  docs/research-papers/dlo-gpu-capacity/plot_compile_memory.py \
  --run-directory runs/dlo-compile-memory-20261219 \
  --output docs/research-papers/dlo-gpu-capacity/figures/compile-memory
```
