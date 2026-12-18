# DRLR critic backbone and return-distribution ablation

This experiment compares four critics while retaining the canonical recursive
DRLR recipe and its DP bootstrap, successful reference replay, two-critic
reference selection, warmup, actor, optimizer schedule and learner-only gates.
History adaptation is not part of this phase-one study.

| Backbone | Value head | Question |
| --- | --- | --- |
| Baseline layer-normalized MLP | Scalar | Canonical DRLR control |
| Baseline layer-normalized MLP | Categorical | Distributional package on the baseline network |
| Residual, batch-normalized | Scalar | Residual package without a distributional head |
| Residual, batch-normalized | Categorical | Combination of the two packages |

The residual package reproduces the structure of a related research critic:
two separate critics, width 256, two inverted residual blocks, pre-activation
batch normalization, post-RMS normalization, projected weights and joint
current/next training batches. Selection and actor updates use running batch
statistics. Each target critic maintains its own batch statistics; its weights
use the canonical Polyak update. The scalar head uses the same residual package.
The categorical package uses 101 bins and the baseline Bellman bounds [-15, 100]
as fixed support, cross-entropy and categorical Bellman projection. It selects
the target critic with the lower expected value. Both selection and the actor
consume expected values, preserving the two-critic selection rule. Terminal
transitions have no bootstrap; entropy is applied only to the learner candidate.
A scalar head uses squared error. The scalar and categorical heads have
different output sizes and training losses, so this is a test of the
*distributional package*, not of representation alone. The architecture package
also includes different normalization, parameter projection and batch handling;
it does not identify their individual contributions.

The incoming ReacherHard experiment used this same FlashSAC-style residual
categorical package; see the [matched critic pilot](../../notes/supersample.md#matched-actor-rate-and-critic-pilot)
and [its implementation](../../learning/reinforcement/flashsac_critic.py).
That pilot compared a wide scalar MLP against the residual categorical package,
so both factors changed. Its results cannot determine which factor caused the
improvement. This study holds the actor and update schedule fixed but runs on
WorkbenchReach, so it tests transfer rather than reproducing that pilot.

A later [nominal DLO comparison](../dlo-env-sweep.md#completed-100m-pilot)
did compare scalar and categorical heads on a shared residual, LayerNorm
backbone. The categorical arm reached the learner-only gate sooner on both
reported pilot seeds. This provides evidence for the distributional package
in that specific DLO setup, although two seeds do not settle its reliability
or the contribution of the original ReacherHard backbone. That DLO backbone
uses LayerNorm; it is not the BatchNorm-based residual package tested here.
The recorded DLO sweep launcher requires a separate native trainer checkout and
archived inputs; the WorkbenchReach matrix below is self-contained apart from
its required DP artifacts.
Unlike the FlashSAC paper, this study does not implement adaptive reward scaling.

## Preview and run

Use the locked Python 3.11 environment and a compatible DP checkpoint as
specified in the repository README. The matrix points to the relative path
`runs/dp/models/final_model.pkl`; edit that override and the companion JSON
`inputs` entry in a local copy of the matrix if the checkpoint is elsewhere.
All jobs use the same checkpoint;
conclusions are conditional on that checkpoint and its demonstrations. Matrix
planning fingerprints the checkpoint, its metadata and the source. Keep both
checkpoint files immutable throughout the campaign.

```bash
uv run --no-sync python -m tools.run_drlr_critic_ablation
uv run --no-sync python -m tools.run_drlr_critic_ablation --run
```

The first command is a preview; the second runs 20 jobs sequentially and refuses
to start if the shared checkpoint or its metadata is missing. To use a modified
matrix in the same directory, pass `--matrix configs/research/my_matrix.json`.
The
canonical recipe permits 100M transitions per stage, up to 21 stages per job:
the 20 jobs can use up to 42 billion training transitions before accounting for
bootstrap and evaluation. Run a small separately recorded smoke
pilot first and check GPU memory and throughput; do not treat it as campaign
evidence. The matrix defaults to the canonical CPU device; for a CUDA campaign,
make a local copy with `runtime.device=cuda` added to the common overrides.
The runner retries failed jobs on a later `--run`; preserve and report each
failure and its cause instead of silently excluding it. Do not mix retries with
successful first attempts in a way that hides failures.

Each job is isolated by critic choices, training seed, source hash and input
hash, and retains resolved settings, provenance, stage summaries and TensorBoard
logs. Five training seeds per arm are a starting point, not a guarantee of
statistical power. The seeds share a DP checkpoint and evaluation seed sets;
matching numeric seeds alone does not ensure paired random experiences after
training trajectories diverge.

## Measurement and interpretation

Predeclare the primary comparison before running: for each seed count the
number of domain levels accepted by the learner-only gate within the configured
per-stage budgets, from zero to 21. Also report the highest level accepted and
the environment transitions used to reach it, plus any transitions spent in a
failed stage. The count gives zero successes a well-defined value. Treat
failures and unaccepted levels as outcomes, not missing successful runs. Report
the four individual seed outcomes and the distribution across seeds; present
transition counts alongside acceptance because early stopping and failure
change the amount of training. Report elapsed time and optimizer updates as
secondary costs. Stage-local progress curves use learner-only progress
screening and stop when the stage passes or exhausts its budget. The progress
seeds and promotion seeds are distinct, but both are reused during development
and are not final held-out test evidence. Mixed assisted training success is
not a learner-only outcome. Initial parent evaluations and varying numbers of
reached stages mean later-stage comparisons are conditional on prior acceptance;
do not compare those stages as if their parent policies were identical.

Compare the four arm means of accepted-level counts. If A is MLP/scalar,
B is MLP/categorical, C is residual/scalar and D is residual/categorical, the
categorical effect is B−A for the MLP and D−C for the residual; the backbone
effect is C−A for scalar and D−B for categorical. Their difference
`D - C - B + A` describes interaction. Show per-run data and uncertainty at the
independent training-run level, not by treating evaluation episodes as
independent training runs. A small or uncertain contrast is inconclusive, not
proof of no effect. If a level is never reached, do not invent a finite time to
reach it. Verify conclusions on fresh, disjoint held-out evaluation seeds after
fixing checkpoint and configuration selection.

The TensorBoard tag `Q-network / Bellman target boundary fraction` reports the
fraction of projected target mass in the two endpoint bins for categorical
critics, and the fraction of scalar targets at a clipping bound for scalar
critics. High values warrant inspecting support saturation; endpoint mass can
also arise from valid returns near a boundary. The support and target clipping
are fixed across this campaign, not tuned separately on evaluation results.
Loss scales differ between MSE and cross-entropy and should not be compared as
if they were the same quantity. With this asymmetric support, uniform initial
categorical probabilities imply a value of 42.5; their initial value scale is
therefore different from the scalar critic's. Critic-only warmup remains in
place, but this initial-condition difference is part of the package being tested.
