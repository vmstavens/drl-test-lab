# Cooperative multi-agent manipulation

[Paper](paper.pdf) · [Browser preview](paper.html) · [LaTeX](paper.tex) · [Experiment profile](../../../configs/research/multi_agent_uclip.json)

U-clip is the first example in this track. We ask whether splitting a joint
controller into two role-conditioned policies improves final seating. The
first proposed comparison pairs joint PPO and MAPPO with the same observations,
demonstrations, sample budget, supervisor and evaluation panels. The paper
ranks follow-up methods and explains how to separate control architecture
from the effect of using a different optimization objective.

## Measured coordination probe

We ran 72 scripted physical trials on 24 new reset families. These trials
use the native collection verifier and are excluded from policy training and
evaluation. No multi-agent learner has been trained.

| Press order | Success | Incomplete seating without a physics error | Physics guard or warning | Median controls |
| --- | ---: | ---: | ---: | ---: |
| Together | 20/24 | 4 | 0 | 226 |
| A first | 16/24 | 8 | 0 | 289 |
| B first | 11/24 | 4 | 9 | 283.5 |

Neither sequential order recovered a failed simultaneous press. All 24
simultaneous trials were still outside the final seating tolerance just
before opening. The crossing height at that point was 23.8–34.5 mm for the
20 eventual successes and 47.1–47.5 mm for four misses. Test whether the
observed cable shape predicts that distinction on new cases. Keep the final
seating check after release. These measurements do not justify adding a
hard release threshold.

## Reproduce the pilot

Use the [pinned source and Python 3.11 setup](../../over-the-peg-experiments.md#set-up-and-check-on-cpu).
Only the routing source and its environment are needed for U-clip. With a
different checkout, pass `--source` to the launcher and adjust the audit
working directory. Use a fresh `--output` for repeat runs. All data stay
under ignored run directories by default.

```bash
.venv/bin/python tools/run_uclip_coordination.py
.venv/bin/python tools/run_uclip_coordination.py --workers 8 --execute
.venv/bin/python docs/research-papers/multi-agent-uclip/plot_pilot.py
(
  cd runs/over-the-peg/source
  PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python \
    ../../../docs/research-papers/multi-agent-uclip/audit_release.py \
    --folder ../../uclip-press-order
)
```

The [figure script](plot_pilot.py) verifies the family pairing, trajectory
hashes and observation/action widths. The [release audit](audit_release.py)
reconstructs geometry from recorded joint positions and the native episode
model. It checks final geometry against the original verifier and reads the
frame immediately preceding the first joint opening command. It does not
simulate new actions or reconstruct contact memory.

The [historical study](../../u-clip.md) used different cases and a learned
diffusion policy. Its 179/200 result is context for failure diagnosis.
Comparing that success rate with these 24 scripted resets would confound
the controller, sampling procedure and evaluation protocol.
