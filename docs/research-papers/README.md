# Research paper drafts

These are **exploratory research drafts**. The DLO insertion studies include
evidence through 20 December 2026, the ReacherHard cutoff is 18 December 2026,
and the routing drafts include evidence through 22 December 2026.
They use the IEEEtran conference LaTeX class, numerical references,
two-column layout, tables and figures. The lab name is a placeholder, not a
verified author list or affiliation. They have not been submitted and should
not be described as IEEE publications.

## How the evidence is grouped

| Draft | Experiments included | Reason for grouping |
| --- | --- | --- |
| [DLO insertion — PDF](dlo/paper.pdf) · [Browser preview](dlo/paper.html) · [LaTeX](dlo/paper.tex) | Matched scalar/categorical critics, actor architecture, replay admission and the earlier environment-count sweep. | These studies share the nominal DLO task and learner-only acceptance gate. They are separate comparisons, not one factorial experiment. |
| [ReacherHard — PDF](reacherhard/paper.pdf) · [Browser preview](reacherhard/paper.html) · [LaTeX](reacherhard/paper.tex) | Throughput and update-rate profiles, FIFO and flow admission, mixed-precision target inference and the FlashSAC-inspired critic package. | These studies share a different benchmark and success protocol from DLO. The results should not be pooled across tasks. |
| [DLO GPU memory and time to acceptance — PDF](dlo-gpu-capacity/paper.pdf) · [Browser preview](dlo-gpu-capacity/paper.html) · [LaTeX](dlo-gpu-capacity/paper.tex) | RTX 4090 telemetry, the archived six-seed environment sweep, fixed-checkpoint GPU probes and completed replay and actor-refinement pilots. | The [replay pilot](dlo-gpu-capacity/verification.md#paired-training-to-the-independent-gate) and [actor-refinement pilot](dlo-gpu-capacity/verification.md#completed-paired-results) measure wall time to independent learner-only acceptance. |
| [Over-the-Peg replay admission — PDF](over-the-peg-flow/paper.pdf) · [Browser preview](over-the-peg-flow/paper.html) · [LaTeX](over-the-peg-flow/paper.tex) | Frozen state-action flow, matched uniform replay admission and their nominal routing protocol. | The [routing campaign](over-the-peg-flow/README.md) has its own fixture, 100 Hz controller and two independent final test families. |
| [Multi-agent U-clip — PDF](multi-agent-uclip/paper.pdf) · [Browser preview](multi-agent-uclip/paper.html) · [LaTeX](multi-agent-uclip/paper.tex) | Paired scripted pressing experiment, seating diagnostics, related work and a ranked multi-agent RL protocol. | The [U-clip study](multi-agent-uclip/README.md) concerns two physical grippers. The learned comparison is planned. |

The [13 December ReacherHard report](../super_sample/paper.md) remains an
unchanged historical snapshot. Its precision analysis used eight pairs; the
new companion reports the later completed ten-pair record. The
[earlier SuperMimic campaign](../methods/supermimic.md#corrected-budgets-and-cartpole-diagnostic-rerun)
remains in the methods record. The DLO GPU paper reports the subsequent
nominal DLO actor-refinement pilot.

The DLO combined-scaling experiment passed all six smoke arms. Its paired pilot
was stopped at the user's request during its first baseline arm, before any
paired comparison completed. Smoke tests are execution checks, not convergence
or speed results. The manuscripts report the interruption as incomplete; the
stopped job is not a failure at the training cap. Review the campaign's
diagnostics before adding any future completed results.

The DLO draft records the two-seed critic comparison. The
[confirmation protocol](../dlo-env-sweep.md#confirmation-on-fresh-seeds)
covers 20 new seed pairs. The [GPU investigation methods](dlo-gpu-capacity/README.md)
describe telemetry and bounded probes, and the [verification record](dlo-gpu-capacity/verification.md)
reports the follow-up evaluation and training comparisons.

## Keeping the drafts current

When new experimental findings are available, update the relevant manuscript
and this index as part of documenting the work. Group DLO findings with the DLO
paper and ReacherHard findings with its companion; use a separate manuscript
when a research question or evaluation protocol needs its own treatment.
Check the source results, reference identities, failures and limitations before
adding claims. Label incomplete campaigns and preliminary findings clearly,
and preserve the dated historical report as a snapshot. Update the reporting
cutoff and rebuild both the PDF and browser preview after changing a draft.

## Evidence and limitations

- The [DLO sweep notes](../dlo-env-sweep.md) contain the two-seed critic and
  replay tables. The completed critic gate results and configuration comparison
  were checked against the original ignored run directory
  `runs/nominal-dlo-distributional-critic-100m/`. Its checkpoint and replay
  were verified against the archived plan and fixed in the confirmation profile.
- The later actor comparison used one recovered reference for all its arms.
  Its documented checkpoint and replay hashes differ from the original critic
  pilot's verified hashes. The actor records are part of the
  [separate handoff archive](../dlo-machine-handoff.md).
- The [SuperSample notebook](../../notes/supersample.md) and
  [experiment notes](../super_sample/notes.md) preserve ReacherHard summaries,
  including the completed precision campaign. Historical raw run directories
  are absent here. Recover and verify source records before external publication.
- The figures are descriptive plots made from the values in those sources,
  not new statistical analyses. No uncertainty interval is inferred from two
  training seeds. Evaluation episodes are not treated as independent training
  replicates, and capped jobs are not reported as times to success.
- No names, affiliations, significance claims, robot-transfer results or
  completed results for the active scaling study have been invented.

## Rebuild

The editable sources are the `paper.tex` files. The browser previews use
local PNG pages. Open `paper.html` in a browser to read them in the
same IEEE conference layout. They are generated from the LaTeX sources, so
regenerate them after editing a manuscript.

The build requires the [IEEEtran class](https://ctan.org/pkg/ieeetran), a
standard LaTeX installation with `amsmath`, `graphicx`, `url`, `cite` and
`flushend`, plus `dvips` and Ghostscript. IEEEtran is not bundled in this repository. For
example, after making the class available through the normal TeX search path:

```bash
.venv/bin/python docs/research-papers/make_figures.py
.venv/bin/python docs/research-papers/build_pdfs.py
.venv/bin/python docs/research-papers/build_previews.py
```

The first command requires the repository's Matplotlib and NumPy installation.
The PDF builder runs `pdflatex` twice in a temporary directory and saves each
`paper.pdf` beside its source. The preview builder runs LaTeX twice in a temporary directory, then renders its
DVI pages to local PNGs. No training, GPU use or run-data changes are needed.
The LaTeX source can also be opened in an IEEEtran-enabled TeX editor; follow
the target venue's template, authorship, anonymization and submission rules.
