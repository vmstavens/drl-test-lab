# Research paper drafts

These are **exploratory research drafts**, with an evidence cutoff of 18 December
2026. They use the IEEEtran conference LaTeX class, numerical references,
two-column layout, tables and figures. The lab name is a placeholder, not a
verified author list or affiliation. They have not been submitted and should
not be described as IEEE publications.

## How the evidence is grouped

| Draft | Experiments included | Reason for grouping |
| --- | --- | --- |
| [DLO insertion — PDF](dlo/paper.pdf) · [Browser preview](dlo/paper.html) · [LaTeX](dlo/paper.tex) | Matched scalar/categorical critics, actor architecture, replay admission and the earlier environment-count sweep. | These studies share the nominal DLO task and learner-only acceptance gate. They are separate comparisons, not one factorial experiment. |
| [ReacherHard — PDF](reacherhard/paper.pdf) · [Browser preview](reacherhard/paper.html) · [LaTeX](reacherhard/paper.tex) | Throughput and update-rate profiles, FIFO and flow admission, mixed-precision target inference and the FlashSAC-inspired critic package. | These studies share a different benchmark and success protocol from DLO. The results should not be pooled across tasks. |

The [13 December ReacherHard report](../super_sample/paper.md) remains an
unchanged historical snapshot. Its precision analysis used eight pairs; the
new companion reports the later completed ten-pair record. SuperMimic remains
a [separate research track](../methods/supermimic.md#corrected-budgets-and-cartpole-diagnostic-rerun):
its earlier campaign had a scheduling defect and no run passed the full target,
so the evidence is not developed into a separate speedup paper here.

The DLO combined-scaling experiment passed all six smoke arms. Its paired pilot
was stopped at the user's request during its first baseline arm, before any
paired comparison completed. Smoke tests are execution checks, not convergence
or speed results. The manuscripts report the interruption as incomplete; the
stopped job is not a failure at the training cap. Review the campaign's
diagnostics before adding any future completed results.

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
  replay tables. Their original run directories are absent from this checkout;
  the drafts transcribe the saved notes and identify that limitation.
- The completed actor comparison is available locally in the ignored
  `runs/nominal-dlo-refined-reference-20261216/comparison/sweep_results.json`.
  Its recovered DP reference was shared within the actor comparison, but has
  not been shown identical to the earlier archived critic reference.
- The [SuperSample notebook](../../notes/supersample.md) and
  [experiment notes](../super_sample/notes.md) preserve ReacherHard summaries,
  including the completed precision campaign. Historical raw run directories
  are absent here. Recover and verify source records before external publication.
- The two figures are descriptive plots made from the values in those sources,
  not new statistical analyses. No uncertainty interval is inferred from two
  training seeds. Evaluation episodes are not treated as independent training
  replicates, and capped jobs are not reported as times to success.
- No names, affiliations, significance claims, robot-transfer results or
  completed results for the active scaling study have been invented.

## Rebuild

The editable sources are the `paper.tex` files. The browser previews use
three local PNG pages each; open `paper.html` in a browser to read them in the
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
