# QuakeTwin

Repository: https://github.com/karantzasstamatis/QuakeTwin

A building-level earthquake damage model for Northern Athens, and a pre-registered
survey-design experiment asking: how many buildings must be inspected before this
model's risk ranking beats simply ranking by distance to the fault?

Full methodology and results are in the paper: `main.tex` (source) — compiled PDF
available on request / via the preprint link once posted.

## Status

This repository accompanies a preprint in preparation. **The survey-experiment
results in `voi/` currently run on a simulated replica of the Northern Athens
building stock, built from the model's own regional statistics — not on the
real 24,199-building footprint dataset.** The replica is roughly twice as
damage-prone as the model's main scenario case. This is disclosed in the
paper's Limitations section. Results will be updated once the experiment is
re-run on the real footprints.

## Contents

- `main.tex` — paper source (LaTeX)
- `fig/` — figures referenced in the paper
- `voi/voi.py` — the survey/ranking experiment (replica-stock version; see
  Status above)
- `validation/protocol.py` — the validation toolkit: parameter freezing with a
  SHA-256 registry, Brier score and skill, reliability tables, leave-one-event-out
  cross-validation, and stratified sampling for the planned field survey
- `scripts/dyfi_residuals.py` — the DYFI community-intensity residual analysis
  (Section 8 of the paper): response-weighted regional means with bootstrap
  confidence intervals, event-demeaned residuals, spatial correlation by
  distance bin, and spatial block cross-validation. Note: the raw DYFI report
  snapshot and model-predicted-intensity files needed to re-run this script are
  not included here yet (see the paper's Data and Code Availability section).

## Model summary

QuakeTwin estimates EMS-98 damage-grade probabilities building by building for
a scenario earthquake, using a two-branch intensity-prediction logic tree
(Papazachos & Papaioannou 1997; Allen, Wald & Worden 2012), a spatial
correlation model for within-event shaking, and ESRM20-based exposure and
vulnerability. Full details, equations, and references are in `main.tex`.

## Citation

Citation details (repository DOI via Zenodo, preprint link) will be added once
the preprint is posted.

## License

To be added.
