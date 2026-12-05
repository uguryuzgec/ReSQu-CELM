# ReSQu-CELM revision reproduction package

This directory extends the original five-dataset ReSQu-CELM release with the
missing comparison, Ecoli, component-control, and Dry Bean experiment code.
The archived October 2026 scripts were moved to relative paths without
changing their model-selection or evaluation logic. These additional scripts
have not yet been rerun as a complete package against all manuscript tables.

## Install

Use Python 3.12 and install `requirements.txt`. The pinned NumPy, pandas,
SciPy, and scikit-learn versions match the manuscript's recorded run.
`intelelm/` contains the local IntelELM-based model code used in that run,
including the ReSQu constructor. The source was derived from
[IntelELM](https://github.com/thieu1995/IntelELM); see `LICENSE`.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Run commands from the repository root. The six headerless benchmark CSVs are
in `data/`. BreastCancer's first column is a grouping ID, not a predictor.

## Experiment map

| Manuscript experiment | Command | Protocol |
| --- | --- | --- |
| Five primary datasets, ReSQu only | `python run_experiments.py --dataset all` | Nested 10×3 folds; five outer seeds |
| Seven-model primary comparison | `python reproduction/benchmark.py --dataset WaveformEW` | Repeat for BreastCancer, Madelon, Hill-Valley, Digits |
| Ecoli seven-model comparison | `python reproduction/benchmark.py --dataset Ecoli` | Five repetitions of stratified two-fold CV; fixed parameters |
| CSELM, CMELM and adapted meta comparisons | `python reproduction/author_aligned_experiments.py --dataset WaveformEW --model CSELM` | Repeat per dataset/model; skip meta models on Ecoli |
| MetaDELM/MetaMELM author-source comparison | `python reproduction/meta_author_baseline.py --dataset WaveformEW` | Primary datasets only; source commit in script |
| Matched-pair and common-output controls | `python reproduction/controlled_2026_10_17/controlled.py --dataset WaveformEW` | Repeat five primary datasets, then use `--summarize` |
| Post hoc best-single comparison | `node reproduction/posthoc_best_single_check.mjs` | Reads archived ablation and matched-pair CSVs; no Python packages needed |
| Alternative allocation and order controls | `python reproduction/extension_analysis.py --dataset WaveformEW` | Repeat five primary datasets, then use `--summarize` |
| Dry Bean | `python reproduction/external_dry_bean.py` | Fixed parameters, stratified group five-fold CV; ARFF is included in `data/` |

`reproduction/ORIGINAL_PROTOCOL.md` records the frozen primary/Ecoli protocol.
It mentions the original Windows path; in this release the data live under
`data/`. The full model selections used by the component controls are included
as `reproduction/*_selections.csv`. The five-dataset ReSQu reference rows are
in `reference_results/` and can be checked with `verify_reference.py` after
rerunning the standalone experiment.
`python reproduction/prepare_dry_bean.py` verifies the bundled Dry Bean file
and can retrieve it again from UCI if it is missing.
`close_baselines.py` retains the earlier paper-style comparison as an audit
trail; the manuscript's later close-method table uses the MATLAB-aligned
constructors in `author_aligned_experiments.py`.

## Interpretation and scope

Primary nested results, Ecoli fixed-setting results, and Dry Bean fixed-setting
results use different protocols and must be reported separately. The matched
pair and common-output runs are diagnostics at ReSQu-selected hyperparameters,
not independently tuned full-method rankings. The close CELM ports are
independent reimplementations; `author_aligned_models.py` documents their
MATLAB provenance. The meta source is pinned to commit `3184966` as recorded
in `meta_author_baseline.py`. Fold-level Wilcoxon calculations are exploratory
because cross-validation training sets overlap. Fit times depend on hardware.

Before publishing, the authors should run each experiment on the intended
machine, compare regenerated tables against the manuscript, and confirm the
redistribution terms and attribution for third-party code and datasets.
