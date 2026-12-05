# ReSQu-CELM revision reproduction package

This repository contains the ReSQu-CELM implementation and the reproducibility materials used in the revised manuscript, **“Randomized Strategy Quartered-Constrained Extreme Learning Machine (ReSQu-CELM) for Classification Problems.”**

The package includes the primary nested-validation experiments, comparison-model experiments, the separate Ecoli evaluation, component-control analyses, the Dry Bean evaluation, archived fold/seed records, and scripts used to verify the post hoc component analyses.

The primary nested analysis, Ecoli evaluation, and Dry Bean evaluation use distinct experimental protocols. Their results should therefore be interpreted separately, as described in the manuscript.

## Installation

The recorded experiments used Python 3.12. The package versions in `requirements.txt` match the software environment reported in the manuscript.

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Run all commands from the repository root.

The six headerless benchmark CSV files are provided in `data/`. For BreastCancer, the first column is a sample identifier used for grouped validation and is not included as a predictor.

Further dataset provenance, hashes, and licensing information are provided in `DATA.md`.

## Experiment map

| Manuscript experiment | Command | Protocol |
|---|---|---|
| Five primary datasets, ReSQu-CELM only | `python run_experiments.py --dataset all` | Nested 10 outer / 3 inner folds, with stochastic fits repeated using seeds 0–4 |
| Seven-model primary comparison | `python reproduction/benchmark.py --dataset WaveformEW` | Repeat for BreastCancer, Madelon, Hill-Valley, and Digits |
| Ecoli seven-model comparison | `python reproduction/benchmark.py --dataset Ecoli` | Five repetitions of stratified two-fold validation with prespecified parameters |
| CSELM, CMELM, and adapted meta comparisons | `python reproduction/author_aligned_experiments.py --dataset WaveformEW --model CSELM` | Repeat for the relevant datasets and models. Meta models are not evaluated on Ecoli |
| MetaDELM / MetaMELM author-source comparison | `python reproduction/meta_author_baseline.py --dataset WaveformEW` | Five primary datasets only |
| Matched-pair and common-output controls | `python reproduction/controlled_2026_10_17/controlled.py --dataset WaveformEW` | Repeat for the five primary datasets, then use `--summarize` |
| Post hoc best-single comparison | `node reproduction/posthoc_best_single_check.mjs` | Recomputes the reported gaps from archived fold/seed records |
| Alternative allocation and order controls | `python reproduction/extension_analysis.py --dataset WaveformEW` | Repeat for the five primary datasets, then use `--summarize` |
| Dry Bean evaluation | `python reproduction/external_dry_bean.py` | Fixed parameters with stratified group five-fold validation |

`reproduction/ORIGINAL_PROTOCOL.md` records the frozen primary and Ecoli experimental protocol used for the revision. The original local Windows data path is retained there as part of the experimental record. In this public repository, the corresponding files are provided under `data/`.

The model selections used by the component controls are included in the relevant CSV files under `reproduction/`. Archived records are also provided for the matched-budget ablation, matched-pair control, and common-output control.

## Verification

After reproducing the standalone ReSQu-CELM experiments, the generated predictions, selected hyperparameters, and non-time metrics can be compared with the archived revision results using:

```bash
python verify_reference.py
```

Fit and tuning times are intentionally excluded from this equality check because they depend on the execution environment.

The post hoc best-single gaps reported in Tables 13 and 14 can be recomputed directly from the archived fold/seed records using:

```bash
node reproduction/posthoc_best_single_check.mjs
```

The best-single reference in this analysis is selected retrospectively from the outer-test results. This comparison is therefore descriptive and is not a training-time model-selection procedure.

## Interpretation and scope

The five primary datasets use nested model selection with shared outer partitions and fold-local preprocessing.

Ecoli uses a separate repeated stratified two-fold protocol with prespecified settings because its rarest class contains only two observations.

Dry Bean uses a separate stratified group five-fold evaluation with fixed hyperparameters.

The matched-pair and common-output experiments are diagnostic component controls performed at ReSQu-CELM-selected settings. They are not independently optimized full-method rankings.

The close constrained-ELM implementations preserve model-specific pair construction and numerical output-layer choices. The common-output diagnostic reduces these differences but does not eliminate the need to interpret the complete-method comparisons separately.

Cross-validation fold-level Wilcoxon analyses are exploratory because the training partitions overlap. Fit times are specific to the reported implementation, hardware, and fitting stage.

The repository provides the experiment scripts and archived records used to support the reported revision analyses. It does not claim an independent third-party end-to-end reproduction of the complete study.

## Data

See `DATA.md` for dataset provenance, exact file hashes, preprocessing notes, and the separate treatment of the Ecoli and Dry Bean datasets.

## License and attribution

This repository is distributed under the GPL-3.0 license.

The local ELM implementation is derived from IntelELM. Relevant attribution and licensing information are retained in the repository. Dataset provenance and licensing information are documented in `DATA.md`.
