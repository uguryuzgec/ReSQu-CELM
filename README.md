# ReSQu-CELM

Minimal, standalone Python code and the five primary datasets used for the
ReSQu-CELM manuscript revision. This repository contains **ReSQu-CELM only**;
comparison algorithms and the separate Ecoli protocol are not included.

## Contents

- `resqu_celm.py`: the four-strategy hidden-layer construction and output solver.
- `run_experiments.py`: the manuscript's nested cross-validation for the five
  primary datasets.
- `data/`: the exact numeric, headerless CSV files used in the experiments.
- `reference_results/`: the ReSQu-CELM rows from the completed revision run.
- `verify_reference.py`: compare reproduced results with those reference rows.
- `DATA.md`: dataset handling, hashes, and source notes.

## Installation

Python 3.12 was used for the revision run. In a terminal opened in this folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The experiment code uses NumPy, pandas, SciPy, and scikit-learn. The numerical
versions used for the recorded results are listed in `requirements.txt`.

## Run

One fold is a quick check:

```powershell
.venv\Scripts\python run_experiments.py --dataset WaveformEW --fold 1
```

Run the complete five-dataset protocol:

```powershell
.venv\Scripts\python run_experiments.py --dataset all
```

The complete run can take substantial time, especially on Madelon. Files are
written to `results/`. Each dataset produces fold/seed scores, selected `L,C`
values, seed-0 predictions, and metadata. `results/` is ignored by Git.

Check reproduced values against the saved reference (excluding machine-dependent
timings):

```powershell
.venv\Scripts\python verify_reference.py
```

## Experimental protocol

- Five datasets: BreastCancer, Digits, Hill-Valley, Madelon, WaveformEW.
- Outer evaluation: shuffled stratified 10-fold CV (`random_state=42`). For
  BreastCancer, the first CSV column is a sample ID and folds are stratified
  **and grouped by this ID**. It is never used as a feature.
- Inner model selection: shuffled stratified 3-fold CV (`random_state=123`),
  also grouped for BreastCancer. The criterion is Weighted-F1.
- Search grid: hidden neurons `L` in `{48, 100, 200}` and `C` in
  `{1000, 1e100}`. The stochastic inner fit uses seed `2026`. Ties choose the
  first candidate in the listed grid.
- Outer fits: seeds `0, 1, 2, 3, 4`. Feature scaling is fitted separately on
  each training partition. No test-fold data enter tuning or scaling.
- The model uses sigmoid activation, `random_order` strategy mode, four
  cyclically interleaved strategy types, and `pinv(H, rcond=1/C)` for the
  output weights. `C` is the pseudoinverse cutoff parameter in this code; it
  is not also used in a separate ridge calculation.
- The CSV score files include accuracy, weighted precision, weighted recall,
  Weighted-F1, macro F1, and fit-only time. Timing is machine-dependent.

The five primary datasets are the ones used in the manuscript's cross-dataset
ranking and nested model selection. Ecoli has a rare class with only two
samples and was evaluated separately with fixed settings; it is deliberately
absent from this compact release.

## Reproducibility note

`reference_results/` contains the exact ReSQu-CELM score, selection, and
prediction rows retained from the completed revision experiments. If package
versions and thread settings match, predictions and metrics should agree.
Fit and tuning times will depend on the computer. The random pair sampling,
four strategy formulas, sigmoid, and output solver in `resqu_celm.py` are
preserved from the local revision code. Its import of IntelELM's activation
module was replaced by the identical sigmoid function, making the model
standalone.

## Code provenance and license

The standalone model was extracted from the local IntelELM-based revision
project. [IntelELM](https://github.com/thieu1995/IntelELM) provides the
framework on which that project was built. Its GPL-3.0 license is included
in `LICENSE`. The five CSVs were copied from the local IntelELM data directory;
see `DATA.md` for hashes and handling.
