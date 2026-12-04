# ReSQu-CELM revision experiment protocol (frozen 9 October 2026)

## Data and splits

- Source data: the six numeric, headerless CSVs under `D:\IntelELM\intelelm\data\cls`.
- BreastCancer is UCI Breast Cancer Wisconsin (Original): column 1 of the local
  CSV is the sample code number (an ID), not a predictor. Exclude it, leaving
  9 measured features. Some IDs repeat, so use stratified group folds on this
  dataset to keep the same ID out of both training and test partitions.
  Source: https://archive.ics.uci.edu/dataset/15/breast%2Bcancer%2Bwisconsin%2Boriginal
- Read with `header=None`; last column is the class label. Fit `LabelEncoder` on
  labels only. The feature transformer is `MinMaxScaler`, fitted separately on
  each training partition and applied to its validation/test partition.
- WaveformEW, Madelon, Hill-Valley, and Digits: outer stratified 10-fold CV,
  shuffled with `random_state=42`. BreastCancer: stratified *group* 10-fold CV
  by sample code number with the same random state.
- Ecoli: stratified 2-fold CV repeated five times with `random_state=42`. Its
  rarest class has two samples. Ecoli is reported separately and omitted from
  cross-dataset ranks and Wilcoxon tests. No inner tuning is possible while
  retaining this class in every inner training fold; its model settings are
  prespecified below.
- Every model uses the same outer splits within each dataset. No test-fold data
  enter preprocessing, model selection, or pair construction.

## Model selection and repetitions

- Primary selection metric: inner-validation Weighted-F1. Within each of the
  five primary datasets' outer training folds, use shuffled stratified 3-fold
  CV (`random_state=123`); BreastCancer's inner folds are also grouped by ID.
  Ties choose the first candidate in the listed grid.
- ReSQu-CELM random order and notebook CDELM: hidden nodes in `{48,100,200}`
  and `C` in `{1000, 1e100}`. The CDELM implementation follows the notebook's
  different-class pair rule, with a finite attempt cap for reproducibility.
- Standard ELM: hidden nodes in `{48,100,200}`.
- SVM RBF: `C` in `{0.1,1,10}`, gamma in `{scale,0.1}`.
- MLP logistic/Adam: hidden nodes in `{50,100}`, alpha in `{1e-4,1e-2}`;
  `max_iter=500`, no early stopping (matching the original comparison's
  iteration limit and avoiding a tiny internal validation split).
- Decision Tree: max depth in `{None,10}`, minimum leaf in `{1,5}`.
- Random Forest: 100 trees, max depth in `{None,10}`, minimum leaf in `{1,5}`.
- Inner tuning fixes `seed=2026` for stochastic candidates. Outer fitting repeats
  stochastic models with seeds `{0,1,2,3,4}`; deterministic SVM runs once.
  Model selection is performed once per outer fold and model, independent of
  the outer test labels.
- Ecoli fixed settings: ReSQu and CDELM `L=100,C=1000`; ELM `L=100`;
  SVM `C=1,gamma=scale`; MLP `100` hidden nodes, `alpha=1e-4`,
  `max_iter=500`, no early stopping; Decision Tree defaults; Random Forest
  100 trees. Ecoli's rows are descriptive and not directly comparable with
  the nested-tuned primary-dataset rows.

## Reporting

- Metrics per outer fold and seed: accuracy, weighted precision, weighted
  recall, weighted F1, macro F1, and fit-only time. The manuscript's general
  F1-score is identical to Weighted-F1 in the original code; generated tables
  retain one Weighted-F1 column to avoid duplication.
- For each model, first average its outer-seed values within a fold; report the
  mean and sample standard deviation of fold means. Fit times exclude tuning
  and preprocessing; tuning time is logged separately.
- Ablation uses each fold's inner-selected ReSQu `L,C` across strategies 1–4,
  fixed order, and random order, with the same five outer seeds. This preserves
  equal hidden-node budgets (all tested `L` are divisible by four). The
  implementation interleaves strategy labels by cycling through
  a four-label base sequence; it does not construct four contiguous blocks.
  This ablation does not claim to isolate neuron-column order: current code
  changes which sampled pair is assigned to each strategy.
- A standard ELM row is generated separately at the same selected ReSQu `L`
  for that fold and the same five seeds. The main ELM comparison may select a
  different `L` through its own inner validation.
- Sensitivity analysis evaluates `L={24,48,100,200,500}` separately at
  `C={1000,1e100}`, five seeds, on the same outer splits. This displays the
  interaction of node count and output-weight regularization. It is
  descriptive and does not choose the primary comparison's hyperparameters.
- Rank models within each of the five primary datasets; average these ranks
  across datasets. For time, lower is better. Report accuracy, precision,
  recall, Weighted-F1 and fit-only time ranks. The overall average uses
  accuracy, precision, Weighted-F1 and time; weighted recall equals accuracy
  for single-label classification and is shown but not counted twice.
- Wilcoxon signed-rank comparisons use the ten paired outer-fold Weighted-F1
  means (averaged across stochastic seeds) for ReSQu against each of six
  baselines on each primary dataset. Two-sided tests; adjust all 30 p-values
  with Holm's procedure. These CV-fold p-values are exploratory because folds
  share training observations.
- Save raw fold/seed scores, selected hyperparameters, predictions, package
  versions, dataset hashes, and generated table files. Do not copy numbers
  into the manuscript until all tables validate against raw records.

## Boundaries

This protocol targets the paper's existing model set and tables. It does not
constitute an external validation set or a close-method CSELM/CMELM benchmark.
Results from the earlier header-dropping notebooks are superseded.
