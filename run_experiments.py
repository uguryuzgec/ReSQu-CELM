"""Five-dataset nested-CV reproduction for ReSQu-CELM only.

Examples:
    python run_experiments.py --dataset all
    python run_experiments.py --dataset WaveformEW --fold 1
"""

from __future__ import annotations

import os

# Keep linear-algebra thread counts stable on machines with many CPU cores.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from resqu_celm import ConstrainedElmClassifier


ROOT = Path(__file__).resolve().parent
DATASETS = {
    "BreastCancer": "BreastCancer.csv",
    "Digits": "Digits.csv",
    "Hill-Valley": "Hill-valley.csv",
    "Madelon": "Madelon.csv",
    "WaveformEW": "WaveformEW.csv",
}
GRID = [
    {"L": L, "C": C}
    for L, C in itertools.product((48, 100, 200), (1000.0, 1e100))
]
OUTER_SEEDS = range(5)


def load_dataset(name: str):
    path = ROOT / "data" / DATASETS[name]
    frame = pd.read_csv(path, header=None)
    if name == "BreastCancer":
        # The first column is a patient/sample ID, used for grouped folds.
        groups = frame.iloc[:, 0].to_numpy()
        X = frame.iloc[:, 1:-1].to_numpy(dtype=float)
    else:
        groups = None
        X = frame.iloc[:, :-1].to_numpy(dtype=float)
    y = LabelEncoder().fit_transform(frame.iloc[:, -1].to_numpy())
    return X, y, groups, path


def splits(X, y, groups, *, inner: bool):
    n_splits, random_state = (3, 123) if inner else (10, 42)
    splitter = (
        StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        if groups is not None
        else StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    )
    return list(splitter.split(X, y, groups))


def scaled(train, evaluation):
    scaler = MinMaxScaler()
    return scaler.fit_transform(train), scaler.transform(evaluation)


def model(params, seed):
    return ConstrainedElmClassifier(
        n_hidden=params["L"],
        act_name="sigmoid",
        C=params["C"],
        seed=seed,
        strategy_mode="random_order",
    )


def fit_predict(estimator, X_train, y_train, X_eval):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="overflow encountered in exp")
        started = time.perf_counter()
        estimator.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started
        prediction = estimator.predict(X_eval)
    return np.asarray(prediction, dtype=int), fit_seconds


def select_params(X_train, y_train, groups_train):
    prepared = []
    for train_idx, valid_idx in splits(X_train, y_train, groups_train, inner=True):
        A, B = scaled(X_train[train_idx], X_train[valid_idx])
        prepared.append((A, y_train[train_idx], B, y_train[valid_idx]))

    started = time.perf_counter()
    scores = []
    for params in GRID:
        fold_scores = []
        for A, train_y, B, valid_y in prepared:
            prediction, _ = fit_predict(model(params, 2026), A, train_y, B)
            fold_scores.append(
                f1_score(valid_y, prediction, average="weighted", zero_division=0)
            )
        scores.append(float(np.mean(fold_scores)))
    best = int(np.argmax(scores))  # First candidate wins a tie.
    return GRID[best], scores[best], time.perf_counter() - started


def metric_row(name, fold, seed, params, true, predicted, fit_seconds):
    return {
        "dataset": name,
        "fold": fold,
        "seed": seed,
        "model": "ReSQu-CELM",
        "params": json.dumps(params, sort_keys=True),
        "accuracy": accuracy_score(true, predicted),
        "precision_weighted": precision_score(
            true, predicted, average="weighted", zero_division=0
        ),
        "recall_weighted": recall_score(
            true, predicted, average="weighted", zero_division=0
        ),
        "weighted_f1": f1_score(
            true, predicted, average="weighted", zero_division=0
        ),
        "macro_f1": f1_score(true, predicted, average="macro", zero_division=0),
        "fit_seconds": fit_seconds,
    }


def run_dataset(name: str, only_fold: int | None, output: Path):
    X, y, groups, data_path = load_dataset(name)
    outer_folds = splits(X, y, groups, inner=False)
    if only_fold is not None and not 1 <= only_fold <= len(outer_folds):
        raise ValueError(f"fold must be between 1 and {len(outer_folds)}")

    scores, selections, predictions = [], [], []
    for fold, (train_idx, test_idx) in enumerate(outer_folds, 1):
        if only_fold is not None and fold != only_fold:
            continue
        train_X, train_y = X[train_idx], y[train_idx]
        test_X, test_y = X[test_idx], y[test_idx]
        params, inner_score, tune_seconds = select_params(
            train_X, train_y, None if groups is None else groups[train_idx]
        )
        selections.append(
            {
                "dataset": name,
                "fold": fold,
                "model": "ReSQu-CELM",
                "params": json.dumps(params, sort_keys=True),
                "inner_weighted_f1": inner_score,
                "tune_seconds": tune_seconds,
            }
        )
        A, B = scaled(train_X, test_X)
        for seed in OUTER_SEEDS:
            predicted, fit_seconds = fit_predict(model(params, seed), A, train_y, B)
            scores.append(metric_row(name, fold, seed, params, test_y, predicted, fit_seconds))
            if seed == 0:
                predictions.extend(
                    {
                        "dataset": name,
                        "fold": fold,
                        "row_index": int(test_idx[j]),
                        "actual": int(test_y[j]),
                        "predicted": int(predicted[j]),
                    }
                    for j in range(len(test_idx))
                )
        print(f"{name}: fold {fold}/{len(outer_folds)} complete", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    suffix = "" if only_fold is None else f"_fold{only_fold}"
    pd.DataFrame(scores).to_csv(output / f"{name}{suffix}_scores.csv", index=False)
    pd.DataFrame(selections).to_csv(output / f"{name}{suffix}_selections.csv", index=False)
    pd.DataFrame(predictions).to_csv(output / f"{name}{suffix}_predictions.csv", index=False)
    metadata = {
        "dataset": name,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "rows": len(y),
        "features": X.shape[1],
        "folds_completed": len(selections),
        "outer_seeds": list(OUTER_SEEDS),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }
    (output / f"{name}{suffix}_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    parser.add_argument("--fold", type=int, help="Run one outer fold for a quick check")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    names = DATASETS if args.dataset == "all" else [args.dataset]
    for name in names:
        run_dataset(name, args.fold, args.output)


if __name__ == "__main__":
    main()
