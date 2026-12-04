"""Reproducible nested-CV benchmark for the ReSQu-CELM revision.

Run from any directory: python benchmark.py --dataset WaveformEW
Outputs are checkpointed by dataset in this directory.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


PROJECT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
DATASETS = {
    "WaveformEW": "WaveformEW.csv",
    "Ecoli": "ecoli.csv",
    "BreastCancer": "BreastCancer.csv",
    "Madelon": "Madelon.csv",
    "Hill-Valley": "Hill-valley.csv",
    "Digits": "Digits.csv",
}
PRIMARY = tuple(name for name in DATASETS if name != "Ecoli")
MODELS = ("ReSQu-CELM", "CDELM", "ELM", "SVM", "MLP", "Decision Tree", "Random Forest")
OUTER_SEEDS = range(5)

sys.path.insert(0, str(PROJECT))
with contextlib.redirect_stdout(io.StringIO()):
    from intelelm import ElmClassifier
    from intelelm.model.constrained_elm import ConstrainedElmClassifier


class NotebookCDELM:
    """Notebook CDELM formula, with bounded pair search and stable sigmoid."""

    def __init__(self, n_hidden: int, C: float, seed: int):
        self.n_hidden, self.C, self.seed = n_hidden, C, seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NotebookCDELM":
        rng = np.random.default_rng(self.seed)
        y_onehot = OneHotEncoder(sparse_output=False).fit_transform(y.reshape(-1, 1))
        n_samples, n_features = X.shape
        n_classes = y_onehot.shape[1]
        self.weights = np.zeros((self.n_hidden, n_features))
        self.biases = np.zeros(self.n_hidden)
        flag = 1
        neuron = 0
        attempts = 0
        max_attempts = max(10000, 200 * self.n_hidden)
        while neuron < self.n_hidden:
            attempts += 1
            if attempts > max_attempts:
                raise ValueError("CDELM could not select enough valid between-class pairs")
            i = rng.integers(0, n_samples)
            j = rng.integers(0, n_samples)
            if i == j or y[i] == y[j]:
                continue
            difference = X[i] - X[j]
            norm_sq = float(difference @ difference)
            if norm_sq == 0:
                continue
            if norm_sq < 1 / (flag * n_classes):
                flag += 1
                continue
            self.weights[neuron] = 2 * difference / norm_sq
            self.biases[neuron] = (X[j] @ X[j] - X[i] @ X[i]) / norm_sq
            neuron += 1
        H = expit(X @ self.weights.T + self.biases)
        if self.C == 1e100:
            self.output_weights = np.linalg.pinv(H) @ y_onehot
        else:
            gram = H.T @ H + np.eye(self.n_hidden) / self.C
            self.output_weights = np.linalg.solve(gram, H.T @ y_onehot)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(expit(X @ self.weights.T + self.biases) @ self.output_weights, axis=1)


def candidates(model: str, ecoli: bool = False) -> list[dict]:
    if ecoli:
        fixed = {
            "ReSQu-CELM": {"L": 100, "C": 1000.0},
            "CDELM": {"L": 100, "C": 1000.0},
            "ELM": {"L": 100},
            "SVM": {"C": 1.0, "gamma": "scale"},
            "MLP": {"L": 100, "alpha": 1e-4},
            "Decision Tree": {"max_depth": None, "min_samples_leaf": 1},
            "Random Forest": {"max_depth": None, "min_samples_leaf": 1},
        }
        return [fixed[model]]
    if model in ("ReSQu-CELM", "CDELM"):
        return [{"L": L, "C": C} for L, C in itertools.product((48, 100, 200), (1000.0, 1e100))]
    if model == "ELM":
        return [{"L": L} for L in (48, 100, 200)]
    if model == "SVM":
        return [{"C": C, "gamma": gamma} for C, gamma in itertools.product((0.1, 1.0, 10.0), ("scale", 0.1))]
    if model == "MLP":
        return [{"L": L, "alpha": alpha} for L, alpha in itertools.product((50, 100), (1e-4, 1e-2))]
    if model in ("Decision Tree", "Random Forest"):
        return [{"max_depth": depth, "min_samples_leaf": leaf} for depth, leaf in itertools.product((None, 10), (1, 5))]
    raise ValueError(model)


def make_model(name: str, params: dict, seed: int, *, ecoli: bool = False, mode: str = "random_order"):
    if name == "ReSQu-CELM":
        return ConstrainedElmClassifier(
            n_hidden=params["L"], act_name="sigmoid", C=params["C"], seed=seed,
            strategy_mode=mode,
        )
    if name == "CDELM":
        return NotebookCDELM(params["L"], params["C"], seed)
    if name == "ELM":
        return ElmClassifier(layer_sizes=(params["L"],), act_name="sigmoid", seed=seed)
    if name == "SVM":
        return SVC(kernel="rbf", C=params["C"], gamma=params["gamma"])
    if name == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(params["L"],), activation="logistic", solver="adam",
            alpha=params["alpha"], max_iter=500, early_stopping=False,
            random_state=seed,
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
            random_state=seed,
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=100, max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"], random_state=seed, n_jobs=1,
        )
    raise ValueError(name)


def fit_predict(model, X_train, y_train, X_test):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="overflow encountered in exp")
        warnings.filterwarnings("ignore", category=sklearn.exceptions.ConvergenceWarning)
        started = time.perf_counter()
        model.fit(X_train, y_train)
        duration = time.perf_counter() - started
        predicted = model.predict(X_test)
    return np.asarray(predicted, dtype=int), duration


def scale_pair(X_train, X_test):
    scaler = MinMaxScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test)


def select_params(name: str, X_train: np.ndarray, y_train: np.ndarray,
                  groups_train: np.ndarray | None = None):
    inner = (StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=123)
             if groups_train is not None else StratifiedKFold(n_splits=3, shuffle=True, random_state=123))
    folds = list(inner.split(X_train, y_train, groups_train))
    prepared = []
    for train_idx, valid_idx in folds:
        A, B = scale_pair(X_train[train_idx], X_train[valid_idx])
        prepared.append((A, y_train[train_idx], B, y_train[valid_idx]))
    started = time.perf_counter()
    scores = []
    for params in candidates(name):
        fold_scores = []
        for A, train_y, B, valid_y in prepared:
            estimator = make_model(name, params, 2026)
            prediction, _ = fit_predict(estimator, A, train_y, B)
            fold_scores.append(f1_score(valid_y, prediction, average="weighted", zero_division=0))
        scores.append(float(np.mean(fold_scores)))
    best = int(np.argmax(scores))
    return candidates(name)[best], scores[best], time.perf_counter() - started


def metric_row(dataset: str, fold: int, seed: int, name: str, params: dict,
               y_true: np.ndarray, y_pred: np.ndarray, fit_seconds: float) -> dict:
    return {
        "dataset": dataset,
        "fold": fold,
        "seed": seed,
        "model": name,
        "params": json.dumps(params, sort_keys=True),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "fit_seconds": fit_seconds,
    }


def save_csv(name: str, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(HERE / name, index=False)


def run_dataset(dataset: str) -> None:
    data_path = PROJECT / "data" / DATASETS[dataset]
    frame = pd.read_csv(data_path, header=None)
    X = frame.iloc[:, 1:-1].to_numpy(dtype=float) if dataset == "BreastCancer" else frame.iloc[:, :-1].to_numpy(dtype=float)
    y = LabelEncoder().fit_transform(frame.iloc[:, -1].to_numpy())
    groups = frame.iloc[:, 0].to_numpy() if dataset == "BreastCancer" else None
    ecoli = dataset == "Ecoli"
    splitter = (
        RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=42)
        if ecoli else StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
        if groups is not None else StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    )
    folds = list(splitter.split(X, y, groups))
    scores, selections, predictions, ablations = [], [], [], []
    for fold_number, (train_idx, test_idx) in enumerate(folds, 1):
        outer_X_train, outer_X_test = X[train_idx], X[test_idx]
        outer_y_train, outer_y_test = y[train_idx], y[test_idx]
        A, B = scale_pair(outer_X_train, outer_X_test)
        chosen = {}
        for name in MODELS:
            if ecoli:
                params, inner_score, tune_seconds = candidates(name, ecoli=True)[0], np.nan, 0.0
            else:
                params, inner_score, tune_seconds = select_params(
                    name, outer_X_train, outer_y_train,
                    None if groups is None else groups[train_idx],
                )
            chosen[name] = params
            selections.append({
                "dataset": dataset, "fold": fold_number, "model": name,
                "params": json.dumps(params, sort_keys=True),
                "inner_weighted_f1": inner_score, "tune_seconds": tune_seconds,
            })
            seeds = (0,) if name == "SVM" else OUTER_SEEDS
            for seed in seeds:
                estimator = make_model(name, params, seed, ecoli=ecoli)
                y_pred, fit_seconds = fit_predict(estimator, A, outer_y_train, B)
                scores.append(metric_row(dataset, fold_number, seed, name, params,
                                         outer_y_test, y_pred, fit_seconds))
                if name == "ReSQu-CELM" and seed == 0:
                    predictions.extend({
                        "dataset": dataset, "fold": fold_number,
                        "row_index": int(test_idx[j]), "actual": int(outer_y_test[j]),
                        "predicted": int(y_pred[j]),
                    } for j in range(len(test_idx)))

        # Ablation uses exactly the selected ReSQu node budget and C for this fold.
        params = chosen["ReSQu-CELM"]
        for mode in ("s1_only", "s2_only", "s3_only", "s4_only", "fixed_order"):
            for seed in OUTER_SEEDS:
                estimator = make_model("ReSQu-CELM", params, seed, ecoli=ecoli, mode=mode)
                y_pred, fit_seconds = fit_predict(estimator, A, outer_y_train, B)
                ablations.append(metric_row(dataset, fold_number, seed, mode, params,
                                            outer_y_test, y_pred, fit_seconds))
        # Reuse primary random-order outer rows to avoid duplicate fits.
        for row in scores:
            if row["dataset"] == dataset and row["fold"] == fold_number and row["model"] == "ReSQu-CELM":
                ablations.append({**row, "model": "random_order"})

        print(f"{dataset}: outer fold {fold_number}/{len(folds)} complete", flush=True)
        # Checkpoint after every outer fold.
        save_csv(f"{dataset}_scores.csv", scores)
        save_csv(f"{dataset}_selections.csv", selections)
        save_csv(f"{dataset}_predictions.csv", predictions)
        save_csv(f"{dataset}_ablation.csv", ablations)

    metadata = {
        "dataset": dataset,
        "csv_path": str(data_path),
        "csv_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "n_rows": len(frame),
        "n_features": X.shape[1],
        "n_groups": int(len(np.unique(groups))) if groups is not None else None,
        "class_counts": dict(zip(map(str, np.unique(y)), map(int, np.bincount(y)))),
        "outer_folds": len(folds),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }
    (HERE / f"{dataset}_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    run_dataset(args.dataset)
