"""Run paper-style CSELM and CMELM under the frozen nested-CV splits.

Based on Zhu, Miao, Qing, 'Constrained Extreme Learning Machines: A Study on
Classification Cases', arXiv:1501.06115, Algorithms 3 and 5. This is an
independent implementation with the present paper's common sigmoid/regularized
output solver and tuning grid; it is not an author-supplied implementation.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "close_baseline_results"
RESULTS.mkdir(exist_ok=True)
DATASETS = {
    "WaveformEW": "WaveformEW.csv",
    "Ecoli": "ecoli.csv",
    "BreastCancer": "BreastCancer.csv",
    "Madelon": "Madelon.csv",
    "Hill-Valley": "Hill-valley.csv",
    "Digits": "Digits.csv",
}
GRID = tuple(itertools.product((48, 100, 200), (1000.0, 1e100)))


class PaperStyleCELM:
    def __init__(self, kind: str, L: int, C: float, seed: int):
        if kind not in ("CSELM", "CMELM"):
            raise ValueError(kind)
        self.kind, self.L, self.C, self.seed = kind, L, C, seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("At least two classes required")
        self.classes_ = classes
        target = OneHotEncoder(sparse_output=False).fit_transform(y.reshape(-1, 1))
        W = np.empty((self.L, d))
        b = np.empty(self.L)
        n_sum = self.L if self.kind == "CSELM" else (self.L + 1) // 2
        for h in range(self.L):
            want_same = h < n_sum
            for _ in range(max(1000, 10 * n)):
                i, j = rng.choice(n, 2, replace=False)
                if (y[i] == y[j]) != want_same:
                    continue
                if want_same:
                    v = X[i] + X[j]
                    norm_sq = float(v @ v)
                    if norm_sq <= 1e-12:
                        continue
                    W[h] = 2.0 * v / norm_sq
                    b[h] = rng.uniform(0, 1)
                else:
                    v = X[j] - X[i]
                    norm_sq = float(v @ v)
                    if norm_sq <= 1e-12:
                        continue
                    W[h] = 2.0 * v / norm_sq
                    b[h] = float((X[i] + X[j]) @ (X[i] - X[j]) / norm_sq)
                break
            else:
                raise ValueError(f"No valid {'same' if want_same else 'different'}-class pair")
        self.W, self.b = W, b
        H = expit(X @ W.T + b)
        if self.C == 1e100:
            self.beta = np.linalg.pinv(H) @ target
        else:
            self.beta = np.linalg.solve(H.T @ H + np.eye(self.L) / self.C, H.T @ target)
        return self

    def predict(self, X: np.ndarray):
        return self.classes_[np.argmax(expit(X @ self.W.T + self.b) @ self.beta, axis=1)]


def scale(A, B):
    scaler = MinMaxScaler().fit(A)
    return scaler.transform(A), scaler.transform(B)


def fit_score(kind, L, C, seed, A, yA, B, yB):
    start = time.perf_counter()
    model = PaperStyleCELM(kind, L, C, seed).fit(A, yA)
    fit_time = time.perf_counter() - start
    return f1_score(yB, model.predict(B), average="weighted", zero_division=0), fit_time


def run_dataset(dataset: str):
    raw = pd.read_csv(PROJECT / "data" / DATASETS[dataset], header=None)
    X = raw.iloc[:, 1:-1].to_numpy(float) if dataset == "BreastCancer" else raw.iloc[:, :-1].to_numpy(float)
    y = LabelEncoder().fit_transform(raw.iloc[:, -1])
    groups = raw.iloc[:, 0].to_numpy() if dataset == "BreastCancer" else None
    ecoli = dataset == "Ecoli"
    outer = (RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=42) if ecoli
             else StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42) if groups is not None
             else StratifiedKFold(n_splits=10, shuffle=True, random_state=42))
    rows, tuning = [], []
    for fold, (train, test) in enumerate(outer.split(X, y, groups), 1):
        A, B = scale(X[train], X[test])
        for kind in ("CSELM", "CMELM"):
            if ecoli:
                L, C = 100, 1000.0
                inner_f1 = np.nan
            else:
                inner = (StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=123)
                         if groups is not None else StratifiedKFold(n_splits=3, shuffle=True, random_state=123))
                inner_folds = []
                for itrain, ival in inner.split(X[train], y[train], groups[train] if groups is not None else None):
                    a, b = scale(X[train][itrain], X[train][ival])
                    inner_folds.append((a, y[train][itrain], b, y[train][ival]))
                grid_scores = []
                for candL, candC in GRID:
                    grid_scores.append(np.mean([fit_score(kind, candL, candC, 2026, a, ya, b, yb)[0]
                                                for a, ya, b, yb in inner_folds]))
                best = int(np.argmax(grid_scores))
                L, C = GRID[best]
                inner_f1 = float(grid_scores[best])
            tuning.append(dict(dataset=dataset, fold=fold, model=kind, L=L, C=C,
                               inner_weighted_f1=inner_f1))
            for seed in range(5):
                f1, seconds = fit_score(kind, L, C, seed, A, y[train], B, y[test])
                rows.append(dict(dataset=dataset, fold=fold, model=kind, L=L, C=C,
                                 seed=seed, weighted_f1=f1, fit_seconds=seconds))
        pd.DataFrame(rows).to_csv(RESULTS / f"{dataset}_scores.csv", index=False)
        pd.DataFrame(tuning).to_csv(RESULTS / f"{dataset}_selections.csv", index=False)
        print(f"{dataset}: completed fold {fold}/10", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS)
    args = parser.parse_args()
    if args.dataset:
        run_dataset(args.dataset)
    else:
        for name in DATASETS:
            run_dataset(name)


if __name__ == "__main__":
    main()
