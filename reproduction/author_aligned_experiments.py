"""Re-evaluate close CELM baselines with MATLAB-aligned base construction.

Results are written to author_aligned_results, leaving the earlier paper-style
and unmodified-GitHub experiments intact for an auditable comparison.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from author_aligned_models import MatlabAlignedCELM, MatlabAlignedMetaCELM

ROOT = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parent.parent
OUT = ROOT / "author_aligned_results"
DATASETS = {
    "WaveformEW": "WaveformEW.csv",
    "Ecoli": "ecoli.csv",
    "BreastCancer": "BreastCancer.csv",
    "Madelon": "Madelon.csv",
    "Hill-Valley": "Hill-valley.csv",
    "Digits": "Digits.csv",
}
MODELS = ("CSELM", "MELM", "MetaDELM", "MetaMELM")
BASE_GRID = tuple(itertools.product((48, 100, 200), (1000.0, 1e100)))
META_GRID = tuple(itertools.product((48, 100, 200), (2, 4)))


def scale(A, B):
    scaler = MinMaxScaler().fit(A)
    return scaler.transform(A), scaler.transform(B)


def score(model_name, hp, seed, A, yA, B, yB):
    if model_name in {"CSELM", "MELM"}:
        model = MatlabAlignedCELM(model_name, hp[0], hp[1], seed)
    else:
        model = MatlabAlignedMetaCELM(model_name, hp[0], hp[1], seed)
    start = time.perf_counter()
    model.fit(A, yA)
    elapsed = time.perf_counter() - start
    return f1_score(yB, model.predict(B), average="weighted", zero_division=0), elapsed


def run(dataset, model_name):
    if dataset == "Ecoli" and model_name.startswith("Meta"):
        raise ValueError("Ecoli is excluded from the meta analysis as before")
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(PROJECT / "data" / DATASETS[dataset], header=None)
    X = raw.iloc[:, 1:-1].to_numpy(float) if dataset == "BreastCancer" else raw.iloc[:, :-1].to_numpy(float)
    y = LabelEncoder().fit_transform(raw.iloc[:, -1])
    groups = raw.iloc[:, 0].to_numpy() if dataset == "BreastCancer" else None
    if dataset == "Ecoli":
        outer = RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=42)
    elif groups is not None:
        outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    else:
        outer = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    grid = META_GRID if model_name.startswith("Meta") else BASE_GRID
    score_path = OUT / f"{dataset}_{model_name}_scores.csv"
    select_path = OUT / f"{dataset}_{model_name}_selections.csv"
    rows = pd.read_csv(score_path).to_dict("records") if score_path.exists() else []
    selections = pd.read_csv(select_path).to_dict("records") if select_path.exists() else []
    completed = {int(s["fold"]) for s in selections if
                 sum(int(r["fold"]) == int(s["fold"]) for r in rows) == 5}
    for fold, (train, test) in enumerate(outer.split(X, y, groups), 1):
        if fold in completed:
            continue
        A, B = scale(X[train], X[test])
        if dataset == "Ecoli":
            hp = (100, 1000.0)
            inner_f1 = np.nan
        else:
            inner = (StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=123)
                     if groups is not None else StratifiedKFold(n_splits=3, shuffle=True, random_state=123))
            inner_folds = []
            for itrain, ival in inner.split(X[train], y[train], groups[train] if groups is not None else None):
                a, b = scale(X[train][itrain], X[train][ival])
                inner_folds.append((a, y[train][itrain], b, y[train][ival]))
            means = [np.mean([score(model_name, hp, 2026, a, ya, b, yb)[0]
                              for a, ya, b, yb in inner_folds]) for hp in grid]
            best = int(np.argmax(means))
            hp = grid[best]
            inner_f1 = float(means[best])
        selection = dict(dataset=dataset, fold=fold, model=model_name, L=hp[0],
                         C=hp[1] if model_name in {"CSELM", "MELM"} else np.nan,
                         sub_count=hp[1] if model_name.startswith("Meta") else np.nan,
                         inner_weighted_f1=inner_f1)
        fold_rows = []
        for seed in range(5):
            f1, seconds = score(model_name, hp, seed, A, y[train], B, y[test])
            fold_rows.append(dict(dataset=dataset, fold=fold, model=model_name,
                                  L=hp[0], C=selection["C"], sub_count=selection["sub_count"],
                                  seed=seed, weighted_f1=f1, fit_seconds=seconds))
        rows = [r for r in rows if int(r["fold"]) != fold] + fold_rows
        selections = [s for s in selections if int(s["fold"]) != fold] + [selection]
        pd.DataFrame(rows).sort_values(["fold", "seed"]).to_csv(score_path, index=False)
        pd.DataFrame(selections).sort_values("fold").to_csv(select_path, index=False)
        print(f"{dataset} {model_name}: fold {fold}/10", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True, choices=MODELS)
    args = parser.parse_args()
    run(args.dataset, args.model)


if __name__ == "__main__":
    main()
