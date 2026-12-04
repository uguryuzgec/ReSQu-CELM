"""Matched nested evaluation of the authors' public MetaDELM/MetaMELM classes.

Source: https://github.com/zafer-sn/Meta-Constrained-ELM (main, 3184966).
Only optional classifier-package imports are omitted; the ELM, DELM, MELM,
MetaELM, MetaDELM, and MetaMELM class definitions are executed unchanged.
The outer/inner folds and fold-local scaling match close_baselines.py.
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from close_baselines import DATASETS, PROJECT, ROOT, scale

SOURCE = ROOT / "meta_celm_source" / "Meta-Constrained-ELM-main" / "models.py"
OUT = ROOT / "meta_author_results"
OUT.mkdir(exist_ok=True)
GRID = tuple(itertools.product((48, 100, 200), (2, 4)))
CLASS_NAMES = {"ELM", "DELM", "MELM", "MetaELM", "MetaDELM", "MetaMELM"}


def load_author_classes():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    selected = [node for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name in CLASS_NAMES
                or isinstance(node, ast.FunctionDef) and node.name == "relu"]
    assert {node.name for node in selected if isinstance(node, ast.ClassDef)} == CLASS_NAMES
    code = compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec")
    namespace = {"np": np, "OneHotEncoder": OneHotEncoder}
    exec(code, namespace)
    return namespace


AUTHOR = load_author_classes()


def score(kind, L, sub_count, seed, A, yA, B, yB):
    order = np.random.default_rng(seed).permutation(len(yA))
    np.random.seed(seed)
    model = AUTHOR[kind](hidden_size=L, sub_elm_count=sub_count)
    start = time.perf_counter()
    model.fit(A[order], yA[order])
    elapsed = time.perf_counter() - start
    pred = model.predict(B)
    return f1_score(yB, pred, average="weighted", zero_division=0), elapsed


def run_dataset(dataset):
    from sklearn.preprocessing import LabelEncoder

    raw = pd.read_csv(PROJECT / "data" / DATASETS[dataset], header=None)
    X = raw.iloc[:, 1:-1].to_numpy(float) if dataset == "BreastCancer" else raw.iloc[:, :-1].to_numpy(float)
    y = LabelEncoder().fit_transform(raw.iloc[:, -1])
    groups = raw.iloc[:, 0].to_numpy() if dataset == "BreastCancer" else None
    outer = (StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
             if groups is not None else StratifiedKFold(n_splits=10, shuffle=True, random_state=42))
    rows, selections = [], []
    for fold, (train, test) in enumerate(outer.split(X, y, groups), 1):
        A, B = scale(X[train], X[test])
        inner = (StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=123)
                 if groups is not None else StratifiedKFold(n_splits=3, shuffle=True, random_state=123))
        inner_folds = []
        for itrain, ival in inner.split(X[train], y[train], groups[train] if groups is not None else None):
            a, b = scale(X[train][itrain], X[train][ival])
            inner_folds.append((a, y[train][itrain], b, y[train][ival]))
        for kind in ("MetaDELM", "MetaMELM"):
            grid_scores = []
            for L, sub_count in GRID:
                grid_scores.append(np.mean([score(kind, L, sub_count, 2026, a, ya, b, yb)[0]
                                            for a, ya, b, yb in inner_folds]))
            best = int(np.argmax(grid_scores))
            L, sub_count = GRID[best]
            selections.append(dict(dataset=dataset, fold=fold, model=kind,
                                   L=L, sub_count=sub_count,
                                   inner_weighted_f1=float(grid_scores[best])))
            for seed in range(5):
                f1, seconds = score(kind, L, sub_count, seed, A, y[train], B, y[test])
                rows.append(dict(dataset=dataset, fold=fold, model=kind,
                                 L=L, sub_count=sub_count, seed=seed,
                                 weighted_f1=f1, fit_seconds=seconds))
        pd.DataFrame(rows).to_csv(OUT / f"{dataset}_scores.csv", index=False)
        pd.DataFrame(selections).to_csv(OUT / f"{dataset}_selections.csv", index=False)
        print(f"{dataset}: fold {fold}/10", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=[d for d in DATASETS if d != "Ecoli"])
    args = parser.parse_args()
    if args.dataset:
        run_dataset(args.dataset)
    else:
        for d in DATASETS:
            if d != "Ecoli":
                run_dataset(d)
    (OUT / "source.json").write_text(json.dumps({
        "url": "https://github.com/zafer-sn/Meta-Constrained-ELM",
        "commit": "3184966379e066e1114b50a8e0041234253aa7cd",
        "class_source": str(SOURCE),
        "grid": GRID,
        "outer_seeds": list(range(5)),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
