"""Post hoc numerical robustness check: same pair banks, C fixed to 1000."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from controlled import DATASETS, HERE, REV, load, run_pairs


def run(name):
    X, y, folds = load(name)
    selected = pd.read_csv(REV / f"{name}_selections.csv")
    selected = selected[selected.model == "ReSQu-CELM"].set_index("fold")
    destination = HERE / f"{name}_matched_pairs_fixedC1000.csv"
    rows = pd.read_csv(destination).to_dict("records") if destination.exists() else []
    for fold, (tr, te) in enumerate(folds, 1):
        L = int(__import__("json").loads(selected.loc[fold, "params"])["L"])
        scaler = MinMaxScaler().fit(X[tr])
        A, B = scaler.transform(X[tr]), scaler.transform(X[te])
        for seed in range(5):
            if sum(int(r["fold"]) == fold and int(r["seed"]) == seed for r in rows) == 6:
                continue
            rows = [r for r in rows if (int(r["fold"]), int(r["seed"])) != (fold, seed)]
            for model, score, seconds in run_pairs(A, y[tr], B, y[te], L, 1000.0, seed):
                rows.append(dict(dataset=name, fold=fold, seed=seed, model=model,
                                 L=L, C=1000.0, weighted_f1=score, fit_seconds=seconds))
            pd.DataFrame(rows).sort_values(["fold", "seed", "model"]).to_csv(destination, index=False)
        print(f"{name}: fixed C fold {fold}/10", flush=True)


def summarize():
    raw = pd.concat([pd.read_csv(HERE / f"{d}_matched_pairs_fixedC1000.csv")
                     for d in DATASETS], ignore_index=True)
    assert len(raw) == 1500
    result = raw.groupby(["dataset", "model", "fold"], as_index=False).weighted_f1.mean()
    table = result.groupby(["dataset", "model"], as_index=False).agg(
        weighted_f1_mean=("weighted_f1", "mean"), fold_sd=("weighted_f1", "std"))
    table.to_csv(HERE / "table_pairs_fixedC1000_summary.csv", index=False)
    for d in DATASETS:
        fixed = result[result.dataset == d].pivot(index="fold", columns="model", values="weighted_f1")
        print(d, "shuffled-minus-fixed", np.mean(fixed.equal_shuffled - fixed.equal_fixed))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.dataset:
        run(args.dataset)
    if args.summarize:
        summarize()
