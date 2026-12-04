"""Exploratory allocation and paired-seed controls for the manuscript revision.

Uses the frozen outer folds and each fold's already selected ReSQu L,C. These
results do not enter model selection or the primary model comparison.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder


DATA = Path(__file__).resolve().parent
OUT = Path(__file__).resolve().parent / "extension_results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(DATA))
import benchmark as bench  # noqa: E402

PRIMARY = ("WaveformEW", "BreastCancer", "Madelon", "Hill-Valley", "Digits")


class AllocatedCELM(bench.ConstrainedElmClassifier):
    def __init__(self, favored_strategy: int, **kwargs):
        super().__init__(strategy_mode="fixed_order", **kwargs)
        self.favored_strategy = favored_strategy

    def _get_strategy_sequence(self):
        L = self.n_hidden
        counts = {s: (L - L // 2) // 3 for s in range(1, 5)}
        for s in range(1, 5):
            if s != self.favored_strategy:
                counts[s] = (L - L // 2) // 3
        rem = L - L // 2 - sum(counts[s] for s in counts if s != self.favored_strategy)
        others = [s for s in range(1, 5) if s != self.favored_strategy]
        for s in others[:rem]:
            counts[s] += 1
        counts[self.favored_strategy] = L // 2
        assert sum(counts.values()) == L, counts
        sequence = [s for s in range(1, 5) for _ in range(counts[s])]
        self._py_rng.shuffle(sequence)
        return sequence


def load_dataset(name):
    frame = pd.read_csv(bench.PROJECT / "data" / bench.DATASETS[name], header=None)
    X = frame.iloc[:, 1:-1].to_numpy(float) if name == "BreastCancer" else frame.iloc[:, :-1].to_numpy(float)
    y = LabelEncoder().fit_transform(frame.iloc[:, -1])
    groups = frame.iloc[:, 0].to_numpy() if name == "BreastCancer" else None
    split = (StratifiedGroupKFold(10, shuffle=True, random_state=42)
             if groups is not None else StratifiedKFold(10, shuffle=True, random_state=42))
    return X, y, list(split.split(X, y, groups))


def run_allocations(name):
    X, y, folds = load_dataset(name)
    selected = pd.read_csv(DATA / f"{name}_selections.csv")
    selected = selected[selected.model == "ReSQu-CELM"].set_index("fold")
    rows = []
    for fold, (tr, te) in enumerate(folds, 1):
        A, B = bench.scale_pair(X[tr], X[te])
        params = json.loads(selected.loc[fold, "params"])
        for seed in range(5):
            for favored in range(1, 5):
                model = AllocatedCELM(favored, n_hidden=params["L"], C=params["C"],
                                      act_name="sigmoid", seed=seed)
                pred, fit_s = bench.fit_predict(model, A, y[tr], B)
                rows.append({"dataset": name, "fold": fold, "seed": seed,
                             "allocation": f"favor_s{favored}", "L": params["L"],
                             "C": params["C"],
                             "weighted_f1": f1_score(y[te], pred, average="weighted", zero_division=0),
                             "fit_seconds": fit_s})
        pd.DataFrame(rows).to_csv(OUT / f"{name}_allocation_raw.csv", index=False)
        print(f"{name}: allocation fold {fold}/10", flush=True)


def summarize_allocations():
    frames = [pd.read_csv(OUT / f"{d}_allocation_raw.csv") for d in PRIMARY]
    raw = pd.concat(frames, ignore_index=True)
    equal = pd.concat([pd.read_csv(DATA / f"{d}_scores.csv").query("model == 'ReSQu-CELM'")
                       for d in PRIMARY], ignore_index=True)
    equal = equal[["dataset", "fold", "seed", "weighted_f1", "fit_seconds"]].copy()
    equal["allocation"] = "equal_random"
    raw = pd.concat([raw, equal], ignore_index=True)
    fold_mean = raw.groupby(["dataset", "allocation", "fold"], as_index=False)[["weighted_f1", "fit_seconds"]].mean()
    table = fold_mean.groupby(["dataset", "allocation"], as_index=False).agg(
        weighted_f1_mean=("weighted_f1", "mean"),
        weighted_f1_sd=("weighted_f1", "std"),
        fit_seconds_mean=("fit_seconds", "mean"))
    table.to_csv(OUT / "table_alternative_allocations.csv", index=False)
    print("Wrote alternative allocation table", flush=True)


def holm(values):
    order = np.argsort(values)
    out = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(values)-rank) * values[i]))
        out[i] = running
    return out


def summarize_order():
    rows = []
    for name in (*PRIMARY, "Ecoli"):
        frame = pd.read_csv(DATA / f"{name}_ablation.csv")
        seed_mean = frame[frame.model.isin(["fixed_order", "random_order"])].groupby(
            ["seed", "model"], as_index=False).weighted_f1.mean()
        wide = seed_mean.pivot(index="seed", columns="model", values="weighted_f1")
        delta = wide.random_order - wide.fixed_order
        p = float(wilcoxon(delta, alternative="two-sided").pvalue) if not np.allclose(delta, 0) else 1.0
        rows.append({"dataset": name,
                     "fixed_mean": wide.fixed_order.mean(), "fixed_seed_sd": wide.fixed_order.std(ddof=1),
                     "random_mean": wide.random_order.mean(), "random_seed_sd": wide.random_order.std(ddof=1),
                     "random_minus_fixed": delta.mean(), "p_seed_paired": p})
    table = pd.DataFrame(rows)
    main = table.dataset.isin(PRIMARY)
    table.loc[main, "p_holm_5_tests"] = holm(table.loc[main, "p_seed_paired"].to_numpy())
    table.to_csv(OUT / "table_fixed_random_seed_control.csv", index=False)
    print("Wrote paired-seed order table", flush=True)


def permutation_invariance():
    # Reorder already generated neurons; no new sample pairs are drawn.
    rows = []
    for name in PRIMARY:
        X, y, folds = load_dataset(name)
        tr, te = folds[0]
        A, B = bench.scale_pair(X[tr], X[te])
        selected = pd.read_csv(DATA / f"{name}_selections.csv")
        params = json.loads(selected.query("fold == 1 and model == 'ReSQu-CELM'").iloc[0].params)
        model = bench.ConstrainedElmClassifier(n_hidden=params["L"], C=params["C"],
                                                act_name="sigmoid", seed=0,
                                                strategy_mode="random_order")
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(A, y[tr])
        rng = np.random.default_rng(101)
        perm = rng.permutation(params["L"])
        H = model.act_func(A @ model.InputWeight[perm].T + model.BiasofHiddenNeurons[perm])
        target = model.encoder.transform(y[tr].reshape(-1, 1))
        beta = np.linalg.pinv(H, rcond=1 / params["C"]) @ target
        original = model.act_func(B @ model.InputWeight.T + model.BiasofHiddenNeurons) @ model.OutputWeight
        H_test = model.act_func(B @ model.InputWeight[perm].T + model.BiasofHiddenNeurons[perm])
        coupled = H_test @ model.OutputWeight[perm]
        recomputed = H_test @ beta
        rows.append({
            "dataset": name, "C": params["C"],
            "coupled_max_score_abs_difference": float(np.max(np.abs(original - coupled))),
            "coupled_prediction_disagreements": int(np.sum(np.argmax(original, axis=1) != np.argmax(coupled, axis=1))),
            "recomputed_max_score_abs_difference": float(np.max(np.abs(original - recomputed))),
            "recomputed_prediction_disagreements": int(np.sum(np.argmax(original, axis=1) != np.argmax(recomputed, axis=1))),
        })
    pd.DataFrame(rows).to_csv(OUT / "table_pure_permutation_control.csv", index=False)
    print("Wrote pure permutation control", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=PRIMARY)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.dataset:
        run_allocations(args.dataset)
    if args.summarize:
        summarize_allocations()
        summarize_order()
        permutation_invariance()
