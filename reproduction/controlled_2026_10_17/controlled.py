"""Matched-pair and harmonized-output controls for reviewer comments.

Run: python controlled.py --dataset WaveformEW
Then: python controlled.py --summarize
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

HERE = Path(__file__).resolve().parent
REV = HERE.parent
PROJECT = REV.parent
sys.path.insert(0, str(REV))
sys.path.insert(0, str(HERE))
import benchmark as bench  # noqa: E402
from author_aligned_models import MatlabAlignedCELM  # noqa: E402

DATASETS = ("WaveformEW", "BreastCancer", "Madelon", "Hill-Valley", "Digits")
PAIR_MODES = ("s1", "s2", "s3", "s4", "equal_fixed", "equal_shuffled")
CLOSE_MODES = ("ReSQu", "CDELM", "CSELM", "MELM", "DELM")


def load(name):
    raw = pd.read_csv(PROJECT / "data" / bench.DATASETS[name], header=None)
    X = raw.iloc[:, 1:-1].to_numpy(float) if name == "BreastCancer" else raw.iloc[:, :-1].to_numpy(float)
    y = LabelEncoder().fit_transform(raw.iloc[:, -1])
    groups = raw.iloc[:, 0].to_numpy() if name == "BreastCancer" else None
    splitter = (StratifiedGroupKFold(10, shuffle=True, random_state=42) if groups is not None
                else StratifiedKFold(10, shuffle=True, random_state=42))
    return X, y, list(splitter.split(X, y, groups))


def pair_bank(X, y, L, seed, same):
    # Independent streams keep equal/unequal banks fixed across all variants.
    rng = np.random.RandomState(seed * 104729 + (1 if same else 2))
    out = np.empty((L, 2), dtype=int)
    n = len(y)
    for h in range(L):
        for _ in range(max(1000, 10 * n)):
            i, j = rng.choice(n, 2, replace=False)
            if bool(y[i] == y[j]) == same and np.dot(X[i] - X[j], X[i] - X[j]) > 1e-12:
                out[h] = i, j
                break
        else:
            raise RuntimeError(f"No valid {'same' if same else 'different'} pair")
    return out


def hidden_from_pairs(X, pair_indices, rules):
    W = np.empty((len(rules), X.shape[1]), dtype=float)
    b = np.empty(len(rules), dtype=float)
    for h, ((i, j), rule) in enumerate(zip(pair_indices, rules)):
        x1, x2 = X[i], X[j]
        diff = x2 - x1
        den = float(diff @ diff) + 1e-8
        W[h] = 2 * (diff if rule in (1, 3) else x1 + x2) / den
        b[h] = float((x1 + x2) @ (x1 - x2)) / den
    return W, b


def common_predict(A, ya, B, W, b, C):
    H = expit(A @ W.T + b)
    target = np.eye(np.max(ya) + 1)[ya]
    beta = np.linalg.pinv(H, rcond=1 / C) @ target
    return np.argmax(expit(B @ W.T + b) @ beta, axis=1)


def run_pairs(A, ya, B, yb, L, C, seed):
    diff = pair_bank(A, ya, L, seed, False)
    same = pair_bank(A, ya, L, seed, True)
    rows = []
    for mode in PAIR_MODES:
        if mode in ("s1", "s2"):
            pairs, rules = diff, np.full(L, int(mode[1]))
        elif mode in ("s3", "s4"):
            pairs, rules = same, np.full(L, int(mode[1]))
        else:
            half = L // 2
            pairs = np.concatenate((diff[:half], same[:half]), axis=0)
            different_rules = np.tile([1, 2], half // 2)
            same_rules = np.tile([3, 4], half // 2)
            if mode == "equal_shuffled":
                rng = np.random.RandomState(seed * 104729 + 3)
                rng.shuffle(different_rules)
                rng.shuffle(same_rules)
            rules = np.concatenate((different_rules, same_rules))
        started = time.perf_counter()
        W, b = hidden_from_pairs(A, pairs, rules)
        pred = common_predict(A, ya, B, W, b, C)
        elapsed = time.perf_counter() - started
        rows.append((mode, f1_score(yb, pred, average="weighted", zero_division=0), elapsed))
    return rows


def run_close(A, ya, B, yb, L, C, seed):
    rows = []
    for name in CLOSE_MODES:
        started = time.perf_counter()
        if name == "ReSQu":
            model = bench.ConstrainedElmClassifier(n_hidden=L, C=C, seed=seed,
                                                    act_name="sigmoid", strategy_mode="random_order")
            with contextlib.redirect_stdout(io.StringIO()):
                model.fit(A, ya)
            W, b = model.InputWeight, model.BiasofHiddenNeurons
        elif name == "CDELM":
            model = bench.NotebookCDELM(L, C, seed).fit(A, ya)
            W, b = model.weights, model.biases
        else:
            model = MatlabAlignedCELM(name, L, C, seed).fit(A, ya)
            W, b = model.W, model.b
        # All hidden constructors receive the same final output training rule.
        pred = common_predict(A, ya, B, W, b, C)
        elapsed = time.perf_counter() - started
        rows.append((name, f1_score(yb, pred, average="weighted", zero_division=0), elapsed))
    return rows


def run_dataset(name):
    X, y, folds = load(name)
    selections = pd.read_csv(REV / f"{name}_selections.csv")
    selected = selections[selections.model == "ReSQu-CELM"].set_index("fold")
    pair_path = HERE / f"{name}_matched_pairs.csv"
    close_path = HERE / f"{name}_common_output.csv"
    pairs = pd.read_csv(pair_path).to_dict("records") if pair_path.exists() else []
    close = pd.read_csv(close_path).to_dict("records") if close_path.exists() else []
    for fold, (tr, te) in enumerate(folds, 1):
        params = json.loads(selected.loc[fold, "params"])
        L, C = int(params["L"]), float(params["C"])
        if L % 4:
            raise ValueError("Selected L must be divisible by 4")
        scaler = MinMaxScaler().fit(X[tr])
        A, B = scaler.transform(X[tr]), scaler.transform(X[te])
        for seed in range(5):
            key = (fold, seed)
            if sum(int(r["fold"]) == fold and int(r["seed"]) == seed for r in pairs) != len(PAIR_MODES):
                pairs = [r for r in pairs if (int(r["fold"]), int(r["seed"])) != key]
                for mode, score, elapsed in run_pairs(A, y[tr], B, y[te], L, C, seed):
                    pairs.append(dict(dataset=name, fold=fold, seed=seed, model=mode,
                                      L=L, C=C, weighted_f1=score, fit_seconds=elapsed))
                pd.DataFrame(pairs).sort_values(["fold", "seed", "model"]).to_csv(pair_path, index=False)
            if sum(int(r["fold"]) == fold and int(r["seed"]) == seed for r in close) != len(CLOSE_MODES):
                close = [r for r in close if (int(r["fold"]), int(r["seed"])) != key]
                for mode, score, elapsed in run_close(A, y[tr], B, y[te], L, C, seed):
                    close.append(dict(dataset=name, fold=fold, seed=seed, model=mode,
                                      L=L, C=C, weighted_f1=score, fit_seconds=elapsed))
                pd.DataFrame(close).sort_values(["fold", "seed", "model"]).to_csv(close_path, index=False)
        print(f"{name}: fold {fold}/{len(folds)} complete", flush=True)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for k, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[index]))
        adjusted[index] = running
    return adjusted


def summarize(kind, suffix, reference):
    raw = pd.concat([pd.read_csv(HERE / f"{name}_{suffix}.csv") for name in DATASETS], ignore_index=True)
    expected = len(DATASETS) * 10 * 5 * (len(PAIR_MODES) if kind == "pairs" else len(CLOSE_MODES))
    if len(raw) != expected or raw.duplicated(["dataset", "fold", "seed", "model"]).any():
        raise RuntimeError(f"{kind}: incomplete/duplicate records: {len(raw)} vs {expected}")
    fold_mean = raw.groupby(["dataset", "fold", "model"], as_index=False).weighted_f1.mean()
    table = fold_mean.groupby(["dataset", "model"], as_index=False).agg(
        weighted_f1_mean=("weighted_f1", "mean"), fold_sd=("weighted_f1", "std"))
    table.to_csv(HERE / f"table_{kind}_summary.csv", index=False)
    contrasts = []
    for name in DATASETS:
        pivot = fold_mean[fold_mean.dataset == name].pivot(index="fold", columns="model", values="weighted_f1")
        for model in pivot.columns:
            if model == reference:
                continue
            delta = pivot[reference] - pivot[model]
            p = 1.0 if np.allclose(delta, 0) else float(wilcoxon(delta).pvalue)
            contrasts.append(dict(dataset=name, reference=reference, comparator=model,
                                  mean_delta=delta.mean(), p_raw=p))
    tests = pd.DataFrame(contrasts)
    tests["p_holm_within_control"] = holm(tests.p_raw.to_numpy())
    tests.to_csv(HERE / f"table_{kind}_contrasts.csv", index=False)
    print(f"{kind}: {len(raw)} records, {len(tests)} exploratory contrasts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.dataset:
        run_dataset(args.dataset)
    if args.summarize:
        summarize("pairs", "matched_pairs", "equal_fixed")
        summarize("close", "common_output", "ReSQu")
