"""Prespecified, leakage-controlled Dry Bean external validation.

All methods use fixed settings chosen before this dataset was evaluated. Exact
duplicate feature rows stay in the same outer group. Scaling is fold-local.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "Dry_Bean_Dataset.arff"
DATA_SHA256 = "b2a4a76a2aedfb8ed415adfc1bfc70b5f202cb00cb72e500766e364c14834014"
OUT = ROOT / "external_results" / "dry_bean_scores.csv"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with redirect_stdout(StringIO()):
    from intelelm import ElmClassifier
    from intelelm.model.constrained_elm import ConstrainedElmClassifier
from author_aligned_models import MatlabAlignedCELM
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import NotebookCDELM


def make_model(name: str, seed: int):
    if name == "ReSQu-CELM":
        return ConstrainedElmClassifier(n_hidden=100, act_name="sigmoid", C=1e3,
                                        seed=seed, strategy_mode="random_order")
    if name == "CDELM":
        return NotebookCDELM(100, 1e3, seed)
    if name in {"CSELM", "CMELM"}:
        return MatlabAlignedCELM("MELM" if name == "CMELM" else name, 100, 1e3, seed)
    if name == "ELM":
        return ElmClassifier(layer_sizes=(100,), act_name="sigmoid", seed=seed)
    if name == "SVM":
        return SVC(kernel="rbf", C=1.0, gamma="scale")
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    raise ValueError(name)


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Missing {DATA}; run prepare_dry_bean.py first")
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Dry Bean ARFF hash differs from the manuscript dataset")
    raw, _ = arff.loadarff(DATA)
    frame = pd.DataFrame(raw)
    X = frame.iloc[:, :-1].to_numpy(float)
    y = LabelEncoder().fit_transform(frame.iloc[:, -1].str.decode("utf-8"))
    groups = pd.factorize(pd.util.hash_pandas_object(frame.iloc[:, :-1], index=False))[0]
    assert len(X) == 13611 and X.shape[1] == 16
    assert len(np.unique(groups)) == 13543
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
    done = {(int(r["fold"]), str(r["model"]), int(r["seed"])) for r in rows}
    models = ("ReSQu-CELM", "CDELM", "CSELM", "CMELM", "ELM", "SVM", "Random Forest")
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(outer.split(X, y, groups), 1):
        assert set(groups[train]).isdisjoint(set(groups[test]))
        scaler = MinMaxScaler().fit(X[train])
        A, B = scaler.transform(X[train]), scaler.transform(X[test])
        for name in models:
            for seed in ((0,) if name == "SVM" else range(5)):
                if (fold, name, seed) in done:
                    continue
                model = make_model(name, seed)
                start = time.perf_counter()
                with redirect_stdout(StringIO()):
                    model.fit(A, y[train])
                fit_seconds = time.perf_counter() - start
                predicted = model.predict(B)
                rows.append(dict(dataset="Dry Bean", fold=fold, model=name, seed=seed,
                                 train_rows=len(train), test_rows=len(test),
                                 accuracy=accuracy_score(y[test], predicted),
                                 weighted_f1=f1_score(y[test], predicted, average="weighted"),
                                 weighted_precision=precision_score(y[test], predicted, average="weighted", zero_division=0),
                                 fit_seconds=fit_seconds))
                pd.DataFrame(rows).sort_values(["fold", "model", "seed"]).to_csv(OUT, index=False)
                print("complete", fold, name, seed, flush=True)
    scores = pd.DataFrame(rows)
    fold_means = scores.groupby(["model", "fold"])[["accuracy", "weighted_f1", "weighted_precision", "fit_seconds"]].mean()
    print("ARFF SHA256", hashlib.sha256(DATA.read_bytes()).hexdigest())
    print("RESULTS", OUT)
    print(fold_means.groupby("model").agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
