"""Validate completeness, split reuse, baseline agreement, and provenance."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
REV = HERE.parent
PROJECT = REV.parent
DATASETS = ("WaveformEW", "BreastCancer", "Madelon", "Hill-Valley", "Digits")
FILES = ("controlled.py", "author_aligned_models.py", "fixed_c_sensitivity.py", "validate.py")

baseline_differences = {}
selected_c_counts = {}
for dataset in DATASETS:
    pair = pd.read_csv(HERE / f"{dataset}_matched_pairs.csv")
    close = pd.read_csv(HERE / f"{dataset}_common_output.csv")
    assert len(pair) == 300 and len(close) == 250
    assert not pair.duplicated(["fold", "seed", "model"]).any()
    assert not close.duplicated(["fold", "seed", "model"]).any()
    assert pair.groupby(["fold", "seed"]).size().eq(6).all()
    assert close.groupby(["fold", "seed"]).size().eq(5).all()
    old = pd.read_csv(REV / f"{dataset}_scores.csv")
    old = old[old.model == "ReSQu-CELM"]
    fresh = close[close.model == "ReSQu"]
    compared = old.merge(fresh, on=["dataset", "fold", "seed"], validate="one_to_one")
    assert len(compared) == 50
    difference = np.max(np.abs(compared.weighted_f1_x - compared.weighted_f1_y))
    assert difference < 1e-12, (dataset, difference)
    baseline_differences[dataset] = float(difference)
    assert pair["weighted_f1"].between(0, 1).all()
    assert close["weighted_f1"].between(0, 1).all()
    fixed_c = pd.read_csv(HERE / f"{dataset}_matched_pairs_fixedC1000.csv")
    assert len(fixed_c) == 300
    assert not fixed_c.duplicated(["fold", "seed", "model"]).any()
    assert fixed_c["C"].eq(1000.0).all()
    chosen = pd.read_csv(REV / f"{dataset}_selections.csv")
    chosen = chosen[chosen.model == "ReSQu-CELM"]
    selected_c_counts[dataset] = {str(k): int(v) for k, v in
                                  chosen.params.map(lambda x: json.loads(x)["C"]).value_counts().items()}

sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = {
    "protocol": "Frozen primary outer folds and selected ReSQu L,C; five outer seeds",
    "datasets": list(DATASETS),
    "records": {"matched_pairs": 1500, "common_output": 1250,
                "matched_pairs_posthoc_fixed_C1000": 1500},
    "baseline_max_weighted_f1_absolute_difference": baseline_differences,
    "selected_C_fold_counts": selected_c_counts,
    "python": platform.python_version(),
    "numpy": np.__version__, "pandas": pd.__version__,
    "scipy": scipy.__version__, "sklearn": sklearn.__version__,
    "code_sha256": {name: sha(HERE / name) for name in FILES},
    "dataset_sha256": {name: sha(PROJECT / "data" /
                                {"WaveformEW": "WaveformEW.csv", "BreastCancer": "BreastCancer.csv",
                                 "Madelon": "Madelon.csv", "Hill-Valley": "Hill-valley.csv",
                                 "Digits": "Digits.csv"}[name]) for name in DATASETS},
}
(HERE / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps({"baseline_max_differences": baseline_differences,
                  "selected_C_fold_counts": selected_c_counts}, indent=2))
