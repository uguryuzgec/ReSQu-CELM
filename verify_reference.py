"""Compare generated predictions, selected settings, and metrics to the revision run.

Run after `python run_experiments.py --dataset all --fold 1` or a full run.
Times are intentionally excluded because they depend on the computer.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_experiments import DATASETS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    result_dir = args.results
    reference_dir = ROOT / "reference_results"
    failures = []
    completed = 0
    for name in DATASETS:
        for suffix in ("", "_fold1"):
            result_scores = result_dir / f"{name}{suffix}_scores.csv"
            if not result_scores.exists():
                continue
            completed += 1
            for kind in ("scores", "selections", "predictions"):
                actual = pd.read_csv(result_dir / f"{name}{suffix}_{kind}.csv")
                expected = pd.read_csv(reference_dir / f"{name}_{kind}.csv")
                expected = expected[expected["fold"].isin(actual["fold"].unique())]
                excluded = {"fit_seconds", "tune_seconds"}
                columns = [col for col in actual.columns if col not in excluded]
                actual = actual[columns].reset_index(drop=True)
                expected = expected[columns].reset_index(drop=True)
                if actual.shape != expected.shape:
                    failures.append(f"{name}{suffix} {kind}: row/column count differs")
                    continue
                for col in columns:
                    a, b = actual[col], expected[col]
                    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                        equal = np.allclose(a, b, rtol=0, atol=1e-12, equal_nan=True)
                    else:
                        equal = a.equals(b)
                    if not equal:
                        failures.append(f"{name}{suffix} {kind}: {col} differs")
            print(f"Checked {name}{suffix}")
    if not completed:
        raise SystemExit("No results found. Run run_experiments.py first.")
    if failures:
        raise SystemExit("\n".join(failures))
    print("Predictions, selected parameters, and non-time metrics match the reference.")


if __name__ == "__main__":
    main()
