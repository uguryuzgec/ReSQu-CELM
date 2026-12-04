"""Ports of the supplied MATLAB CSELM, MELM, and DELM hidden-node rules.

The base models follow D:/constrained-extreme-learning-machine-master/*.m.
The meta models retain the submodel partition and second-stage pseudoinverse
from zafer-sn/Meta-Constrained-ELM at commit 3184966379e066e1114b50a8e0041234253aa7cd,
but replace its DELM/MELM base learners with the MATLAB-aligned ports below.
They are therefore adapted meta models, not the unmodified GitHub release.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def _threshold(flag: int, class_count: int) -> float:
    # MATLAB evaluates 1/0 as Inf. This occurs in the supplied CSELM/MELM
    # code because a rejected sum pair decrements Flag to zero.
    return np.inf if flag == 0 else 1.0 / (flag * class_count)


class MatlabAlignedCELM:
    def __init__(self, kind: str, L: int, C: float, seed: int):
        if kind not in {"CSELM", "MELM", "DELM"}:
            raise ValueError(kind)
        self.kind, self.L, self.C, self.seed = kind, L, C, seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, d = X.shape
        classes, yi = np.unique(y, return_inverse=True)
        k = len(classes)
        if n < 2 or (self.kind != "DELM" and k < 2):
            raise ValueError("Insufficient observations or classes")
        self.classes_ = classes
        rng = np.random.RandomState(self.seed)
        W = np.zeros((self.L, d))
        b = np.zeros(self.L) if self.kind == "DELM" else rng.rand(self.L)
        flag = k if self.kind == "CSELM" else 1
        rejects = 0
        # MATLAB randi is with replacement. The MATLAB DELM.m different-class
        # selection loop is commented out, and that behavior is retained here.
        for h in range(self.L):
            sum_node = self.kind == "CSELM" or (self.kind == "MELM" and h < (self.L + 1) // 2)
            for attempt in range(max(10000, 100 * n)):
                i, j = rng.randint(n, size=2)
                if sum_node and yi[i] != yi[j]:
                    continue
                if self.kind == "MELM" and not sum_node and yi[i] == yi[j]:
                    continue
                if not sum_node and yi[i] > yi[j]:
                    i, j = j, i
                v = X[i] + X[j] if sum_node else X[i] - X[j]
                norm_sq = float(v @ v)
                if sum_node and norm_sq > _threshold(flag, k):
                    flag -= 1
                    rejects += 1
                    continue
                if not sum_node and norm_sq < _threshold(flag, k):
                    flag += 1
                    rejects += 1
                    continue
                # The MATLAB source has no zero-norm guard. Keep the model
                # finite here and record this deviation when it occurs.
                if norm_sq <= 1e-15:
                    rejects += 1
                    continue
                W[h] = 2.0 * v / norm_sq
                if not sum_node:
                    b[h] = (float(X[j] @ X[j]) - float(X[i] @ X[i])) / norm_sq
                break
            else:
                raise RuntimeError(f"{self.kind}: no valid pair for neuron {h}")
        self.W, self.b = W, b
        self.rejected_pairs_ = rejects
        # The MATLAB classifiers encode a class as +1 and other classes as -1.
        target = 2.0 * np.eye(k)[yi] - 1.0
        H = expit(X @ W.T + b)
        if self.C == 1e100:
            self.beta = np.linalg.pinv(H) @ target
        else:
            self.beta = np.linalg.solve(H.T @ H + np.eye(self.L) / self.C, H.T @ target)
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        return expit(np.asarray(X) @ self.W.T + self.b) @ self.beta

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_scores(X), axis=1)]


class MatlabAlignedMetaCELM:
    """Original GitHub meta stage with MATLAB-aligned DELM/MELM submodels."""

    def __init__(self, kind: str, L: int, sub_count: int, seed: int):
        if kind not in {"MetaDELM", "MetaMELM"}:
            raise ValueError(kind)
        if L < sub_count:
            raise ValueError("At least one hidden neuron per submodel required")
        self.kind, self.L, self.sub_count, self.seed = kind, L, sub_count, seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        order = np.random.RandomState(self.seed).permutation(len(y))
        parts = np.array_split(order, self.sub_count)
        self.sub_models_ = []
        base_kind = "DELM" if self.kind == "MetaDELM" else "MELM"
        for part_idx, indices in enumerate(parts):
            model = MatlabAlignedCELM(base_kind, self.L // self.sub_count, 1e100,
                                      self.seed * 1009 + part_idx)
            model.fit(X[indices], y[indices])
            self.sub_models_.append(model)
        H = np.concatenate([m.predict_scores(X) for m in self.sub_models_], axis=1)
        target = np.eye(len(self.classes_))[np.searchsorted(self.classes_, y)]
        self.beta = np.linalg.pinv(H) @ target
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        H = np.concatenate([m.predict_scores(X) for m in self.sub_models_], axis=1)
        return self.classes_[np.argmax(H @ self.beta, axis=1)]
