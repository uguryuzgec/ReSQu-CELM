# ReSQu-CELM standalone extraction from IntelELM (GPL-3.0).
# The neuron construction and solver are unchanged from the revision experiments.
import numpy as np
import random
from sklearn.preprocessing import OneHotEncoder
class activation:
    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def relu(x):
        return np.maximum(0, x)


class ConstrainedElmClassifier:
    def __init__(
        self,
        n_hidden=100,
        act_name="relu",
        seed=None,
        C=1e100,
        strategy_mode="random_order"
    ):
        self.n_hidden = n_hidden
        self.act_name = act_name
        self.act_func = getattr(activation, act_name)
        self.seed = seed
        self.C = C
        self.strategy_mode = strategy_mode

        self.InputWeight = None
        self.BiasofHiddenNeurons = None
        self.OutputWeight = None

        try:
            self.encoder = OneHotEncoder(sparse_output=False)
        except TypeError:
            self.encoder = OneHotEncoder(sparse=False)

        self.strategy_mapping = {}
        self._np_rng = None
        self._py_rng = None

    def _select_two_samples(self, X, y, same_class=True):
        n_samples = X.shape[0]
        # A bounded search avoids hanging on an impossible class condition.
        # Equal feature vectors produce a degenerate difference neuron and an
        # unstable sum neuron, even when the row indices differ.
        for _ in range(max(1000, 10 * n_samples)):
            i, j = self._np_rng.choice(n_samples, 2, replace=False)
            class_condition = (y[i] == y[j]) if same_class else (y[i] != y[j])
            if class_condition and np.dot(X[i] - X[j], X[i] - X[j]) > 1e-12:
                return X[i], X[j]

        kind = "same-class" if same_class else "different-class"
        raise ValueError(f"No non-identical {kind} sample pair could be selected")

    def _calculate_weight_bias(self, X, y, strategy):
        if strategy == 1:
            # Different-class difference
            x1, x2 = self._select_two_samples(X, y, same_class=False)
            diff = x2 - x1
            norm_sq = np.dot(diff, diff) + 1e-8
            w = 2 * diff / norm_sq
            b = np.dot(x1 + x2, x1 - x2) / norm_sq

        elif strategy == 2:
            # Different-class sum
            x1, x2 = self._select_two_samples(X, y, same_class=False)
            diff = x2 - x1
            norm_sq = np.dot(diff, diff) + 1e-8
            w = 2 * (x1 + x2) / norm_sq
            b = np.dot(x1 + x2, x1 - x2) / norm_sq

        elif strategy == 3:
            # Same-class difference
            x1, x2 = self._select_two_samples(X, y, same_class=True)
            diff = x2 - x1
            norm_sq = np.dot(diff, diff) + 1e-8
            w = 2 * diff / norm_sq
            b = np.dot(x1 + x2, x1 - x2) / norm_sq

        elif strategy == 4:
            # Same-class sum
            x1, x2 = self._select_two_samples(X, y, same_class=True)
            diff = x2 - x1
            norm_sq = np.dot(diff, diff) + 1e-8
            w = 2 * (x1 + x2) / norm_sq
            b = np.dot(x1 + x2, x1 - x2) / norm_sq

        else:
            raise ValueError("Geçersiz strateji numarası.")

        return w, b

    def _get_strategy_sequence(self):
        if self.strategy_mode == "s1_only":
            return [1] * self.n_hidden

        elif self.strategy_mode == "s2_only":
            return [2] * self.n_hidden

        elif self.strategy_mode == "s3_only":
            return [3] * self.n_hidden

        elif self.strategy_mode == "s4_only":
            return [4] * self.n_hidden

        elif self.strategy_mode == "fixed_order":
            base = [1, 2, 3, 4]

        elif self.strategy_mode == "random_order":
            base = [1, 2, 3, 4]
            self._py_rng.shuffle(base)

        else:
            raise ValueError(
                "strategy_mode şu değerlerden biri olmalı: "
                "'s1_only', 's2_only', 's3_only', 's4_only', "
                "'fixed_order', 'random_order'"
            )

        strategy_sequence = []
        for i in range(self.n_hidden):
            strategy_sequence.append(base[i % 4])

        return strategy_sequence

    def fit(self, X, y):
        # Private generators preserve reproducibility without resetting callers'
        # global NumPy and Python random states.
        self._np_rng = np.random.RandomState(self.seed)
        self._py_rng = random.Random(self.seed)

        num_samples, num_features = X.shape
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2:
            raise ValueError("At least two classes are required")
        if counts.max() < 2:
            raise ValueError("At least one class needs two rows for same-class strategies")

        self.InputWeight = np.zeros((self.n_hidden, num_features))
        self.BiasofHiddenNeurons = np.zeros(self.n_hidden)

        y_onehot = self.encoder.fit_transform(y.reshape(-1, 1))

        strategy_names = {
            1: "Different-class difference",
            2: "Different-class sum",
            3: "Same-class difference",
            4: "Same-class sum"
        }

        strategy_sequence = self._get_strategy_sequence()

        self.strategy_mapping = {}
        print("\nStrategy mode:", self.strategy_mode)
        print("Used strategies:")

        for s in sorted(set(strategy_sequence)):
            self.strategy_mapping[s] = strategy_names[s]
            print(f"  Strategy-{s}: {strategy_names[s]}")

        for i in range(self.n_hidden):
            strategy = strategy_sequence[i]
            w, b = self._calculate_weight_bias(X, y, strategy)

            self.InputWeight[i, :] = w
            self.BiasofHiddenNeurons[i] = b

        H = self.act_func(
            np.dot(X, self.InputWeight.T) + self.BiasofHiddenNeurons
        )

        self.OutputWeight = np.dot(
            np.linalg.pinv(H, rcond=1 / self.C),
            y_onehot
        )

        return self

    def predict(self, X):
        H = self.act_func(
            np.dot(X, self.InputWeight.T) + self.BiasofHiddenNeurons
        )

        output = np.dot(H, self.OutputWeight)
        return np.argmax(output, axis=1)


