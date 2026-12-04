import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis, LinearDiscriminantAnalysis
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

def relu(x):
    return np.maximum(x, 0, x)

class ELM:
    def __init__(self, hidden_size=1000, **kwargs):
        self.hidden_size = hidden_size
        self.input_weights = None
        self.biases = None
        self.output_weights = None
        self.onehotencoder = OneHotEncoder(categories='auto', sparse_output=False, handle_unknown='ignore')

    def _hidden_nodes(self, X):
        G = np.dot(X, self.input_weights)
        G = G + self.biases
        H = relu(G)
        return H

    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        input_size = X.shape[1]
        self.input_weights = np.random.normal(size=[input_size, self.hidden_size])
        self.biases = np.random.normal(size=[self.hidden_size])
        H = self._hidden_nodes(X)
        self.output_weights = np.dot(np.linalg.pinv(H), y_onehot)
        return self

    def predict_proba(self, X):
        out = self._hidden_nodes(X)
        return np.dot(out, self.output_weights)

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

# --- Base Constrained ELM Implementations ---

class DELM(ELM):
    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        y_labels = y.ravel()
        NumberofTrainingData, input_size = X.shape
        self.input_weights = np.random.normal(size=[input_size, self.hidden_size])
        self.biases = np.random.normal(size=[self.hidden_size])
        unique_class_labels = np.unique(y_labels)
        if len(unique_class_labels) >= 2 and NumberofTrainingData >= 2:
            j, flag, number_class, tries, max_tries = 0, 1, len(unique_class_labels), 0, self.hidden_size * 200
            while j < self.hidden_size:
                tries += 1
                if tries > max_tries: break
                c1_idx, c2_idx = np.random.choice(NumberofTrainingData, 2, replace=False)
                if y_labels[c1_idx] == y_labels[c2_idx]: continue
                self.input_weights[:, j] = X[c1_idx, :] - X[c2_idx, :]
                NormWeight = np.dot(self.input_weights[:, j], self.input_weights[:, j])
                if NormWeight < 1 / (flag * number_class): 
                    flag += 1
                    continue
                self.input_weights[:, j] /= (NormWeight / 2)
                self.biases[j] = (np.dot(X[c2_idx, :], X[c2_idx, :]) - np.dot(X[c1_idx, :], X[c1_idx, :])) / NormWeight
                j += 1
        H = self._hidden_nodes(X)
        self.output_weights = np.dot(np.linalg.pinv(H), y_onehot)
        return self

class CELM(DELM): # CELM is an alias for DELM
    pass

class SELM(ELM):
    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        NumberofTrainingData, input_size = X.shape
        self.input_weights = np.zeros([input_size, self.hidden_size])
        self.biases = np.random.normal(size=[self.hidden_size])
        if NumberofTrainingData >= 2:
            for j in range(self.hidden_size):
                c1_idx, c2_idx = np.random.choice(NumberofTrainingData, 2, replace=False)
                self.input_weights[:, j] = X[c1_idx, :] + X[c2_idx, :]
        H = self._hidden_nodes(X)
        self.output_weights = np.dot(np.linalg.pinv(H), y_onehot)
        return self

class CSELM(ELM):
    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        y_labels = y.ravel()
        NumberofTrainingData, input_size = X.shape
        self.input_weights = np.zeros([input_size, self.hidden_size])
        self.biases = np.random.normal(size=[self.hidden_size])
        if NumberofTrainingData >= 2:
            j, tries, max_tries = 0, 0, self.hidden_size * 200
            while j < self.hidden_size:
                tries += 1
                if tries > max_tries:
                    self.input_weights[:, j:] = np.random.normal(size=[input_size, self.hidden_size - j])
                    break
                c1_idx, c2_idx = np.random.choice(NumberofTrainingData, 2, replace=False)
                if y_labels[c1_idx] == y_labels[c2_idx]:
                    self.input_weights[:, j] = X[c1_idx, :] + X[c2_idx, :]
                    j += 1
        H = self._hidden_nodes(X)
        self.output_weights = np.dot(np.linalg.pinv(H), y_onehot)
        return self

class MELM(ELM):
    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        y_labels = y.ravel()
        NumberofTrainingData, input_size = X.shape
        self.input_weights = np.random.normal(size=[input_size, self.hidden_size])
        self.biases = np.random.normal(size=[self.hidden_size])
        unique_class_labels = np.unique(y_labels)
        if len(unique_class_labels) >= 2 and NumberofTrainingData >= 2:
            j, tries, max_tries = 0, 0, self.hidden_size * 200
            # CSELM part
            while j < self.hidden_size // 2:
                tries += 1
                if tries > max_tries: break
                c1_idx, c2_idx = np.random.choice(NumberofTrainingData, 2, replace=False)
                if y_labels[c1_idx] == y_labels[c2_idx]:
                    self.input_weights[:, j] = X[c1_idx, :] + X[c2_idx, :]
                    j += 1
            # DELM part
            flag, number_class = 1, len(unique_class_labels)
            while j < self.hidden_size:
                tries += 1
                if tries > max_tries * 2: break
                c1_idx, c2_idx = np.random.choice(NumberofTrainingData, 2, replace=False)
                if y_labels[c1_idx] != y_labels[c2_idx]:
                    self.input_weights[:, j] = X[c1_idx, :] - X[c2_idx, :]
                    NormWeight = np.dot(self.input_weights[:, j], self.input_weights[:, j])
                    if NormWeight < 1 / (flag * number_class): 
                        flag += 1
                        continue
                    self.input_weights[:, j] /= (NormWeight / 2)
                    self.biases[j] = (np.dot(X[c2_idx, :], X[c2_idx, :]) - np.dot(X[c1_idx, :], X[c1_idx, :])) / NormWeight
                    j += 1
        H = self._hidden_nodes(X)
        self.output_weights = np.dot(np.linalg.pinv(H), y_onehot)
        return self

# --- Meta ELM Implementations ---

class MetaELM(ELM):
    def __init__(self, hidden_size=1000, sub_elm_count=100, **kwargs):
        super().__init__(hidden_size)
        self.sub_elm_count = sub_elm_count
        self.sub_models = []

    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        X_train_parts = np.array_split(X, self.sub_elm_count)
        y_train_parts = np.array_split(y, self.sub_elm_count)
        self.sub_models = []
        for i in range(self.sub_elm_count):
            sub_elm = ELM(hidden_size=self.hidden_size // self.sub_elm_count)
            if len(X_train_parts[i]) > 0:
                sub_elm.fit(X_train_parts[i], y_train_parts[i])
                self.sub_models.append(sub_elm)
        Hm_train = [sub_elm.predict_proba(X) for sub_elm in self.sub_models]
        HM_train = np.concatenate(Hm_train, axis=1)
        self.output_weights = np.dot(np.linalg.pinv(HM_train), y_onehot)
        return self

    def predict_proba(self, X):
        Hm_test = [sub_elm.predict_proba(X) for sub_elm in self.sub_models]
        HM_test = np.concatenate(Hm_test, axis=1)
        return np.dot(HM_test, self.output_weights)

class MetaDELM(MetaELM):
    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        X_train_parts = np.array_split(X, self.sub_elm_count)
        y_train_parts_onehot = np.array_split(y_onehot, self.sub_elm_count)
        self.sub_models = []
        for i in range(self.sub_elm_count):
            sub_elm = DELM(hidden_size=self.hidden_size // self.sub_elm_count)
            if X_train_parts[i].shape[0] > 0:
                sub_elm.fit(X_train_parts[i], np.argmax(y_train_parts_onehot[i], axis=1))
                self.sub_models.append(sub_elm)
        Hm_train = [sub_elm.predict_proba(X) for sub_elm in self.sub_models]
        HM_train = np.concatenate(Hm_train, axis=1)
        self.output_weights = np.dot(np.linalg.pinv(HM_train), y_onehot)
        return self

class MetaSELM(MetaELM):
    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        X_train_parts = np.array_split(X, self.sub_elm_count)
        y_train_parts_onehot = np.array_split(y_onehot, self.sub_elm_count)
        self.sub_models = []
        for i in range(self.sub_elm_count):
            sub_elm = SELM(hidden_size=self.hidden_size // self.sub_elm_count)
            if X_train_parts[i].shape[0] > 0:
                sub_elm.fit(X_train_parts[i], np.argmax(y_train_parts_onehot[i], axis=1))
                self.sub_models.append(sub_elm)
        Hm_train = [sub_elm.predict_proba(X) for sub_elm in self.sub_models]
        HM_train = np.concatenate(Hm_train, axis=1)
        self.output_weights = np.dot(np.linalg.pinv(HM_train), y_onehot)
        return self

class MetaCSELM(MetaELM):
    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        X_train_parts = np.array_split(X, self.sub_elm_count)
        y_train_parts_onehot = np.array_split(y_onehot, self.sub_elm_count)
        self.sub_models = []
        for i in range(self.sub_elm_count):
            sub_elm = CSELM(hidden_size=self.hidden_size // self.sub_elm_count)
            if X_train_parts[i].shape[0] > 0:
                sub_elm.fit(X_train_parts[i], np.argmax(y_train_parts_onehot[i], axis=1))
                self.sub_models.append(sub_elm)
        Hm_train = [sub_elm.predict_proba(X) for sub_elm in self.sub_models]
        HM_train = np.concatenate(Hm_train, axis=1)
        self.output_weights = np.dot(np.linalg.pinv(HM_train), y_onehot)
        return self

class MetaMELM(MetaELM):
    def fit(self, X, y):
        y = np.asarray(y)
        y_onehot = self.onehotencoder.fit_transform(y.reshape(-1, 1))
        X_train_parts = np.array_split(X, self.sub_elm_count)
        y_train_parts_onehot = np.array_split(y_onehot, self.sub_elm_count)
        self.sub_models = []
        for i in range(self.sub_elm_count):
            sub_elm = MELM(hidden_size=self.hidden_size // self.sub_elm_count)
            if X_train_parts[i].shape[0] > 0:
                sub_elm.fit(X_train_parts[i], np.argmax(y_train_parts_onehot[i], axis=1))
                self.sub_models.append(sub_elm)
        Hm_train = [sub_elm.predict_proba(X) for sub_elm in self.sub_models]
        HM_train = np.concatenate(Hm_train, axis=1)
        self.output_weights = np.dot(np.linalg.pinv(HM_train), y_onehot)
        return self

def get_model_definitions():
    return {
        # Base Models
        "elm": ELM,
        "delm": DELM,
        "celm": CELM,
        "selm": SELM,
        "cselm": CSELM,
        "melm": MELM,
        # Meta Models
        "metaelm": MetaELM,
        "metadelm": MetaDELM,
        "metaselm": MetaSELM,
        "metacselm": MetaCSELM,
        "metamelm": MetaMELM,
        # Classical Models
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "knn": KNeighborsClassifier,
        "adaboost": AdaBoostClassifier,
        "logistic_regression": LogisticRegression,
        "svm": SVC,
        "naive_bayes": GaussianNB,
        "qda": QuadraticDiscriminantAnalysis,
        "lda": LinearDiscriminantAnalysis,
        "gradient_boosting": GradientBoostingClassifier,
        "xgboost": xgb.XGBClassifier,
        "lightgbm": lgb.LGBMClassifier,
        "catboost": CatBoostClassifier,
    }