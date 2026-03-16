# gaussian naive bayes classifier
#
# assumes each feature is independently gaussian-distributed within each class
# prediction uses log-probabilities to avoid floating-point underflow
#
# per-feature variance is smoothed by a small epsilon to handle zero-variance features

import numpy as np


class GaussianNaiveBayes:
    # var_smoothing: added to per-feature variances to prevent log(0)
    #
    # after fitting:
    #   classes_   - unique labels seen during fit
    #   priors_    - dict {class: log P(class)}
    #   means_     - dict {class: feature means array}
    #   vars_      - dict {class: feature variances array (smoothed)}

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.priors_ = {}
        self.means_ = {}
        self.vars_ = {}

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        self.classes_ = np.sort(np.unique(y))

        for cls in self.classes_:
            X_c = X[y == cls]
            self.priors_[cls] = np.log(len(X_c) / len(y))
            self.means_[cls] = X_c.mean(axis=0)
            # smooth variance so features with no spread don't break the log
            self.vars_[cls] = X_c.var(axis=0) + self.var_smoothing

        return self

    def _log_likelihood(self, X, cls):
        # sum of log Gaussian pdf across features
        mean = self.means_[cls]
        var  = self.vars_[cls]
        return -0.5 * np.sum(np.log(2 * np.pi * var) + (X - mean) ** 2 / var, axis=1)

    def predict_log_proba(self, X):
        if self.classes_ is None:
            raise RuntimeError("Call fit() before predict().")
        X = np.array(X, dtype=float)
        log_probs = np.zeros((len(X), len(self.classes_)))
        for i, cls in enumerate(self.classes_):
            log_probs[:, i] = self.priors_[cls] + self._log_likelihood(X, cls)
        return log_probs

    def predict(self, X):
        log_probs = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_probs, axis=1)]

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
