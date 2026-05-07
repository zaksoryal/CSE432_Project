import numpy as np


class StandardScaler:

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def _check_fitted(self):
        if self.mean_ is None:
            raise RuntimeError("Call fit() before transform.")

    def fit(self, X):
        X = np.array(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std == 0, 1.0, std)  # constant features: avoid dividing by zero
        return self

    def transform(self, X):
        self._check_fitted()
        return (np.array(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled):
        self._check_fitted()
        return np.array(X_scaled, dtype=float) * self.std_ + self.mean_
