# standard scaler: z-score normalization
# formula: x_scaled = (x - mean) / std
#
# always fit on training data only, then use those same mean/std
# to transform train, val, and test: don't let test data leak in

import numpy as np


class StandardScaler:

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        # compute mean and std from training data
        X = np.array(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        # if a feature has zero variance, just leave it as-is instead of dividing by 0
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("Call fit() before transform().")
        X = np.array(X, dtype=float)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        # shortcut: fit and transform in one shot
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled):
        # undo the scaling: x = x_scaled * std + mean
        if self.mean_ is None:
            raise RuntimeError("Call fit() before inverse_transform().")
        return np.array(X_scaled, dtype=float) * self.std_ + self.mean_
