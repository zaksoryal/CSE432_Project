import numpy as np


class GaussianNaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        self.classes_  = np.sort(np.unique(y))
        n_classes      = len(self.classes_)
        n_features     = X.shape[1]

        self.priors_ = np.zeros(n_classes)
        self.means_  = np.zeros((n_classes, n_features))
        self.vars_   = np.zeros((n_classes, n_features))

        for i, cls in enumerate(self.classes_):
            X_c              = X[y == cls]
            self.priors_[i]  = np.log(len(X_c) / len(y))
            self.means_[i]   = X_c.mean(axis=0)
            # smooth variance so features with no spread don't break the log
            self.vars_[i]    = X_c.var(axis=0) + self.var_smoothing

        return self

    def predict_log_proba(self, X):
        if not hasattr(self, 'classes_'):
            raise RuntimeError("Call fit() before predict().")
        X    = np.array(X, dtype=float)
        diff = X[:, np.newaxis, :] - self.means_   # (n_samples, n_classes, n_features)
        log_likelihood = -0.5 * np.sum(
            np.log(2 * np.pi * self.vars_) + diff ** 2 / self.vars_, axis=2
        )
        return log_likelihood + self.priors_        # (n_samples, n_classes)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
