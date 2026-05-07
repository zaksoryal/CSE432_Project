import numpy as np

from minilearn.metrics import r2_score


class LinearRegression:

    def __init__(
        self,
        solver="normal_equation",
        learning_rate=0.01,
        n_iterations=1000,
        fit_intercept=True,
    ):
        if solver not in ("normal_equation", "gradient_descent"):
            raise ValueError("solver must be 'normal_equation' or 'gradient_descent'.")
        self.solver = solver
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.intercept_ = 0.0
        self.loss_history_ = []

    def _add_intercept(self, X):
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float).ravel()
        X_aug = self._add_intercept(X) if self.fit_intercept else X

        if self.solver == "normal_equation":
            weights = self._fit_normal(X_aug, y)
        else:
            weights = self._fit_gradient_descent(X_aug, y)

        if self.fit_intercept:
            self.intercept_ = weights[0]
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = weights
        return self

    def _fit_normal(self, X, y):
        # lstsq over explicit inversion: handles near-singular cases better
        return np.linalg.lstsq(X, y, rcond=None)[0]

    def _fit_gradient_descent(self, X, y):
        # gradient: (1/n) X^T (Xw - y)
        n, p = X.shape
        weights = np.zeros(p)
        self.loss_history_ = []
        for _ in range(self.n_iterations):
            residuals = X @ weights - y
            weights -= self.learning_rate * (X.T @ residuals / n)
            self.loss_history_.append(residuals @ residuals / n)
        return weights

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict().")
        return np.array(X, dtype=float) @ self.coef_ + self.intercept_

    def score(self, X, y):
        return r2_score(y, self.predict(X))
