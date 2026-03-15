# linear regression from scratch

import numpy as np


class LinearRegression:
    # solver: which method to use
    # learning_rate / n_iterations: only matter for gradient descent
    # fit_intercept: adds a bias term (almost always want this on)
    #
    # after fitting:
    #   coef_         — weights (excludes intercept)
    #   intercept_    — the bias
    #   loss_history_ — MSE per step (gradient descent only)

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
        # stick a column of ones on the left so the dot product handles bias
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float).ravel()

        if self.fit_intercept:
            X_aug = self._add_intercept(X)
        else:
            X_aug = X

        if self.solver == "normal_equation":
            self._fit_normal(X_aug, y)
        else:
            self._fit_gradient_descent(X_aug, y)

        # peel off the intercept from the weight vector
        if self.fit_intercept:
            self.intercept_ = self._weights[0]
            self.coef_ = self._weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = self._weights

        return self

    def _fit_normal(self, X, y):
        # using lstsq instead of explicit inversion — handles near-singular cases better
        self._weights, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    def _fit_gradient_descent(self, X, y):
        # gradient = (1/n) * X^T (Xw - y), then step in the downhill direction
        n_samples, n_params = X.shape
        self._weights = np.zeros(n_params)
        self.loss_history_ = []

        for _ in range(self.n_iterations):
            y_pred = X @ self._weights
            residuals = y_pred - y
            gradient = (1 / n_samples) * X.T @ residuals
            self._weights -= self.learning_rate * gradient
            mse = np.mean(residuals ** 2)
            self.loss_history_.append(mse)

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict().")
        X = np.array(X, dtype=float)
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        # R² = how much variance does the model explain?
        from minilearn.metrics import r2_score
        return r2_score(y, self.predict(X))
