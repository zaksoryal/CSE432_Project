import numpy as np


class LogisticRegression:
    def __init__(
        self,
        learning_rate=0.1,
        n_iterations=1000,
        lambda_=0.0,
        tol=1e-6,
        verbose=False,
    ):
        self.learning_rate = learning_rate
        self.n_iterations  = n_iterations
        self.lambda_       = lambda_
        self.tol           = tol
        self.verbose       = verbose

    @staticmethod
    def _sigmoid(z):
        # clip to avoid overflow in exp
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _binary_cross_entropy(y, p):
        # clip to avoid log(0)
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def _fit_binary(self, X, y_bin):
        n_samples, n_features = X.shape
        w = np.zeros(n_features)
        b = 0.0
        losses = []
        prev_loss = np.inf

        for iteration in range(self.n_iterations):
            z     = X @ w + b
            p     = self._sigmoid(z)
            error = p - y_bin

            # L2 reg only on weights, not bias
            dw = (X.T @ error + self.lambda_ * w) / n_samples
            db = error.sum() / n_samples

            w -= self.learning_rate * dw
            b -= self.learning_rate * db

            loss = self._binary_cross_entropy(y_bin, p)
            losses.append(loss)

            if self.verbose and (iteration + 1) % 100 == 0:
                print(f"  iter {iteration + 1:5d}  loss={loss:.6f}")

            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

        return w, b, losses

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        self.classes_ = np.sort(np.unique(y))
        n_classes     = len(self.classes_)

        self.coef_      = np.zeros((n_classes, X.shape[1]))
        self.intercept_ = np.zeros(n_classes)
        all_losses      = []

        for i, cls in enumerate(self.classes_):
            y_bin = (y == cls).astype(float)
            w, b, losses = self._fit_binary(X, y_bin)
            self.coef_[i]      = w
            self.intercept_[i] = b
            all_losses.append(losses)

        min_len = min(len(l) for l in all_losses)
        self.loss_history_ = np.array([l[:min_len] for l in all_losses]).mean(axis=0)
        return self

    def predict_proba(self, X):
        # OvR sigmoid scores — rows do not sum to 1
        if getattr(self, 'coef_', None) is None:
            raise RuntimeError("Call fit() before predict_proba().")
        X = np.array(X, dtype=float)
        return self._sigmoid(X @ self.coef_.T + self.intercept_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
