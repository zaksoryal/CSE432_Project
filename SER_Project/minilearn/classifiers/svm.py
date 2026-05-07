import numpy as np


class SVM:
    def __init__(
        self,
        C=1.0,
        learning_rate=0.01,
        n_iterations=1000,
        lr_schedule=False,
        tol=1e-6,
        verbose=False,
    ):
        self.C             = C
        self.learning_rate = learning_rate
        self.n_iterations  = n_iterations
        self.lr_schedule   = lr_schedule
        self.tol           = tol
        self.verbose       = verbose

    @staticmethod
    def _hinge_loss(w, b, X, y_pm, C):
        # y_pm is ±1
        margins = y_pm * (X @ w + b)
        return 0.5 * np.dot(w, w) + C * np.maximum(0, 1 - margins).mean()

    def _fit_binary(self, X, y_pm):
        n_samples, n_features = X.shape
        w         = np.zeros(n_features)
        b         = 0.0
        losses    = []
        prev_loss = np.inf
        C_n       = self.C / n_samples

        for t in range(1, self.n_iterations + 1):
            # Pegasos schedule: 1 / (lambda * t) where lambda = 1/C
            lr = self.C / t if self.lr_schedule else self.learning_rate

            margins = y_pm * (X @ w + b)

            # subgradient: -C * y_i * x_i for support vectors (margin < 1), else 0
            mask = margins < 1
            dw   = w - C_n * (mask * y_pm) @ X
            db   =   - C_n * (mask * y_pm).sum()

            w -= lr * dw
            b -= lr * db

            loss = self._hinge_loss(w, b, X, y_pm, self.C)
            losses.append(loss)

            if self.verbose and t % 100 == 0:
                print(f"  iter {t:5d}  loss={loss:.6f}")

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
            y_pm = np.where(y == cls, 1.0, -1.0)
            w, b, losses = self._fit_binary(X, y_pm)
            self.coef_[i]      = w
            self.intercept_[i] = b
            all_losses.append(losses)

        min_len = min(len(l) for l in all_losses)
        self.loss_history_ = np.array([l[:min_len] for l in all_losses]).mean(axis=0)
        return self

    def decision_function(self, X):
        if getattr(self, 'coef_', None) is None:
            raise RuntimeError("Call fit() before decision_function().")
        X = np.array(X, dtype=float)
        return X @ self.coef_.T + self.intercept_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
