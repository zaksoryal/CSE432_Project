# logistic regression from scratch
#
# binary case: learns w and b so that sigmoid(Xw + b) gives class probabilities
# minimizes binary cross-entropy via gradient descent
#
# multi-class: uses one-vs-rest (OvR): trains one binary classifier per class,
# then at prediction time picks whichever class scores highest
#
# optional L2 regularization (lambda_) to keep weights from blowing up

import numpy as np


class LogisticRegression:
    # learning_rate / n_iterations: gradient descent knobs
    # lambda_: L2 reg strength (0 = off)
    # fit_intercept: add a bias term
    # tol: stop early if loss barely changes
    # verbose: print loss every 100 iters
    #
    # after fitting:
    #   classes_       — unique labels seen during fit
    #   coef_          — weight matrix, one row per OvR classifier
    #   intercept_     — bias per classifier
    #   loss_history_  — mean loss across classifiers per iteration

    def __init__(
        self,
        learning_rate=0.1,
        n_iterations=1000,
        lambda_=0.0,
        fit_intercept=True,
        tol=1e-6,
        verbose=False,
    ):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.lambda_ = lambda_
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.verbose = verbose

        self.classes_ = None
        self.coef_ = None
        self.intercept_ = None
        self.loss_history_ = []

    @staticmethod
    def _sigmoid(z):
        # clip first to avoid overflow in exp
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _binary_cross_entropy(y, p):
        # clip p so we never take log(0)
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def _fit_binary(self, X, y_bin):
        # trains one OvR binary classifier, returns (weights, bias, loss history)
        n_samples, n_features = X.shape
        w = np.zeros(n_features)
        b = 0.0
        losses = []
        prev_loss = np.inf

        for iteration in range(self.n_iterations):
            z = X @ w + b
            p = self._sigmoid(z)
            error = p - y_bin

            # L2 reg only on weights, not bias
            dw = (1 / n_samples) * (X.T @ error) + (self.lambda_ / n_samples) * w
            db = (1 / n_samples) * error.sum()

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
        n_classes = len(self.classes_)

        self.coef_ = np.zeros((n_classes, X.shape[1]))
        self.intercept_ = np.zeros(n_classes)
        all_losses = []

        for i, cls in enumerate(self.classes_):
            y_bin = (y == cls).astype(float)  # 1 for this class, 0 for everything else
            w, b, losses = self._fit_binary(X, y_bin)
            self.coef_[i] = w
            self.intercept_[i] = b
            all_losses.append(losses)

        # average loss across all classifiers per step
        min_len = min(len(l) for l in all_losses)
        self.loss_history_ = [
            np.mean([all_losses[c][t] for c in range(n_classes)])
            for t in range(min_len)
        ]
        return self

    def predict_proba(self, X):
        # raw sigmoid scores — rows don't sum to 1 (it's OvR not softmax)
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict_proba().")
        X = np.array(X, dtype=float)
        scores = X @ self.coef_.T + self.intercept_
        return self._sigmoid(scores)

    def predict(self, X):
        # pick the class with the highest sigmoid score
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes_[indices]

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
