# linear support vector machine classifier
#
# implements a soft-margin linear SVM using subgradient descent on the
# primal objective:
#
#   L(w, b) = 0.5 * ||w||^2 + C * sum_i max(0, 1 - y_i * (w·x_i + b))
#
# y_i must be ±1 (enforced internally).  multi-class is handled via
# one-vs-rest (OvR): one binary SVM per class, predict whichever scores
# highest.
#
# why subgradient descent instead of SMO?  SMO requires a full QP solver;
# subgradient descent on the primal is simpler to implement from scratch
# and converges fine for the dataset sizes used here.
#
# hyperparameters:
#   C             - regularisation inverse: larger C = harder margin (less reg)
#   learning_rate - step size; decayed as lr / sqrt(t) if lr_schedule=True
#   n_iterations  - gradient descent steps per binary classifier
#   lr_schedule   - if True, use 1/(lambda * t) learning rate schedule (Pegasos)
#   tol           - early stop when loss improvement drops below this
#   verbose       - print loss every 100 iters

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
        self.C = C
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.lr_schedule = lr_schedule
        self.tol = tol
        self.verbose = verbose

        self.classes_ = None
        self.coef_ = None       # (n_classes, n_features)
        self.intercept_ = None  # (n_classes,)
        self.loss_history_ = [] # mean hinge loss per iteration across all OvR classifiers

    # ------------------------------------------------------------------
    # primal hinge loss
    # ------------------------------------------------------------------
    @staticmethod
    def _hinge_loss(w, b, X, y_pm, C):
        # y_pm is ±1
        margins = y_pm * (X @ w + b)          # (n,)
        hinge   = np.maximum(0, 1 - margins)  # (n,)
        return 0.5 * np.dot(w, w) + C * hinge.mean()

    # ------------------------------------------------------------------
    # train one binary OvR classifier
    # ------------------------------------------------------------------
    def _fit_binary(self, X, y_pm):
        n_samples, n_features = X.shape
        w = np.zeros(n_features)
        b = 0.0
        losses = []
        prev_loss = np.inf

        for t in range(1, self.n_iterations + 1):
            # effective learning rate
            if self.lr_schedule:
                # Pegasos schedule: 1 / (lambda * t) where lambda = 1/C
                lr = self.C / t
            else:
                lr = self.learning_rate

            # compute margins for all samples
            margins = y_pm * (X @ w + b)          # (n,)

            # subgradient of the hinge term:
            #   support vector (margin < 1): subgradient = -C * y_i * x_i
            #   non-support vector (margin >= 1): subgradient = 0
            mask = (margins < 1).astype(float)    # 1 where hinge is active

            # gradient of 0.5 ||w||^2 + C * mean(hinge)
            dw = w - (self.C / n_samples) * (mask * y_pm) @ X
            db =    -(self.C / n_samples) * (mask * y_pm).sum()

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

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        self.classes_ = np.sort(np.unique(y))
        n_classes = len(self.classes_)

        self.coef_      = np.zeros((n_classes, X.shape[1]))
        self.intercept_ = np.zeros(n_classes)
        all_losses      = []

        for i, cls in enumerate(self.classes_):
            # convert to ±1
            y_pm = np.where(y == cls, 1.0, -1.0)
            w, b, losses = self._fit_binary(X, y_pm)
            self.coef_[i]      = w
            self.intercept_[i] = b
            all_losses.append(losses)

        # mean loss across classifiers per iteration step
        min_len = min(len(l) for l in all_losses)
        self.loss_history_ = [
            np.mean([all_losses[c][t] for c in range(n_classes)])
            for t in range(min_len)
        ]
        return self

    def decision_function(self, X):
        """Raw margin scores for each class (n_samples × n_classes)."""
        if self.coef_ is None:
            raise RuntimeError("Call fit() before decision_function().")
        X = np.array(X, dtype=float)
        return X @ self.coef_.T + self.intercept_

    def predict(self, X):
        """Predict the class with the highest OvR decision score."""
        scores  = self.decision_function(X)   # (n_samples, n_classes)
        indices = np.argmax(scores, axis=1)
        return self.classes_[indices]

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
