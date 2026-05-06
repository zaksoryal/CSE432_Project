import numpy as np


class ANN:
    def __init__(
        self,
        hidden_layer_sizes=(128, 64),
        learning_rate=0.01,
        n_iterations=200,
        batch_size=32,
        alpha=1e-4,
        momentum=0.9,
        random_state=None,
        tol=1e-6,
        verbose=False,
        verbose_interval=10,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.alpha = alpha
        self.momentum = momentum
        self.random_state = random_state
        self.tol = tol
        self.verbose = verbose
        self.verbose_interval = verbose_interval

    @staticmethod
    def _relu(z):
        return np.maximum(0, z)

    @staticmethod
    def _relu_grad(z):
        # subgradient: 1 where z > 0, 0 elsewhere
        return z > 0

    @staticmethod
    def _softmax(z):
        # subtract row-wise max for numerical stability (log-sum-exp trick)
        z_shifted = z - z.max(axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def _cross_entropy(self, proba, y_onehot):
        # clip to avoid log(0)
        proba = np.clip(proba, 1e-15, 1 - 1e-15)
        n = y_onehot.shape[0]
        ce = -np.sum(y_onehot * np.log(proba)) / n
        l2 = sum(np.sum(W ** 2) for W in self.weights_)
        return ce + 0.5 * self.alpha * l2 / n

    def _init_weights(self, layer_sizes, rng):
        self.weights_ = []
        self.biases_ = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # He initialization: std = sqrt(2 / fan_in)
            W = rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)
            b = np.zeros(fan_out)
            self.weights_.append(W)
            self.biases_.append(b)

    def _forward(self, X):
        activations = [X]
        pre_acts = []
        for i, (W, b) in enumerate(zip(self.weights_, self.biases_)):
            z = activations[-1] @ W + b
            pre_acts.append(z)
            a = self._relu(z) if i < len(self.weights_) - 1 else self._softmax(z)
            activations.append(a)
        return activations, pre_acts

    def _backward(self, activations, pre_acts, y_onehot):
        n = y_onehot.shape[0]
        n_layers = len(self.weights_)
        dW = [None] * n_layers
        db = [None] * n_layers
        # d(CE)/d(softmax input) = softmax_out - y_onehot
        delta = activations[-1] - y_onehot
        for i in reversed(range(n_layers)):
            dW[i] = (activations[i].T @ delta) / n + self.alpha * self.weights_[i] / n
            db[i] = delta.mean(axis=0)
            if i > 0:
                delta = (delta @ self.weights_[i].T) * self._relu_grad(pre_acts[i - 1])
        return dW, db

    def _to_onehot(self, y):
        idx = np.searchsorted(self.classes_, y)
        onehot = np.zeros((len(y), len(self.classes_)))
        onehot[np.arange(len(y)), idx] = 1.0
        return onehot

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        rng = np.random.default_rng(self.random_state)

        self.classes_ = np.sort(np.unique(y))
        n_samples, n_features = X.shape
        layer_sizes = [n_features] + list(self.hidden_layer_sizes) + [len(self.classes_)]
        self._init_weights(layer_sizes, rng)

        vW = [np.zeros_like(W) for W in self.weights_]
        vb = [np.zeros_like(b) for b in self.biases_]
        y_onehot = self._to_onehot(y)
        batch_size = n_samples if self.batch_size is None else self.batch_size
        self.loss_history_ = []
        prev_loss = np.inf

        for epoch in range(self.n_iterations):
            perm = rng.permutation(n_samples)
            X_shuf, y_shuf = X[perm], y_onehot[perm]

            for start in range(0, n_samples, batch_size):
                Xb = X_shuf[start: start + batch_size]
                yb = y_shuf[start: start + batch_size]
                acts, pre_acts = self._forward(Xb)
                dW, db = self._backward(acts, pre_acts, yb)
                for i, (dW_i, db_i) in enumerate(zip(dW, db)):
                    vW[i] = self.momentum * vW[i] - self.learning_rate * dW_i
                    vb[i] = self.momentum * vb[i] - self.learning_rate * db_i
                    self.weights_[i] += vW[i]
                    self.biases_[i] += vb[i]

            acts_full, _ = self._forward(X)
            loss = self._cross_entropy(acts_full[-1], y_onehot)
            self.loss_history_.append(loss)

            if self.verbose and (epoch + 1) % self.verbose_interval == 0:
                preds = self.classes_[np.argmax(acts_full[-1], axis=1)]
                acc = np.mean(preds == y)
                print(f"  epoch {epoch + 1:4d}/{self.n_iterations}  loss={loss:.5f}  train_acc={acc:.4f}")

            if abs(prev_loss - loss) < self.tol:
                if self.verbose:
                    print(f"  early stop at epoch {epoch + 1} (Δloss < {self.tol})")
                break
            prev_loss = loss

        return self

    def predict_proba(self, X):
        if not getattr(self, "weights_", []):
            raise RuntimeError("Call fit() before predict_proba().")
        X = np.array(X, dtype=float)
        acts, _ = self._forward(X)
        return acts[-1]

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
