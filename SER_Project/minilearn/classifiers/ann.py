# multi-layer perceptron (ANN) from scratch
#
# architecture:  input → [Dense + ReLU] × n_hidden → Dense + Softmax
# loss:          categorical cross-entropy
# optimizer:     mini-batch SGD with momentum
# regularization: L2 weight decay (bias terms are NOT regularized)
#
# design choices vs. alternatives:
#   - ReLU not sigmoid: avoids vanishing gradient in deeper nets
#   - softmax + cross-entropy: numerically stable with the log-sum-exp trick
#   - momentum: damps oscillations and speeds convergence vs. vanilla SGD
#   - He initialization: keeps gradient magnitude stable with ReLU activations

import numpy as np


class ANN:
    # hidden_layer_sizes : tuple of ints, one entry per hidden layer
    # learning_rate      : SGD step size
    # n_iterations       : number of full passes over the training data (epochs)
    # batch_size         : mini-batch size; None → full-batch gradient descent
    # alpha              : L2 regularization strength (applied to weights only)
    # momentum           : momentum coefficient for SGD (0 = vanilla SGD)
    # random_state       : seed for weight initialization and batch shuffling
    # tol                : early-stop when epoch loss drops by less than tol
    # verbose            : print loss every `verbose_interval` epochs
    # verbose_interval   : how often to print when verbose=True
    #
    # after fit():
    #   classes_        - sorted unique class labels seen during training
    #   weights_        - list of weight matrices [W1, W2, ...]
    #   biases_         - list of bias vectors   [b1, b2, ...]
    #   loss_history_   - cross-entropy loss per epoch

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

        self.classes_ = None
        self.weights_ = []
        self.biases_ = []
        self.loss_history_ = []

    # ------------------------------------------------------------------
    # activation functions
    # ------------------------------------------------------------------

    @staticmethod
    def _relu(z):
        return np.maximum(0, z)

    @staticmethod
    def _relu_grad(z):
        # subgradient: 1 where z > 0, 0 elsewhere
        return (z > 0).astype(float)

    @staticmethod
    def _softmax(z):
        # subtract row-wise max for numerical stability (log-sum-exp trick)
        z_shifted = z - z.max(axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------
    # loss
    # ------------------------------------------------------------------

    def _cross_entropy(self, proba, y_onehot):
        # clip to avoid log(0); L2 reg term added separately
        proba = np.clip(proba, 1e-15, 1 - 1e-15)
        n = y_onehot.shape[0]
        ce = -np.sum(y_onehot * np.log(proba)) / n
        l2 = sum(np.sum(W ** 2) for W in self.weights_)
        return ce + 0.5 * self.alpha * l2 / n

    # ------------------------------------------------------------------
    # weight initialization (He for ReLU layers)
    # ------------------------------------------------------------------

    def _init_weights(self, layer_sizes, rng):
        self.weights_ = []
        self.biases_ = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # He initialization: std = sqrt(2 / fan_in)
            W = rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)
            b = np.zeros(fan_out)
            self.weights_.append(W)
            self.biases_.append(b)

    # ------------------------------------------------------------------
    # forward pass
    # ------------------------------------------------------------------

    def _forward(self, X):
        # returns (activations, pre-activations)
        # activations[0]  = X (input)
        # activations[-1] = softmax output
        # pre_acts[i]     = z before activation at layer i+1
        activations = [X]
        pre_acts = []

        for i, (W, b) in enumerate(zip(self.weights_, self.biases_)):
            z = activations[-1] @ W + b
            pre_acts.append(z)
            if i < len(self.weights_) - 1:
                # hidden layer: ReLU
                a = self._relu(z)
            else:
                # output layer: softmax
                a = self._softmax(z)
            activations.append(a)

        return activations, pre_acts

    # ------------------------------------------------------------------
    # backward pass (backpropagation)
    # ------------------------------------------------------------------

    def _backward(self, activations, pre_acts, y_onehot):
        n = y_onehot.shape[0]
        n_layers = len(self.weights_)

        # gradient lists (same order as weights_ / biases_)
        dW = [None] * n_layers
        db = [None] * n_layers

        # output layer gradient: d(CE)/d(softmax input) = softmax_out - y_onehot
        # (this is the combined gradient of cross-entropy + softmax)
        delta = activations[-1] - y_onehot   # (n, n_classes)

        for i in reversed(range(n_layers)):
            a_prev = activations[i]           # (n, fan_in)
            dW[i] = (a_prev.T @ delta) / n + self.alpha * self.weights_[i] / n
            db[i] = delta.mean(axis=0)

            if i > 0:
                # propagate error back through ReLU
                delta = (delta @ self.weights_[i].T) * self._relu_grad(pre_acts[i - 1])

        return dW, db

    # ------------------------------------------------------------------
    # one-hot encoding helper
    # ------------------------------------------------------------------

    def _to_onehot(self, y):
        n_classes = len(self.classes_)
        label_to_idx = {cls: i for i, cls in enumerate(self.classes_)}
        onehot = np.zeros((len(y), n_classes))
        for row, label in enumerate(y):
            onehot[row, label_to_idx[label]] = 1.0
        return onehot

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        rng = np.random.default_rng(self.random_state)

        self.classes_ = np.sort(np.unique(y))
        n_classes = len(self.classes_)
        n_samples, n_features = X.shape

        # build layer size list: [input, hidden..., output]
        layer_sizes = [n_features] + list(self.hidden_layer_sizes) + [n_classes]
        self._init_weights(layer_sizes, rng)

        # momentum velocity buffers (same shape as weights/biases)
        vW = [np.zeros_like(W) for W in self.weights_]
        vb = [np.zeros_like(b) for b in self.biases_]

        y_onehot = self._to_onehot(y)
        batch_size = n_samples if self.batch_size is None else self.batch_size
        self.loss_history_ = []
        prev_loss = np.inf

        for epoch in range(self.n_iterations):
            # shuffle training data each epoch
            perm = rng.permutation(n_samples)
            X_shuf = X[perm]
            y_shuf = y_onehot[perm]

            for start in range(0, n_samples, batch_size):
                Xb = X_shuf[start: start + batch_size]
                yb = y_shuf[start: start + batch_size]

                acts, pre_acts = self._forward(Xb)
                dW, db = self._backward(acts, pre_acts, yb)

                # SGD with momentum update
                for i in range(len(self.weights_)):
                    vW[i] = self.momentum * vW[i] - self.learning_rate * dW[i]
                    vb[i] = self.momentum * vb[i] - self.learning_rate * db[i]
                    self.weights_[i] += vW[i]
                    self.biases_[i]  += vb[i]

            # epoch loss on full training set
            acts_full, _ = self._forward(X)
            loss = self._cross_entropy(acts_full[-1], y_onehot)
            self.loss_history_.append(loss)

            if self.verbose and (epoch + 1) % self.verbose_interval == 0:
                preds = self.classes_[np.argmax(acts_full[-1], axis=1)]
                acc = np.mean(preds == y)
                print(f"  epoch {epoch + 1:4d}/{self.n_iterations}  "
                      f"loss={loss:.5f}  train_acc={acc:.4f}")

            if abs(prev_loss - loss) < self.tol:
                if self.verbose:
                    print(f"  early stop at epoch {epoch + 1} (Δloss < {self.tol})")
                break
            prev_loss = loss

        return self

    def predict_proba(self, X):
        if not self.weights_:
            raise RuntimeError("Call fit() before predict_proba().")
        X = np.array(X, dtype=float)
        acts, _ = self._forward(X)
        return acts[-1]   # softmax probabilities

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes_[indices]

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
