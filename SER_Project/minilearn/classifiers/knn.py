import numpy as np


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train_ = np.array(X, dtype=float)
        self.y_train_ = np.array(y)
        self.classes_  = np.unique(y)
        return self

    def _euclidean_distances(self, X):
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
        X = np.array(X, dtype=float)
        sq_train = (self.X_train_ ** 2).sum(axis=1)
        sq_query = (X ** 2).sum(axis=1, keepdims=True)
        cross    = X @ self.X_train_.T
        dist_sq  = sq_query + sq_train - 2 * cross
        # numerical noise can give tiny negatives — clamp before sqrt
        return np.sqrt(np.clip(dist_sq, 0, None))

    def predict(self, X):
        if not hasattr(self, 'X_train_'):
            raise RuntimeError("Call fit() before predict().")
        dists   = self._euclidean_distances(X)
        n_train = dists.shape[1]
        k       = min(self.k, n_train)
        nn_idx  = np.argpartition(dists, k - 1, axis=1)[:, :k]
        nn_labels = self.y_train_[nn_idx]

        # vectorized majority vote: encode labels → flat bincount → argmax
        encoded   = np.searchsorted(self.classes_, nn_labels)   # (n_query, k)
        n_query   = len(encoded)
        n_classes = len(self.classes_)
        flat      = encoded.ravel() + np.repeat(np.arange(n_query) * n_classes, k)
        counts    = np.bincount(flat, minlength=n_query * n_classes).reshape(n_query, n_classes)
        return self.classes_[np.argmax(counts, axis=1)]

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
