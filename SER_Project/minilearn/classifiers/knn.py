# k-nearest neighbours classifier
#
# at prediction time, find the k training samples closest to each query point
# (Euclidean distance by default) and return the majority label
#
# brute-force: O(n*d) per query - fine for the dataset sizes used here

import numpy as np


class KNN:
    # k: number of neighbours to consider
    # after fitting:
    #   X_train_  - stored training features
    #   y_train_  - stored training labels

    def __init__(self, k=5):
        self.k = k
        self.X_train_ = None
        self.y_train_ = None

    def fit(self, X, y):
        # just memorise the training set
        self.X_train_ = np.array(X, dtype=float)
        self.y_train_ = np.array(y)
        return self

    def _euclidean_distances(self, X):
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b  (vectorised, avoids the loop)
        X = np.array(X, dtype=float)
        sq_train = (self.X_train_ ** 2).sum(axis=1)   # (n_train,)
        sq_query = (X ** 2).sum(axis=1, keepdims=True) # (n_query, 1)
        cross = X @ self.X_train_.T                    # (n_query, n_train)
        dist_sq = sq_query + sq_train - 2 * cross
        # numerical noise can give tiny negatives - clamp before sqrt
        return np.sqrt(np.clip(dist_sq, 0, None))

    def predict(self, X):
        if self.X_train_ is None:
            raise RuntimeError("Call fit() before predict().")
        dists = self._euclidean_distances(X)           # (n_query, n_train)
        nn_idx = np.argsort(dists, axis=1)[:, :self.k] # (n_query, k)
        nn_labels = self.y_train_[nn_idx]              # (n_query, k)
        preds = []
        for row in nn_labels:
            values, counts = np.unique(row, return_counts=True)
            preds.append(values[np.argmax(counts)])
        return np.array(preds)

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
