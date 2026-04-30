# k-means clustering (Lloyd's algorithm)
#
# initialisation: k-means++ by default (much better than random for SER features)
# convergence: stop when centroids shift less than tol, or after max_iter steps
# multiple restarts (n_init): keep the run with lowest inertia

import numpy as np


class KMeans:
    # after fitting:
    #   cluster_centers_  - (k, d) centroid array
    #   labels_           - integer cluster index for each training point
    #   inertia_          - total within-cluster sum of squared distances
    #   n_iter_           - number of iterations in the best run

    def __init__(self, n_clusters=8, init="kmeans++", n_init=10,
                 max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.init = init          # "kmeans++" or "random"
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None

    # ------------------------------------------------------------------
    # initialisation
    # ------------------------------------------------------------------

    def _init_random(self, X, rng):
        idx = rng.choice(len(X), size=self.n_clusters, replace=False)
        return X[idx].copy()

    def _init_kmeanspp(self, X, rng):
        # choose first centre uniformly at random, then each subsequent one
        # with probability proportional to its squared distance to the nearest
        # already-chosen centre
        n = len(X)
        first = rng.integers(0, n)
        centres = [X[first]]
        for _ in range(1, self.n_clusters):
            dists = np.array([
                min(np.sum((x - c) ** 2) for c in centres)
                for x in X
            ])
            probs = dists / dists.sum()
            cumprobs = np.cumsum(probs)
            r = rng.random()
            idx = np.searchsorted(cumprobs, r)
            centres.append(X[min(idx, n - 1)])
        return np.array(centres)

    def _init_centres(self, X, rng):
        if self.init == "kmeans++":
            return self._init_kmeanspp(X, rng)
        return self._init_random(X, rng)

    # ------------------------------------------------------------------
    # distance helper
    # ------------------------------------------------------------------

    def _assign(self, X, centres):
        # squared euclidean: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x·c
        sq_X = (X ** 2).sum(axis=1, keepdims=True)       # (n, 1)
        sq_C = (centres ** 2).sum(axis=1)                 # (k,)
        cross = X @ centres.T                             # (n, k)
        dist_sq = sq_X + sq_C - 2 * cross
        return np.argmin(np.clip(dist_sq, 0, None), axis=1)

    def _inertia(self, X, labels, centres):
        total = 0.0
        for k in range(self.n_clusters):
            mask = labels == k
            if mask.any():
                diff = X[mask] - centres[k]
                total += (diff ** 2).sum()
        return total

    # ------------------------------------------------------------------
    # single run of Lloyd's algorithm
    # ------------------------------------------------------------------

    def _run_once(self, X, rng):
        centres = self._init_centres(X, rng)
        labels = None
        for iteration in range(1, self.max_iter + 1):
            labels = self._assign(X, centres)
            new_centres = np.zeros_like(centres)
            for k in range(self.n_clusters):
                mask = labels == k
                if mask.any():
                    new_centres[k] = X[mask].mean(axis=0)
                else:
                    # empty cluster — reinitialise to a random point
                    new_centres[k] = X[rng.integers(0, len(X))]
            shift = np.linalg.norm(new_centres - centres)
            centres = new_centres
            if shift < self.tol:
                break
        inertia = self._inertia(X, labels, centres)
        return centres, labels, inertia, iteration

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def fit(self, X):
        X = np.array(X, dtype=float)
        rng = np.random.default_rng(self.random_state)

        best_inertia = np.inf
        best_centres = None
        best_labels = None
        best_iters = 0

        for _ in range(self.n_init):
            centres, labels, inertia, n_iter = self._run_once(X, rng)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centres = centres
                best_labels = labels
                best_iters = n_iter

        self.cluster_centers_ = best_centres
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_iters
        return self

    def predict(self, X):
        if self.cluster_centers_ is None:
            raise RuntimeError("Call fit() before predict().")
        X = np.array(X, dtype=float)
        return self._assign(X, self.cluster_centers_)

    def fit_predict(self, X):
        return self.fit(X).labels_

    def transform(self, X):
        # return distances to each centroid
        if self.cluster_centers_ is None:
            raise RuntimeError("Call fit() before transform().")
        X = np.array(X, dtype=float)
        sq_X = (X ** 2).sum(axis=1, keepdims=True)
        sq_C = (self.cluster_centers_ ** 2).sum(axis=1)
        cross = X @ self.cluster_centers_.T
        dist_sq = np.clip(sq_X + sq_C - 2 * cross, 0, None)
        return np.sqrt(dist_sq)
