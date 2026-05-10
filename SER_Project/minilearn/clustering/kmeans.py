import numpy as np

class KMeans:
    def __init__(self, n_clusters=8, init="kmeans++", n_init=10,
                 max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None

    def _dist_sq(self, X, centres):
        """Squared Euclidean distances (n, k): ||x-c||^2 = ||x||^2 + ||c||^2 - 2x·c."""
        return np.clip(
            (X ** 2).sum(axis=1, keepdims=True) + (centres ** 2).sum(axis=1) - 2 * (X @ centres.T),
            0, None,
        )

    def _assign(self, X, centres):
        return np.argmin(self._dist_sq(X, centres), axis=1)

    def _inertia(self, X, labels, centres):
        diffs = X - centres[labels]
        return float((diffs ** 2).sum())

    def _init_random(self, X, rng):
        return X[rng.choice(len(X), size=self.n_clusters, replace=False)].copy()

    def _init_kmeanspp(self, X, rng):
        # first centre uniform at random; each subsequent centre chosen with
        # probability proportional to squared distance to the nearest chosen centre
        centres = [X[rng.integers(0, len(X))]]
        for _ in range(1, self.n_clusters):
            dists = self._dist_sq(X, np.array(centres)).min(axis=1)
            probs = dists / dists.sum()
            centres.append(X[rng.choice(len(X), p=probs)])
        return np.array(centres)

    def _init_centres(self, X, rng):
        return self._init_kmeanspp(X, rng) if self.init == "kmeans++" else self._init_random(X, rng)

    def _run_once(self, X, rng):
        centres = self._init_centres(X, rng)
        labels = None
        for iteration in range(1, self.max_iter + 1):
            labels = self._assign(X, centres)
            new_centres = np.zeros_like(centres)
            for k in range(self.n_clusters):
                mask = labels == k
                new_centres[k] = X[mask].mean(axis=0) if mask.any() else X[rng.integers(0, len(X))]
            shift = np.linalg.norm(new_centres - centres)
            centres = new_centres
            if shift < self.tol:
                break
        return centres, labels, self._inertia(X, labels, centres), iteration

    def fit(self, X):
        X = np.array(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        best = (np.inf, None, None, 0)
        for _ in range(self.n_init):
            centres, labels, inertia, n_iter = self._run_once(X, rng)
            if inertia < best[0]:
                best = (inertia, centres, labels, n_iter)
        self.inertia_, self.cluster_centers_, self.labels_, self.n_iter_ = best
        return self

    def predict(self, X):
        if self.cluster_centers_ is None:
            raise RuntimeError("Call fit() before predict().")
        return self._assign(np.array(X, dtype=float), self.cluster_centers_)

    def fit_predict(self, X):
        return self.fit(X).labels_

    def transform(self, X):
        if self.cluster_centers_ is None:
            raise RuntimeError("Call fit() before transform().")
        return np.sqrt(self._dist_sq(np.array(X, dtype=float), self.cluster_centers_))
