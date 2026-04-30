# principal component analysis via eigendecomposition of the covariance matrix
#
# fit: centre the data, compute the covariance matrix, eigdecompose, sort
# transform: project centred data onto the top-n_components eigenvectors
# inverse_transform: reconstruct in original feature space (lossy)

import numpy as np


class PCA:
    # after fitting:
    #   components_           - (n_components, n_features) top eigenvectors (rows)
    #   explained_variance_   - eigenvalue for each component
    #   explained_variance_ratio_ - fraction of total variance each component captures
    #   mean_                 - per-feature mean used to centre the data

    def __init__(self, n_components=None):
        # n_components=None keeps all components
        self.n_components = n_components

        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None

    def fit(self, X):
        X = np.array(X, dtype=float)
        n_samples, n_features = X.shape

        self.mean_ = X.mean(axis=0)
        X_c = X - self.mean_

        # unbiased covariance (divides by n-1, matching sklearn default)
        cov = (X_c.T @ X_c) / (n_samples - 1)

        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # eigh returns in ascending order; reverse to descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]   # columns are eigenvectors

        k = self.n_components if self.n_components is not None else n_features
        k = min(k, n_features)

        self.components_ = eigenvectors[:, :k].T          # (k, n_features)
        self.explained_variance_ = eigenvalues[:k]
        total_var = eigenvalues.sum()
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_var if total_var > 0
            else np.zeros(k)
        )
        return self

    def transform(self, X):
        if self.components_ is None:
            raise RuntimeError("Call fit() before transform().")
        X = np.array(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X_transformed):
        if self.components_ is None:
            raise RuntimeError("Call fit() before inverse_transform().")
        X_transformed = np.array(X_transformed, dtype=float)
        return X_transformed @ self.components_ + self.mean_
