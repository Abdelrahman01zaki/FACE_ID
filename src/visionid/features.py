"""PCA / Eigenfaces implemented from scratch with NumPy (via SVD).

Math:  X_c = X - mean ;  X_c = U S V^T  (SVD)
  - rows of V^T            = principal axes (eigenfaces), sorted by importance
  - eigenvalue of cov matrix = S^2 / (n - 1)   (variance along each axis)
  - projection (features)  = X_c @ V_k
Using SVD is numerically safer than building the 4096x4096 covariance matrix.
"""
import numpy as np


class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        # keep everything, so we can later choose how many components to use
        self.all_components_ = Vt
        self.all_variance_ = (S ** 2) / (n - 1)
        total = self.all_variance_.sum()
        self.all_ratio_ = self.all_variance_ / total
        k = self.n_components or len(S)
        self.set_n_components(k)
        return self

    def set_n_components(self, k):
        """Choose how many components to keep (no need to refit)."""
        k = int(min(k, len(self.all_variance_)))
        self.n_components = k
        self.components_ = self.all_components_[:k]
        self.explained_variance_ = self.all_variance_[:k]
        self.explained_variance_ratio_ = self.all_ratio_[:k]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_

    def n_components_for_variance(self, ratio=0.95):
        """Smallest k whose cumulative explained variance >= ratio."""
        return int(np.searchsorted(np.cumsum(self.all_ratio_), ratio) + 1)
