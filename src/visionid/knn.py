"""k-Nearest Neighbours implemented from scratch with NumPy.

Steps (as in the lecture): 1) compute distance to every training sample,
2) sort, 3) take the k nearest, 4) majority vote.
Ties are resolved by the class of the NEAREST neighbour among the tied classes.
"""
import numpy as np


def pairwise_distances(A, B, metric="euclidean"):
    """Distance matrix (len(A), len(B))."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if metric == "euclidean":
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b   (fast, vectorised)
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T
        return np.sqrt(np.maximum(d2, 0.0))
    if metric == "manhattan":
        out = np.empty((len(A), len(B)))
        for i, a in enumerate(A):
            out[i] = np.abs(B - a).sum(axis=1)
        return out
    raise ValueError("metric must be 'euclidean' or 'manhattan'")


class KNN:
    def __init__(self, k=1, metric="euclidean"):
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float64)
        self.y_ = np.asarray(y)
        return self

    def kneighbors(self, X, k=None):
        """Return (distances, indices) of the k nearest training samples."""
        k = k or self.k
        D = pairwise_distances(X, self.X_, self.metric)
        idx = np.argsort(D, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(D, idx, axis=1), idx

    def predict(self, X, k=None):
        k = k or self.k
        _, idx = self.kneighbors(X, k)
        labels = self.y_[idx]  # (n, k), ordered nearest -> farthest
        preds = []
        for row in labels:
            classes, counts = np.unique(row, return_counts=True)
            tied = set(classes[counts == counts.max()])
            # first neighbour (nearest) whose class is among the tied classes
            preds.append(next(c for c in row if c in tied))
        return np.array(preds)

    def score(self, X, y, k=None):
        return float(np.mean(self.predict(X, k) == np.asarray(y)))
