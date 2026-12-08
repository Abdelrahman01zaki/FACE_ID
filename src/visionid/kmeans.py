"""K-Means from scratch (Lecture 9): init centroids -> assign -> update -> repeat until no change.

Lloyd's algorithm with
  - init="random"   : k distinct training points chosen at random
  - init="kmeans++" : first centre random, next centres chosen with probability ~ squared distance
  - init=<array>    : explicit (k, d) start centroids (used to reproduce the lecture example)
n_init restarts are run and the result with the LOWEST inertia is kept (K-Means only finds a
local minimum, so the start matters).
"""
import numpy as np


def _sq_dist(X, C):
    """Squared Euclidean distances (n, k) between rows of X and rows of C."""
    d = (X ** 2).sum(1)[:, None] - 2.0 * X @ C.T + (C ** 2).sum(1)[None, :]
    return np.maximum(d, 0.0)


class KMeans:
    def __init__(self, n_clusters=2, init="kmeans++", n_init=10, max_iter=300, seed=0):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.seed = seed

    def _init_centers(self, X, rng):
        k = self.n_clusters
        if not isinstance(self.init, str):
            C = np.asarray(self.init, dtype=float).copy()
            assert C.shape == (k, X.shape[1]), "init array must have shape (k, d)"
            return C
        if self.init == "random":
            return X[rng.choice(len(X), k, replace=False)].copy()
        if self.init == "kmeans++":
            C = [X[rng.integers(len(X))]]
            for _ in range(1, k):
                d2 = _sq_dist(X, np.array(C)).min(axis=1)
                if d2.sum() == 0:                      # all points identical to a centre
                    C.append(X[rng.integers(len(X))])
                else:
                    C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
            return np.array(C)
        raise ValueError("init must be 'random', 'kmeans++' or an array")

    def _lloyd(self, X, C):
        labels = None
        history = [C.copy()]
        for it in range(1, self.max_iter + 1):
            D = _sq_dist(X, C)
            new_labels = D.argmin(axis=1)
            if labels is not None and np.array_equal(new_labels, labels):
                it -= 1                                # nothing changed: previous update was the last
                break
            labels = new_labels
            counts = np.bincount(labels, minlength=self.n_clusters)
            for j in np.flatnonzero(counts == 0):      # empty cluster: take the worst-fitted point
                cost = D[np.arange(len(X)), labels]
                far = np.where(counts[labels] > 1, cost, -1.0).argmax()  # donor must keep >= 1
                counts[labels[far]] -= 1
                counts[j] = 1
                labels[far] = j
            for j in range(self.n_clusters):
                C[j] = X[labels == j].mean(axis=0)
            history.append(C.copy())
        inertia = float(_sq_dist(X, C)[np.arange(len(X)), labels].sum())
        return C, labels, inertia, it, history

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        n_runs = 1 if not isinstance(self.init, str) else self.n_init
        best = None
        for _ in range(n_runs):
            C, labels, inertia, n_iter, hist = self._lloyd(X, self._init_centers(X, rng))
            if best is None or inertia < best[2]:
                best = (C, labels, inertia, n_iter, hist)
        self.centers_, self.labels_, self.inertia_, self.n_iter_, self.history_ = best
        return self

    def predict(self, X):
        return _sq_dist(np.asarray(X, dtype=float), self.centers_).argmin(axis=1)