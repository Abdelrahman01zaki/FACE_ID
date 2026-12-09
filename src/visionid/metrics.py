"""Distance measures in PCA space, written as a transform plus a KNN metric.

Each measure is turned into "transform the PCA features, then use Euclidean (or Manhattan)",
so the from-scratch KNN needs no change and the nearest neighbour is the same:
    cosine      : Euclidean on unit-length rows.  ||a-b||^2 = 2 - 2 cos(a, b)
    mahalanobis : Euclidean on features divided by sqrt(variance of each component) (whitening)
    mahcosine   : cosine after whitening (the "Mahalanobis cosine" of the CSU evaluation system)
The variance of each component is PCA.explained_variance_ (fitted on TRAIN only).
"""

import numpy as np

MEASURES = ("euclidean", "manhattan", "cosine", "mahalanobis", "mahcosine")


def unit_rows(Z: np.ndarray) -> np.ndarray:
    """Scale every row to length 1."""
    Z = np.asarray(Z, dtype=np.float64)
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("cannot normalise a zero vector")
    return Z / norms


def whiten(Z: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Divide each column by the standard deviation of that component."""
    Z = np.asarray(Z, dtype=np.float64)
    var = np.asarray(variance, dtype=np.float64)
    if Z.shape[1] != var.shape[0]:
        raise ValueError("one variance per column is needed")
    if np.any(var <= 0):
        raise ValueError("variances must be positive")
    return Z / np.sqrt(var)


def embed(
    Z: np.ndarray, measure: str, variance: np.ndarray | None = None
) -> tuple[np.ndarray, str]:
    """Return (features, knn_metric) so that KNN(metric=knn_metric) ranks by `measure`."""
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {MEASURES}, got {measure!r}")
    if measure in ("mahalanobis", "mahcosine") and variance is None:
        raise ValueError(f"{measure} needs the component variances")
    if measure in ("euclidean", "manhattan"):
        return np.asarray(Z, dtype=np.float64), measure
    if measure == "cosine":
        return unit_rows(Z), "euclidean"
    assert variance is not None
    W = whiten(Z, variance)
    return (W if measure == "mahalanobis" else unit_rows(W)), "euclidean"
