import numpy as np
import pytest

from visionid.features import PCA
from visionid.knn import pairwise_distances
from visionid.metrics import MEASURES, embed, unit_rows, whiten


def test_unit_rows_have_length_one():
    Z = np.random.default_rng(0).normal(size=(7, 5))
    assert np.allclose(np.linalg.norm(unit_rows(Z), axis=1), 1.0)


def test_unit_rows_rejects_zero_vector():
    with pytest.raises(ValueError):
        unit_rows(np.array([[1.0, 2.0], [0.0, 0.0]]))


def test_euclidean_on_unit_rows_is_cosine():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(6, 4)), rng.normal(size=(9, 4))
    cos = unit_rows(A) @ unit_rows(B).T
    d = pairwise_distances(unit_rows(A), unit_rows(B))
    assert np.allclose(d ** 2, 2.0 - 2.0 * cos)
    assert np.array_equal(np.argmin(d, axis=1), np.argmax(cos, axis=1))


def test_whitened_euclidean_is_mahalanobis():
    rng = np.random.default_rng(2)
    A, B = rng.normal(size=(5, 3)), rng.normal(size=(4, 3))
    var = np.array([4.0, 1.0, 0.25])
    d = pairwise_distances(whiten(A, var), whiten(B, var))
    explicit = np.sqrt((((A[:, None, :] - B[None, :, :]) ** 2) / var).sum(axis=2))
    assert np.allclose(d, explicit)


def test_whitened_train_features_have_unit_variance():
    X = np.random.default_rng(3).normal(size=(40, 12)) * np.arange(1, 13)
    pca = PCA().fit(X).set_n_components(6)
    W = whiten(pca.transform(X), pca.explained_variance_)
    assert np.allclose(W.var(axis=0, ddof=1), 1.0)


def test_embed_returns_metric_names():
    Z = np.random.default_rng(4).normal(size=(5, 3))
    var = np.ones(3)
    assert embed(Z, "manhattan")[1] == "manhattan"
    for m in ("euclidean", "cosine", "mahalanobis", "mahcosine"):
        assert embed(Z, m, var)[1] == "euclidean"


def test_embed_errors():
    Z = np.ones((2, 2))
    with pytest.raises(ValueError):
        embed(Z, "chebyshev")
    with pytest.raises(ValueError):
        embed(Z, "mahalanobis")
    with pytest.raises(ValueError):
        whiten(Z, np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        whiten(Z, np.array([1.0]))
    assert set(MEASURES) == {"euclidean", "manhattan", "cosine", "mahalanobis", "mahcosine"}
