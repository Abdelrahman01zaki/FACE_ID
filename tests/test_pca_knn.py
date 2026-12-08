import numpy as np
from sklearn.decomposition import PCA as SkPCA
from sklearn.neighbors import KNeighborsClassifier

from visionid.features import PCA
from visionid.knn import KNN, pairwise_distances


def _data(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(60, 30)) @ rng.normal(size=(30, 30))


def test_pca_matches_sklearn_variance_and_axes():
    X = _data()
    mine = PCA(10).fit(X)
    ref = SkPCA(10, svd_solver="full").fit(X)
    assert np.allclose(mine.explained_variance_, ref.explained_variance_)
    assert np.allclose(mine.explained_variance_ratio_, ref.explained_variance_ratio_)
    # axes are equal up to sign
    dots = np.abs(np.sum(mine.components_ * ref.components_, axis=1))
    assert np.allclose(dots, 1.0, atol=1e-6)


def test_pca_reconstruction_is_exact_with_all_components():
    X = _data()
    p = PCA().fit(X)
    assert np.allclose(p.inverse_transform(p.transform(X)), X)


def test_pca_components_are_orthonormal():
    p = PCA(10).fit(_data())
    assert np.allclose(p.components_ @ p.components_.T, np.eye(10), atol=1e-8)


def test_distances_match_bruteforce():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(5, 8)), rng.normal(size=(7, 8))
    brute = np.array([[np.linalg.norm(a - b) for b in B] for a in A])
    assert np.allclose(pairwise_distances(A, B), brute)


def test_knn_matches_sklearn_on_two_classes():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(0, 1, (40, 5)), rng.normal(2, 1, (40, 5))])
    y = np.array([0] * 40 + [1] * 40)
    Xt = rng.normal(1, 1.5, (30, 5))
    for k in (1, 3, 5):  # odd k, 2 classes -> no ties
        mine = KNN(k).fit(X, y).predict(Xt)
        ref = KNeighborsClassifier(k).fit(X, y).predict(Xt)
        assert np.array_equal(mine, ref)


def test_knn_tie_goes_to_nearest_neighbour():
    # lecture example: k=3 gives 1 vote each -> nearest neighbour decides
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([10, 20, 30])
    assert KNN(3).fit(X, y).predict(np.array([[1.1]]))[0] == 10
