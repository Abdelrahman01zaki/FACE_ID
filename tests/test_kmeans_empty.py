import numpy as np

from visionid.kmeans import KMeans


def test_two_empty_clusters_in_same_iteration():
    X = np.array([[0.0, 0], [0, 1], [10, 10], [10, 11], [0, 5]])
    start = np.array([[0.0, 0], [0, 1], [100, 100], [200, 200]])
    km = KMeans(4, init=start, max_iter=1).fit(X)
    assert np.bincount(km.labels_, minlength=4).min() >= 1
