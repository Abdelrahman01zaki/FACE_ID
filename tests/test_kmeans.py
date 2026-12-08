import numpy as np
from sklearn.cluster import KMeans as SkKMeans
from sklearn.metrics import adjusted_rand_score

from visionid.evaluation import adjusted_rand_index, purity
from visionid.kmeans import KMeans

# Classic 4-medicines example: (weight, pH). Start centroids = A and B.
MED = np.array([[1, 1], [2, 1], [4, 3], [5, 4]], dtype=float)


def test_medicines_example_by_hand():
    km = KMeans(n_clusters=2, init=MED[:2]).fit(MED)
    # iteration 1: A->c1, B,C,D->c2 ; c2 becomes (11/3, 8/3)
    assert np.allclose(km.history_[1], [[1, 1], [11 / 3, 8 / 3]])
    # iteration 2: A,B -> c1 ; C,D -> c2 ; centroids (1.5, 1) and (4.5, 3.5)
    assert np.allclose(km.history_[2], [[1.5, 1], [4.5, 3.5]])
    assert km.labels_.tolist() == [0, 0, 1, 1]
    assert km.n_iter_ == 2          # two update steps, the 3rd assignment changes nothing


def test_blobs_match_sklearn_partition():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(m, 0.4, (40, 2)) for m in [(0, 0), (5, 0), (0, 5)]])
    mine = KMeans(3, init="kmeans++", n_init=5, seed=1).fit(X)
    ref = SkKMeans(3, n_init=5, random_state=1).fit(X)
    assert np.isclose(adjusted_rand_score(ref.labels_, mine.labels_), 1.0)
    assert np.isclose(mine.inertia_, ref.inertia_, rtol=1e-6)


def test_inertia_never_increases_with_more_restarts():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(120, 5))
    a = KMeans(4, init="random", n_init=1, seed=7).fit(X).inertia_
    b = KMeans(4, init="random", n_init=10, seed=7).fit(X).inertia_
    assert b <= a + 1e-9


def test_empty_cluster_is_repaired():
    X = np.array([[0.0, 0], [0, 1], [10, 10], [10, 11]])
    km = KMeans(3, init=np.array([[0.0, 0], [0, 1], [100, 100]])).fit(X)
    assert len(np.unique(km.labels_)) == 3


def test_metrics_match_sklearn():
    rng = np.random.default_rng(5)
    a = rng.integers(0, 6, 200)
    b = rng.integers(0, 5, 200)
    assert np.isclose(adjusted_rand_index(a, b), adjusted_rand_score(a, b))
    assert np.isclose(adjusted_rand_index(a, a), 1.0)


def test_purity_by_hand():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0, 0, 1, 1, 1, 1])      # cluster0: {0,0}; cluster1: {0,1,1,1}
    assert np.isclose(purity(y, p), 5 / 6)