import numpy as np
from sklearn.naive_bayes import GaussianNB as SkGNB

from visionid.classifiers import GaussianNB, entropy, information_gain


def _toy(seed=0, n_classes=5, per_class=12, dims=8):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, size=(n_classes, dims))
    X = np.vstack([c + rng.normal(0, 1.0, size=(per_class, dims)) for c in centers])
    y = np.repeat(np.arange(n_classes), per_class)
    return X, y


def test_gaussian_nb_matches_sklearn():
    Xtr, ytr = _toy(0)
    Xte, _ = _toy(1)
    mine = GaussianNB().fit(Xtr, ytr)
    ref = SkGNB().fit(Xtr, ytr)
    assert np.array_equal(mine.predict(Xte), ref.predict(Xte))
    assert np.allclose(mine.theta_, ref.theta_)
    assert np.allclose(mine.var_, ref.var_)
    assert np.allclose(mine.predict_proba(Xte), ref.predict_proba(Xte), atol=1e-8)


def test_probabilities_sum_to_one():
    X, y = _toy(2)
    p = GaussianNB().fit(X, y).predict_proba(X)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_entropy_values():
    assert abs(entropy([1, 1, 1, 1])) < 1e-12              # pure node
    assert abs(entropy([0, 1, 0, 1]) - 1.0) < 1e-12        # 50/50
    assert abs(entropy([1, 1, 1, 0]) - 0.8113) < 1e-4      # 3:1 ratio


def test_information_gain_perfect_split():
    labels = np.array([1, 1, 0, 0])
    feature = np.array(["a", "a", "b", "b"])
    assert abs(information_gain(feature, labels) - entropy(labels)) < 1e-12
    useless = np.array(["a", "b", "a", "b"])
    assert abs(information_gain(useless, labels)) < 1e-12