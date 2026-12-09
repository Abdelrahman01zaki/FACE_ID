import numpy as np
import pytest

from visionid.openset import choose_threshold
from visionid.verify import calibrate_deployment, fit_pca, nn_scores


def _data(impostor_shift):
    rng = np.random.default_rng(0)
    orl_train = rng.normal(0, 1, (60, 50))
    face = rng.normal(0, 1, 50)
    gallery = face + 0.1 * rng.normal(size=(8, 50))
    genuine = face + 0.1 * rng.normal(size=(10, 50))
    impostors = face * (1 - impostor_shift) + impostor_shift * rng.normal(0, 1, (12, 50))
    return orl_train, gallery, genuine, impostors


def _scores(measure, orl_train, gallery, genuine, impostors):
    pca = fit_pca("A", orl_train, gallery)
    return (nn_scores(pca, 10, gallery, genuine, measure),
            nn_scores(pca, 10, gallery, impostors, measure))


@pytest.mark.parametrize("measure", ["mahcosine", "euclidean"])
def test_separated_threshold_is_largest_genuine_distance(measure):
    d = _data(impostor_shift=1.0)
    cfg = {"measure": measure, "candidate": "A", "n_components": 10, "threshold": 123.0}
    out = calibrate_deployment(cfg, *d)
    dg, di = _scores(measure, *d)
    assert dg.max() < di.min()  # precondition: the synthetic data really are separated
    assert out["threshold"] == pytest.approx(dg.max())
    assert out["calib_FRR"] == 0 and out["calib_FAR"] == 0
    assert out["margin_to_nearest_impostor"] == pytest.approx(di.min() - dg.max())
    assert out["n_genuine"] == 10 and out["n_impostor"] == 12


@pytest.mark.parametrize("measure", ["mahcosine", "euclidean"])
def test_matches_choose_threshold_when_overlapping(measure):
    d = _data(impostor_shift=0.05)
    cfg = {"measure": measure, "candidate": "A", "n_components": 10}
    out = calibrate_deployment(cfg, *d)
    dg, di = _scores(measure, *d)
    ones = np.ones(len(dg), dtype=int)
    expected, _ = choose_threshold(ones, ones, dg, di, rule="eer")
    assert out["threshold"] == pytest.approx(expected)
