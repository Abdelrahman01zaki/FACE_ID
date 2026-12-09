import numpy as np
import pytest

from visionid.features import PCA
from visionid.verify import (
    TIE,
    evaluate,
    fit_pca,
    nn_scores,
    pick_config,
    select_config,
)


def make_data(seed=0, dim=60):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(12, dim)) * 3.0
    orl_train = np.vstack([centers[i] + rng.normal(size=(6, dim)) for i in range(6)])
    me = centers[6]
    gallery = me + rng.normal(size=(20, dim)) * 0.3
    genuine = me + rng.normal(size=(15, dim)) * 0.3
    impostors = np.vstack([centers[i] + rng.normal(size=(5, dim)) for i in range(7, 12)])
    return orl_train, gallery, genuine, impostors


def test_nn_scores_matches_brute_force_euclidean():
    orl, gal, gen, _ = make_data()
    pca = PCA().fit(orl)
    d = nn_scores(pca, 10, gal, gen, "euclidean")
    g, p = pca.transform(gal), pca.transform(gen)
    expected = np.sqrt(((p[:, None, :] - g[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    assert np.allclose(d, expected)


def test_nn_scores_cosine_is_in_zero_to_two():
    orl, gal, gen, imp = make_data()
    pca = fit_pca("A", orl, gal)
    d = nn_scores(pca, 10, gal, imp, "mahcosine")
    assert d.shape == (len(imp),)
    assert np.all(d >= 0) and np.all(d <= 2.0 + 1e-9)


def test_pick_config_takes_clear_winner():
    table = {("A", 10): 0.90, ("A", 20): 0.903, ("B", 10): 0.904, ("B", 30): 0.95}
    assert pick_config(table) == ("B", 30)


def test_pick_config_tie_prefers_smaller_n():
    table = {("A", 20): 0.950, ("B", 10): 0.947, ("A", 40): 0.9501}
    assert pick_config(table) == ("B", 10)


def test_pick_config_tie_same_n_prefers_a():
    assert pick_config({("B", 10): 0.95, ("A", 10): 0.948}) == ("A", 10)


def test_pick_config_difference_of_exactly_tie_is_not_a_tie():
    assert pick_config({("A", 40): 0.95, ("A", 10): 0.95 - TIE}) == ("A", 40)


def test_fit_pca_candidate_sizes():
    orl, gal, _, _ = make_data()
    assert fit_pca("A", orl, gal).all_variance_.shape[0] == len(orl)
    assert fit_pca("B", orl, gal).all_variance_.shape[0] == len(orl) + len(gal)
    with pytest.raises(ValueError):
        fit_pca("C", orl, gal)


def test_select_config_easy_data():
    orl, gal, gen, imp = make_data()
    cfg = select_config(orl, gal, gen, imp, "mahcosine", grid=(5, 10, 20))
    assert cfg["val_AUROC"] > 0.99
    assert cfg["candidate"] == "A" and cfg["n_components"] == 5
    assert 0.0 <= cfg["val_FRR"] <= 1.0 and 0.0 <= cfg["val_FAR"] <= 1.0
    assert set(cfg["grid_AUROC"]) == {f"{c}-{n}" for c in "AB" for n in (5, 10, 20)}


def test_evaluate_extreme_thresholds():
    orl, gal, gen, imp = make_data()
    cfg = select_config(orl, gal, gen, imp, "euclidean", grid=(5, 10))
    open_all = evaluate({**cfg, "threshold": 1e9}, orl, gal, gen, imp)
    assert open_all["FRR"] == 0.0 and open_all["FAR"] == 1.0
    closed = evaluate({**cfg, "threshold": -1.0}, orl, gal, gen, imp)
    assert closed["FRR"] == 1.0 and closed["FAR"] == 0.0
    assert closed["n_genuine"] == len(gen) and closed["n_impostor"] == len(imp)


def test_evaluate_uses_frozen_threshold_not_retuned():
    orl, gal, gen, imp = make_data()
    cfg = select_config(orl, gal, gen, imp, "euclidean", grid=(5,))
    out = evaluate(cfg, orl, gal, gen, imp)
    assert out["threshold"] == cfg["threshold"]
