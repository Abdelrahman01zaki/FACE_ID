import numpy as np
from sklearn.metrics import roc_auc_score

from visionid.openset import (UNKNOWN, auroc_known_vs_unknown, choose_threshold,
                              open_set_metrics, open_set_predict, threshold_sweep)

# Small hand-made case that can be checked on paper:
# 4 known probes (one is mis-identified by KNN), 3 unknown probes.
Y_K = np.array([0, 1, 2, 3])
P_K = np.array([0, 1, 2, 0])          # last one is wrong
D_K = np.array([1.0, 2.0, 3.0, 4.0])
D_U = np.array([2.5, 5.0, 6.0])


def test_predict_rejects_far_probes():
    out = open_set_predict([5, 6, 7], [1.0, 3.0, 2.0], threshold=2.0)
    assert out.tolist() == [5, UNKNOWN, 7]


def test_metrics_by_hand():
    m = open_set_metrics(Y_K, P_K, D_K, D_U, threshold=3.0)
    # known accepted: 1,2,3 (all correct), rejected: 4  -> FRR 1/4, DIR 3/4, misID 0
    # unknown accepted: 2.5 only -> FAR 1/3
    assert np.isclose(m["FRR"], 0.25)
    assert np.isclose(m["DIR"], 0.75)
    assert np.isclose(m["misID"], 0.0)
    assert np.isclose(m["FAR"], 1 / 3)
    # good = 3 known + 2 unknown rejected = 5 of 7
    assert np.isclose(m["open_set_acc"], 5 / 7)


def test_known_probe_rates_add_up_to_one():
    for t in [0.5, 2.0, 3.5, 4.0, 10.0]:
        m = open_set_metrics(Y_K, P_K, D_K, D_U, t)
        assert np.isclose(m["DIR"] + m["misID"] + m["FRR"], 1.0)


def test_sweep_goes_from_reject_all_to_accept_all():
    sw = threshold_sweep(Y_K, P_K, D_K, D_U)
    assert sw["FAR"][0] == 0 and sw["FRR"][0] == 1
    assert sw["FAR"][-1] == 1 and sw["FRR"][-1] == 0
    assert np.all(np.diff(sw["FAR"]) >= 0) and np.all(np.diff(sw["FRR"]) <= 0)


def test_eer_threshold():
    t, _ = choose_threshold(Y_K, P_K, D_K, D_U, rule="eer")
    m = open_set_metrics(Y_K, P_K, D_K, D_U, t)
    # at t=3.0: FAR=1/3, FRR=1/4 -> gap 1/12, the smallest possible here
    assert t == 3.0
    assert abs(m["FAR"] - m["FRR"]) < 0.1


def test_max_acc_threshold():
    t, sw = choose_threshold(Y_K, P_K, D_K, D_U, rule="max_acc")
    assert np.isclose(open_set_metrics(Y_K, P_K, D_K, D_U, t)["open_set_acc"], sw["open_set_acc"].max())


def test_auroc_matches_sklearn():
    rng = np.random.default_rng(0)
    dk = rng.normal(1.0, 1.0, 50).round(1)      # rounding creates ties on purpose
    du = rng.normal(2.0, 1.0, 40).round(1)
    labels = np.r_[np.ones(50), np.zeros(40)]   # 1 = known
    expected = roc_auc_score(labels, -np.r_[dk, du])   # closer = more "known"
    assert np.isclose(auroc_known_vs_unknown(dk, du), expected)