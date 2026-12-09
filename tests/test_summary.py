import copy

import pytest

from visionid.summary import REQUIRED, build_summary, md_table, pct, pm, pm_raw, wilson


def ms(mean: float, std: float) -> dict[str, float]:
    return {"mean": mean, "std": std}


def make_results() -> dict:
    """Small stand-in with the same keys as the real json files (values copied from a real run)."""
    metrics = ["closed_set_acc_test", "DIR", "misID", "FRR", "FAR", "open_set_acc", "AUROC"]
    openset = {m: ms(0.5, 0.01) for m in metrics}
    openset["AUROC"] = ms(0.9064, 0.0306)
    grid = {f"{c}-{n}": 1.0 for c in "AB" for n in (10, 20)}
    cfg = {"measure": "x", "candidate": "A", "n_components": 10, "threshold": 0.2916,
           "val_AUROC": 1.0, "grid_AUROC": grid}
    dist = {"min": 0.087, "median": 0.134, "max": 0.318}
    imp = {"min": 0.877, "median": 1.359, "max": 1.782}
    day3_model = {"test_acc": ms(0.87625, 0.015), "train_acc": ms(0.99, 0.03), "f1": ms(0.867, 0.018),
                  "fit_ms": ms(0.002, 0.0005), "predict_ms": ms(1.48, 0.09)}
    km = {"purity": ms(0.5845, 0.0125), "ari": ms(0.39, 0.021), "sk_purity": ms(0.6, 0.022),
          "sk_ari": ms(0.39, 0.025), "agree_ari": ms(0.537, 0.033)}
    init = {"inertia": ms(23028.7, 401.0), "iterations": ms(10.7, 2.5), "ari": ms(0.364, 0.028)}
    return {
        "day2_results": {"best_components": 30, "best_k": 7, "val_accuracy": 0.8625,
                         "test_accuracy": 0.8875, "sklearn_agreement": 0.9,
                         "raw_pixels_test_accuracy": 0.85,
                         "variance_components": {"90": 72, "95": 112, "99": 187}},
        "day3_results": {"seeds": list(range(10)),
                         "summary": {"KNN": day3_model, "GaussianNB": copy.deepcopy(day3_model)}},
        "day4_openset": {"summary": openset},
        "day4_kmeans": {"pca20": km, "pca60": copy.deepcopy(km), "pca40": copy.deepcopy(km),
                        "init_random": init, "init_kmeans++": copy.deepcopy(init),
                        "k_sweep": {"k": [5, 10], "inertia": [45092.5, 38631.2],
                                    "purity": [0.12, 0.2175], "ari": [0.049, 0.141]}},
        "day5_metrics": {"summary": {"euclidean": {**openset}, "mahcosine": {**openset}},
                         "adopt": {"mahcosine": True, "cosine": False}},
        "day5_val_selection": {
            "euclidean": {"mean": 0.9045, "std": 0.0289, "wins_ties_losses_vs_euclidean": [0, 10, 0],
                          "chosen_by_rule_on_validation": False},
            "mahcosine": {"mean": 0.9431, "std": 0.0234, "wins_ties_losses_vs_euclidean": [9, 0, 1],
                          "chosen_by_rule_on_validation": True},
            "_chosen_on_validation": "mahcosine"},
        "webcam_selection": {"pid": "p01", "primary": "mahcosine",
                             "configs": {"mahcosine": cfg, "euclidean": copy.deepcopy(cfg)}},
        "webcam_test": {"results": {
            "mahcosine": {"FRR": 0.075, "FAR": 0.0, "AUROC": 1.0, "n_genuine": 40,
                          "genuine_distance": dist, "impostor_distance": imp},
            "euclidean": {"FRR": 0.075, "FAR": 0.0, "AUROC": 1.0, "n_genuine": 40,
                          "genuine_distance": dist, "impostor_distance": imp}}},
        "webcam_deployment": {"measure": "mahcosine", "candidate": "A", "n_components": 10,
                              "threshold": 0.3176, "calib_FRR": 0.0, "calib_FAR": 0.0,
                              "margin_to_nearest_impostor": 0.5365, "n_genuine": 80,
                              "n_impostor": 100, "genuine_distance": dist,
                              "impostor_distance": imp, "note": "stand-in note"},
        "detection_counts": {
            "counting_unit": "frames (not people, not crops)",
            "camera_check": {"frames": 60, "face_found": 60, "note": "one sitting position only"},
            "enroll": {"s1": {"frames_seen": 216, "zero_face": 16, "multi_face": 2, "crops_saved": 40}},
            "demo_run": {"date": "2026-12-09", "frames": 793, "with_face": 632, "multi_face": 16,
                         "accepted": 443, "elapsed_s": 31.3, "mean_fps": 25.3,
                         "smoothing_window": 5, "threshold": 0.3176, "note": "stand-in run note"}},
    }


def test_formatters():
    assert pct(0.8876) == "88.8"
    assert pct(0.9, 0) == "90"
    assert pm(ms(0.931, 0.0335)) == "93.1 ± 3.4"
    assert pm_raw(ms(0.951, 0.0251)) == "0.951 ± 0.025"


def test_md_table_shape_and_error():
    t = md_table(["a", "b"], [["1", "2"], ["3", "4"]])
    assert t.splitlines() == ["| a | b |", "|---|---|", "| 1 | 2 |", "| 3 | 4 |"]
    with pytest.raises(ValueError):
        md_table(["a", "b"], [["only one"]])


def test_wilson_known_values():
    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(3.8416 / 13.8416, abs=1e-4)   # z^2 / (n + z^2) when k = 0
    lo, hi = wilson(3, 40)
    assert lo < 3 / 40 < hi
    assert lo == pytest.approx(0.026, abs=0.002)
    assert hi == pytest.approx(0.199, abs=0.002)
    with pytest.raises(ValueError):
        wilson(5, 3)


def test_build_summary_contains_the_numbers():
    text = build_summary(make_results())
    for needle in ["## 1.", "## 6.", "87.6 ± 1.5", "0.906 ± 0.031", "7.5 % (3/40)",
                   "Wilson 95 %", "0.3176", "NOT an accuracy", "stand-in run note", "adopted",
                   "ORL validation, post-hoc", "0.9431 ± 0.0234", "9/0/1"]:
        assert needle in text, needle


def test_tie_rule_sentence_and_varied_grid():
    r = make_results()
    assert "fixed by the tie rule alone" in build_summary(r)
    r["webcam_selection"]["configs"]["mahcosine"]["grid_AUROC"]["B-20"] = 0.9
    text = build_summary(r)
    assert "grid AUROC ranges from 0.900 to 1.000" in text


def test_missing_file_is_named():
    r = make_results()
    del r["webcam_test"]
    with pytest.raises(ValueError, match="webcam_test"):
        build_summary(r)


def test_required_matches_fixture():
    assert set(REQUIRED) == set(make_results())
