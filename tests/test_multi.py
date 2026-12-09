import threading

import numpy as np
import pytest

from visionid.enroll_utils import crop_box_with_margin
from visionid.features import PCA
from visionid.live import LiveVerifier, probe_vector
from visionid.multi import MultiVerifier
from visionid.people import FEATURE_DIM
from visionid.preprocessing import preprocess_face_bgr
from visionid.verify import nn_scores

N_COMP = 10
MEASURE = "mahcosine"
BOX = (200, 150, 120, 120)


@pytest.fixture(scope="module")
def pca():
    """PCA fitted once on random vectors. No real faces anywhere in these tests."""
    rng = np.random.default_rng(0)
    return PCA().fit(rng.random((60, FEATURE_DIM)).astype(np.float32))


def make_frame(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(480, 640), dtype=np.uint8)


def make_galleries(frame_a: np.ndarray) -> dict[str, np.ndarray]:
    """'ua' contains the exact probe vector of frame_a; 'ub' is pure noise."""
    rng = np.random.default_rng(7)
    own = probe_vector(frame_a, BOX, 0.10)[None, :]
    ua = np.vstack([own, rng.random((4, FEATURE_DIM))]).astype(np.float32)
    ub = rng.random((5, FEATURE_DIM)).astype(np.float32)
    return {"ua": ua, "ub": ub}


def make_engine(pca, threshold: float = 1e9) -> MultiVerifier:
    return MultiVerifier(pca, N_COMP, MEASURE, threshold=threshold)


def test_best_person_is_chosen_and_threshold_decides(pca):
    frame = make_frame(1)
    engine = make_engine(pca)
    engine.set_galleries(make_galleries(frame))
    r = engine.step(frame, [BOX])
    assert set(r.distances) == {"ua", "ub"}
    assert r.best_id == "ua" and r.person_id == "ua" and r.accepted
    assert r.smoothed["ua"] < r.smoothed["ub"]
    assert r.best_smoothed == r.smoothed["ua"]

    strict = make_engine(pca, threshold=-1.0)
    strict.set_galleries(make_galleries(frame))
    r = strict.step(frame, [BOX])
    assert r.best_id == "ua" and r.person_id is None and not r.accepted


def test_distances_equal_nn_scores(pca):
    frame = make_frame(1)
    galleries = make_galleries(frame)
    engine = make_engine(pca)
    engine.set_galleries(galleries)
    r = engine.step(frame, [BOX])
    probe = probe_vector(frame, BOX, 0.10)[None, :]
    for pid, gallery in galleries.items():
        expected = nn_scores(pca, N_COMP, gallery, probe, MEASURE)[0]
        assert r.distances[pid] == pytest.approx(float(expected))


def test_single_person_matches_live_verifier(pca):
    gallery = make_galleries(make_frame(1))["ua"]
    live = LiveVerifier(pca, N_COMP, gallery, MEASURE, 1e9, "ua")
    multi = make_engine(pca)
    multi.set_galleries({"ua": gallery})
    for seed in (1, 2, 3, 4):
        frame = make_frame(seed)
        a = live.step(frame, [BOX])
        b = multi.step(frame, [BOX])
        assert b.distances["ua"] == pytest.approx(a.distance)
        assert b.smoothed["ua"] == pytest.approx(a.smoothed)
        assert b.accepted == a.accepted


def test_smoothing_is_a_per_person_median(pca):
    engine = make_engine(pca)
    engine.set_galleries(make_galleries(make_frame(1)))
    raw = []
    for seed in (1, 2, 3):
        r = engine.step(make_frame(seed), [BOX])
        raw.append(r.distances["ub"])
        assert r.smoothed["ub"] == pytest.approx(float(np.median(raw)))


def test_no_face_resets_buffers(pca):
    engine = make_engine(pca)
    engine.set_galleries(make_galleries(make_frame(1)))
    engine.step(make_frame(1), [BOX])
    engine.step(make_frame(2), [BOX])
    r = engine.step(make_frame(2), [])
    assert r.n_faces == 0 and r.box is None and r.distances == {} and not r.accepted
    r = engine.step(make_frame(3), [BOX])
    for pid, d in r.distances.items():
        assert r.smoothed[pid] == pytest.approx(d)


def test_set_galleries_resets_and_validates(pca):
    galleries = make_galleries(make_frame(1))
    engine = make_engine(pca)
    engine.set_galleries(galleries)
    engine.step(make_frame(1), [BOX])
    engine.step(make_frame(2), [BOX])
    engine.set_galleries(galleries)
    r = engine.step(make_frame(3), [BOX])
    for pid, d in r.distances.items():
        assert r.smoothed[pid] == pytest.approx(d)
    bad_sets = [
        {"ux": np.empty((0, FEATURE_DIM), dtype=np.float32)},
        {"ux": np.zeros((2, 10), dtype=np.float32)},
        {"ux": np.zeros(FEATURE_DIM, dtype=np.float32)},
        {"ux": np.full((1, FEATURE_DIM), np.nan, dtype=np.float32)},
    ]
    for bad in bad_sets:
        with pytest.raises(ValueError):
            engine.set_galleries(bad)
    assert engine.person_ids() == ["ua", "ub"]


def test_no_people_never_accepts(pca):
    engine = make_engine(pca)
    r = engine.step(make_frame(1), [BOX])
    assert r.n_people == 0 and r.box == BOX and not r.accepted
    assert r.person_id is None and r.best_id is None and r.distances == {}


def test_largest_face_is_used(pca):
    engine = make_engine(pca)
    engine.set_galleries(make_galleries(make_frame(1)))
    small = (10, 10, 50, 50)
    r = engine.step(make_frame(1), [small, BOX])
    assert r.box == BOX and r.others == [small] and r.n_faces == 2


def test_concurrent_set_galleries_and_step_do_not_fail(pca):
    """No failure observed with a lock; this cannot prove the absence of races."""
    g = make_galleries(make_frame(1))
    set1, set2 = {"ua": g["ua"]}, {"ub": g["ub"]}
    engine = make_engine(pca)
    engine.set_galleries(set1)
    frame = make_frame(2)
    errors: list[Exception] = []
    seen: list[frozenset[str]] = []

    def writer():
        try:
            for i in range(20):
                engine.set_galleries(set2 if i % 2 == 0 else set1)
        except Exception as exc:
            errors.append(exc)

    def reader():
        try:
            for _ in range(20):
                seen.append(frozenset(engine.step(frame, [BOX]).distances))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert set(seen) <= {frozenset({"ua"}), frozenset({"ub"})}


def test_probe_vector_matches_manual_pipeline():
    frame = make_frame(1)
    v = probe_vector(frame, BOX, 0.10)
    x0, y0, x1, y1 = crop_box_with_margin(frame.shape, BOX, 0.10)
    np.testing.assert_array_equal(v, preprocess_face_bgr(frame[y0:y1, x0:x1]))
    assert v.shape == (FEATURE_DIM,) and v.dtype == np.float32


def test_constructor_validation(pca):
    for kwargs in ({"n_components": 0}, {"window": 0}, {"threshold": float("nan")}):
        params = {"n_components": N_COMP, "measure": MEASURE, "threshold": 0.3, **kwargs}
        with pytest.raises(ValueError):
            MultiVerifier(pca, **params)
