import json

import numpy as np
import pytest

from visionid.live import LiveVerifier, MedianSmoother, largest_box, load_deployment
from visionid.preprocessing import preprocess_face_bgr
from visionid.verify import fit_pca

BOX = (60, 40, 100, 100)


def _face(rng, noise):
    base = np.random.default_rng(7).integers(0, 256, (120, 120))
    return np.clip(base + rng.normal(0, noise, base.shape), 0, 255).astype(np.uint8)


def _frame(face_img, box=BOX):
    frame = np.full((240, 320), 128, dtype=np.uint8)
    x, y, w, h = box
    frame[y - 10 : y + h + 10, x - 10 : x + w + 10] = face_img
    return frame


def _verifier(threshold, window=3):
    rng = np.random.default_rng(0)
    orl_train = rng.random((30, 4096)).astype(np.float32)
    gallery = np.stack([preprocess_face_bgr(_face(rng, 5)[10:110, 10:110]) for _ in range(6)])
    pca = fit_pca("A", orl_train, gallery)
    return LiveVerifier(pca, 10, gallery, "mahcosine", threshold, "p01", window=window)


def test_largest_box_picks_biggest_area_and_handles_empty():
    assert largest_box(()) is None
    assert largest_box(np.empty((0, 4), dtype=int)) is None
    faces = np.array([[0, 0, 50, 50], [10, 10, 90, 90], [5, 5, 60, 60]])
    assert largest_box(faces) == (10, 10, 90, 90)
    assert largest_box([(0, 0, 40, 40), (9, 9, 40, 40)]) == (0, 0, 40, 40)  # tie -> first


def test_median_smoother_window_and_reset():
    s = MedianSmoother(window=3)
    assert s.update(1.0) == 1.0
    assert s.update(9.0) == 5.0
    assert s.update(2.0) == 2.0
    assert s.update(3.0) == 3.0  # 1.0 dropped: median of 9, 2, 3
    s.reset()
    assert len(s) == 0
    with pytest.raises(ValueError):
        MedianSmoother(window=0)


def test_load_deployment_checks_keys(tmp_path):
    good = {"pid": "p01", "measure": "mahcosine", "candidate": "A", "n_components": 10, "threshold": 0.3}
    p = tmp_path / "d.json"
    p.write_text(json.dumps(good), encoding="utf-8")
    assert load_deployment(p)["threshold"] == 0.3
    p.write_text(json.dumps({"pid": "p01"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_deployment(p)


def test_no_face_resets_buffer():
    v = _verifier(threshold=10.0)
    frame = _frame(_face(np.random.default_rng(1), 5))
    v.step(frame, [BOX])
    assert len(v.smoother) == 1
    r = v.step(frame, ())
    assert r.label == "No face" and r.box is None and len(v.smoother) == 0


def test_accept_and_reject_follow_threshold():
    frame = _frame(_face(np.random.default_rng(2), 5))
    d = _verifier(threshold=10.0).score(frame, BOX)
    assert _verifier(threshold=d).step(frame, [BOX]).label == "p01"  # d <= threshold accepts
    assert _verifier(threshold=d * 0.5).step(frame, [BOX]).label == "Unknown"


def test_step_scores_only_the_largest_face():
    rng = np.random.default_rng(3)
    frame = _frame(_face(rng, 5))
    small = (250, 180, 40, 40)
    frame[small[1] : small[1] + 40, small[0] : small[0] + 40] = rng.integers(0, 256, (40, 40))
    v = _verifier(threshold=10.0)
    r = v.step(frame, np.array([small, BOX]))
    assert r.box == BOX and r.others == [small] and r.n_faces == 2
    assert r.distance == pytest.approx(_verifier(threshold=10.0).score(frame, BOX))
