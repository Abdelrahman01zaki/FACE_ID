import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionid.app import create_app
from visionid.features import PCA
from visionid.frames import MAX_FRAME_BYTES
from visionid.orl import CROP_MARGIN
from visionid.people import CONSENT_VERSION, FEATURE_DIM, list_people, load_gallery

BOX = (200, 150, 120, 120)
SMALL = (10, 10, 50, 50)
GOOD = {"display_name": "Ali Hassan", "consent": True, "consent_version": CONSENT_VERSION}
JPEG = {"content-type": "image/jpeg"}


class FakeDetector:
    """Returns scripted boxes, so no real face and no cascade are needed."""

    def __init__(self) -> None:
        self.faces: list[tuple[int, int, int, int]] = [BOX]

    def __call__(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        return list(self.faces)


def jpeg_bytes(seed: int = 1, h: int = 480, w: int = 640) -> bytes:
    small = np.random.default_rng(seed).integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC))
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def pca():
    """PCA fitted on random vectors. No real faces anywhere in these tests."""
    rng = np.random.default_rng(0)
    return PCA().fit(rng.random((60, FEATURE_DIM)).astype(np.float32))


@pytest.fixture()
def data_dir(tmp_path):
    return tmp_path / "people"


def make_client(pca, data_dir, detector, threshold=0.3176):
    deployment = {"measure": "mahcosine", "n_components": 10, "threshold": threshold}
    return TestClient(create_app(pca, detector, data_dir, deployment), base_url="http://localhost")


def new_person(client) -> str:
    return client.post("/api/people", json=GOOD).json()["id"]


def test_enroll_adds_one_crop_per_good_frame(pca, data_dir, monkeypatch):
    monkeypatch.setattr("visionid.app.ENROLL_TARGET", 3)
    client = make_client(pca, data_dir, FakeDetector())
    pid = new_person(client)
    url = f"/api/people/{pid}/frames"
    frame = jpeg_bytes()
    for expected in (1, 2, 3):
        r = client.post(url, content=frame, headers=JPEG)
        assert r.status_code == 200
        body = r.json()
        assert body["accepted"] is True and body["n_crops"] == expected
        assert body["target"] == 3 and body["box"] == list(BOX)
        assert body["complete"] is (expected == 3)
    assert load_gallery(data_dir, pid).shape == (3, FEATURE_DIM)
    assert client.app.state.engine.person_ids() == [pid]
    assert client.post(url, content=frame, headers=JPEG).status_code == 409


def test_enroll_rejects_frames_without_exactly_one_face(pca, data_dir):
    detector = FakeDetector()
    client = make_client(pca, data_dir, detector)
    pid = new_person(client)
    url = f"/api/people/{pid}/frames"
    detector.faces = []
    body = client.post(url, content=jpeg_bytes(), headers=JPEG).json()
    assert body["accepted"] is False and body["reason"] == "no_face"
    assert body["n_faces"] == 0 and body["box"] is None and body["n_crops"] == 0
    detector.faces = [BOX, SMALL]
    body = client.post(url, content=jpeg_bytes(), headers=JPEG).json()
    assert body["accepted"] is False and body["reason"] == "several_faces"
    assert body["n_faces"] == 2 and body["box"] is None
    assert load_gallery(data_dir, pid).shape[0] == 0
    assert list_people(data_dir)[0]["n_crops"] == 0


def test_enroll_request_errors(pca, data_dir):
    client = make_client(pca, data_dir, FakeDetector())
    pid = new_person(client)
    url = f"/api/people/{pid}/frames"
    frame = jpeg_bytes()
    for bad in ("u00000000", "p01", "not-an-id"):
        assert client.post(f"/api/people/{bad}/frames", content=frame, headers=JPEG).status_code == 404
    for ctype in ("application/json", "multipart/form-data; boundary=x", "text/plain"):
        assert client.post(url, content=frame, headers={"content-type": ctype}).status_code == 415
    assert client.post(url, content=frame).status_code == 415
    r = client.post(url, content=b"not a jpeg at all", headers=JPEG)
    assert r.status_code == 422 and r.json()["detail"].startswith("not_jpeg")
    r = client.post(url, content=b"\xff\xd8\xff" + bytes(MAX_FRAME_BYTES), headers=JPEG)
    assert r.status_code == 413

    def chunks():
        for _ in range(11):
            yield bytes(100_000)

    assert client.post(url, content=chunks(), headers=JPEG).status_code == 413
    assert load_gallery(data_dir, pid).shape[0] == 0


def test_live_without_people_or_face(pca, data_dir):
    detector = FakeDetector()
    client = make_client(pca, data_dir, detector)
    body = client.post("/api/live", content=jpeg_bytes(), headers=JPEG).json()
    assert body["state"] == "no_people" and body["n_people"] == 0
    assert body["box"] == list(BOX) and body["frame"] == {"width": 640, "height": 480}
    assert body["person_id"] is None and body["name"] is None and body["distance"] is None
    detector.faces = []
    body = client.post("/api/live", content=jpeg_bytes(), headers=JPEG).json()
    assert body["state"] == "no_face" and body["box"] is None and body["n_faces"] == 0


def test_live_matches_the_enrolled_person_and_threshold_decides(pca, data_dir):
    client = make_client(pca, data_dir, FakeDetector())
    pid = new_person(client)
    frame = jpeg_bytes(seed=5)
    for _ in range(2):
        assert client.post(f"/api/people/{pid}/frames", content=frame, headers=JPEG).status_code == 200
    body = client.post("/api/live", content=frame, headers=JPEG).json()
    assert body["state"] == "match" and body["person_id"] == pid and body["name"] == "Ali Hassan"
    assert body["distance"] is not None and body["distance"] < 1e-3
    assert body["threshold"] == 0.3176 and body["n_people"] == 1

    strict = make_client(pca, data_dir, FakeDetector(), threshold=-1.0)
    body = strict.post("/api/live", content=frame, headers=JPEG).json()
    assert body["state"] == "unknown" and body["person_id"] is None and body["name"] is None
    assert body["distance"] is not None


def test_live_uses_the_largest_face(pca, data_dir):
    detector = FakeDetector()
    detector.faces = [SMALL, BOX]
    client = make_client(pca, data_dir, detector)
    body = client.post("/api/live", content=jpeg_bytes(), headers=JPEG).json()
    assert body["box"] == list(BOX) and body["others"] == [list(SMALL)] and body["n_faces"] == 2


def test_deleted_person_disappears_from_live(pca, data_dir):
    client = make_client(pca, data_dir, FakeDetector())
    pid = new_person(client)
    frame = jpeg_bytes()
    client.post(f"/api/people/{pid}/frames", content=frame, headers=JPEG)
    assert client.post("/api/live", content=frame, headers=JPEG).json()["n_people"] == 1
    assert client.delete(f"/api/people/{pid}").status_code == 200
    body = client.post("/api/live", content=frame, headers=JPEG).json()
    assert body["state"] == "no_people" and body["n_people"] == 0
    assert not (data_dir / pid).exists()


def test_frame_endpoints_share_the_guards(pca, data_dir):
    client = make_client(pca, data_dir, FakeDetector())
    pid = new_person(client)
    frame = jpeg_bytes()
    evil = {**JPEG, "host": "localhost:8000", "origin": "http://evil.example"}
    assert client.post("/api/live", content=frame, headers=evil).status_code == 403
    assert client.post(f"/api/people/{pid}/frames", content=frame, headers=evil).status_code == 403
    assert client.post("/api/live", content=frame, headers={**JPEG, "host": "evil.example"}).status_code == 400
    assert client.post("/api/live", content=frame, headers={"content-type": "application/json"}).status_code == 415
    assert client.post("/api/live", content=b"x", headers=JPEG).status_code == 422
    assert list_people(data_dir)[0]["n_crops"] == 0


def test_engine_margin_is_the_frozen_crop_margin(pca, data_dir):
    client = make_client(pca, data_dir, FakeDetector())
    assert client.app.state.engine.margin == CROP_MARGIN == 0.10
