import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionid.app import ALLOWED_HOSTS, create_app
from visionid.features import PCA
from visionid.people import (
    CONSENT_VERSION,
    FEATURE_DIM,
    add_crops,
    create_person,
    list_people,
)
from visionid.security_lab import LabConfig, security_lab_overview
from visionid.threshold_analysis import verification_threshold_overview

DEPLOY = {"measure": "mahcosine", "n_components": 10, "threshold": 0.3176}
GOOD = {"display_name": "Ali Hassan", "consent": True, "consent_version": CONSENT_VERSION}


@pytest.fixture(scope="module")
def pca():
    """PCA fitted on random vectors. No real faces anywhere in these tests."""
    rng = np.random.default_rng(0)
    return PCA().fit(rng.random((60, FEATURE_DIM)).astype(np.float32))


def make_client(pca, data_dir):
    app = create_app(pca, lambda gray: [], data_dir, DEPLOY)
    return TestClient(app, base_url="http://localhost")


@pytest.fixture()
def data_dir(tmp_path):
    return tmp_path / "people"


@pytest.fixture()
def client(pca, data_dir):
    return make_client(pca, data_dir)


def crops(n, seed=0):
    return np.random.default_rng(seed).random((n, FEATURE_DIM)).astype(np.float32)


def test_security_lab_status_is_read_only_and_safe(client):
    r = client.get("/api/security-lab/status")
    assert r.status_code == 200
    body = r.json()
    assert body["protocol"]["protocol_id"] == "visionid-security-lab"
    assert body["protocol"]["protocol_revision"] == "v1.2-amendment-2a"
    assert body["hill_climbing_attack"] == {"implementation_status": "present_in_source"}
    assert body["quantization_defense"] == {
        "implementation_status": "present_in_source",
        "runtime_status": "disabled",
        "raw_decision_unchanged": True,
    }
    assert "effective_step" not in body["quantization_defense"]
    assert body["experiment"]["configuration_status"] == "declared_in_source"
    assert body["experiment"]["execution_status"] == "not_tracked"
    assert body["experiment"]["max_queries"] == 5000
    assert body["experiment"]["subject_split"] == "Defined by the approved protocol; not displayed by this overview"
    assert body["artifacts"] == {"availability": "not_checked", "integrity": "not_verified"}
    assert body["historical_results"] == {"status": "not_verified"}
    assert "executed" not in body["experiment"]
    assert "status" not in body["experiment"]
    serialized = repr(body)
    for forbidden in ("data/", "models/", ".tmp_security_lab", "gallery", "embedding", "person_id", "name"):
        assert forbidden not in serialized

    post = client.post("/api/security-lab/status")
    assert post.status_code == 405


def test_security_lab_status_reports_effective_quantization_config(pca, data_dir):
    app = create_app(
        pca,
        lambda gray: [],
        data_dir,
        {**DEPLOY, "quantize_step": 0.1},
        lab_config=LabConfig.quantized(0.05),
    )
    client = TestClient(app, base_url="http://localhost")

    response = client.get("/api/security-lab/status")

    assert response.status_code == 200
    assert response.json()["quantization_defense"] == {
        "implementation_status": "present_in_source",
        "runtime_status": "enabled",
        "raw_decision_unchanged": True,
        "effective_step": 0.05,
    }
    assert app.state.engine.threshold == DEPLOY["threshold"]


def test_security_lab_overview_does_not_inspect_filesystem(monkeypatch):
    from pathlib import Path

    def forbidden(*args, **kwargs):
        pytest.fail("status overview must not inspect the filesystem")

    for name in ("exists", "is_file", "read_text", "iterdir"):
        monkeypatch.setattr(Path, name, forbidden)

    body = security_lab_overview(LabConfig.disabled())

    assert body["experiment"]["execution_status"] == "not_tracked"
    assert body["artifacts"] == {"availability": "not_checked", "integrity": "not_verified"}


def test_verification_threshold_analysis_is_read_only_and_honest(client, data_dir):
    engine = client.app.state.engine
    before = (engine.measure, engine.threshold, list_people(data_dir))

    response = client.get("/api/verification-threshold-analysis")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "no_evaluation_record_loaded"
    assert body["dataset"] == {"status": "unavailable", "label": None}
    assert body["distance_measure"] == {"status": "available", "value": "mahcosine"}
    assert body["selected_threshold"] == {
        "status": "unavailable",
        "value": None,
        "source_split": "not recorded",
        "selection_method": "not recorded",
    }
    assert body["active_deployment_threshold"] == {
        "status": "available",
        "value": 0.3176,
        "source": "active deployment configuration",
        "source_split": "not recorded",
        "selection_method": "not recorded",
        "provenance_status": "unavailable",
    }
    for key, split in (("validation", "validation"), ("test", "test")):
        metrics = body[key]
        assert metrics["split"] == split
        assert metrics["status"] == "unavailable"
        assert metrics["far"] is None and metrics["frr"] is None
        assert metrics["genuine_count"] is None and metrics["impostor_count"] is None
    assert body["test"]["calculation_status"] == "not_computed_by_this_read_only_endpoint"
    assert body["score_distribution"] == {
        "status": "unavailable",
        "genuine": None,
        "impostor": None,
    }
    assert body["roc_det"] == {"status": "not_computed", "roc": None, "det": None}
    serialized = repr(body)
    for private_field in ("person_id", "display_name", "embedding", "gallery_path"):
        assert private_field not in serialized
    assert client.post("/api/verification-threshold-analysis").status_code == 405
    assert (engine.measure, engine.threshold, list_people(data_dir)) == before


def test_threshold_analysis_does_not_select_or_evaluate_a_threshold(client, monkeypatch):
    import visionid.openset as openset
    import visionid.verify as verify

    def forbidden(*args, **kwargs):
        pytest.fail("read-only analysis endpoint must not calibrate or evaluate probes")

    monkeypatch.setattr(openset, "choose_threshold", forbidden)
    monkeypatch.setattr(verify, "select_config", forbidden)
    monkeypatch.setattr(verify, "evaluate", forbidden)

    response = client.get("/api/verification-threshold-analysis")

    assert response.status_code == 200
    assert response.json()["active_deployment_threshold"]["value"] == 0.3176


def test_threshold_analysis_rejects_invalid_or_incomplete_deployment_settings():
    invalid = [
        (None, 0.2),
        ("unknown", 0.2),
        ("euclidean", None),
        ("euclidean", True),
        ("euclidean", float("nan")),
        ("euclidean", float("inf")),
    ]
    for measure, threshold in invalid:
        with pytest.raises(ValueError):
            verification_threshold_overview(measure, threshold)


def test_status_and_closed_docs(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    body = r.json()
    assert body["threshold"] == 0.3176 and body["measure"] == "mahcosine"
    assert "ONE person" in body["calibration_note"]
    assert body["consent_version"] == CONSENT_VERSION and body["consent_text"]
    assert body["n_people"] == 0 and body["enroll_target"] == 40
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_create_and_list_person(client, data_dir):
    r = client.post("/api/people", json={**GOOD, "display_name": "  Ali   Hassan "})
    assert r.status_code == 201
    pid = r.json()["id"]
    assert r.json()["display_name"] == "Ali Hassan"
    rows = client.get("/api/people").json()["people"]
    assert [row["id"] for row in rows] == [pid]
    assert set(rows[0]) == {"id", "display_name", "n_crops", "created_utc"}
    assert client.get("/api/status").json()["n_people"] == 1
    assert (data_dir / pid / "meta.json").exists()


def test_consent_is_required_and_exact(client, data_dir):
    bad_bodies = [
        {**GOOD, "consent": False},
        {**GOOD, "consent": "yes"},
        {**GOOD, "consent": 1},
        {"display_name": "Ali", "consent_version": CONSENT_VERSION},
        {**GOOD, "consent_version": "an-old-text"},
    ]
    for bad in bad_bodies:
        r = client.post("/api/people", json=bad)
        assert r.status_code in (400, 422), bad
    assert list_people(data_dir) == []


def test_display_name_is_validated(client, data_dir):
    for bad in ("", "   ", "x" * 41, "a\u202eb", "a\u200bb", 5, None):
        r = client.post("/api/people", json={**GOOD, "display_name": bad})
        assert r.status_code == 422, bad
    assert list_people(data_dir) == []


def test_delete_removes_files_and_updates_engine(pca, data_dir):
    a = create_person(data_dir, "Ali", consent=True)
    b = create_person(data_dir, "Mona", consent=True)
    add_crops(data_dir, a, crops(3))
    add_crops(data_dir, b, crops(2, seed=1))
    client = make_client(pca, data_dir)
    engine = client.app.state.engine
    assert engine.person_ids() == sorted([a, b])
    assert client.delete(f"/api/people/{a}").status_code == 200
    assert not (data_dir / a).exists() and (data_dir / b).exists()
    assert engine.person_ids() == [b]
    assert client.delete(f"/api/people/{a}").status_code == 404


def test_bad_person_ids_are_404(client, data_dir):
    create_person(data_dir, "Ali", consent=True)
    for bad in ("not-an-id", "u0000000g", "p01", "U0000000A", "u123"):
        assert client.delete(f"/api/people/{bad}").status_code == 404, bad
    assert len(list_people(data_dir)) == 1


def test_host_header_allowlist(client):
    assert ALLOWED_HOSTS == ["localhost", "127.0.0.1"]
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/api/status", headers={"host": "localhost:8000"}).status_code == 200
    assert client.get("/api/status", headers={"host": "127.0.0.1:8000"}).status_code == 200


def test_cross_origin_writes_are_refused(client, data_dir):
    host = {"host": "localhost:8000"}
    for origin in ("http://evil.example", "http://localhost:9999", "null"):
        r = client.post("/api/people", json=GOOD, headers={**host, "origin": origin})
        assert r.status_code == 403, origin
    assert list_people(data_dir) == []
    ok = client.post(
        "/api/people", json=GOOD, headers={**host, "origin": "http://localhost:8000"}
    )
    assert ok.status_code == 201
    pid = ok.json()["id"]
    bad_delete = client.delete(
        f"/api/people/{pid}", headers={**host, "origin": "http://evil.example"}
    )
    assert bad_delete.status_code == 403
    assert len(list_people(data_dir)) == 1
    assert client.get("/api/people", headers={"origin": "http://evil.example"}).status_code == 200
