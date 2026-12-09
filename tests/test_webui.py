import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionid.app import create_app
from visionid.features import PCA
from visionid.people import FEATURE_DIM
from visionid.webui import PAGES, SECURITY_HEADERS

DEPLOY = {"measure": "mahcosine", "n_components": 10, "threshold": 0.3176}


@pytest.fixture(scope="module")
def pca():
    """PCA fitted on random vectors. No real faces anywhere in these tests."""
    rng = np.random.default_rng(0)
    return PCA().fit(rng.random((60, FEATURE_DIM)).astype(np.float32))


@pytest.fixture()
def static_dir(tmp_path):
    d = tmp_path / "static"
    d.mkdir()
    (d / "index.html").write_text("<!doctype html><title>t</title>", encoding="utf-8")
    (d / "app.js").write_text("// js", encoding="utf-8")
    (d / "style.css").write_text("/* css */", encoding="utf-8")
    (d / "secret.txt").write_text("do not serve", encoding="utf-8")
    return d


def make_client(pca, tmp_path, static_dir=None):
    app = create_app(pca, lambda gray: [], tmp_path / "people", DEPLOY, static_dir=static_dir)
    return TestClient(app, base_url="http://localhost")


def test_pages_are_served_with_the_right_types(pca, tmp_path, static_dir):
    client = make_client(pca, tmp_path, static_dir)
    expected = {"/": "text/html", "/static/app.js": "text/javascript", "/static/style.css": "text/css"}
    assert set(PAGES) == set(expected)
    for url, ctype in expected.items():
        r = client.get(url)
        assert r.status_code == 200, url
        assert r.headers["content-type"].startswith(ctype), url
    assert "<title>t</title>" in client.get("/").text


def test_security_headers_on_every_kind_of_response(pca, tmp_path, static_dir):
    client = make_client(pca, tmp_path, static_dir)
    responses = [
        client.get("/"),
        client.get("/api/status"),
        client.get("/nope"),
        client.get("/api/status", headers={"host": "evil.example"}),
        client.post(
            "/api/people",
            json={},
            headers={"host": "localhost:8000", "origin": "http://evil.example"},
        ),
    ]
    assert [r.status_code for r in responses] == [200, 200, 404, 400, 403]
    for r in responses:
        for name, value in SECURITY_HEADERS.items():
            assert r.headers[name] == value, (name, r.status_code)


def test_csp_and_permissions_policy_are_strict():
    csp = SECURITY_HEADERS["Content-Security-Policy"]
    for needed in ("default-src 'none'", "script-src 'self'", "connect-src 'self'", "frame-ancestors 'none'"):
        assert needed in csp
    for banned in ("unsafe-inline", "unsafe-eval", "*", "http:", "https:"):
        assert banned not in csp
    policy = SECURITY_HEADERS["Permissions-Policy"]
    assert "camera=(self)" in policy and "microphone=()" in policy and "geolocation=()" in policy


def test_only_listed_files_are_served(pca, tmp_path, static_dir):
    client = make_client(pca, tmp_path, static_dir)
    for url in (
        "/static/secret.txt",
        "/static/",
        "/static/%2e%2e/index.html",
        "/static/..%2fsecret.txt",
        "/index.html",
        "/app.js",
    ):
        assert client.get(url).status_code == 404, url


def test_missing_static_file_stops_the_start(pca, tmp_path, static_dir):
    (static_dir / "app.js").unlink()
    with pytest.raises(FileNotFoundError):
        make_client(pca, tmp_path, static_dir)


def test_no_static_dir_means_no_pages_but_headers_stay(pca, tmp_path):
    client = make_client(pca, tmp_path)
    assert client.get("/").status_code == 404
    r = client.get("/api/status")
    assert r.status_code == 200
    assert r.headers["Content-Security-Policy"] == SECURITY_HEADERS["Content-Security-Policy"]


def test_favicon_is_empty(pca, tmp_path, static_dir):
    r = make_client(pca, tmp_path, static_dir).get("/favicon.ico")
    assert r.status_code == 204 and r.content == b""
