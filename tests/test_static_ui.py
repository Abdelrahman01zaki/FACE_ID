import re
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from visionid.app import create_app
from visionid.features import PCA
from visionid.people import FEATURE_DIM
from visionid.webui import PAGES

STATIC = Path(__file__).resolve().parents[1] / "src" / "visionid" / "static"
FORBIDDEN = (
    "innerHTML",
    "outerHTML",
    "insertAdjacentHTML",
    "document.write",
    "eval(",
    "new Function",
    "localStorage",
    "sessionStorage",
    "http://",
    "https://",
    "@import",
    "url(",
)


def read(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def test_real_pages_exist_and_are_served(tmp_path):
    rng = np.random.default_rng(0)
    pca = PCA().fit(rng.random((60, FEATURE_DIM)).astype(np.float32))
    deploy = {"measure": "mahcosine", "n_components": 10, "threshold": 0.3176}
    app = create_app(pca, lambda gray: [], tmp_path / "people", deploy, static_dir=STATIC)
    client = TestClient(app, base_url="http://localhost")
    for url, (filename, _) in PAGES.items():
        assert (STATIC / filename).is_file(), filename
        r = client.get(url)
        assert r.status_code == 200 and r.content == (STATIC / filename).read_bytes(), url
    assert "VisionID" in client.get("/").text


def test_no_dangerous_or_external_constructs():
    for name in ("index.html", "app.js", "style.css"):
        text = read(name)
        for bad in FORBIDDEN:
            assert bad not in text, (name, bad)


def test_html_has_no_inline_code_and_only_local_links():
    html = read("index.html")
    assert re.search(r"<script(?![^>]*\bsrc=)", html) is None
    assert re.search(r"\sstyle\s*=", html) is None
    assert re.search(r"\son[a-z]+\s*=", html) is None
    assert "<form" not in html
    values = re.findall(r'\b(?:src|href)="([^"]*)"', html)
    assert values, "no links found; the regex or the page changed"
    for value in values:
        assert value.startswith(("/static/", "#")), value


def test_every_element_id_used_by_the_script_exists():
    html_ids = set(re.findall(r'\bid="([^"]+)"', read("index.html")))
    used = set(re.findall(r'\$\("([^"]+)"\)', read("app.js")))
    assert used, "no ids found; the regex or the script changed"
    assert used <= html_ids, sorted(used - html_ids)
    for view in ("live", "enroll", "people", "security-lab", "threshold-analysis"):
        assert f"view-{view}" in html_ids


def test_views_and_navigation_agree():
    match = re.search(r"const VIEWS = \[([^\]]*)\]", read("app.js"))
    assert match
    names = re.findall(r'"([a-z-]+)"', match.group(1))
    assert names == ["live", "enroll", "people", "security-lab", "threshold-analysis"]
    html = read("index.html")
    assert re.findall(r'data-view="([a-z-]+)"', html) == names
    assert re.findall(r'href="#([a-z-]+)"', html) == names


def test_navigation_sequence_includes_all_security_lab_transitions():
    js = read("app.js")
    html = read("index.html")
    for view in ("live", "enroll", "people", "security-lab"):
        assert f'data-view="{view}"' in html
        assert f'href="#{view}"' in html
    assert 'else if (view === "security-lab")' in js
    assert 'if (view === "people")' in js


def test_security_lab_view_is_static_and_read_only():
    html = read("index.html")
    js = read("app.js")
    assert 'id="view-security-lab"' in html
    assert 'data-view="security-lab"' in html
    assert 'href="#security-lab"' in html
    assert 'security-lab/status' in js
    assert "Present in source" in js
    assert "Disabled at runtime" in js
    assert "Not tracked by this page" in js
    assert "Not checked by this page" in js
    assert "Not verified" in js
    assert "Experiment not run" not in js
    assert "infrastructure_ready" not in js


def test_threshold_analysis_view_is_read_only_and_uses_safe_rendering():
    html = read("index.html")
    js = read("app.js")
    assert 'id="view-threshold-analysis"' in html
    assert 'data-view="threshold-analysis"' in html
    assert 'href="#threshold-analysis"' in html
    assert 'id="threshold-analysis-content"' in html
    assert 'verification-threshold-analysis' in js
    assert 'textContent = value' in js
    assert "No evaluation record loaded" in js
    assert "Validation-selected threshold" in js
    assert "Not computed (no test evaluation record loaded)" in js
    assert "ROC / DET" in js


def test_evaluation_status_rendering_fails_closed():
    js = read("app.js")
    assert 'const EVALUATION_STATUS_LABELS = new Map([' in js
    assert '["available", "Available"]' in js
    assert '["no_evaluation_record_loaded", "No evaluation record loaded"]' in js
    assert 'if (typeof status !== "string")' in js
    assert 'return EVALUATION_STATUS_LABELS.get(status) || "Unknown";' in js
    assert '["Evaluation status", evaluationStatusLabel(data.status)]' in js
    assert 'data.status === "no_evaluation_record_loaded" ? "No evaluation record loaded" : "Available"' not in js


def test_script_stops_camera_tracks_and_checks_jpeg():
    js = read("app.js")
    assert js.lstrip().startswith('"use strict";')
    for needed in ("track.stop()", '"image/jpeg"', "pagehide", "hashchange", "textContent"):
        assert needed in js, needed
