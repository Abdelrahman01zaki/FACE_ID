import re
from pathlib import Path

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


def _theme_variables(css: str, dark: bool) -> dict[str, str]:
    if dark:
        match = re.search(r"@media \(prefers-color-scheme: dark\)\s*\{\s*:root\s*\{([^}]*)\}", css)
    else:
        match = re.search(r":root\s*\{([^}]*)\}", css)
    assert match
    return dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})", match.group(1)))


def _contrast_ratio(first: str, second: str) -> float:
    def luminance(color: str) -> float:
        channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
        linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_real_pages_exist_and_are_served(tmp_path):
    import numpy as np
    from fastapi.testclient import TestClient

    from visionid.app import create_app
    from visionid.features import PCA
    from visionid.people import FEATURE_DIM
    from visionid.webui import PAGES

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


def test_status_failure_keeps_navigation_available_and_enrollment_gated():
    html = read("index.html")
    js = read("app.js")
    assert 'id="banner-note" role="status" aria-live="polite"' in html
    assert 'id="status-retry" type="button" hidden' in html
    assert 'id="enroll-start" type="button" class="primary" disabled' in html
    assert 'id="consent-check" aria-describedby="consent-text" disabled' in html
    assert 'id="enroll-name" maxlength="40" autocomplete="off" disabled' in html

    init = js.split("  function init() {", 1)[1].split("\n  }\n\n  init();", 1)[0]
    assert init.index("bindEvents();") < init.index("show(currentView());")
    assert init.index("show(currentView());") < init.index("refreshStatus();")
    assert "if (listenersBound)" in js
    assert "function enrollIdle()" in js and "if (!status)" in js
    assert 'if (!status) {\n      setMessage("enroll-status", ENROLL_UNAVAILABLE_MESSAGE' in js


def test_manual_status_retry_is_single_flight_and_get_only():
    js = read("app.js")
    retry = js.split("  function refreshStatus() {", 1)[1].split("\n  function init()", 1)[0]
    assert "if (statusRequest)" in retry
    assert 'getJson("/api/status", controller.signal)' in retry
    assert "sendJson(" not in retry and "postJpeg(" not in retry
    assert 'bannerNote.textContent =' in retry
    assert '$("consent-text").textContent = status.consent_text' in retry
    assert 'retryButton.hidden = true' in retry
    assert 'retryButton.hidden = false' in retry
    assert "retryButton.disabled" not in retry
    assert 'nav a[aria-current="page"]' in retry
    assert "bannerNote.focus()" not in retry
    assert "Number.isInteger(data.enroll_target)" in js
    assert "Number.isFinite(data.threshold)" in js


def test_navigation_wraps_at_narrow_widths_without_changing_views():
    css = read("style.css")
    html = read("index.html")
    assert re.search(r"nav\s*\{[^}]*flex-wrap:\s*wrap", css)
    assert re.search(r"@media\s*\(max-width:\s*600px\)[\s\S]*?\.top\s*\{[^}]*flex-direction:\s*column", css)
    assert re.search(r"@media\s*\(max-width:\s*600px\)[\s\S]*?nav\s*\{[^}]*width:\s*100%", css)
    assert re.findall(r'data-view="([a-z-]+)"', html) == [
        "live", "enroll", "people", "security-lab", "threshold-analysis"
    ]


def test_theme_text_and_control_contrast_tokens_meet_aa_targets():
    css = read("style.css")
    for dark in (False, True):
        variables = _theme_variables(css, dark)
        for foreground in ("fg", "muted", "ok", "bad", "warn"):
            for background in ("bg", "card"):
                assert _contrast_ratio(variables[foreground], variables[background]) >= 4.5, (dark, foreground, background)
        assert _contrast_ratio(variables["accent-fg"], variables["accent"]) >= 4.5, dark
        for background in ("bg", "card"):
            assert _contrast_ratio(variables["line"], variables[background]) >= 3, (dark, background)
            assert _contrast_ratio(variables["accent"], variables[background]) >= 3, (dark, background)


def test_controls_and_async_content_have_accessible_names_and_statuses():
    html = read("index.html")
    js = read("app.js")
    assert '<nav aria-label="Pages">' in html
    assert 'id="enroll-name"' in html and '<label class="field">Display name' in html
    assert 'id="consent-check" aria-describedby="consent-text"' in html
    assert 'id="enroll-progress"' in html and 'aria-label="Enrollment progress"' in html
    assert 'id="enroll-status" class="result info" aria-live="off"' in html
    assert 'id="enroll-announcement" class="visually-hidden" role="status" aria-live="polite"' in html
    assert 'id="live-result" class="result info" aria-live="off"' in html
    assert 'id="live-announcement" class="visually-hidden" role="status" aria-live="polite"' in html
    assert 'id="people-loading" class="detail" role="status"' in html
    assert 'id="security-lab-loading" class="detail" role="status"' in html
    assert 'id="threshold-analysis-loading" class="detail" role="status"' in html
    assert 'id="people-error" class="result bad" role="alert"' in html
    assert 'id="banner-note" role="status" aria-live="polite"' in html
    assert 'error.setAttribute("role", "alert")' in js
    assert 'button.setAttribute("aria-label", `Delete ${person.display_name}`)' in js
    assert 'if (element.textContent !== text)' in js


def test_removed_or_busy_controls_keep_keyboard_focus_logical():
    js = read("app.js")
    assert '$("live-toggle").setAttribute("aria-disabled", "true")' in js
    assert 'if (startedFromButton) {\n      $("enroll-stop").focus();' in js
    assert 'if (generation === enrollmentGeneration)' in js
    assert 'if (restoreFocus) {\n          startButton.focus();' in js
    assert 'focusTarget.focus();' in js
    assert 'if (document.activeElement === retryButton)' in js
    html = read("index.html")
    assert 'h2[tabindex="-1"]:focus-visible' in read("style.css")
    assert '<h2 tabindex="-1">People</h2>' in html
    assert '|| $("view-people").querySelector("h2")' in js
    assert 'const restoreNavigationFocus = focusedView && focusedView.id !== "view-" + view;' in js
    assert 'nav a[aria-current="page"]' in js
    assert 'const generation = ++enrollmentGeneration;' in js
    assert 'if (generation === enrollmentGeneration)' in js
    assert 'window.addEventListener("pagehide", handlePageHide)' in js
    assert 'window.addEventListener("pageshow", handlePageShow)' in js


def test_live_and_enrollment_progress_announcements_are_limited():
    html = read("index.html")
    js = read("app.js")
    assert 'id="live-result" class="result info" aria-live="off"' in html
    assert 'id="live-announcement" class="visually-hidden" role="status" aria-live="polite"' in html
    assert "const LIVE_ANNOUNCEMENT_DELAY_MS = 800;" in js
    assert "const LIVE_ANNOUNCEMENT_MIN_INTERVAL_MS = 2500;" in js
    assert "const ENROLL_ANNOUNCEMENT_MIN_INTERVAL_MS = 2500;" in js
    assert "lastAnnouncementAt" in js
    assert "timerGeneration" in js
    assert "const FRAME_INTERVAL_MS = 200;" in js
    assert 'id="enroll-status" class="result info" aria-live="off"' in html
    assert 'id="enroll-announcement" class="visually-hidden" role="status" aria-live="polite"' in html
    assert 'bar.value = result.n_crops;' in js
    assert "result.n_crops % ENROLL_ANNOUNCEMENT_INTERVAL === 0" in js
    assert 'announceEnrollment("Enrollment started. Opening the camera.", true)' in js
    assert 'announceEnrollment("Enrollment stopped.", true)' in js
    assert "function cancelEnrollmentFeedback(forgetLast = false)" in js
    assert "ENROLL_FEEDBACK_ANNOUNCEMENT_DELAY_MS" in js
    assert 'cancelEnrollmentFeedback(true);' in js
