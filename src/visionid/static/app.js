"use strict";

(() => {
  const FRAME_INTERVAL_MS = 200; // live: about one frame per 200 ms (design value, not tuned)
  const ENROLL_PAUSE_MS = 300; // enrol: pause after a saved crop so the crops differ (GUESS)
  const RETRY_PAUSE_MS = 250;
  const ERROR_PAUSE_MS = 1000;
  const JPEG_QUALITY = 0.8; // GUESS: not tuned; its effect on the distances is not measured
  const VIEWS = ["live", "enroll", "people", "security-lab", "threshold-analysis"];
  const BOX_COLOURS = { match: "#2ecc71", unknown: "#ff5252", no_people: "#ffd54f" };
  const CAMERA_ERRORS = new Map([
    ["NotAllowedError", "The camera was refused. Allow it in the browser address bar and try again."],
    ["NotFoundError", "No camera was found."],
    ["NotReadableError", "The camera is busy. Close other programs that use it."],
  ]);

  const $ = (id) => document.getElementById(id);
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  class Cancelled extends Error {}

  let status = null; // /api/status
  let camera = null; // { stream, video } while a camera is open
  let session = 0; // changes whenever a camera session starts or stops; old loops see it and exit
  const grabCanvas = document.createElement("canvas");

  // ---- network ----------------------------------------------------------------------------

  async function readJson(response) {
    let data = null;
    try {
      data = await response.json();
    } catch (err) {
      data = null;
    }
    if (!response.ok) {
      const detail = data && typeof data.detail === "string" ? data.detail : `${response.status} ${response.statusText}`;
      const error = new Error(detail);
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function getJson(url) {
    return fetch(url, { cache: "no-store" }).then(readJson);
  }

  function sendJson(url, method, payload) {
    const options = { method, cache: "no-store" };
    if (payload !== undefined) {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(payload);
    }
    return fetch(url, options).then(readJson);
  }

  function postJpeg(url, blob) {
    return fetch(url, {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "image/jpeg" },
      body: blob,
    }).then(readJson);
  }

  // ---- camera -----------------------------------------------------------------------------

  function stopCamera() {
    session += 1;
    if (camera) {
      for (const track of camera.stream.getTracks()) {
        track.stop();
      }
      camera.video.srcObject = null;
      camera = null;
    }
  }

  function beginSession() {
    stopCamera();
    return session;
  }

  async function openCamera(video, token) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("The camera API is not available here. Open the address printed by run_app.py in a normal browser window.");
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    if (token !== session) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
      throw new Cancelled("cancelled");
    }
    camera = { stream, video };
    video.srcObject = stream;
    await video.play();
    if (!video.videoWidth) {
      await new Promise((resolve) => video.addEventListener("loadedmetadata", resolve, { once: true }));
    }
    if (token !== session) {
      throw new Cancelled("cancelled");
    }
  }

  async function grabJpeg(video) {
    grabCanvas.width = video.videoWidth;
    grabCanvas.height = video.videoHeight;
    grabCanvas.getContext("2d").drawImage(video, 0, 0, grabCanvas.width, grabCanvas.height);
    const blob = await new Promise((resolve) => grabCanvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
    if (!blob || blob.type !== "image/jpeg") {
      throw new Error("This browser could not encode a JPEG frame.");
    }
    return blob;
  }

  function describeError(err) {
    if (err && CAMERA_ERRORS.has(err.name)) {
      return CAMERA_ERRORS.get(err.name);
    }
    return err && err.message ? err.message : String(err);
  }

  function setMessage(id, text, kind) {
    const element = $(id);
    element.textContent = text;
    element.className = "result " + kind;
  }

  // ---- live -------------------------------------------------------------------------------

  function liveIdle(message) {
    $("live-toggle").textContent = "Start camera";
    $("live-toggle").disabled = false;
    setMessage("live-result", message || "Camera is off.", "info");
    $("live-detail").textContent = "";
    const overlay = $("live-overlay");
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  }

  function drawBoxes(overlay, result) {
    if (overlay.width !== result.frame.width || overlay.height !== result.frame.height) {
      overlay.width = result.frame.width;
      overlay.height = result.frame.height;
    }
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    ctx.lineWidth = Math.max(2, Math.round(overlay.width / 200));
    ctx.strokeStyle = "#9aa0a6";
    for (const [x, y, w, h] of result.others) {
      ctx.strokeRect(x, y, w, h);
    }
    if (result.box) {
      const [x, y, w, h] = result.box;
      ctx.strokeStyle = BOX_COLOURS[result.state] || "#9aa0a6";
      ctx.strokeRect(x, y, w, h);
    }
  }

  function renderLive(result, overlay) {
    let text = "No face found";
    let kind = "info";
    if (result.state === "match") {
      text = result.name;
      kind = "match";
    } else if (result.state === "unknown") {
      text = "Unknown";
      kind = "unknown";
    } else if (result.state === "no_people") {
      text = "No one is enrolled yet. Use the Enroll page.";
    }
    setMessage("live-result", text, kind);
    const parts = [];
    if (result.distance !== null && result.distance !== undefined) {
      parts.push(`distance ${result.distance.toFixed(3)} (accepted when at most ${result.threshold.toFixed(3)})`);
    }
    if (result.n_faces > 1) {
      parts.push(`${result.n_faces} faces in view, only the largest is used`);
    }
    $("live-detail").textContent = parts.join(" · ");
    drawBoxes(overlay, result);
  }

  async function runLive(token) {
    const video = $("live-video");
    const overlay = $("live-overlay");
    while (token === session) {
      const started = performance.now();
      try {
        const blob = await grabJpeg(video);
        if (token !== session) {
          return;
        }
        const result = await postJpeg("/api/live", blob);
        if (token !== session) {
          return;
        }
        renderLive(result, overlay);
      } catch (err) {
        if (token !== session) {
          return;
        }
        $("live-detail").textContent = describeError(err);
        await sleep(ERROR_PAUSE_MS);
      }
      await sleep(Math.max(0, FRAME_INTERVAL_MS - (performance.now() - started)));
    }
  }

  async function toggleLive() {
    if (camera) {
      stopCamera();
      liveIdle();
      return;
    }
    const token = beginSession();
    $("live-toggle").disabled = true;
    setMessage("live-result", "Opening the camera…", "info");
    try {
      await openCamera($("live-video"), token);
      $("live-toggle").textContent = "Stop camera";
      $("live-toggle").disabled = false;
      setMessage("live-result", "Looking for a face…", "info");
      await runLive(token);
    } catch (err) {
      if (err instanceof Cancelled || token !== session) {
        return;
      }
      stopCamera();
      liveIdle(describeError(err));
    }
  }

  // ---- enrol ------------------------------------------------------------------------------

  function enrollBusy(busy) {
    $("enroll-start").disabled = busy;
    $("enroll-stop").hidden = !busy;
    $("enroll-name").disabled = busy;
    $("consent-check").disabled = busy;
  }

  function enrollIdle() {
    enrollBusy(false);
    $("enroll-progress").max = status.enroll_target;
    $("enroll-progress").value = 0;
    setMessage("enroll-status", "", "info");
  }

  async function enrollLoop(token, person) {
    const video = $("enroll-video");
    const bar = $("enroll-progress");
    const url = `/api/people/${encodeURIComponent(person.id)}/frames`;
    while (token === session) {
      const blob = await grabJpeg(video);
      if (token !== session) {
        return false;
      }
      let result;
      try {
        result = await postJpeg(url, blob);
      } catch (err) {
        if (err.status !== 409) {
          throw err;
        }
        result = { accepted: false, complete: true, n_crops: status.enroll_target, target: status.enroll_target };
      }
      if (token !== session) {
        return false;
      }
      bar.max = result.target;
      bar.value = result.n_crops;
      if (result.complete) {
        setMessage("enroll-status", `Done: ${result.n_crops} face crops saved for ${person.display_name}. Open the Live page to test.`, "ok");
        return true;
      }
      if (result.accepted) {
        setMessage("enroll-status", `Captured ${result.n_crops} of ${result.target}. Turn your head slowly: left, right, up, down.`, "info");
      } else if (result.reason === "several_faces") {
        setMessage("enroll-status", "More than one face in view. Only one person, please.", "bad");
      } else {
        setMessage("enroll-status", "No face found. Look at the camera.", "bad");
      }
      await sleep(result.accepted ? ENROLL_PAUSE_MS : RETRY_PAUSE_MS);
    }
    return false;
  }

  async function startEnroll() {
    const name = $("enroll-name").value.trim();
    if (!$("consent-check").checked) {
      setMessage("enroll-status", "Please read the text above and tick the box first.", "bad");
      return;
    }
    if (!name) {
      setMessage("enroll-status", "Please type a display name.", "bad");
      return;
    }
    const token = beginSession();
    enrollBusy(true);
    setMessage("enroll-status", "Opening the camera…", "info");
    try {
      await openCamera($("enroll-video"), token);
      const person = await sendJson("/api/people", "POST", {
        display_name: name,
        consent: true,
        consent_version: status.consent_version,
      });
      if (token !== session) {
        return;
      }
      const finished = await enrollLoop(token, person);
      if (finished && token === session) {
        stopCamera();
      }
    } catch (err) {
      if (err instanceof Cancelled || token !== session) {
        return;
      }
      stopCamera();
      setMessage("enroll-status", describeError(err), "bad");
    } finally {
      enrollBusy(false);
    }
  }

  function stopEnroll() {
    stopCamera();
    enrollBusy(false);
    setMessage("enroll-status", "Stopped. If a person was already created it is listed on the People page, where it can be deleted.", "info");
  }

  // ---- people -----------------------------------------------------------------------------

  function describePerson(person, target) {
    const parts = [`${person.n_crops}/${target} face crops`];
    if (person.n_crops < target) {
      parts.push("incomplete");
    }
    if (person.created_utc) {
      parts.push(person.created_utc.replace("T", " ").replace("+00:00", " UTC"));
    }
    return parts.join(" · ");
  }

  function renderPeople(data) {
    const list = $("people-list");
    list.replaceChildren();
    $("people-empty").hidden = data.people.length > 0;
    for (const person of data.people) {
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = person.display_name;
      const meta = document.createElement("span");
      meta.className = "meta";
      meta.textContent = describePerson(person, data.enroll_target);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "danger";
      button.textContent = "Delete";
      button.addEventListener("click", () => removePerson(person));
      item.append(name, meta, button);
      list.append(item);
    }
  }

  async function loadPeople() {
    $("people-error").textContent = "";
    try {
      renderPeople(await getJson("/api/people"));
    } catch (err) {
      $("people-error").textContent = describeError(err);
    }
  }

  async function removePerson(person) {
    if (!window.confirm(`Delete ${person.display_name} and all stored face data?`)) {
      return;
    }
    try {
      await sendJson(`/api/people/${encodeURIComponent(person.id)}`, "DELETE");
    } catch (err) {
      $("people-error").textContent = describeError(err);
      return;
    }
    await loadPeople();
  }

  // ---- security lab overview -------------------------------------------------------------

  function sourceImplementationLabel(status) {
    return status === "present_in_source" ? "Present in source" : "Unknown";
  }

  function quantizationRuntimeLabel(config) {
    if (config.runtime_status === "disabled") {
      return "Disabled at runtime";
    }
    if (config.runtime_status !== "enabled") {
      return "Runtime status unknown";
    }
    if (typeof config.effective_step !== "number" || !Number.isFinite(config.effective_step)) {
      return "Enabled; effective step unavailable";
    }
    return `Enabled; effective response step ${config.effective_step}`;
  }

  function renderSecurityLab(data) {
    const container = $("security-lab-content");
    container.replaceChildren();

    const cards = [
      ["Research purpose", data.research_purpose],
      ["Hill-Climbing implementation", sourceImplementationLabel(data.hill_climbing_attack.implementation_status)],
      ["Quantization implementation", sourceImplementationLabel(data.quantization_defense.implementation_status)],
      ["Quantization runtime", quantizationRuntimeLabel(data.quantization_defense)],
      ["Raw recognition decision", data.quantization_defense.raw_decision_unchanged ? "Unchanged by response quantization" : "Status not available"],
      ["Protocol", `${data.protocol.protocol_id} / ${data.protocol.protocol_revision}`],
      ["Experiment configuration", data.experiment.configuration_status === "declared_in_source" ? "Declared in source" : "Unknown"],
      ["Experiment execution", data.experiment.execution_status === "not_tracked" ? "Not tracked by this page" : "Unknown"],
      ["Query budget", String(data.experiment.max_queries)],
      ["Dataset", data.experiment.dataset],
      ["Subject split", data.experiment.subject_split],
      ["Artifact availability", data.artifacts.availability === "not_checked" ? "Not checked by this page" : "Unknown"],
      ["Artifact integrity", data.artifacts.integrity === "not_verified" ? "Not verified" : "Unknown"],
      ["Historical results", data.historical_results.status === "not_verified" ? "Not verified" : "Unknown"],
    ];

    for (const [label, value] of cards) {
      const card = document.createElement("article");
      card.className = "lab-card";
      const title = document.createElement("h3");
      title.textContent = label;
      const text = document.createElement("p");
      text.textContent = value;
      card.append(title, text);
      container.append(card);
    }

    for (const limitation of data.limitations) {
      const item = document.createElement("p");
      item.className = "detail";
      item.textContent = limitation;
      container.append(item);
    }
  }

  async function loadSecurityLab() {
    const container = $("security-lab-content");
    container.replaceChildren();
    const loading = document.createElement("p");
    loading.className = "detail";
    loading.textContent = "Loading status…";
    container.append(loading);
    try {
      renderSecurityLab(await getJson("/api/security-lab/status"));
    } catch (err) {
      container.replaceChildren();
      const error = document.createElement("p");
      error.className = "result bad";
      error.textContent = describeError(err);
      container.append(error);
    }
  }

  // ---- verification threshold analysis -----------------------------------------------------

  function analysisMetric(record, value, formatter = String) {
    if (!record || record.status !== "available" || value === null || value === undefined) {
      return "Unavailable (no validated evaluation record loaded)";
    }
    if (typeof value === "number" && !Number.isFinite(value)) {
      return "Unavailable (invalid metric value)";
    }
    if (typeof value !== "number" && (typeof value !== "string" || value.length === 0)) {
      return "Unavailable (invalid metric value)";
    }
    return formatter(value);
  }

  const EVALUATION_STATUS_LABELS = new Map([
    ["available", "Available"],
    ["no_evaluation_record_loaded", "No evaluation record loaded"],
    ["unavailable", "Unavailable"],
    ["not_computed", "Not computed"],
  ]);

  function evaluationStatusLabel(status) {
    if (typeof status !== "string") {
      return "Unknown";
    }
    return EVALUATION_STATUS_LABELS.get(status) || "Unknown";
  }

  function renderThresholdAnalysis(data) {
    const container = $("threshold-analysis-content");
    container.replaceChildren();
    const threshold = data.active_deployment_threshold;
    const selectedThreshold = data.selected_threshold;
    const validation = data.validation;
    const test = data.test;
    const cards = [
      ["Evaluation status", evaluationStatusLabel(data.status)],
      ["Dataset", data.dataset.status === "available" ? data.dataset.label : "Unavailable (not recorded)"],
      ["Distance measure", analysisMetric(data.distance_measure, data.distance_measure.value)],
      ["Validation-selected threshold", analysisMetric(selectedThreshold, selectedThreshold.value, (value) => value.toFixed(4))],
      ["Active deployment threshold", analysisMetric(threshold, threshold.value, (value) => value.toFixed(4))],
      ["Threshold source split", selectedThreshold.source_split],
      ["Threshold selection method", selectedThreshold.selection_method],
      ["Validation FAR / FRR", `${analysisMetric(validation, validation.far, (value) => value.toFixed(3))} / ${analysisMetric(validation, validation.frr, (value) => value.toFixed(3))}`],
      ["Validation genuine / impostor counts", `${analysisMetric(validation, validation.genuine_count)} / ${analysisMetric(validation, validation.impostor_count)}`],
      ["Test FAR / FRR", test.status === "available" ? `${analysisMetric(test, test.far, (value) => value.toFixed(3))} / ${analysisMetric(test, test.frr, (value) => value.toFixed(3))}` : "Not computed (no test evaluation record loaded)"],
      ["Test genuine / impostor counts", test.status === "available" ? `${analysisMetric(test, test.genuine_count)} / ${analysisMetric(test, test.impostor_count)}` : "Not computed (no test evaluation record loaded)"],
      ["Score distribution", data.score_distribution.status === "available" ? "Aggregate summaries available" : "Unavailable (no genuine/impostor summaries)"],
      ["ROC / DET", data.roc_det.status === "available" ? "Aggregate curves available" : "Not computed (score records unavailable)"],
    ];

    for (const [label, value] of cards) {
      const card = document.createElement("article");
      card.className = "lab-card";
      const title = document.createElement("h3");
      title.textContent = label;
      const text = document.createElement("p");
      text.textContent = value;
      card.append(title, text);
      container.append(card);
    }

    for (const limitation of data.limitations) {
      const item = document.createElement("p");
      item.className = "detail";
      item.textContent = limitation;
      container.append(item);
    }
  }

  async function loadThresholdAnalysis() {
    const container = $("threshold-analysis-content");
    container.replaceChildren();
    const loading = document.createElement("p");
    loading.className = "detail";
    loading.textContent = "Loading threshold analysis…";
    container.append(loading);
    try {
      renderThresholdAnalysis(await getJson("/api/verification-threshold-analysis"));
    } catch (err) {
      container.replaceChildren();
      const error = document.createElement("p");
      error.className = "result bad";
      error.setAttribute("role", "alert");
      error.textContent = describeError(err);
      container.append(error);
    }
  }

  // ---- navigation -------------------------------------------------------------------------

  function currentView() {
    const name = window.location.hash.slice(1);
    return VIEWS.includes(name) ? name : "live";
  }

  function show(view) {
    stopCamera();
    liveIdle();
    enrollIdle();
    for (const name of VIEWS) {
      $("view-" + name).hidden = name !== view;
    }
    for (const link of document.querySelectorAll("nav a")) {
      const active = link.dataset.view === view;
      link.classList.toggle("active", active);
      if (active) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    }
    if (view === "people") {
      loadPeople();
    } else if (view === "security-lab") {
      loadSecurityLab();
    } else if (view === "threshold-analysis") {
      loadThresholdAnalysis();
    }
  }

  async function init() {
    try {
      status = await getJson("/api/status");
    } catch (err) {
      $("banner-note").textContent = "Cannot reach the local server: " + describeError(err);
      return;
    }
    $("consent-text").textContent = status.consent_text;
    $("banner-note").textContent = `${status.calibration_note} Threshold ${status.threshold.toFixed(4)} (${status.measure}).`;
    $("live-toggle").addEventListener("click", toggleLive);
    $("enroll-start").addEventListener("click", startEnroll);
    $("enroll-stop").addEventListener("click", stopEnroll);
    window.addEventListener("hashchange", () => show(currentView()));
    window.addEventListener("pagehide", stopCamera);
    show(currentView());
  }

  init();
})();
