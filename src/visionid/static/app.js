"use strict";

(() => {
  const FRAME_INTERVAL_MS = 200; // live: about one frame per 200 ms (design value, not tuned)
  const LIVE_ANNOUNCEMENT_DELAY_MS = 800;
  const LIVE_ANNOUNCEMENT_MIN_INTERVAL_MS = 2500;
  const ENROLL_FEEDBACK_ANNOUNCEMENT_DELAY_MS = 800;
  const ENROLL_ANNOUNCEMENT_MIN_INTERVAL_MS = 2500;
  const ENROLL_ANNOUNCEMENT_INTERVAL = 10;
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
  let statusRequest = null;
  let statusRequestController = null;
  let statusFailed = false;
  let listenersBound = false;
  let camera = null; // { stream, video } while a camera is open
  let liveStarting = false;
  let enrollmentGeneration = 0;
  let viewGeneration = 0;
  let lifecycleGeneration = 0;
  let peopleRequestGeneration = 0;
  let pageHidden = false;
  let session = 0; // changes whenever a camera session starts or stops; old loops see it and exit
  const ENROLL_UNAVAILABLE_MESSAGE = "Enrollment is unavailable until server status is loaded.";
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

  function getJson(url, signal) {
    const options = { cache: "no-store" };
    if (signal) {
      options.signal = signal;
    }
    return fetch(url, options).then(readJson);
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
    if (element.textContent !== text) {
      element.textContent = text;
    }
    const className = "result " + kind;
    if (element.className !== className) {
      element.className = className;
    }
  }

  function createAnnouncementScheduler(id, debounceMs, minIntervalMs) {
    let timer = null;
    let timerGeneration = 0;
    let pendingText = "";
    let pendingCategory = "";
    let pendingSince = 0;
    let lastText = "";
    let lastCategory = "";
    let lastAnnouncementAt = Number.NEGATIVE_INFINITY;

    function cancel({ category = "", forgetLast = false, resetRate = false } = {}) {
      if (!category || pendingCategory === category) {
        timerGeneration += 1;
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        pendingText = "";
        pendingCategory = "";
      }
      if (forgetLast && (!category || lastCategory === category)) {
        lastText = "";
        lastCategory = "";
      }
      if (resetRate) {
        lastAnnouncementAt = Number.NEGATIVE_INFINITY;
      }
    }

    function publish(text, now, category) {
      const region = $(id);
      if (region.textContent !== text) {
        region.textContent = text;
      }
      lastText = text;
      lastCategory = category;
      lastAnnouncementAt = now;
    }

    function schedule() {
      if (timer !== null || !pendingText) {
        return;
      }
      const token = timerGeneration;
      const now = performance.now();
      const wait = Math.max(
        0,
        debounceMs - (now - pendingSince),
        minIntervalMs - (now - lastAnnouncementAt),
      );
      timer = setTimeout(() => {
        if (token !== timerGeneration) {
          return;
        }
        timer = null;
        const firedAt = performance.now();
        if (firedAt - pendingSince < debounceMs || firedAt - lastAnnouncementAt < minIntervalMs) {
          schedule();
          return;
        }
        const message = pendingText;
        const category = pendingCategory;
        pendingText = "";
        pendingCategory = "";
        if (message && (message !== lastText || category !== lastCategory)) {
          publish(message, firedAt, category);
        }
      }, wait);
    }

    function announce(text, immediate = false, category = "normal") {
      if (!text) {
        return;
      }
      const now = performance.now();
      if (immediate) {
        cancel();
        publish(text, now, category);
        return;
      }
      if (text === lastText && category === lastCategory) {
        cancel({ category });
        return;
      }
      if (text === pendingText && category === pendingCategory) {
        return;
      }
      if (pendingCategory === "progress" && category === "feedback") {
        return;
      }
      pendingText = text;
      pendingCategory = category;
      pendingSince = now;
      schedule();
    }

    return { announce, cancel };
  }

  const liveAnnouncementScheduler = createAnnouncementScheduler(
    "live-announcement",
    LIVE_ANNOUNCEMENT_DELAY_MS,
    LIVE_ANNOUNCEMENT_MIN_INTERVAL_MS,
  );
  const enrollmentAnnouncementScheduler = createAnnouncementScheduler(
    "enroll-announcement",
    ENROLL_FEEDBACK_ANNOUNCEMENT_DELAY_MS,
    ENROLL_ANNOUNCEMENT_MIN_INTERVAL_MS,
  );

  function cancelLiveAnnouncement(resetRate = false) {
    liveAnnouncementScheduler.cancel({ forgetLast: resetRate, resetRate });
  }

  function announceLive(text, immediate = false) {
    liveAnnouncementScheduler.announce(text, immediate);
  }

  function announceEnrollment(text, immediate = false, category = "normal") {
    enrollmentAnnouncementScheduler.announce(text, immediate, category);
  }

  function cancelEnrollmentFeedback(forgetLast = false) {
    enrollmentAnnouncementScheduler.cancel({ category: "feedback", forgetLast });
  }

  function cancelEnrollmentAnnouncements(resetRate = false) {
    enrollmentAnnouncementScheduler.cancel({ forgetLast: true, resetRate });
  }

  function announceEnrollmentFeedback(text) {
    enrollmentAnnouncementScheduler.announce(`Enrollment feedback: ${text}`, false, "feedback");
  }

  // ---- live -------------------------------------------------------------------------------

  function liveIdle(message) {
    cancelLiveAnnouncement();
    liveStarting = false;
    $("live-toggle").textContent = "Start camera";
    $("live-toggle").removeAttribute("aria-disabled");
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
    announceLive(text);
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
        const message = describeError(err);
        $("live-detail").textContent = message;
        announceLive(`Live recognition error: ${message}`);
        await sleep(ERROR_PAUSE_MS);
      }
      await sleep(Math.max(0, FRAME_INTERVAL_MS - (performance.now() - started)));
    }
  }

  async function toggleLive() {
    if (liveStarting) {
      return;
    }
    if (camera) {
      stopCamera();
      liveIdle();
      announceLive("Camera is off.", true);
      return;
    }
    const token = beginSession();
    liveStarting = true;
    $("live-toggle").setAttribute("aria-disabled", "true");
    setMessage("live-result", "Opening the camera…", "info");
    announceLive("Opening the camera…", true);
    try {
      await openCamera($("live-video"), token);
      liveStarting = false;
      $("live-toggle").removeAttribute("aria-disabled");
      $("live-toggle").textContent = "Stop camera";
      setMessage("live-result", "Looking for a face…", "info");
      announceLive("Camera started. Looking for a face.", true);
      await runLive(token);
    } catch (err) {
      if (err instanceof Cancelled || token !== session) {
        return;
      }
      stopCamera();
      const message = describeError(err);
      liveIdle(message);
      announceLive(`Camera error: ${message}`, true);
    }
  }

  // ---- enrol ------------------------------------------------------------------------------

  function isCurrentEnrollment(generation, token) {
    return generation === enrollmentGeneration && token === session;
  }

  function enrollBusy(busy) {
    $("enroll-start").disabled = busy || !status;
    $("enroll-stop").hidden = !busy;
    $("enroll-name").disabled = busy || !status;
    $("consent-check").disabled = busy || !status;
  }

  function enrollIdle() {
    cancelEnrollmentAnnouncements();
    enrollBusy(false);
    $("enroll-progress").value = 0;
    if (!status) {
      setMessage("enroll-status", ENROLL_UNAVAILABLE_MESSAGE, "info");
      return;
    }
    $("enroll-progress").max = status.enroll_target;
    setMessage("enroll-status", "", "info");
  }

  async function enrollLoop(token, generation, person) {
    const video = $("enroll-video");
    const bar = $("enroll-progress");
    const url = `/api/people/${encodeURIComponent(person.id)}/frames`;
    while (isCurrentEnrollment(generation, token)) {
      const blob = await grabJpeg(video);
      if (!isCurrentEnrollment(generation, token)) {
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
      if (!isCurrentEnrollment(generation, token)) {
        return false;
      }
      bar.max = result.target;
      bar.value = result.n_crops;
      if (result.complete) {
        setMessage("enroll-status", `Done: ${result.n_crops} face crops saved for ${person.display_name}. Open the Live page to test.`, "ok");
        announceEnrollment(`Enrollment complete. ${result.n_crops} face crops saved for ${person.display_name}.`, true);
        return true;
      }
      if (result.accepted) {
        cancelEnrollmentFeedback(true);
        setMessage("enroll-status", `Captured ${result.n_crops} of ${result.target}. Turn your head slowly: left, right, up, down.`, "info");
        if (result.n_crops % ENROLL_ANNOUNCEMENT_INTERVAL === 0) {
          announceEnrollment(`Enrollment progress: ${result.n_crops} of ${result.target} crops captured.`, false, "progress");
        }
      } else if (result.reason === "several_faces") {
        const message = "More than one face in view. Only one person, please.";
        setMessage("enroll-status", message, "bad");
        announceEnrollmentFeedback(message);
      } else {
        const message = "No face found. Look at the camera.";
        setMessage("enroll-status", message, "bad");
        announceEnrollmentFeedback(message);
      }
      await sleep(result.accepted ? ENROLL_PAUSE_MS : RETRY_PAUSE_MS);
    }
    return false;
  }

  async function startEnroll() {
    cancelEnrollmentAnnouncements();
    if (!status) {
      setMessage("enroll-status", ENROLL_UNAVAILABLE_MESSAGE, "bad");
      announceEnrollment(ENROLL_UNAVAILABLE_MESSAGE, true);
      return;
    }
    const name = $("enroll-name").value.trim();
    if (!$("consent-check").checked) {
      setMessage("enroll-status", "Please read the text above and tick the box first.", "bad");
      announceEnrollment("Please read the consent text and agree before starting enrollment.", true);
      return;
    }
    if (!name) {
      setMessage("enroll-status", "Please type a display name.", "bad");
      announceEnrollment("Please type a display name before starting enrollment.", true);
      return;
    }
    const generation = ++enrollmentGeneration;
    const token = beginSession();
    const startButton = $("enroll-start");
    const startedFromButton = document.activeElement === startButton;
    enrollBusy(true);
    if (startedFromButton) {
      $("enroll-stop").focus();
    }
    setMessage("enroll-status", "Opening the camera…", "info");
    announceEnrollment("Enrollment started. Opening the camera.", true);
    try {
      await openCamera($("enroll-video"), token);
      if (!isCurrentEnrollment(generation, token)) {
        return;
      }
      const person = await sendJson("/api/people", "POST", {
        display_name: name,
        consent: true,
        consent_version: status.consent_version,
      });
      if (!isCurrentEnrollment(generation, token)) {
        return;
      }
      const finished = await enrollLoop(token, generation, person);
      if (finished && isCurrentEnrollment(generation, token)) {
        stopCamera();
      }
    } catch (err) {
      if (err instanceof Cancelled || !isCurrentEnrollment(generation, token)) {
        return;
      }
      stopCamera();
      const message = describeError(err);
      setMessage("enroll-status", message, "bad");
      announceEnrollment(`Enrollment error: ${message}`, true);
    } finally {
      if (generation === enrollmentGeneration) {
        const stopButton = $("enroll-stop");
        const restoreFocus = document.activeElement === stopButton;
        enrollBusy(false);
        if (restoreFocus) {
          startButton.focus();
        }
      }
    }
  }

  function stopEnroll() {
    const stopButton = $("enroll-stop");
    const restoreFocus = document.activeElement === stopButton;
    enrollmentGeneration += 1;
    stopCamera();
    enrollBusy(false);
    if (restoreFocus) {
      $("enroll-start").focus();
    }
    setMessage("enroll-status", "Stopped. If a person was already created it is listed on the People page, where it can be deleted.", "info");
    announceEnrollment("Enrollment stopped.", true);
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
      button.setAttribute("aria-label", `Delete ${person.display_name}`);
      button.addEventListener("click", () => removePerson(person));
      item.append(name, meta, button);
      list.append(item);
    }
    list.setAttribute("aria-busy", "false");
  }

  async function loadPeople(generation = viewGeneration, lifecycle = lifecycleGeneration, focusOwner = null) {
    const requestGeneration = ++peopleRequestGeneration;
    $("people-error").textContent = "";
    $("people-empty").hidden = true;
    $("people-loading").hidden = false;
    $("people-list").setAttribute("aria-busy", "true");
    try {
      const data = await getJson("/api/people");
      if (
        requestGeneration !== peopleRequestGeneration ||
        generation !== viewGeneration ||
        lifecycle !== lifecycleGeneration
      ) {
        return { refreshed: false, restoreFocus: false };
      }
      const restoreFocus = focusOwner !== null && document.activeElement === focusOwner;
      renderPeople(data);
      return { refreshed: true, restoreFocus };
    } catch (err) {
      if (
        requestGeneration !== peopleRequestGeneration ||
        generation !== viewGeneration ||
        lifecycle !== lifecycleGeneration
      ) {
        return { refreshed: false, restoreFocus: false };
      }
      const list = $("people-list");
      const focusedDeleteButton = list.querySelectorAll("button.danger").includes(document.activeElement);
      list.replaceChildren();
      $("people-empty").hidden = true;
      list.setAttribute("aria-busy", "false");
      $("people-error").textContent = describeError(err);
      if (focusedDeleteButton) {
        $("view-people").querySelector("h2").focus();
      }
      return { refreshed: false, restoreFocus: false };
    } finally {
      if (
        requestGeneration === peopleRequestGeneration &&
        generation === viewGeneration &&
        lifecycle === lifecycleGeneration
      ) {
        $("people-loading").hidden = true;
      }
    }
  }

  async function removePerson(person) {
    if (!window.confirm(`Delete ${person.display_name} and all stored face data?`)) {
      return;
    }
    const generation = viewGeneration;
    const lifecycle = lifecycleGeneration;
    const deleteButtons = Array.from($("people-list").querySelectorAll("button.danger"));
    const focusIndex = deleteButtons.indexOf(document.activeElement);
    try {
      await sendJson(`/api/people/${encodeURIComponent(person.id)}`, "DELETE");
    } catch (err) {
      if (generation === viewGeneration && lifecycle === lifecycleGeneration) {
        $("people-error").textContent = describeError(err);
      }
      return;
    }
    if (generation !== viewGeneration || lifecycle !== lifecycleGeneration) {
      return;
    }
    const focusOwner = focusIndex >= 0 && document.activeElement === deleteButtons[focusIndex]
      ? deleteButtons[focusIndex]
      : null;
    const refreshResult = await loadPeople(generation, lifecycle, focusOwner);
    if (refreshResult.refreshed && refreshResult.restoreFocus && generation === viewGeneration && lifecycle === lifecycleGeneration) {
      const remainingButtons = $("people-list").querySelectorAll("button.danger");
      const focusTarget = remainingButtons[Math.min(focusIndex, remainingButtons.length - 1)] || $("view-people").querySelector("h2");
      focusTarget.focus();
    }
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
    container.setAttribute("aria-busy", "false");
    $("security-lab-loading").hidden = true;
  }

  async function loadSecurityLab(generation = viewGeneration, lifecycle = lifecycleGeneration) {
    const container = $("security-lab-content");
    const loading = $("security-lab-loading");
    loading.textContent = "Loading Security Lab status…";
    loading.hidden = false;
    container.setAttribute("aria-busy", "true");
    container.replaceChildren();
    try {
      const data = await getJson("/api/security-lab/status");
      if (generation !== viewGeneration || lifecycle !== lifecycleGeneration) {
        return;
      }
      renderSecurityLab(data);
    } catch (err) {
      if (generation !== viewGeneration || lifecycle !== lifecycleGeneration) {
        return;
      }
      container.replaceChildren();
      container.setAttribute("aria-busy", "false");
      loading.hidden = true;
      const error = document.createElement("p");
      error.className = "result bad";
      error.setAttribute("role", "alert");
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
    container.setAttribute("aria-busy", "false");
    $("threshold-analysis-loading").hidden = true;
  }

  async function loadThresholdAnalysis(generation = viewGeneration, lifecycle = lifecycleGeneration) {
    const container = $("threshold-analysis-content");
    const loading = $("threshold-analysis-loading");
    loading.textContent = "Loading verification threshold analysis…";
    loading.hidden = false;
    container.setAttribute("aria-busy", "true");
    container.replaceChildren();
    try {
      const data = await getJson("/api/verification-threshold-analysis");
      if (generation !== viewGeneration || lifecycle !== lifecycleGeneration) {
        return;
      }
      renderThresholdAnalysis(data);
    } catch (err) {
      if (generation !== viewGeneration || lifecycle !== lifecycleGeneration) {
        return;
      }
      container.replaceChildren();
      container.setAttribute("aria-busy", "false");
      loading.hidden = true;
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
    const requestGeneration = ++viewGeneration;
    const requestLifecycle = lifecycleGeneration;
    const activeElement = document.activeElement;
    const focusedView = activeElement.closest ? activeElement.closest("section[id^='view-']") : null;
    const restoreNavigationFocus = focusedView && focusedView.id !== "view-" + view;
    if (view !== "enroll") {
      enrollmentGeneration += 1;
    }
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
    if (restoreNavigationFocus) {
      document.querySelector('nav a[aria-current="page"]')?.focus();
    }
    if (view === "people") {
      loadPeople(requestGeneration, requestLifecycle);
    } else if (view === "security-lab") {
      loadSecurityLab(requestGeneration, requestLifecycle);
    } else if (view === "threshold-analysis") {
      loadThresholdAnalysis(requestGeneration, requestLifecycle);
    }
  }

  function validStatus(data) {
    return Boolean(
      data &&
      typeof data === "object" &&
      typeof data.consent_text === "string" &&
      data.consent_text.trim() &&
      typeof data.consent_version === "string" &&
      data.consent_version.trim() &&
      Number.isInteger(data.enroll_target) &&
      data.enroll_target > 0 &&
      typeof data.calibration_note === "string" &&
      data.calibration_note.trim() &&
      typeof data.measure === "string" &&
      data.measure.trim() &&
      Number.isFinite(data.threshold),
    );
  }

  function resetPageLifecycle() {
    lifecycleGeneration += 1;
    viewGeneration += 1;
    enrollmentGeneration += 1;
    if (statusRequestController) {
      statusRequestController.abort();
      statusRequestController = null;
    }
    statusRequest = null;
    liveAnnouncementScheduler.cancel({ forgetLast: true, resetRate: true });
    enrollmentAnnouncementScheduler.cancel({ forgetLast: true, resetRate: true });
    stopCamera();
    liveIdle();
    enrollIdle();
  }

  function handlePageHide() {
    pageHidden = true;
    resetPageLifecycle();
  }

  function handlePageShow(event) {
    if (!event.persisted) {
      pageHidden = false;
      return;
    }
    pageHidden = false;
    status = null;
    resetPageLifecycle();
    show(currentView());
    void refreshStatus();
  }

  function bindEvents() {
    if (listenersBound) {
      return;
    }
    listenersBound = true;
    $("live-toggle").addEventListener("click", toggleLive);
    $("enroll-start").addEventListener("click", startEnroll);
    $("enroll-stop").addEventListener("click", stopEnroll);
    $("status-retry").addEventListener("click", () => {
      void refreshStatus();
    });
    window.addEventListener("hashchange", () => show(currentView()));
    window.addEventListener("pagehide", handlePageHide);
    window.addEventListener("pageshow", handlePageShow);
  }

  function refreshStatus() {
    if (statusRequest) {
      return statusRequest;
    }

    const retryButton = $("status-retry");
    const bannerNote = $("banner-note");
    const lifecycle = lifecycleGeneration;
    const controller = new AbortController();
    statusRequestController = controller;
    bannerNote.textContent = statusFailed ? "Retrying connection…" : "Connecting…";

    const request = getJson("/api/status", controller.signal)
      .then((data) => {
        if (lifecycle !== lifecycleGeneration) {
          return;
        }
        if (!validStatus(data)) {
          throw new Error("The server returned an invalid status response.");
        }
        const recovered = statusFailed;
        status = data;
        $("consent-text").textContent = status.consent_text;
        $("enroll-progress").max = status.enroll_target;
        enrollBusy(false);
        if ($("enroll-status").textContent === ENROLL_UNAVAILABLE_MESSAGE) {
          setMessage("enroll-status", "", "info");
        }
        const prefix = recovered ? "Connection restored. " : "";
        bannerNote.textContent = `${prefix}${status.calibration_note} Threshold ${status.threshold.toFixed(4)} (${status.measure}).`;
        statusFailed = false;
        if (document.activeElement === retryButton) {
          document.querySelector('nav a[aria-current="page"]')?.focus();
        }
        retryButton.hidden = true;
      })
      .catch((err) => {
        if (lifecycle !== lifecycleGeneration) {
          return;
        }
        status = null;
        statusFailed = true;
        enrollBusy(false);
        bannerNote.textContent = "Cannot reach the local server: " + describeError(err);
        retryButton.hidden = false;
      })
      .finally(() => {
        if (statusRequest === request) {
          statusRequest = null;
          statusRequestController = null;
          if (lifecycle !== lifecycleGeneration && !pageHidden && !status) {
            void refreshStatus();
          }
        }
      });

    statusRequest = request;
    return request;
  }

  function init() {
    bindEvents();
    show(currentView());
    void refreshStatus();
  }

  init();
})();
