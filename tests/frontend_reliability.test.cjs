"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

const root = path.resolve(__dirname, "..");
const app = fs.readFileSync(path.join(root, "src/visionid/static/app.js"), "utf8");
const html = fs.readFileSync(path.join(root, "src/visionid/static/index.html"), "utf8");
const status = { consent_text: "Synthetic consent", consent_version: "test-v1", enroll_target: 40, calibration_note: "OK", measure: "test", threshold: 0.4 };
const defer = () => {
  let resolve;
  let reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
};
const ok = (data) => ({ ok: true, status: 200, statusText: "OK", json: async () => data });
const failed = (detail = "Synthetic failure", statusCode = 503) => ({
  ok: false,
  status: statusCode,
  statusText: "Failure",
  json: async () => ({ detail }),
});
const stream = () => {
  const tracks = [{ stops: 0, stop() { this.stops += 1; } }];
  return { tracks, getTracks: () => tracks };
};

function harness(options = {}) {
  let now = 0;
  let nextTimer = 0;
  const timers = new Map();
  const media = [];
  const calls = [];
  const flush = async () => { for (let i = 0; i < 24; i += 1) await Promise.resolve(); };
  const advance = async (ms) => {
    const end = now + ms;
    for (let count = 0; count < 20000; count += 1) {
      const task = [...timers.values()].filter((item) => item.at <= end).sort((a, b) => a.at - b.at || a.id - b.id)[0];
      if (!task) break;
      now = task.at;
      timers.delete(task.id);
      task.run();
      await flush();
      if (count === 19999) throw new Error("fake timer limit exceeded");
    }
    now = end;
    await flush();
  };
  const nodes = {};
  const makeNode = (id = "", tag = "div", hidden = false) => {
    const listeners = {};
    const attributes = {};
    const node = {
      id, tag, hidden, disabled: false, checked: false, value: 0, max: 0, videoWidth: 640,
      section: null, dataset: {}, className: "", children: [], history: [], srcObject: null,
      addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
      getAttribute(name) { return attributes[name] ?? null; },
      setAttribute(name, value) { attributes[name] = String(value); },
      removeAttribute(name) { delete attributes[name]; },
      focus() { if (!node.disabled && !node.hidden && !node.section?.hidden) document.activeElement = node; },
      click() {
        if (node.disabled || node.hidden || node.section?.hidden) return;
        node.focus();
        const result = (listeners.click || []).map((fn) => fn({ target: node, type: "click" })).at(-1);
        if (node.tag === "a" && node.href?.startsWith("#")) {
          window.location.hash = node.href;
        }
        return result;
      },
      closest(selector) { return selector === "section[id^='view-']" ? node.section : null; },
      append(...items) { node.children.push(...items); },
      replaceChildren(...items) { node.children = [...items]; },
      querySelector(selector) { return selector === "h2" && node.id === "view-people" ? nodes["people-heading"] || null : null; },
      querySelectorAll(selector) { return selector === "button.danger" ? node.children.flatMap((li) => li.children.filter((child) => child.className === "danger")) : []; },
      getContext() { return { clearRect() {}, drawImage() {}, strokeRect() {} }; },
      toBlob(fn, type) { fn({ type }); },
      play() { return Promise.resolve(); },
      classList: { toggle(name, force) {
        const classes = new Set(node.className.split(/\s+/).filter(Boolean));
        if (force) classes.add(name); else classes.delete(name);
        node.className = [...classes].join(" ");
      } },
    };
    Object.defineProperty(node, "textContent", {
      get: () => node._text || "",
      set(value) {
        const text = String(value);
        if (text !== (node._text || "")) {
          node._text = text;
          node.history.push({ text, at: now });
        }
      },
    });
    return node;
  };

  for (const match of html.matchAll(/<([a-z][\w-]*)\b[^>]*\bid="([^"]+)"[^>]*>/gi)) {
    nodes[match[2]] = makeNode(match[2], match[1], /\shidden(?:\s|>)/.test(match[0]));
  }
  const members = {
    live: ["live-video", "live-overlay", "live-toggle", "live-result", "live-announcement", "live-detail"],
    enroll: ["consent-text", "consent-check", "enroll-name", "enroll-video", "enroll-progress", "enroll-start", "enroll-stop", "enroll-status", "enroll-announcement"],
    people: ["people-loading", "people-empty", "people-list", "people-error"],
    "security-lab": ["security-lab-loading", "security-lab-content"],
    "threshold-analysis": ["threshold-analysis-loading", "threshold-analysis-content"],
  };
  for (const [view, children] of Object.entries(members)) for (const id of children) nodes[id].section = nodes[`view-${view}`];
  const body = makeNode("body", "body");
  nodes["people-heading"] = makeNode("people-heading", "h2");
  nodes["people-heading"].section = nodes["view-people"];
  const links = ["live", "enroll", "people", "security-lab", "threshold-analysis"].map((view) => {
    const link = makeNode(`nav-${view}`, "a");
    link.dataset.view = view;
    link.href = `#${view}`;
    return link;
  });
  const document = {
    activeElement: body,
    getElementById(id) { if (!nodes[id]) throw new Error(`Missing fake DOM node: ${id}`); return nodes[id]; },
    createElement(tag) { return makeNode("", tag); },
    querySelectorAll(selector) { return selector === "nav a" ? links : []; },
    querySelector(selector) { return selector === 'nav a[aria-current="page"]' ? links.find((link) => link.getAttribute("aria-current") === "page") || null : null; },
  };
  const winListeners = {};
  let currentHash = options.hash || "#live";
  const historyEntries = [currentHash];
  let historyIndex = 0;
  const setHash = (hash, addEntry = true) => {
    if (hash === currentHash) return;
    if (addEntry) {
      historyEntries.splice(historyIndex + 1);
      historyEntries.push(hash);
      historyIndex = historyEntries.length - 1;
    }
    currentHash = hash;
    window.dispatch("hashchange");
  };
  const window = {
    location: {
      get hash() { return currentHash; },
      set hash(value) { setHash(String(value)); },
    },
    history: {
      back() {
        if (historyIndex === 0) return;
        historyIndex -= 1;
        setHash(historyEntries[historyIndex], false);
      },
      forward() {
        if (historyIndex >= historyEntries.length - 1) return;
        historyIndex += 1;
        setHash(historyEntries[historyIndex], false);
      },
    },
    confirm: () => true,
    addEventListener(type, fn) { (winListeners[type] ||= []).push(fn); },
    dispatch(type, event = {}) { for (const fn of winListeners[type] || []) fn(event); },
    listenerCount(type) { return (winListeners[type] || []).length; },
  };
  const navigator = { mediaDevices: { getUserMedia(constraints) {
    const index = media.length;
    if (options.mediaFactory) return options.mediaFactory(index, constraints);
    const request = defer();
    media.push(request);
    return request.promise;
  } } };
  let liveResultProvider = options.liveResult;
  let frameResultProvider = options.frameResult;
  let createProvider = options.createPerson;
  let peopleProvider = options.peopleResponse;
  let statusProvider = options.statusResponse;
  let peopleCount = 0;
  let statusCount = 0;
  let liveCount = 0;
  let frameCount = 0;
  let createCount = 0;
  const fetch = async (url, init = {}) => {
    calls.push({ url, init, at: now });
    if (url === "/api/status") {
      const index = statusCount++;
      return statusProvider ? await statusProvider(index) : ok(status);
    }
    if (url === "/api/live") {
      const i = liveCount++;
      return ok(liveResultProvider ? liveResultProvider(now, i) : { state: "unknown", frame: { width: 640, height: 480 }, others: [], box: null, distance: null, threshold: 0.4, n_faces: 0 });
    }
    if (url === "/api/people" && init.method === "POST") {
      const i = createCount++;
      if (createProvider) return await createProvider(i, init);
      return ok({ id: `person-${i}`, display_name: JSON.parse(init.body).display_name });
    }
    if (url.endsWith("/frames") && init.method === "POST") {
      const i = frameCount++;
      return ok(frameResultProvider ? frameResultProvider(now, i) : { accepted: false, complete: false, n_crops: 0, target: 40, reason: "no_face" });
    }
    if (url === "/api/people") {
      const index = peopleCount++;
      return peopleProvider ? await peopleProvider(index) : ok({ people: [], enroll_target: 40 });
    }
    if (init.method === "DELETE") return ok({ deleted: true });
    return ok({});
  };

  vm.runInNewContext(app, {
    document, window, navigator, fetch, AbortController, performance: { now: () => now },
    setTimeout(callback, delay) { const id = ++nextTimer; timers.set(id, { id, at: now + Math.max(0, Number(delay) || 0), run: callback }); return id; },
    clearTimeout(id) { timers.delete(id); },
  }, { filename: "app.js" });

  return {
    nodes, links, media, calls, window, document, flush, advance, now: () => now,
    setLiveResultProvider(fn) { liveResultProvider = fn; },
    setFrameResultProvider(fn) { frameResultProvider = fn; },
    statusCalls: () => statusCount,
    stream,
  };
}

async function ready(options) {
  const appHarness = harness(options);
  await appHarness.flush();
  return appHarness;
}

const views = ["live", "enroll", "people", "security-lab", "threshold-analysis"];

function assertCurrentView(h, view) {
  assert.equal(h.window.location.hash, `#${view}`);
  for (const candidate of views) {
    assert.equal(h.nodes[`view-${candidate}`].hidden, candidate !== view, `${candidate} visibility`);
    assert.equal(h.links.find((link) => link.dataset.view === candidate).getAttribute("aria-current"), candidate === view ? "page" : null);
  }
}

async function startConcurrentPeopleRefreshes() {
  const refreshes = [];
  const h = await ready({
    hash: "#people",
    peopleResponse(index) {
      if (index === 0) return ok({
        people: [
          { id: "person-1", display_name: "First person", n_crops: 40 },
          { id: "person-2", display_name: "Second person", n_crops: 40 },
        ],
        enroll_target: 40,
      });
      const request = defer();
      refreshes.push(request);
      return request.promise;
    },
  });
  const buttons = h.nodes["people-list"].querySelectorAll("button.danger");
  assert.equal(buttons.length, 2);
  const deleteRuns = buttons.map((button) => button.click());
  await h.flush();
  assert.equal(refreshes.length, 2);
  assert.equal(h.calls.filter((call) => call.init.method === "DELETE").length, 2);
  assert.equal(h.calls.filter((call) => call.url === "/api/people" && !call.init.method).length, 3);
  return { h, refreshes, deleteRuns };
}

async function startPendingPeopleDelete() {
  let refresh;
  const h = await ready({
    hash: "#people",
    peopleResponse(index) {
      if (index === 0) return ok({
        people: [
          { id: "person-1", display_name: "First person", n_crops: 40 },
          { id: "person-2", display_name: "Second person", n_crops: 40 },
        ],
        enroll_target: 40,
      });
      refresh = defer();
      return refresh.promise;
    },
  });
  const deleteButton = h.nodes["people-list"].querySelectorAll("button.danger")[0];
  const deleteRun = deleteButton.click();
  await h.flush();
  assert.ok(refresh, "delete should start a pending People refresh");
  return { h, refresh, deleteButton, deleteRun };
}

test("hash navigation covers all views and Back/Forward keeps the URL and view synchronized", async () => {
  const h = await ready();
  assertCurrentView(h, "live");

  for (const view of views.slice(1)) {
    h.links.find((link) => link.dataset.view === view).click();
    await h.flush();
    assertCurrentView(h, view);
  }
  for (const view of [...views].slice(0, -1).reverse()) {
    h.window.history.back();
    await h.flush();
    assertCurrentView(h, view);
  }
  for (const view of views.slice(1)) {
    h.window.history.forward();
    await h.flush();
    assertCurrentView(h, view);
  }
});

test("navigation invalidates pending People reads and returning loads the current result", async () => {
  const pending = defer();
  const h = await ready({
    hash: "#people",
    peopleResponse(index) {
      if (index === 0) return pending.promise;
      return ok({ people: [{ id: "current", display_name: "Current person", n_crops: 40 }], enroll_target: 40 });
    },
  });
  assert.equal(h.nodes["people-loading"].hidden, false);
  h.links.find((link) => link.dataset.view === "live").click();
  assertCurrentView(h, "live");
  pending.resolve(ok({ people: [{ id: "stale", display_name: "Stale person", n_crops: 40 }], enroll_target: 40 }));
  await h.flush();
  assert.equal(h.nodes["people-list"].children.length, 0);

  h.links.find((link) => link.dataset.view === "people").click();
  await h.flush();
  assertCurrentView(h, "people");
  assert.deepEqual(h.nodes["people-list"].children.map((item) => item.children[0].textContent), ["Current person"]);
});

test("People successful refresh transitions from busy old content to current content", async () => {
  const refresh = defer();
  const h = await ready({
    hash: "#people",
    peopleResponse(index) {
      if (index === 0) return ok({ people: [{ id: "old", display_name: "Old person", n_crops: 40 }], enroll_target: 40 });
      return refresh.promise;
    },
  });
  h.links.find((link) => link.dataset.view === "live").click();
  h.links.find((link) => link.dataset.view === "people").click();
  await h.flush();
  assert.equal(h.nodes["people-loading"].hidden, false);
  assert.equal(h.nodes["people-list"].getAttribute("aria-busy"), "true");
  assert.deepEqual(h.nodes["people-list"].children.map((item) => item.children[0].textContent), ["Old person"]);

  refresh.resolve(ok({ people: [{ id: "new", display_name: "New person", n_crops: 3 }], enroll_target: 40 }));
  await h.flush();
  assert.equal(h.nodes["people-loading"].hidden, true);
  assert.equal(h.nodes["people-list"].getAttribute("aria-busy"), "false");
  assert.equal(h.nodes["people-error"].textContent, "");
  assert.deepEqual(h.nodes["people-list"].children.map((item) => item.children[0].textContent), ["New person"]);
});

test("failed People refresh does not leave a stale empty state beside the error", async () => {
  const refresh = defer();
  const h = await ready({
    hash: "#people",
    peopleResponse(index) {
      if (index === 0) return ok({ people: [], enroll_target: 40 });
      return refresh.promise;
    },
  });
  assert.equal(h.nodes["people-empty"].hidden, false);
  h.links.find((link) => link.dataset.view === "live").click();
  h.links.find((link) => link.dataset.view === "people").click();
  await h.flush();
  assert.equal(h.nodes["people-empty"].hidden, true);
  refresh.reject(new Error("Synthetic refresh failure"));
  await h.flush();
  assert.equal(h.nodes["people-list"].children.length, 0);
  assert.equal(h.nodes["people-empty"].hidden, true);
  assert.equal(h.nodes["people-error"].textContent, "Synthetic refresh failure");
  assert.equal(h.nodes["people-loading"].hidden, true);
});

test("failed People refresh clears stale content and preserves a logical focus target", async () => {
  const { h, refresh, deleteButton, deleteRun } = await startPendingPeopleDelete();
  const peopleCalls = h.calls.filter((call) => call.url === "/api/people" || call.init.method === "DELETE");
  assert.deepEqual(peopleCalls.map((call) => call.init.method), [undefined, "DELETE", undefined]);
  assert.equal(h.calls.filter((call) => call.init.method === "DELETE").length, 1);

  refresh.reject(new Error("Synthetic refresh failure"));
  await h.flush();
  await deleteRun;
  assert.equal(h.nodes["people-list"].children.length, 0);
  assert.equal(h.nodes["people-empty"].hidden, true);
  assert.equal(h.nodes["people-error"].textContent, "Synthetic refresh failure");
  assert.equal(h.nodes["people-loading"].hidden, true);
  assert.equal(h.nodes["people-list"].getAttribute("aria-busy"), "false");
  assert.notEqual(h.document.activeElement, deleteButton);
  assert.equal(h.document.activeElement, h.nodes["people-heading"]);
});

test("initial status failure remains fail-closed and manual Retry recovers", async () => {
  const h = await ready({ statusResponse: (index) => index === 0 ? failed() : ok(status) });
  assert.equal(h.statusCalls(), 1);
  assert.equal(h.nodes["status-retry"].hidden, false);
  assert.match(h.nodes["banner-note"].textContent, /Cannot reach the local server/);
  assert.equal(h.nodes["enroll-start"].disabled, true);
  assert.equal(h.nodes["enroll-name"].disabled, true);
  assert.equal(h.nodes["consent-check"].disabled, true);

  h.nodes["status-retry"].click();
  await h.flush();
  assert.equal(h.statusCalls(), 2);
  assert.equal(h.nodes["status-retry"].hidden, true);
  assert.match(h.nodes["banner-note"].textContent, /Connection restored/);
  assert.equal(h.nodes["enroll-start"].disabled, false);
  assert.equal(h.nodes["enroll-name"].disabled, false);
  assert.equal(h.nodes["consent-check"].disabled, false);
  assert.equal(h.document.activeElement, h.links[0]);
  assert.ok(h.calls.filter((call) => call.url === "/api/status").every((call) => !call.init.method || call.init.method === "GET"));
});

test("repeated Retry clicks share one pending status GET", async () => {
  const retry = defer();
  const h = await ready({ statusResponse: (index) => index === 0 ? failed() : retry.promise });
  h.nodes["status-retry"].click();
  h.nodes["status-retry"].click();
  await h.flush();
  assert.equal(h.statusCalls(), 2);
  assert.equal(h.calls.filter((call) => call.url === "/api/status").length, 2);
  assert.match(h.nodes["banner-note"].textContent, /Retrying connection/);
  assert.equal(h.nodes["enroll-start"].disabled, true);

  retry.resolve(ok(status));
  await h.flush();
  assert.equal(h.statusCalls(), 2);
  assert.equal(h.nodes["enroll-start"].disabled, false);
});

test("status completion survives route navigation while enrollment remains gated", async () => {
  const pendingStatus = defer();
  const h = await ready({ statusResponse: () => pendingStatus.promise });
  assert.equal(h.statusCalls(), 1);
  assert.equal(h.nodes["enroll-start"].disabled, true);
  h.links.find((link) => link.dataset.view === "enroll").click();
  assertCurrentView(h, "enroll");
  assert.equal(h.nodes["enroll-start"].disabled, true);

  pendingStatus.resolve(ok(status));
  await h.flush();
  assertCurrentView(h, "enroll");
  assert.equal(h.statusCalls(), 1);
  assert.equal(h.nodes["enroll-start"].disabled, false);
  assert.equal(h.calls.some((call) => call.init.method === "POST" || call.init.method === "DELETE"), false);
});

test("People delete refresh preserves current focus and restores it when still owned", async () => {
  const moved = await startPendingPeopleDelete();
  const userSelectedControl = moved.h.links[0];
  userSelectedControl.focus();
  moved.refresh.resolve(ok({
    people: [{ id: "person-2", display_name: "Second person", n_crops: 40 }],
    enroll_target: 40,
  }));
  await moved.h.flush();
  await moved.deleteRun;
  assert.equal(moved.h.document.activeElement, userSelectedControl);

  const retained = await startPendingPeopleDelete();
  retained.refresh.resolve(ok({
    people: [{ id: "person-2", display_name: "Second person", n_crops: 40 }],
    enroll_target: 40,
  }));
  await retained.h.flush();
  await retained.deleteRun;
  const remainingButton = retained.h.nodes["people-list"].querySelectorAll("button.danger")[0];
  assert.equal(retained.h.document.activeElement, remainingButton);
});

test("only the latest concurrent People refresh can render data or errors", async () => {
  const newestPeople = [{ id: "newest", display_name: "Newest person", n_crops: 40 }];
  const resolved = await startConcurrentPeopleRefreshes();
  resolved.refreshes[1].resolve(ok({ people: newestPeople, enroll_target: 40 }));
  await resolved.h.flush();
  resolved.refreshes[0].resolve(ok({
    people: [{ id: "stale", display_name: "Stale person", n_crops: 40 }],
    enroll_target: 40,
  }));
  await resolved.h.flush();
  await Promise.allSettled(resolved.deleteRuns);
  assert.deepEqual(
    resolved.h.nodes["people-list"].children.map((item) => item.children[0].textContent),
    ["Newest person"],
  );
  assert.equal(resolved.h.nodes["people-error"].textContent, "");

  const rejected = await startConcurrentPeopleRefreshes();
  rejected.refreshes[1].resolve(ok({ people: newestPeople, enroll_target: 40 }));
  await rejected.h.flush();
  rejected.refreshes[0].reject(new Error("Stale refresh failure"));
  await rejected.h.flush();
  await Promise.allSettled(rejected.deleteRuns);
  assert.deepEqual(
    rejected.h.nodes["people-list"].children.map((item) => item.children[0].textContent),
    ["Newest person"],
  );
  assert.equal(rejected.h.nodes["people-error"].textContent, "");
  assert.equal(rejected.h.nodes["people-loading"].hidden, true);
  assert.equal(rejected.h.nodes["people-list"].getAttribute("aria-busy"), "false");
});

test("old permission and POST completions cannot clean up a newer enrollment", async () => {
  const h = await ready({ hash: "#enroll" });
  const start = h.nodes["enroll-start"];
  const stop = h.nodes["enroll-stop"];
  h.nodes["enroll-name"].value = "Synthetic person";
  h.nodes["consent-check"].checked = true;
  start.focus();
  const permissionRun = start.click();
  await h.flush();
  stop.click();
  start.focus();
  const currentRun = start.click();
  await h.flush();
  const lateStream = h.stream();
  h.media[0].resolve(lateStream);
  await h.flush();
  assert.equal(lateStream.tracks[0].stops, 1);
  assert.equal(start.disabled, true);
  assert.equal(stop.hidden, false);
  assert.equal(h.document.activeElement, stop);
  stop.click();
  const currentStream = h.stream();
  h.media[1].resolve(currentStream);
  await Promise.allSettled([permissionRun, currentRun]);

  const creates = [];
  const network = await ready({
    hash: "#enroll",
    createPerson() { const request = defer(); creates.push(request); return request.promise; },
  });
  network.nodes["enroll-name"].value = "Synthetic person";
  network.nodes["consent-check"].checked = true;
  network.nodes["enroll-start"].focus();
  const oldRun = network.nodes["enroll-start"].click();
  const oldStream = network.stream();
  network.media[0].resolve(oldStream);
  await network.flush();
  network.nodes["enroll-stop"].click();
  network.nodes["enroll-start"].focus();
  const newRun = network.nodes["enroll-start"].click();
  const newStream = network.stream();
  network.media[1].resolve(newStream);
  await network.flush();
  creates[0].resolve(ok({ id: "old", display_name: "Old" }));
  await network.flush();
  assert.equal(network.nodes["enroll-start"].disabled, true);
  assert.equal(network.nodes["enroll-stop"].hidden, false);
  assert.equal(network.document.activeElement, network.nodes["enroll-stop"]);
  network.nodes["enroll-stop"].click();
  creates[1].resolve(ok({ id: "new", display_name: "New" }));
  await Promise.allSettled([oldRun, newRun]);
  const posts = network.calls.filter((call) => call.url === "/api/people" && call.init.method === "POST");
  assert.equal(posts.length, 2);
  assert.deepEqual(JSON.parse(posts[0].init.body), { display_name: "Synthetic person", consent: true, consent_version: "test-v1" });
});

test("BFCache restore refreshes previously successful status and fails closed while pending", async () => {
  const restored = defer();
  const h = await ready({
    hash: "#live",
    statusResponse: (index) => index === 0 ? ok(status) : restored.promise,
  });
  assert.equal(h.statusCalls(), 1);
  assert.equal(h.nodes["enroll-start"].disabled, false);

  h.window.dispatch("pagehide");
  h.window.dispatch("pageshow", { persisted: true });
  await h.flush();
  assert.equal(h.statusCalls(), 2);
  assert.equal(h.nodes["enroll-start"].disabled, true);
  assert.match(h.nodes["banner-note"].textContent, /Connecting/);
  assert.equal(h.window.listenerCount("pagehide"), 1);
  assert.equal(h.window.listenerCount("pageshow"), 1);

  restored.resolve(ok({ ...status, calibration_note: "Refreshed status" }));
  await h.flush();
  assert.match(h.nodes["banner-note"].textContent, /Refreshed status/);
  assert.equal(h.nodes["enroll-start"].disabled, false);
  assert.equal(h.calls.some((call) => call.init.method === "POST" || call.init.method === "DELETE"), false);
});

test("BFCache restore ignores stale status completions from the prior lifecycle", async () => {
  const responses = [];
  const h = await ready({
    hash: "#live",
    statusResponse() { const request = defer(); responses.push(request); return request.promise; },
  });
  assert.equal(h.statusCalls(), 1);
  const firstSignal = h.calls.find((call) => call.url === "/api/status").init.signal;
  h.window.dispatch("pagehide");
  assert.equal(firstSignal.aborted, true);
  h.window.dispatch("pageshow", { persisted: true });
  await h.flush();
  assert.equal(h.statusCalls(), 2);

  responses[1].resolve(ok({ ...status, calibration_note: "Fresh lifecycle status" }));
  await h.flush();
  assert.match(h.nodes["banner-note"].textContent, /Fresh lifecycle status/);
  responses[0].resolve(ok({ ...status, calibration_note: "Stale lifecycle status" }));
  await h.flush();
  assert.match(h.nodes["banner-note"].textContent, /Fresh lifecycle status/);
  assert.doesNotMatch(h.nodes["banner-note"].textContent, /Stale lifecycle status/);
  assert.equal(h.nodes["enroll-start"].disabled, false);
});

test("pagehide stops late getUserMedia tracks and BFCache restoration reuses one listener set", async () => {
  const h = await ready({ hash: "#live" });
  const button = h.nodes["live-toggle"];
  const firstRun = button.click();
  await h.flush();
  assert.equal(button.getAttribute("aria-disabled"), "true");
  h.window.dispatch("pagehide");
  assert.equal(button.getAttribute("aria-disabled"), null);
  const late = h.stream();
  h.media[0].resolve(late);
  await h.flush();
  assert.equal(late.tracks[0].stops, 1);
  h.window.dispatch("pageshow", { persisted: true });
  await h.flush();
  assert.equal(h.window.listenerCount("pagehide"), 1);
  assert.equal(h.window.listenerCount("pageshow"), 1);
  const restoredRun = button.click();
  await h.flush();
  assert.equal(h.media.length, 2);
  h.window.dispatch("pagehide");
  const lateRestored = h.stream();
  h.media[1].resolve(lateRestored);
  await Promise.allSettled([firstRun, restoredRun]);
  assert.equal(lateRestored.tracks[0].stops, 1);
  assert.equal(button.getAttribute("aria-disabled"), null);
});

test("pagehide cancels pending Live and Enrollment announcements through restoration", async () => {
  const live = await ready({
    hash: "#live", mediaFactory: () => Promise.resolve(stream()),
    liveResult: () => ({ state: "match", name: "Synthetic match", frame: { width: 640, height: 480 }, others: [], box: null, distance: null, threshold: 0.4, n_faces: 1 }),
  });
  live.nodes["live-toggle"].click();
  await live.flush();
  live.window.dispatch("pagehide");
  live.window.dispatch("pageshow", { persisted: true });
  await live.advance(6000);
  assert.notEqual(live.nodes["live-announcement"].textContent, "Synthetic match");
  const liveCallsAfterRestore = live.calls.filter(({ url }) => url === "/api/live").length;
  assert.equal(liveCallsAfterRestore, 1);
  live.nodes["live-toggle"].click();
  await live.flush();
  const callsInRestoredLoop = live.calls.filter(({ url }) => url === "/api/live").length;
  await live.advance(200);
  assert.equal(live.calls.filter(({ url }) => url === "/api/live").length, callsInRestoredLoop + 1);
  live.nodes["live-toggle"].click();

  const enroll = await ready({
    hash: "#enroll", mediaFactory: () => Promise.resolve(stream()),
    frameResult: () => ({ accepted: false, complete: false, n_crops: 0, target: 40, reason: "no_face" }),
  });
  enroll.nodes["enroll-name"].value = "Synthetic person";
  enroll.nodes["consent-check"].checked = true;
  enroll.nodes["enroll-start"].click();
  await enroll.flush();
  enroll.window.dispatch("pagehide");
  enroll.window.dispatch("pageshow", { persisted: true });
  await enroll.advance(6000);
  assert.equal(enroll.nodes["enroll-announcement"].textContent, "Enrollment started. Opening the camera.");
});

test("Live and Enrollment alternating states obey the minimum announcement interval", async () => {
  const live = await ready({
    hash: "#live", mediaFactory: () => Promise.resolve(stream()),
    liveResult: (now) => ({ state: Math.floor(now / 1000) % 2 ? "unknown" : "match", name: "Synthetic match", frame: { width: 640, height: 480 }, others: [], box: null, distance: null, threshold: 0.4, n_faces: 1 }),
  });
  live.nodes["live-toggle"].click();
  await live.flush();
  assert.ok(live.nodes["live-announcement"].history.some(({ text }) => text === "Camera started. Looking for a face."));
  await live.advance(20000);
  const states = live.nodes["live-announcement"].history.filter(({ text }) => text === "Unknown" || text === "Synthetic match");
  assert.ok(states.length <= 9);
  for (let i = 1; i < states.length; i += 1) assert.ok(states[i].at - states[i - 1].at >= 2500);
  live.setLiveResultProvider(() => ({ state: "no_people", frame: { width: 640, height: 480 }, others: [], box: null, distance: null, threshold: 0.4, n_faces: 0 }));
  await live.advance(6000);
  assert.ok(live.nodes["live-announcement"].history.some(({ text }) => text === "No one is enrolled yet. Use the Enroll page."));
  live.nodes["live-toggle"].click();
  assert.equal(live.nodes["live-announcement"].textContent, "Camera is off.");

  const enroll = await ready({
    hash: "#enroll", mediaFactory: () => Promise.resolve(stream()),
    frameResult: (now) => ({ accepted: false, complete: false, n_crops: 0, target: 40, reason: Math.floor(now / 1000) % 2 ? "several_faces" : "no_face" }),
  });
  enroll.nodes["enroll-name"].value = "Synthetic person";
  enroll.nodes["consent-check"].checked = true;
  enroll.nodes["enroll-start"].click();
  await enroll.flush();
  await enroll.advance(20000);
  const feedback = enroll.nodes["enroll-announcement"].history.filter(({ text }) => text.startsWith("Enrollment feedback:"));
  assert.ok(feedback.length > 0);
  assert.ok(feedback.length <= 9);
  for (let i = 1; i < feedback.length; i += 1) assert.ok(feedback[i].at - feedback[i - 1].at >= 2500);
  const latestFeedback = feedback.at(-1).text;
  const stableReason = latestFeedback.includes("No face found") ? "several_faces" : "no_face";
  enroll.setFrameResultProvider(() => ({ accepted: false, complete: false, n_crops: 0, target: 40, reason: stableReason }));
  await enroll.advance(4000);
  const stableMessage = stableReason === "several_faces" ? "More than one face in view. Only one person, please." : "No face found. Look at the camera.";
  assert.ok(enroll.nodes["enroll-announcement"].history.some(({ text }) => text === `Enrollment feedback: ${stableMessage}`));
  enroll.nodes["enroll-stop"].click();
  assert.equal(enroll.nodes["enroll-announcement"].textContent, "Enrollment stopped.");
});

test("tenth-crop progress, completion, and fatal errors are announced without changing crop payloads", async () => {
  let captured = 0;
  const progress = await ready({
    hash: "#enroll", mediaFactory: () => Promise.resolve(stream()),
    frameResult: () => ({ accepted: true, complete: false, n_crops: ++captured, target: 40 }),
  });
  progress.nodes["enroll-name"].value = "Synthetic person";
  progress.nodes["consent-check"].checked = true;
  progress.nodes["enroll-start"].click();
  await progress.flush();
  await progress.advance(2700);
  assert.equal(progress.nodes["enroll-progress"].value, 10);
  assert.equal(progress.nodes["enroll-progress"].max, 40);
  await progress.advance(800);
  assert.equal(progress.nodes["enroll-progress"].value, 12);
  assert.equal(progress.nodes["enroll-announcement"].textContent, "Enrollment progress: 10 of 40 crops captured.");
  progress.nodes["enroll-stop"].click();

  const complete = await ready({
    hash: "#enroll", mediaFactory: () => Promise.resolve(stream()),
    frameResult: () => ({ accepted: false, complete: true, n_crops: 40, target: 40 }),
  });
  complete.nodes["enroll-name"].value = "Synthetic person";
  complete.nodes["consent-check"].checked = true;
  const completionRun = complete.nodes["enroll-start"].click();
  await Promise.all([completionRun, complete.flush()]);
  assert.equal(complete.nodes["enroll-progress"].value, 40);
  assert.equal(complete.nodes["enroll-announcement"].textContent, "Enrollment complete. 40 face crops saved for Synthetic person.");

  const fatal = await ready({
    hash: "#enroll", mediaFactory: () => Promise.resolve(stream()),
    createPerson: async () => ({ ok: false, status: 500, statusText: "Failure", json: async () => ({ detail: "Synthetic failure" }) }),
  });
  fatal.nodes["enroll-name"].value = "Synthetic person";
  fatal.nodes["consent-check"].checked = true;
  const fatalRun = fatal.nodes["enroll-start"].click();
  await Promise.all([fatalRun, fatal.flush()]);
  assert.equal(fatal.nodes["enroll-announcement"].textContent, "Enrollment error: Synthetic failure");
});
