// Live Inspection - operator workflow: product -> camera / test video -> Start -> live overlays -> PASS / FAIL /
// UNCERTAIN -> Next inspection. The model / recipe are RESOLVED from the product configuration on the server
// (/api/inspection/resolve) - the operator never chooses them. Technical facts and tools live in "Advanced details".
//
// Video transport is WebRTC (web/rtc.py): the browser owns the camera (getUserMedia) and sends it to the backend,
// which returns it annotated by the real inspection engine; a test video is read by the backend and sent here.
// Verdicts / cycle state come from /api/live/state (polling), independent of the video.
import { api, uploadFiles, waitTask } from "./api.js";
import { consoleKey, consoleModel, engineOf, loadToday, renderConsole, renderStrip, renderTiles, renderTracks, updateElapsed } from "./engine_v2.js";
import { setContext, getContext, setPageStatus } from "./app.js";
import {
  $, alertBox, badge, dropzone, errorBox, esc, html, icon, loadingBox, mount, progressBar, raw, readHash, setBusy, table, toast, toastError,
} from "./ui.js";

const CAM = { STOPPED: "Stopped", CONNECTING: "Connecting", READY: "Camera Ready", INSPECTING: "Inspecting", ERROR: "Camera Error" };
let VARIANTS = [], CTX = { product_id: "", variant_id: "" }, RES = null, LIVE = null;
let SOURCE = "camera", camState = CAM.STOPPED, camError = "", cameras = [], cameraId = "", videoChoice = null;
let pc = null, localStream = null, poll = null, starting = false, armed = false, lastCycleShown = null;
// Transport of the live video: "webrtc" (browser camera <-> backend, needs a network adapter with an IP) or "local"
// (the backend opens the USB camera / test video and this page shows its annotated frames as an MJPEG image from
// 127.0.0.1 - works with the LAN cable unplugged). TR = /api/live/transport (live.transport: auto | webrtc | local).
let TR = null, TRANSPORT = null, localSeq = -1, localSeqAt = 0;
let REVIEW = null, reviewCycle = null;                 // the finished cycle under review (detections + decisions)
// CANDIDATE TEST (technical, opened from Model Registry): an explicitly chosen candidate model on live frames - test
// output only, recorded apart from production records; production configuration and deployment are untouched.
let CAND = null;
// The configuration is locked here: model / recipe assignments are managed in Products & Recipes (technical view).

// ==================================================================== init
async function init() {
  $("#context-bar").hidden = true;                       // this page has its own product step
  try { VARIANTS = await api.get("/api/inspection/variants"); } catch (e) { mount("#op-product", errorBox(e).__raw); return; }
  try { LIVE = await api.get("/api/live/state"); } catch { LIVE = { open: false }; }
  const c = getContext();
  const has = (pid, vid) => VARIANTS.some((x) => x.product.id === pid && x.variant.id === vid);
  const hh = readHash();
  if (hh.candidate && has(hh.product, hh.variant)) { CAND = { model_id: hh.candidate, verifier: hh.verifier || "", diag: hh.diag === "1" }; CTX = { product_id: hh.product, variant_id: hh.variant }; }
  else if (LIVE.open && has(LIVE.product.id, LIVE.variant.id)) CTX = { product_id: LIVE.product.id, variant_id: LIVE.variant.id };
  else if (has(c.product_id, c.variant_id)) CTX = { product_id: c.product_id, variant_id: c.variant_id };
  else if (VARIANTS.length) CTX = { product_id: VARIANTS[0].product.id, variant_id: VARIANTS[0].variant.id };
  renderProductStep();
  renderSource();
  renderRun();
  await selectVariant(CTX, false);
  listCameras();
  navigator.mediaDevices?.addEventListener?.("devicechange", listCameras);
  clearInterval(poll);
  poll = setInterval(pollState, 200);
}

// ==================================================================== 1 · product
function renderProductStep() {
  if (!VARIANTS.length) { mount("#op-product", alertBox("warn", "No products are set up yet — ask technical staff (Products & Recipes).").__raw); return; }
  const key = (x) => `${x.product.id}/${x.variant.id}`;
  if (CAND) {
    const x = VARIANTS.find((y) => y.product.id === CTX.product_id && y.variant.id === CTX.variant_id);
    mount("#op-product", html`<div class="op-status warn" id="cand-banner">${icon("warn")}<span><b>CANDIDATE TEST</b> — ${x ? x.product.name : ""}: test output only. It does not approve, deploy or change the production inspection.</span></div>
      <button class="btn btn-sm mt-s" id="cand-leave">Leave candidate test</button><div id="op-config" class="mt-s"></div>`);
    $("#cand-leave").onclick = async () => { await stopAll("candidate test ended"); await api.post("/api/live/close").catch(() => {}); location.href = "/inspection"; };
    return;
  }
  mount("#op-product", html`<label class="field"><span>Product</span><select id="op-variant" aria-label="Product">
      ${raw(VARIANTS.map((x) => `<option value="${esc(key(x))}" ${x.product.id === CTX.product_id && x.variant.id === CTX.variant_id ? "selected" : ""}>${esc(x.product.name)}${x.variant.name && x.variant.name !== "Standard" ? " — " + esc(x.variant.name) : ""}${x.ready ? "" : " (not ready)"}</option>`).join(""))}</select></label>
    <div id="op-config" class="mt-s"></div>`);
  $("#op-variant").onchange = async (ev) => {
    const [pid, vid] = ev.target.value.split("/");
    await selectVariant({ product_id: pid, variant_id: vid }, true);
  };
}

async function selectVariant(c, userChange) {
  if (userChange && LIVE?.open) {                        // a new product: the previous product's session ends
    await stopAll("product changed");
    await api.post("/api/live/close").catch(() => {});
    LIVE = { open: false };
  }
  CTX = c; setContext(c);
  clearReview();
  armed = false; lastCycleShown = null;
  showVerdict(null);
  mount("#op-config", loadingBox("Checking the inspection configuration…").__raw);
  mount("#op-cycletime", "");                     // per product: shown again with THIS product's own value
  try {
    RES = CAND ? await api.get(`/api/inspection/candidate-test?product_id=${encodeURIComponent(c.product_id)}&variant_id=${encodeURIComponent(c.variant_id)}&model_id=${encodeURIComponent(CAND.model_id)}${CAND.verifier ? `&verification_calibration=${encodeURIComponent(CAND.verifier)}` : ""}`)
      : await api.get(`/api/inspection/resolve?product_id=${encodeURIComponent(c.product_id)}&variant_id=${encodeURIComponent(c.variant_id)}`);
  }
  catch (e) { RES = null; mount("#op-config", errorBox(e).__raw); renderRun(); return; }
  renderConfig();
  renderPackets();
  renderSource();
  renderRun();
  renderAdvanced();
  if (usesV2()) { renderTiles(RES.packets, LIVE); renderStrip(LIVE); renderTracks(LIVE); refreshToday(); } else {
    const tiles = $("#v2-tiles"); if (tiles) tiles.hidden = true;
    const card = $("#v2-card"); if (card) card.hidden = true;
    mount("#op-today", ""); mount("#op-exports", "");
    loadRecords();
  }
}

function renderConfig() {
  if (!RES) return;
  document.body.classList.toggle("engine-v2-config", !!RES.engine_v2);
  const md = RES.advanced?.model, src = RES.advanced?.source;
  const deployed = !RES.candidate && md?.id && (src === "assigned" || src === "production");
  const st = RES.ready ? [deployed || !RES.demonstration ? "ok" : "warn", deployed ? "Ready to inspect" : RES.message] : ["err", RES.message];
  const running = RES.candidate ? "" : md?.id ? `${md.name} v${md.version}${src === "assigned" || src === "production" ? "" : " · not deployed"}`
    : RES.advanced?.engine === "poc2" ? "proven POC2 pipeline · deployed for this product" : "No deployed model available for this product";
  if (RES.engine_v2) setPageStatus("");
  else setPageStatus(`${RES.product?.name || ""}${RES.variant?.name && RES.variant.name !== "Standard" ? " — " + RES.variant.name : ""} · ${RES.candidate ? "candidate test" : running} · ${camState}`,
    RES.ready ? "ok" : "err");
  mount("#op-config", html`<div class="op-status ${st[0]}" id="op-config-status">${icon(st[0] === "err" ? "x" : st[0] === "ok" ? "check" : "warn")}<span>${st[1]}</span></div>
    ${RES.candidate || RES.engine_v2 ? "" : raw(`<div class="small mt-s" id="op-model"><b>${esc(RES.product?.name || "")}${RES.variant?.name && RES.variant.name !== "Standard" ? " — " + esc(RES.variant.name) : ""}</b> · Model: ${esc(running)}</div>`)}
    ${RES.candidate ? raw(`<div class="small muted mt-s">Pipeline: ${esc(RES.verification || "YOLO only")}. Every cycle and the frame predictions are recorded as candidate-test output (separate from production records).</div>`) : ""}
    <div id="op-profile" class="mt-s"></div>`);
  renderCycleTime();
  if (!RES.candidate) renderProfiles();
}

// operator cycle time limit (the operator decides; empty / 0 = no limit): all packets confirmed within it, else FAIL
async function renderCycleTime() {
  const c = CTX;
  const ctMsg = (s) => (s ? `Every packet must be confirmed within ${s} s of Start — otherwise the cycle FAILs.` : "0 = no time limit for this product.");
  mount("#op-cycletime", html`<label class="field"><span><b>Cycle time for ${RES?.product?.name || "this product"} (seconds, 0 = no limit)</b></span>
      <span style="display:flex;gap:8px"><input type="number" id="op-ct-in" min="0" max="3600" step="1" value="0" style="max-width:140px">
      <button class="btn btn-primary" id="op-ct-save" type="button">Set time</button></span></label>
    <div class="small muted" id="op-ct-msg">Loading…</div>`);
  // the button is blue only while the typed value differs from the saved one (faint = saved / nothing to save)
  let saved = null;
  const typed = () => { const s = $("#op-ct-in").value.trim(); return s === "" ? 0 : +s; };
  const sync = () => { const b = $("#op-ct-save"); if (b) b.disabled = saved === null || typed() === saved; };
  sync();
  $("#op-ct-in").oninput = sync;
  $("#op-ct-in").onkeydown = (e) => { if (e.key === "Enter" && !$("#op-ct-save").disabled) $("#op-ct-save").click(); };
  $("#op-ct-save").onclick = async () => {
    const v = typed();
    $("#op-ct-save").disabled = true;
    try {
      const r = await api.post("/api/inspection/cycle-time", { product_id: c.product_id, variant_id: c.variant_id, seconds: v });
      saved = r.seconds || 0;
      $("#op-ct-in").value = saved;
      sync();
      mount("#op-ct-msg", r.seconds ? `Saved: ${r.seconds} s (from the next cycle). ${ctMsg(r.seconds)}` : "Saved: no time limit (from the next cycle).");
    } catch (e) {
      mount("#op-ct-msg", html`<span class="err">${e.status === 404 ? "Restart the platform to enable the cycle time." : e.message || e}</span>`);
      sync();
    }
  };
  try {
    const ct = await api.get(`/api/inspection/cycle-time?product_id=${encodeURIComponent(c.product_id)}&variant_id=${encodeURIComponent(c.variant_id)}`);
    if (c !== CTX || !$("#op-ct-in")) return;
    saved = ct.seconds || 0;
    $("#op-ct-in").value = saved;
    sync();
    mount("#op-ct-msg", ctMsg(ct.seconds));
  } catch (e) {
    if (c === CTX && $("#op-ct-msg")) mount("#op-ct-msg", html`<span class="err">Restart the platform to enable the cycle time.</span>`);
  }
}

// detection profile dropdown (platform_config.yaml inspection_engine.profiles): detector + P1/P2/P3 classifier pair
let PROFILES = null;
async function renderProfiles() {
  const c = CTX;
  try { PROFILES = await api.get(`/api/inspection/profiles?product_id=${encodeURIComponent(c.product_id)}&variant_id=${encodeURIComponent(c.variant_id)}`); }
  catch { PROFILES = null; }
  if (c !== CTX) return;
  const host = $("#op-profile");
  if (!host) return;
  if (!PROFILES?.profiles?.length) { mount("#op-profile", ""); return; }
  const busy = camState !== CAM.STOPPED && camState !== CAM.ERROR;
  mount("#op-profile", html`<label class="field"><span>Model + classifier</span><select id="op-profile-sel" ${busy ? "disabled" : ""}>
      ${raw((PROFILES.active ? "" : `<option value="" selected>— choose —</option>`) + PROFILES.profiles.map((x) => `<option value="${esc(x.id)}" ${x.id === PROFILES.active ? "selected" : ""} ${x.model.missing ? "disabled" : ""}>${esc(x.label)}${x.model.missing ? " (model missing)" : ""}</option>`).join(""))}</select></label>
    <div class="small muted" id="op-profile-msg">${busy ? "Stop the camera to switch." : ""}</div>`);
  $("#op-profile-sel").onchange = async (ev) => {
    const id = ev.target.value;
    if (!id) return;
    ev.target.disabled = true;
    mount("#op-profile-msg", "Switching… (loads on next Start)");
    try {
      await api.post("/api/inspection/profiles/select", { product_id: c.product_id, variant_id: c.variant_id, profile_id: id });
      LIVE = { open: false };
      await selectVariant(c, false);
    } catch (e) {
      mount("#op-profile-msg", html`<span class="err">${e.message || e}</span>`);
      ev.target.disabled = false;
    }
  };
}

const canRun = () => !!RES?.ready;
const usesV2 = () => !!(RES?.engine_v2 || engineOf(LIVE));
let consoleK = "", lastCycleId = null, slowSince = null;
const isCollecting = (s) => s === "COLLECTING" || s === "CYCLE_IN_PROGRESS";     // legacy engine | engine v2

// ==================================================================== 2 · input (camera / test video)
function renderSource() {
  const vids = VIDEOS.filter((v) => v.product_id === CTX.product_id && v.variant_id === CTX.variant_id);
  const busy = camState !== CAM.STOPPED && camState !== CAM.ERROR;
  mount("#op-source", html`<div class="op-seg" role="tablist">
      <button class="${SOURCE === "camera" ? "on" : ""}" data-src="camera" ${busy ? "disabled" : ""}>${icon("camera")} Live camera</button>
      <button class="${SOURCE === "video" ? "on" : ""}" data-src="video" ${busy ? "disabled" : ""}>${icon("video")} Test video</button></div>
    <div class="mt-s">${SOURCE === "camera" ? raw(TR?.camera_source === "station"
      ? `<div class="small muted">Station camera ${esc(TR.camera_index ?? 0)} — opened by this device (no browser camera permission needed).</div>`
      : cameras.length > 1
      ? `<label class="field"><span>Camera</span><select id="op-cam" ${busy ? "disabled" : ""}>${cameras.map((d, i) => `<option value="${esc(d.deviceId)}" ${d.deviceId === cameraId ? "selected" : ""}>${esc(d.label || "Camera " + (i + 1))}</option>`).join("")}</select></label>`
      : `<div class="small muted">${cameras.length === 1 && cameras[0].label ? esc(cameras[0].label) : cameras.length ? "Camera found" : "The browser will ask for camera access when you press Start."}</div>`)
    : raw(`<label class="field"><span>Recorded video</span><select id="op-vid" ${busy ? "disabled" : ""}><option value="">— choose —</option>${vids.map((v) => `<option value="${esc(v.id)}" ${videoChoice?.type === "recorded" && videoChoice.id === v.id ? "selected" : ""}>${esc(v.original_name)}</option>`).join("")}</select></label>
       <div class="dropzone mt-s" id="op-vid-dz" style="padding:10px" tabindex="0" role="button">${videoChoice?.type === "upload" ? "Selected: " + esc(videoChoice.name) : "…or drop / choose a video file"}</div>`)}</div>`);
  document.querySelectorAll("#op-source [data-src]").forEach((b) => b.onclick = () => { SOURCE = b.dataset.src; renderSource(); renderRun(); });
  $("#op-cam")?.addEventListener("change", (e) => { cameraId = e.target.value; });
  $("#op-vid")?.addEventListener("change", (e) => {
    const v = vids.find((x) => x.id === e.target.value);
    videoChoice = v ? { type: "recorded", id: v.id, name: v.original_name } : null; renderSource(); renderRun();
  });
  const dz = $("#op-vid-dz");
  if (dz) dropzone(dz, { accept: "video/*", multiple: false, onFiles: async (files) => {
    try {
      mount("#op-vid-dz", progressBar(0, 0, true).__raw);
      const up = await uploadFiles("video", files, (s, t) => mount("#op-vid-dz", progressBar(s, t).__raw));
      if (!up.saved) throw new Error(up.rejected.join("; ") || "not a supported video");
      videoChoice = { type: "upload", upload_id: up.upload_id, name: files[0].name || files[0].file?.name || "video" };
    } catch (e) { toastError(e); }
    renderSource(); renderRun();
  } });
}
let VIDEOS = [];
// who opens the live camera (browser / station) is known before Start, so the input panel says it
api.get("/api/live/transport").then((t) => { if (!TR) TR = t; if (SOURCE === "camera") renderSource(); }).catch(() => {});
api.get("/api/datasets/videos").then((v) => { VIDEOS = v || []; if (SOURCE === "video") renderSource(); }).catch(() => {});

async function listCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    cameras = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    if (!cameras.some((d) => d.deviceId === cameraId)) cameraId = cameras[0]?.deviceId || "";
  } catch { cameras = []; }
  if (SOURCE === "camera") renderSource();
}

// ==================================================================== 3 · inspect
function renderRunV2() {
  const camLive = camState === CAM.READY || camState === CAM.INSPECTING;
  const m = consoleModel(LIVE, { camLive, connecting: camState === CAM.CONNECTING, canRun: canRun(), needVideo: SOURCE === "video" && !videoChoice });
  consoleK = consoleKey(m);
  renderConsole(m);
  renderTiles(RES?.packets, LIVE);
  if (camState === CAM.ERROR && camError) mount("#op-msg", alertBox("err", camError).__raw);
  $("#op-start")?.addEventListener("click", start);
  $("#op-stop")?.addEventListener("click", () => stopAll("stopped by operator"));
  $("#op-next")?.addEventListener("click", nextInspection);
  $("#op-finish")?.addEventListener("click", finishNow);
  $("#op-box")?.addEventListener("click", boxRemoved);
}

async function boxRemoved(ev) {
  setBusy(ev.target, true);
  try { await api.post("/api/engine/confirm-box-cleared"); await pollState(); }
  catch (e) { toastError(e); setBusy(ev.target, false); }
}

function refreshToday() {
  if (usesV2()) loadToday(CTX).catch((e) => mount("#records", errorBox(e).__raw));
}

function renderRun() {
  if (usesV2()) { renderRunV2(); return; }
  const live = camState === CAM.READY || camState === CAM.INSPECTING;
  const cyc = LIVE?.open ? LIVE.cycle : null;
  const done = cyc && ["PASS", "FAIL"].includes(cyc.state);
  const needVideo = SOURCE === "video" && !videoChoice;
  mount("#op-run", html`<div class="verdict op-verdict" id="verdict">—</div><div class="op-reason" id="reasons"></div>
    <div class="small mt-s" id="op-prev"></div>
    <div class="op-buttons mt">
      ${live || camState === CAM.CONNECTING ? raw(`<button class="btn btn-xl" id="op-stop">${icon("stop").__raw} Stop</button>`)
        : raw(`<button class="btn btn-primary btn-xl" id="op-start" ${canRun() && !needVideo ? "" : "disabled"}>${icon("play").__raw} ${camState === CAM.ERROR ? "Reconnect" : "Start"}</button>`)}
      ${done ? raw(`<button class="btn btn-primary btn-xl" id="op-next">Next inspection</button>`)
        : raw(`<button class="btn btn-xl" id="op-finish" ${camState === CAM.INSPECTING && isCollecting(cyc?.state) && cyc.armed ? "" : "disabled"} title="End this inspection now and judge what was seen">Finish</button>`)}
    </div>
    <div class="small muted mt-s" id="op-hint">${needVideo ? "Choose a test video first." : !canRun() ? "Inspection is blocked — see step 1." : ""}</div>
    <div id="op-msg" class="mt-s">${camState === CAM.ERROR && camError ? raw(alertBox("err", camError).__raw) : ""}</div>`);
  $("#op-start")?.addEventListener("click", start);
  $("#op-stop")?.addEventListener("click", () => stopAll("stopped by operator"));
  $("#op-next")?.addEventListener("click", nextInspection);
  $("#op-finish")?.addEventListener("click", finishNow);
  showCycle();
}

function setCam(state, error = "") {
  if (RES) { const t = $("#page-status"); if (t && !t.hidden) t.textContent = t.textContent.replace(/ · [^·]*$/, ` · ${state}`); }
  camState = state; camError = error;
  const chip = $("#cam-state");
  chip.dataset.state = state; chip.textContent = state;
  renderSource(); renderRun();
}

async function ensureSession() {
  const body = CAND ? { ...CTX, mode: "candidate_test", model_id: CAND.model_id, verification_calibration: CAND.verifier || null, diagnostic_frames: CAND.diag, reuse: true }   // explicit test only
    : { ...CTX, configuration: "auto", reuse: true };       // the resolved configuration, never a choice
  let r;
  try { r = await api.post("/api/live/open", body); }
  catch (e) {
    if (e.code !== "conflict") throw e;                   // another configuration is loaded: this product wins
    await api.post("/api/rtc/close", { reason: "reloading the inspection engine" }).catch(() => {});
    await api.post("/api/live/close");
    r = await api.post("/api/live/open", body);
  }
  if (!r.reused) {
    $("#stage-ph").textContent = "Loading the inspection engine…";
    await waitTask(r);
  }
  LIVE = await api.get("/api/live/state");
}

async function start() {
  if (starting) return;
  starting = true;
  setCam(CAM.CONNECTING);
  showStage("video-wait", "Connecting…");
  try {
    await ensureSession();
    if (engineOf(LIVE)?.cycle?.status === "CYCLE_COMPLETED") {   // "Start next": no frames yet, the operator confirms the box
      await api.post("/api/engine/confirm-box-cleared");
      LIVE = await api.post("/api/live/next");
    }
    TR = await api.get("/api/live/transport").catch(() => null);
    TRANSPORT = TR?.use === "local" ? "local" : "webrtc";
    if (TRANSPORT === "local") await connectLocal(TR?.webrtc?.possible === false ? "no network" : "");
    else {
      try { if (SOURCE === "camera") await connectCamera(); else await connectVideo(); }
      catch (e) {
        if (!canFallBack() || isCameraProblem(e)) throw e;
        await fallBackLocal(e.message || String(e));
      }
    }
  } catch (e) {
    await stopAll("start failed", e.message || String(e));
  } finally { starting = false; }
}

// ---- local mode (no WebRTC, no network needed)
const canFallBack = () => TRANSPORT === "webrtc" && (TR?.configured || "auto") === "auto";
const isCameraProblem = (e) => /permission|No camera found|Camera is busy|cannot open cameras/i.test(e?.message || "");

// Local mode with the BROWSER camera: the browser keeps the camera (company endpoint protection - Kaspersky webcam
// control - lets the browser use it but gives python.exe only black frames) and posts JPEG frames to 127.0.0.1;
// the annotated result comes back as the MJPEG image. One frame in flight at a time: never a growing backlog.
let frameLoop = null;
function startFrameLoop(track) {
  const v = document.createElement("video");               // off-screen player of the camera stream
  v.muted = true; v.playsInline = true; v.srcObject = new MediaStream([track]);
  v.play().catch(() => {});
  const canvas = document.createElement("canvas");
  const loop = { stopped: false, sent: 0, v };
  const MIN_GAP_MS = 50;                                   // at most ~20 frames/s: the AI takes the newest anyway
  const send = async () => {
    if (loop.stopped) return;
    const t0 = performance.now();
    if (v.videoWidth > 0) {
      canvas.width = v.videoWidth; canvas.height = v.videoHeight;
      canvas.getContext("2d").drawImage(v, 0, 0);
      const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.9));
      if (blob && !loop.stopped) {
        try {
          const r = await fetch("/api/live/frame", { method: "POST", body: blob,
            headers: { "Content-Type": "image/jpeg", "X-VP-Request": "1" } });
          if (r.status === 409) { stopAll("session closed", "The inspection engine was closed. Press Reconnect."); return; }
          loop.sent += 1;
        } catch { /* the next frame retries */ }
      }
    }
    if (!loop.stopped) setTimeout(send, Math.max(0, MIN_GAP_MS - (performance.now() - t0)));
  };
  send();
  return loop;
}
function stopFrameLoop() {
  if (!frameLoop) return;
  frameLoop.stopped = true;
  frameLoop.v.srcObject = null;
  frameLoop = null;
}

async function connectLocal(why = "", cameraIndex = null) {
  TRANSPORT = "local";
  const seq0 = LIVE?.frame_seq ?? 0;
  // station camera (Linux / Raspberry Pi: camera.source): the backend opens the camera - the Pi camera module is not
  // visible to the browser, and the page then needs no camera permission at all
  if (SOURCE === "camera" && cameraIndex === null && TR?.camera_source === "station") cameraIndex = TR.camera_index ?? 0;
  const browserCam = SOURCE === "camera" && cameraIndex === null;
  if (browserCam) {
    const track = await openBrowserCamera();
    LIVE = await api.post("/api/live/browser-camera/start");
    frameLoop = startFrameLoop(track);
  } else if (SOURCE === "camera") {                       // Advanced -> backend camera (OpenCV): explicit only
    LIVE = await api.post("/api/live/source", { type: "camera", camera_index: cameraIndex });
  } else {
    await arm(false);                                     // armed BEFORE the first video frame: nothing is missed
    const v = videoChoice;
    LIVE = await api.post("/api/live/source", v.type === "recorded" ? { type: "recorded", video_id: v.id } : { type: "upload", upload_id: v.upload_id });
  }
  const img = $("#stage-img");
  img.alt = "live inspection video";
  img.src = `/api/live/stream?ts=${Date.now()}`;          // annotated frames from 127.0.0.1 (MJPEG)
  localSeq = LIVE?.frame_seq ?? seq0; localSeqAt = performance.now();
  $("#stage-info").textContent = `Local video mode${why ? ` (${why})` : ""} — ${browserCam ? "the browser camera's frames go to the station on this PC" : `the station reads the ${SOURCE === "camera" ? "camera" : "video"} itself`}; no network needed.`;
  waitFirstLocalFrame(seq0);
}

function waitFirstLocalFrame(seq0) {
  const t0 = Date.now();
  const tick = async () => {
    if (camState !== CAM.CONNECTING || TRANSPORT !== "local") return;
    if ((LIVE?.frame_seq ?? 0) > seq0) {
      showStage("image");
      if (armed) setCam(CAM.INSPECTING);
      else { setCam(CAM.READY); await arm(); }
      return;
    }
    if (Date.now() - t0 > 15000) {
      const why = LIVE?.last_error || LIVE?.events?.[LIVE.events.length - 1]?.message || "";
      stopAll("no video", `No picture arrived within 15 s${why ? ` (${why})` : ""}. Check that the camera is connected and not used by another program, then press Reconnect.`);
      return;
    }
    setTimeout(tick, 150);
  };
  tick();
}

// WebRTC could not connect (no usable network address): continue in local mode with the same camera / video
async function fallBackLocal(reason) {
  if (pc) { try { pc.close(); } catch { /* closed */ } pc = null; }
  $("#video").srcObject = null;                            // the camera itself stays open: local mode reuses it
  await api.post("/api/rtc/close", { reason: "falling back to local video mode" }).catch(() => {});
  if (LIVE?.open && LIVE.source_running) await api.post("/api/live/stop-source").catch(() => {});
  setCam(CAM.CONNECTING);
  showStage("video-wait", "Connecting (local video mode)…");
  try { await connectLocal(`WebRTC unavailable: ${reason}`); }
  catch (e) { await stopAll("local mode failed", e.message || String(e)); }
}

// same cases and wording as the POC2 station (try-packet/apps/flask_webrtc/static/app.js)
function cameraErrorText(err) {
  switch (err && err.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera permission denied. Click the camera icon in the browser address bar, choose Allow, then press Reconnect. Open the page as http://127.0.0.1 or http://localhost (browsers only allow cameras on localhost or https).";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera found. Connect a webcam, then press Reconnect.";
    case "NotReadableError":
    case "AbortError":
      return "Camera is busy. Another application is using the camera. Close it (or the other inspection tab) and press Reconnect.";
    default:
      return `Camera error: ${(err && (err.message || err.name)) || "unknown error"}`;
  }
}

async function openBrowserCamera() {
  if (localStream) return localStream.getVideoTracks()[0];
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser cannot open cameras on this page (use Edge or Chrome at http://127.0.0.1).");
  try {
    localStream = await navigator.mediaDevices.getUserMedia({ audio: false,
      video: { ...(cameraId ? { deviceId: { exact: cameraId } } : {}), width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
  } catch (e) { throw new Error(cameraErrorText(e)); }
  listCameras();                                          // labels are visible once access is granted
  const track = localStream.getVideoTracks()[0];
  track.onended = () => stopAll("camera disconnected", "The camera stopped (unplugged or taken by another program). Reconnect it and press Reconnect.");
  return track;
}

async function connectCamera() {
  const track = await openBrowserCamera();
  pc = new RTCPeerConnection({ iceServers: [] });
  const sender = addCameraTrack(pc, track);
  await negotiate("camera");
  tuneSender(sender);                                    // encodings exist once negotiated
}

// The model sees what WebRTC delivers: keep the camera's resolution under load (no silent downscaling to 640x360)
// and allow a high bitrate on this local link, so small or moving packets (e.g. held in a hand) keep their detail.
function addCameraTrack(conn, track) {
  try { track.contentHint = "detail"; } catch { /* older browser */ }
  const sender = conn.addTrack(track, localStream);
  tuneSender(sender);
  return sender;
}
function tuneSender(sender) {
  try {
    const prm = sender.getParameters();
    prm.degradationPreference = "maintain-resolution";
    prm.encodings = prm.encodings && prm.encodings.length ? prm.encodings : [{}];
    prm.encodings[0].maxBitrate = 8000000;
    prm.encodings[0].scaleResolutionDownBy = 1;
    sender.setParameters(prm).catch(() => { /* re-applied after negotiation, or not supported */ });
  } catch { /* not supported: the backend still reports the real resolution */ }
}

async function connectVideo() {
  pc = new RTCPeerConnection({ iceServers: [] });
  pc.addTransceiver("video", { direction: "recvonly" });
  await negotiate("video");
  await arm(false);                                       // armed BEFORE the first video frame: nothing is missed
  const v = videoChoice;
  LIVE = await api.post("/api/live/source", v.type === "recorded" ? { type: "recorded", video_id: v.id } : { type: "upload", upload_id: v.upload_id });
}

async function negotiate(kind, takeover = false) {
  const conn = pc;
  conn.ontrack = (ev) => {
    const vid = $("#video");
    vid.srcObject = ev.streams && ev.streams[0] ? ev.streams[0] : new MediaStream([ev.track]);
    vid.play().catch(() => {});
  };
  conn.onconnectionstatechange = () => {
    if (pc !== conn) return;
    if (conn.connectionState !== "failed") return;
    if (canFallBack()) fallBackLocal("the WebRTC connection failed");
    else stopAll("connection failed", "The video connection to the inspection station failed. Press Reconnect.");
  };
  await conn.setLocalDescription(await conn.createOffer());
  await waitIce(conn);
  let ans;
  try { ans = await api.post("/api/rtc/offer", { sdp: conn.localDescription.sdp, type: conn.localDescription.type, kind, takeover }); }
  catch (e) {
    if (e.code === "camera_busy" && !takeover) {         // one camera session at a time: offer to take it over
      mount("#op-msg", alertBox("warn", raw(`${esc(e.message)} <button class="btn btn-sm" id="op-take">Use the camera here</button>`)).__raw);
      await new Promise((resolve, reject) => {
        $("#op-take").onclick = resolve;
        setTimeout(() => reject(new Error(e.message)), 30000);
      });
      return negotiateRetry(kind);
    }
    throw e;
  }
  await conn.setRemoteDescription({ sdp: ans.sdp, type: ans.type });
  waitFirstFrame();
}
async function negotiateRetry(kind) {
  const tracks = localStream ? localStream.getVideoTracks() : [];
  try { pc.close(); } catch { /* closed */ }
  pc = new RTCPeerConnection({ iceServers: [] });
  if (kind === "camera") addCameraTrack(pc, tracks[0]); else pc.addTransceiver("video", { direction: "recvonly" });
  return negotiate(kind, true);
}

function waitIce(conn) {
  if (conn.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((resolve) => {
    const done = () => { if (conn.iceGatheringState === "complete") { conn.removeEventListener("icegatheringstatechange", done); resolve(); } };
    conn.addEventListener("icegatheringstatechange", done);
    setTimeout(resolve, 3000);                            // host candidates only - never wait for a STUN server
  });
}

function waitFirstFrame() {
  const vid = $("#video");
  const t0 = Date.now();
  const tick = async () => {
    if (camState !== CAM.CONNECTING) return;
    if (vid.readyState >= 2 && vid.videoWidth > 0) {
      showStage("video");
      if (armed) setCam(CAM.INSPECTING);
      else { setCam(CAM.READY); await arm(); }
      return;
    }
    if (Date.now() - t0 > 20000) {
      // never connected = no usable network path: local mode; connected but no picture = a camera problem (stop)
      if (canFallBack() && pc && pc.connectionState !== "connected") { fallBackLocal("WebRTC could not connect within 20 s"); return; }
      stopAll("no video", "No picture arrived within 20 s. Check the camera / video and press Reconnect.");
      return;
    }
    setTimeout(tick, 150);
  };
  tick();
}

async function arm(show = true) {
  try {
    const v2Done = engineOf(LIVE)?.cycle?.status === "CYCLE_COMPLETED";
    if (v2Done) await api.post("/api/engine/confirm-box-cleared").catch(() => {});   // no frames yet: the operator's Start confirms
    if (v2Done || (LIVE?.cycle && ["PASS", "FAIL"].includes(LIVE.cycle.state))) await api.post("/api/live/next");
    LIVE = await api.post("/api/live/start");
    armed = true; lastCycleShown = null;
    if (show) setCam(CAM.INSPECTING);
  } catch (e) {
    if (usesV2() && engineOf(LIVE)?.cycle?.status === "CYCLE_COMPLETED") {          // the finished box is still in view: show its step
      armed = true;
      if (show) setCam(CAM.INSPECTING);
    } else mount("#op-msg", alertBox("err", e.message).__raw);
  }
}

async function nextInspection(ev) {
  setBusy(ev.target, true);
  try {
    LIVE = await api.post("/api/live/next");
    if (usesV2() && SOURCE === "video" && !LIVE.source_running) {   // the test video has ended: play it again
      await stopAll("next cycle");
      await start();
      return;
    }
    showVerdict(null);
    clearReview();
    renderPackets();                                      // the new cycle starts from Waiting / 0 confirmed
    if (camState === CAM.READY || camState === CAM.INSPECTING) await arm();
    else renderRun();
  } catch (e) { toastError(e); } finally { setBusy(ev.target, false); }
}

async function finishNow(ev) {
  setBusy(ev.target, true);
  try { LIVE = await api.post("/api/live/finish"); showCycle(); if (usesV2()) await pollState(); }
  catch (e) { toastError(e); } finally { setBusy(ev.target, false); }
}

async function stopAll(reason, error = "") {
  const had = pc || localStream || camState !== CAM.STOPPED;
  const wasLocal = TRANSPORT === "local";
  TRANSPORT = null;
  stopFrameLoop();
  if (wasLocal) $("#stage-img").removeAttribute("src");    // closes the MJPEG connection
  if (pc) { try { pc.close(); } catch { /* closed */ } pc = null; }
  if (localStream) { localStream.getTracks().forEach((t) => t.stop()); localStream = null; }
  const vid = $("#video");
  vid.srcObject = null;                                   // never leave a frozen frame on screen
  if (had) {
    await api.post("/api/rtc/close", { reason }).catch(() => {});
    if (wasLocal || (LIVE?.open && LIVE.source_running)) LIVE = await api.post("/api/live/stop-source").catch(() => LIVE);
  }
  armed = false;
  showStage("placeholder", error ? "Stopped — see the message on the right." : "Stopped. Press Start to inspect.");
  setCam(error ? CAM.ERROR : CAM.STOPPED, error);
}

function showStage(which, text) {
  const vid = $("#video"), img = $("#stage-img"), ph = $("#stage-ph");
  vid.hidden = which !== "video"; img.hidden = which !== "image";
  ph.hidden = which === "video" || which === "image";
  if (text) ph.textContent = text;
}

// ==================================================================== state polling (verdict) - separate from video
let polling = false, lastPoll = 0;
async function pollState() {
  if (document.hidden || polling) return;
  if (!LIVE?.open && performance.now() - lastPoll < 500) return;   // nothing happening: no need to ask this often
  polling = true;
  lastPoll = performance.now();
  try { LIVE = await api.get("/api/live/state"); } catch { return; } finally { polling = false; }
  if (LIVE.open && LIVE.frame_seq !== localSeq) { localSeq = LIVE.frame_seq; localSeqAt = performance.now(); }
  if (TRANSPORT === "local" && SOURCE === "camera" && !frameLoop && LIVE.open && !LIVE.source_running
      && (camState === CAM.READY || camState === CAM.INSPECTING)) {
    const why = LIVE.last_error || LIVE.events?.[LIVE.events.length - 1]?.message || "the camera stopped";
    stopAll("camera stopped", `The camera stopped delivering pictures (${why}). Reconnect it and press Reconnect.`);
    return;
  }
  if (LIVE.open && LIVE.rtc && !LIVE.rtc.active && pc && camState !== CAM.CONNECTING) {
    const why = LIVE.rtc.last_closed?.error || LIVE.rtc.last_closed?.reason || "connection closed";
    stopAll("server closed the connection", `The video connection ended (${why}). Press Reconnect.`);
    return;
  }
  if (SOURCE === "video" && LIVE.open && LIVE.events?.length && camState === CAM.INSPECTING && !LIVE.source_running) {
    const ev = LIVE.events[LIVE.events.length - 1];
    $("#stage-info").textContent = ev.message;
  }
  if (usesV2()) {
    renderTiles(RES?.packets, LIVE);
    renderTracks(LIVE);
    renderStrip(LIVE, (SOURCE === "camera" ? "Live camera" : (videoChoice?.name || "Test video")) + (TRANSPORT === "local" ? " · local mode" : ""));
    updateElapsed(LIVE);
    const m = consoleModel(LIVE, { camLive: camState === CAM.READY || camState === CAM.INSPECTING, connecting: camState === CAM.CONNECTING, canRun: canRun(), needVideo: SOURCE === "video" && !videoChoice });
    if (consoleKey(m) !== consoleK) renderRunV2();
    const c = engineOf(LIVE)?.cycle;
    const finished = c?.status === "CYCLE_COMPLETED" ? c.cycle_id : null;
    const chip = $("#cam-state");
    if (camState === CAM.INSPECTING) chip.textContent = finished ? "Cycle finished" : CAM.INSPECTING;
    chip.classList.toggle("op-chip-done", !!finished && camState === CAM.INSPECTING);
    if (finished && finished !== lastCycleId) { lastCycleId = finished; refreshToday(); }
    renderAdvLive();
    renderLiveWarnings();
    return;
  }
  showCycle();
  renderPacketStates();
  renderAdvLive();
  renderLiveWarnings();
  renderRecording();
  renderDetections();
  if (LIVE.open && LIVE.review?.available && ["PASS", "FAIL"].includes(LIVE.cycle?.state) && reviewCycle !== LIVE.review.cycle) loadReview();
}

// ==================================================================== detections (live) + review (finished cycle)
const STATE_CLASS = { confirmed: "cell-good", "placement confirmed": "cell-good", provisional: "", uncertain: "muted" };
function detRows(rows, review = false) {
  return table([{ label: "Track", num: true, render: (r) => r.track_id },
    { label: "Class", render: (r) => raw(`<b>${esc(r.class || "?")}</b>${r.auto_corrected ? ` <span class="small muted" title="automatic correction">(was ${esc(r.original_class || "?")})</span>` : ""}`) },
    { label: "Conf.", num: true, render: (r) => (r.confidence == null ? "—" : r.confidence.toFixed(2)) },
    { label: "State", render: (r) => raw(`<span class="${STATE_CLASS[r.state] || ""}">${esc(r.state)}</span>${r.counted ? "" : ' <span class="small muted">not counted</span>'}`) },
    { label: "Verification", render: (r) => (r.verification ? `${r.verification.detector_class} → ${r.verification.verified_class} (${r.verification.frames} fr.)` : "—") },
    { label: "Box", render: (r) => raw(`<span class="small muted">${r.box ? r.box.map((x) => Math.round(x)).join(", ") : "—"}${r.visible ? "" : " · out of view"}</span>`) },
    ...(review ? [{ label: "Decision", render: (r) => raw(`<select data-act="${r.track_id}" aria-label="Decision for track ${r.track_id}"><option value="">keep engine result</option><option value="confirm">Confirm</option><option value="correct">Correct…</option><option value="reject">Reject (false detection)</option><option value="review">Review (unresolved)</option></select>
        <select data-cls="${r.track_id}" hidden aria-label="Correct class">${REVIEW.classes.map((c) => `<option value="${esc(c)}" ${c === r.class ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>`) }] : [])],
  rows, { empty: "No packet tracked." }).__raw;
}

function renderDetections() {
  const box = $("#detections");
  if (!box || !LIVE?.open || !Array.isArray(LIVE.tracks)) return;
  const h = detRows(LIVE.tracks);
  if (box.dataset.h !== h) { box.dataset.h = h; box.innerHTML = h; }
}

async function loadReview() {
  reviewCycle = LIVE.review.cycle;
  try { REVIEW = await api.get("/api/live/review"); } catch (e) { REVIEW = null; return; }
  renderReview();
}

function renderReview() {
  const card = $("#review-card");
  if (!REVIEW) { card.hidden = true; return; }
  card.hidden = false;
  const m = REVIEW.model_result || {}, rv = REVIEW.reviewed;
  mount("#review", html`<div class="small">Cycle <b>${REVIEW.cycle}</b> · model result <b>${m.result}</b>${(m.reasons || []).length ? raw(` <span class="muted">(${esc(m.reasons.slice(0, 2).join("; "))})</span>`) : ""}</div>
    <div class="mt-s">${raw(detRows(REVIEW.rows, true))}</div>
    <div class="section-title mt">Automatic corrections</div>
    ${REVIEW.changes.length ? raw(table([{ label: "Track", num: true, render: (c) => c.track_id }, { label: "Previous", render: (c) => c.previous }, { label: "Corrected", render: (c) => raw(`<b>${esc(c.corrected)}</b>`) },
      { label: "Source / reason", render: (c) => raw(`${esc(c.source)}<div class="small muted">${esc(c.reason)}</div>`) }, { label: "Conf.", num: true, render: (c) => (c.confidence == null ? "—" : c.confidence.toFixed(2)) },
      { label: "Time", render: (c) => `${c.at_s ?? "?"} s${c.timestamp ? " · " + c.timestamp.slice(11) : ""}` }], REVIEW.changes).__raw) : raw('<div class="small muted">None — the engine kept every detected class.</div>')}
    <div class="row mt"><button class="btn btn-primary" id="rv-apply">Apply review</button>
      ${rv ? raw(`<button class="btn" id="rv-save" ${REVIEW.frame_available && !REVIEW.saved_image ? "" : "disabled"} title="Save this cycle's frame with the reviewed boxes as a new image of this product's dataset">${REVIEW.saved_image ? "Saved to dataset" : "Save as dataset annotation"}</button>`) : ""}</div>
    <div id="rv-result" class="mt-s">${rv ? raw(alertBox(rv.result === "PASS" ? "ok" : rv.result === "FAIL" ? "err" : "warn", raw(`<b>Reviewed result: ${esc(rv.result)}</b> — your decision (model result: ${esc(m.result)}). ${esc((rv.reasons || []).slice(0, 3).join("; "))}`)).__raw) : ""}</div>`);
  document.querySelectorAll("#review [data-act]").forEach((s) => {
    const d = (REVIEW.decisions || {})[s.dataset.act];
    if (d) { s.value = d.action; if (d.action === "correct") { const c = $(`#review [data-cls="${s.dataset.act}"]`); c.hidden = false; c.value = d.class; } }
    s.onchange = () => { $(`#review [data-cls="${s.dataset.act}"]`).hidden = s.value !== "correct"; };
  });
  $("#rv-apply").onclick = applyReview;
  $("#rv-save")?.addEventListener("click", saveReviewAnnotation);
}

async function applyReview() {
  const decisions = {};
  document.querySelectorAll("#review [data-act]").forEach((s) => {
    if (!s.value) return;
    decisions[s.dataset.act] = s.value === "correct" ? { action: "correct", class: $(`#review [data-cls="${s.dataset.act}"]`).value } : { action: s.value };
  });
  try { REVIEW = await api.post("/api/live/review", { decisions }); renderReview(); toast("Review recorded"); } catch (e) { toastError(e); }
}

async function saveReviewAnnotation() {
  try { const r = await api.post("/api/live/review/annotation", {}); REVIEW.saved_image = r.image_id; renderReview(); toast(`Saved to the dataset (${r.boxes} boxes)`); } catch (e) { toastError(e); }
}

function clearReview() { REVIEW = null; reviewCycle = null; const c = $("#review-card"); if (c) c.hidden = true; const d = $("#detections"); if (d) { d.dataset.h = ""; d.innerHTML = '<div class="empty small">Detections appear here while inspecting.</div>'; } }

// operator-visible conditions that make a result unreliable (never hidden): resources, configuration changed
// recording of the frames the engine receives (imported into the product's dataset as one recording group)
function renderRecording() {
  const box = $("#rec");
  if (!box) return;
  const r = LIVE?.open ? LIVE.recording : null;
  const fs = LIVE?.frame_size ? `${LIVE.frame_size[0]}×${LIVE.frame_size[1]}` : "—";
  const key = JSON.stringify([!!LIVE?.open, r && [r.frames, r.active], fs]);
  if (box.dataset.k === key) return;
  box.dataset.k = key;
  if (!LIVE?.open) { box.innerHTML = '<div class="small muted">Start the camera to record.</div>'; return; }
  box.innerHTML = r ? `<div class="row">${badge("running", `recording ${r.condition}`).__raw}<span class="small">${r.frames} / ${r.max_frames} frame(s) · ${esc(r.resolution || fs)}${r.active ? "" : " · limit reached"}</span>
      <span class="grow"></span><button class="btn btn-sm btn-primary" id="rec-stop">Stop and add to dataset</button><button class="btn btn-sm" id="rec-discard">Discard</button></div>
      <div class="small muted mt-s">Present each packet as in production (in the hand, at the real distance, slowly turning it). Then label EVERY visible packet in Annotation and tick "in hand" for held ones.</div>`
    : `<div class="row filters"><label class="field"><span>What is shown</span><select id="rec-cond"><option value="hand-held">packets held in the hand</option><option value="placed">packets placed</option><option value="mixed">both</option></select></label>
      <label class="field"><span>Frames per second</span><input type="number" id="rec-fps" min="0.5" max="10" step="0.5" value="3"></label>
      <button class="btn btn-sm" id="rec-start" style="align-self:flex-end">Start recording</button></div>
      <div class="small muted">Camera frames arrive at <b>${fs}</b>. Recorded frames go to this product's dataset as one recording (never split between training and test).</div>`;
  $("#rec-start")?.addEventListener("click", async (ev) => {
    setBusy(ev.target, true);
    try { await api.post("/api/live/record/start", { condition: $("#rec-cond").value, every_s: 1 / Math.max(0.5, +$("#rec-fps").value || 3) }); toast("Recording"); }
    catch (e) { toastError(e); } finally { box.dataset.k = ""; pollState(); }
  });
  for (const [id, keep] of [["#rec-stop", true], ["#rec-discard", false]]) {
    $(id)?.addEventListener("click", async (ev) => {
      setBusy(ev.target, true);
      try { const x = await api.post("/api/live/record/stop", { keep }); toast(keep ? `${x.imported} frame(s) added to the dataset (${x.group}) - label them in Annotation` : "Recording discarded"); }
      catch (e) { toastError(e); } finally { box.dataset.k = ""; pollState(); }
    });
  }
}

function renderLiveWarnings() {
  const box = $("#op-msg");
  if (!box || camState === CAM.ERROR) return;
  const w = [];
  if (LIVE?.open && LIVE.resource_warning) {
    slowSince = slowSince ?? Date.now();
    if (!usesV2() || Date.now() - slowSince > 8000) w.push(LIVE.resource_warning);
  } else slowSince = null;
  if (LIVE?.open && LIVE.camera_warning) w.push(LIVE.camera_warning);
  if (LIVE?.open && LIVE.code_outdated) w.push("The platform software was updated on this computer after it was started. Restart the platform (close it and run run_platform.py again) — until then this page and the server may not match.");
  if (LIVE?.open && LIVE.config_changed) w.push("The product configuration was changed while this inspection was loaded. This cycle keeps the configuration it started with — finish it, then press Stop and Start to load the new one.");
  const html_ = w.map((x) => alertBox("warn", x).__raw).join("");
  if (box.dataset.w !== html_) { box.dataset.w = html_; box.innerHTML = html_; }
}

// the previous FINALIZED cycle (as persisted) and today's OK / NG totals - visible while the next cycle runs
function showPrevious() {
  const el = $("#op-prev");
  if (!el) return;
  const p = LIVE?.previous_cycle, t = LIVE?.totals;
  const h = (p ? `Previous cycle <b>${esc(p["Cycle ID"])}</b>: <span class="${p.Result === "OK" ? "cell-good" : "cell-bad"}"><b>${esc(p.Result)}</b></span>${p.reason_codes?.length ? " · " + p.reason_codes.map(esc).join(" ") : ""} · saved ${esc(p.Completed || "")}` : "No cycle finished in this session yet")
    + (t ? ` · today: <span class="cell-good">OK ${t.OK || 0}</span> / <span class="cell-bad">NG ${t.NG || 0}</span>` : "");
  if (el.dataset.h !== h) { el.dataset.h = h; el.innerHTML = h; }
}

function showCycle() {
  if (usesV2()) return;
  showPrevious();
  if (!LIVE?.open || !$("#verdict")) return;
  const c = LIVE.cycle, v = LIVE.verdict;
  if (["PASS", "FAIL"].includes(c.state) && armed) {
    if (lastCycleShown !== c.cycle_id) { lastCycleShown = c.cycle_id; renderRun(); loadRecords(); return; }
    showVerdict(v);
    const f = $("#op-finish"); if (f) f.disabled = true;
  } else if (camState === CAM.INSPECTING) {
    const el = $("#verdict");
    el.className = "verdict op-verdict"; el.textContent = "INSPECTING…";
    $("#reasons").innerHTML = `<div class="muted">Place the packets — the result appears when the inspection completes${LIVE.blockers?.length ? "" : ""}.</div>`;
    const f = $("#op-finish"); if (f) f.disabled = !(isCollecting(c.state) && c.armed);
  }
}

function plainReason(v) {
  if (!v) return "";
  if (v.result === "PASS") return "All expected packets are present.";
  const parts = (v.reasons || []).slice(0, 4).map(esc);
  if (incomplete(v)) parts.unshift("<b>Inspection incomplete.</b> Some required evidence could not be confirmed (for example a packet hidden after placement was not seen being placed). Check the product and inspect again — this is not a PASS.");
  else if (v.result === "UNCERTAIN") parts.unshift("<b>Not enough evidence to decide.</b> Check the product and inspect again.");
  if ((v.reason_codes || []).length) parts.unshift(`<b>NG: ${v.reason_codes.map(esc).join(" · ")}</b>`);
  if (v.record_error) parts.push(`<span class="cell-bad">Result NOT saved: ${esc(v.record_error)}</span>`);
  return parts.map((x) => `<div>${x}</div>`).join("");
}

// INCOMPLETE = an UNCERTAIN cycle whose evidence could not be established (unverifiable placement / blocked check);
// it is displayed as such and recorded as UNCERTAIN - never as PASS
const incomplete = (v) => v && v.result === "UNCERTAIN" && (Object.keys(v.unverifiable || {}).length || (v.blocked || []).length);

function showVerdict(v, stillImage = false) {
  const el = $("#verdict");
  if (!el || (usesV2() && !stillImage)) return;          // engine v2: its console shows the cycle; a still image has no cycle
  el.className = `verdict op-verdict ${v?.result || ""}`;
  const label = v ? (incomplete(v) ? "INCOMPLETE" : v.result) : "—";
  el.textContent = v ? (CAND ? `TEST: ${label}` : label) : "—";
  const why = $("#reasons");                             // not in engine v2's finished-cycle console
  if (why) why.innerHTML = plainReason(v);
}

// ==================================================================== expected packets (operator wording)
function renderPackets() {
  if (!RES?.packets?.length) { mount("#packets", '<div class="empty small">No expected packets — the product has no usable recipe.</div>'); return; }
  mount("#packets", table([{ label: "Packet", render: (p) => raw(`<b>${esc(p.slot)}</b> <span class="muted">${esc(p.name)}</span>${p.hidden_after_placement ? ' <span class="small muted">(placed, then covered)</span>' : ""}`) },
    { label: "Required", num: true, render: (p) => p.qty },
    { label: "Confirmed", num: true, render: (p) => raw(`<span data-pkn="${esc(p.class_name)}">0</span>`) },
    { label: "Status", render: (p) => raw(`<span data-pk="${esc(p.class_name)}">Waiting</span>`) },
    { label: "Confidence", num: true, render: (p) => raw(`<span data-pkc="${esc(p.class_name)}">—</span>`) },
    { label: "Detail", render: (p) => raw(`<span class="small muted" data-pkr="${esc(p.class_name)}"></span>`) }], RES.packets).__raw);
}

// One expected packet's row, derived from the VERDICT itself (the object the PASS / FAIL / UNCERTAIN comes from):
// confirmed quantity = the verdict's count of confirmed physical packets (track-based, never frame detections);
// packet_states only adds "Confirming" (evidence still short of the confirmation rules). So a PASS can never be shown
// next to a required packet that is not OK.
export function expectedPacketRow(p, v, done) {
  const ps = (v.packet_states || {})[p.class_name] || {}, st = ps.state;
  const n = (v.detected || {})[p.class_name] || 0;
  // per-packet detail of the same verdict: status (NOT_SEEN / CANDIDATE / VERIFIED / UNCERTAIN / DUPLICATE / MISSING),
  // best confidence and the reason - shown next to the operator wording, never deciding it
  const extra = { status: ps.status || null, conf: ps.confidence ?? null, reason: ps.reason || "" };
  if (n > p.qty) return { n, cls: "cell-bad", text: "Duplicate", ...extra };
  if (n >= p.qty) return { n, cls: "cell-good", text: "OK", ...extra };
  if ((v.uncertain || {})[p.class_name] || (v.unverifiable || {})[p.class_name]) return { n, cls: "", text: "Uncertain", ...extra };
  if (done && (v.missing || {})[p.class_name]) return { n, cls: "cell-bad", text: "Missing", ...extra };
  if (st === "CONFIRMING" || st === "SEEN") return { n, cls: "", text: "Confirming…", ...extra };
  return { n, cls: "", text: "Waiting", ...extra };
}

function renderPacketStates() {
  if (!LIVE?.open || !RES?.packets || !(camState === CAM.INSPECTING || ["PASS", "FAIL"].includes(LIVE.cycle.state))) return;
  // ONE source: the current cycle's verdict (the same object the result banner shows), polled with it
  const v = LIVE.verdict || {}, done = ["PASS", "FAIL"].includes(LIVE.cycle.state);
  for (const p of RES.packets) {
    const el = document.querySelector(`[data-pk="${CSS.escape(p.class_name)}"]`);
    const nEl = document.querySelector(`[data-pkn="${CSS.escape(p.class_name)}"]`);
    if (!el) continue;
    const r = expectedPacketRow(p, v, done);
    el.className = r.cls; el.textContent = r.text;
    if (nEl) nEl.textContent = String(r.n);
    const cEl = document.querySelector(`[data-pkc="${CSS.escape(p.class_name)}"]`);
    const rEl = document.querySelector(`[data-pkr="${CSS.escape(p.class_name)}"]`);
    if (cEl) cEl.textContent = r.conf ? `${Math.round(r.conf * 100)} %` : "—";
    if (rEl) rEl.textContent = r.reason;
  }
}

// ==================================================================== advanced details (technical staff)
function renderAdvanced() {
  const a = RES?.advanced;
  mount("#adv-body", html`<div class="grid grid-2">
    <div><div class="section-title">Resolved configuration</div>${a ? raw(`<dl class="kv">
      <dt>Source</dt><dd>${esc({ assigned: "deployed for this product (Model Registry → Deploy, or Products & Recipes → Model Assignment)", production: "earlier global deployment of a model trained for this product", none: "none" }[a.source] || a.source)}${a.assignment ? ` · by ${esc(a.assignment.assigned_by || "?")} ${esc(a.assignment.assigned_at || "")} · “${esc(a.assignment.reason || "")}”` : ""}</dd>
      <dt>Engine</dt><dd>${a.engine === "poc2" ? "Proven POC2 pipeline" : "Platform model"}</dd>
      <dt>Model</dt><dd>${esc(a.model?.name || "—")} ${a.model?.version ? "v" + esc(a.model.version) : ""} · ${esc(a.model?.status || "")} · md5 <code>${esc(String(a.model?.md5 || "").slice(0, 12))}</code> · id <code>${esc(a.model?.id || "")}</code></dd>
      <dt>Recipe</dt><dd>${a.revision ? `r${a.revision.revision} · ${esc(a.revision.status.replaceAll("_", " "))}` : "—"}</dd>
      <dt>Specialist</dt><dd>${a.specialist ? `${esc(a.specialist.name)} · md5 <code>${esc(String(a.specialist.md5).slice(0, 12))}</code>` : "none"}</dd>
      ${Object.keys(a.class_map || {}).length ? `<dt>Class mapping</dt><dd class="small">${Object.entries(a.class_map).map(([c, e]) => `<code>${esc(c)}</code> → <code>${esc(e || "—")}</code>`).join("<br>")}</dd>` : ""}
      ${a.demonstration_reasons?.length ? `<dt>Demonstration</dt><dd class="small">${a.demonstration_reasons.map(esc).join("<br>")}</dd>` : ""}
      ${a.warnings?.length ? `<dt>Notes</dt><dd class="small">${a.warnings.map(esc).join("<br>")}</dd>` : ""}</dl>`) : ""}
      ${RES && !RES.ready ? raw(alertBox("err", raw(`<b>Why it is blocked:</b><ul>${RES.problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>`)).__raw) : ""}
      <div class="section-title mt">Live engine</div><div class="small" id="adv-live">—</div></div>
    <div><div class="small muted">Model and recipe assignments are managed in Products &amp; Recipes → Technical view → Model Assignment.</div>
      <div class="section-title mt">Still image check</div>
      <div class="dropzone" id="img-dz" tabindex="0" role="button">${icon("upload")}<div>Drop an image here — inspected with the resolved configuration and recorded</div></div>
      <div class="section-title mt">Backend camera (USB through OpenCV)</div>
      <div class="small muted">For diagnosis when the browser camera cannot be used. Explicit only — never started automatically.</div>
      <div class="row mt-s"><input type="number" id="be-cam" min="0" max="9" value="0" style="width:70px"><button class="btn btn-sm" id="be-start">Start backend camera</button></div></div>
  </div>`);
  dropzone($("#img-dz"), { accept: "image/*", multiple: false, onFiles: (f) => inspectImage(f[0].file) });
  $("#be-start").onclick = backendCamera;
}

function renderAdvLive() {
  const el = $("#adv-live");
  if (!el || !$("#advanced").open) return;
  if (!LIVE?.open) { el.textContent = "not loaded"; return; }
  const s = LIVE.stats || {}, r = LIVE.rtc || {};
  el.innerHTML = `${esc(LIVE.detector_mode || "")}<br>specialist: ${esc(LIVE.specialist_status || "—")} · tracking ${esc(LIVE.tracking?.backend || "")}<br>
    source: ${esc(LIVE.source || (r.active ? (r.kind === "camera" ? "browser camera" : "test video") : "none"))} · camera ${esc(s.camera_fps)} fps · AI ${esc(s.ai_fps)} fps · inference ${esc(s.inference_ms)} ms · end-to-end ${esc(s.end_to_end_ms)} ms · frames ${esc(s.frames_in)}/${esc(s.frames_processed)}<br>
    WebRTC: ${r.active ? `${esc(r.kind)} · ${esc(r.connection)} · in ${r.frames_in} / out ${r.frames_out} · last frame ${esc(r.last_frame_age_s)} s ago` : "no connection"}${r.last_closed ? ` · last closed: ${esc(r.last_closed.reason)}` : ""}<br>
    cycle ${esc(LIVE.cycle.cycle_id)} · ${esc(LIVE.cycle.display_state)} · ${esc(LIVE.cycle.elapsed_s)} s · configuration: ${esc(LIVE.config_source || "")} · ${LIVE.demonstration ? "DEMONSTRATION" : "production"}${LIVE.last_error ? `<br><span class="cell-bad">${esc(LIVE.last_error)}</span>` : ""}`;
}

async function inspectImage(file) {
  const fd = new FormData();
  fd.append("image", file, file.name); fd.append("product_id", CTX.product_id); fd.append("variant_id", CTX.variant_id);
  fd.append("configuration", "auto");
  if (camState !== CAM.STOPPED && camState !== CAM.ERROR) await stopAll("still image check");
  $("#stage-img").alt = "still image result";
  showStage("placeholder", "Inspecting the image…");
  try {
    const r = await api.form("/api/inspection/image", fd);
    $("#stage-img").src = r.annotated_jpeg; showStage("image");
    $("#stage-info").textContent = `Still image ${file.name} · ${r.detections.length} detections · ${r.inference_ms} ms${r.demonstration ? " · demonstration" : ""}`;
    armed = false; showVerdict(r, true);
    loadRecords();
  } catch (e) { showStage("placeholder", "Image check failed."); toastError(e); }
}

async function backendCamera(ev) {
  setBusy(ev.target, true);
  try {
    await stopAll("backend camera");
    await ensureSession();
    SOURCE = "camera";
    setCam(CAM.CONNECTING);
    showStage("video-wait", "Connecting (backend camera)…");
    await connectLocal("backend camera", +$("#be-cam").value);   // shown as MJPEG from 127.0.0.1: no WebRTC
  } catch (e) { await stopAll("backend camera failed", e.message); }
  finally { setBusy(ev.target, false); }
}
$("#advanced").addEventListener("toggle", renderAdvLive);

// ---- displayed-frame watchdog (as in the POC2 station): a stalled stream is never shown as live
let shownAt = 0, shown = [], noSignal = false;
function onShownFrame() {
  shownAt = performance.now();
  shown.push(shownAt);
  while (shown.length && shownAt - shown[0] > 2000) shown.shift();
  $("#video").requestVideoFrameCallback(onShownFrame);
}
if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) $("#video").requestVideoFrameCallback(onShownFrame);
else { let lastT = -1; setInterval(() => { const v = $("#video"); if (v.currentTime !== lastT) { lastT = v.currentTime; shownAt = performance.now(); } }, 100); }
setInterval(() => {
  const local = TRANSPORT === "local";
  const live = (camState === CAM.READY || camState === CAM.INSPECTING) && !(local ? $("#stage-img") : $("#video")).hidden;
  const stalled = live && SOURCE === "camera" && performance.now() - (local ? localSeqAt : shownAt) > 2500;
  if (stalled !== noSignal) {
    noSignal = stalled;
    $("#stage-info").textContent = stalled ? "No video frames — the stream stopped updating. It resumes automatically, or press Stop then Start." : "";
    $("#cam-state").textContent = stalled ? "No signal" : camState;
  }
}, 500);
window.displayedFps = () => (shown.length > 1 ? (shown.length - 1) / ((shown[shown.length - 1] - shown[0]) / 1000) : 0);

// ==================================================================== records (operator columns)
async function loadRecords() {
  if (usesV2()) { refreshToday(); return; }
  try {
    const r = await api.get("/api/records?limit=15");
    mount("#records", table([{ label: "Time", render: (x) => x.Timestamp }, { label: "Product", render: (x) => `${x.Product} / ${x.Variant}` },
      { label: "Input", render: (x) => x.Source }, { label: "Result", render: (x) => badge(x.Result) },
      { label: "Reason", render: (x) => x.Reasons }], r.rows, { empty: "No inspection recorded today." }).__raw);
  } catch (e) { mount("#records", errorBox(e).__raw); }
}

// ==================================================================== release everything on page exit
window.addEventListener("pagehide", () => {
  clearInterval(poll);
  const h = { "Content-Type": "application/json", "X-VP-Request": "1" };
  if (pc || localStream) {
    fetch("/api/rtc/close", { method: "POST", keepalive: true, headers: h, body: JSON.stringify({ reason: "page closed" }) }).catch(() => {});
    if (SOURCE === "video") fetch("/api/live/stop-source", { method: "POST", keepalive: true, headers: h, body: "{}" }).catch(() => {});
  }
  if (TRANSPORT === "local") fetch("/api/live/stop-source", { method: "POST", keepalive: true, headers: h, body: "{}" }).catch(() => {});
  if (pc) { try { pc.close(); } catch { /* closed */ } }
  if (localStream) localStream.getTracks().forEach((t) => t.stop());
});

init().catch((e) => mount("#op-product", errorBox(e).__raw));
