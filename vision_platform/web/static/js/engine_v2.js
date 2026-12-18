// Inspection engine v2 on the live inspection page: packet tiles, result console and status strip. State comes from
// /api/live/state -> engine_v2 (polled by the page every 200 ms); the browser never computes counts or PASS / FAIL.
import { api } from "./api.js";
import { $, esc, formDialog, icon, mount, toast, toastError } from "./ui.js";

export const engineOf = (live) => (live?.open && live.inspection_engine === "inspection_engine_v2" ? live.engine_v2 : null);

const TILE = {
  NOT_RECEIVED: ["waiting", "Waiting", "clock"], DETECTED: ["seen", "Seen", "scan"], CONFIRMED: ["ok", "OK", "check"],
  DUPLICATE: ["bad", "Duplicate", "warn"], UNKNOWN: ["unclear", "Identifying", "info"],
};

// ==================================================================== packet tiles (under the camera)
export function renderTiles(packets, live) {
  const box = $("#v2-tiles");
  if (!box) return;
  const e = engineOf(live), c = e?.cycle, done = c?.status === "CYCLE_COMPLETED";
  const fromEngine = e?.indicators || {};
  const list = (packets || []).map((p) => {
    const x = fromEngine[p.class_name];
    return { cls: p.class_name, short: x?.short || String(p.class_name).split("_")[0], name: p.name, st: x?.state || "NOT_RECEIVED", n: x?.count ?? 0, req: x?.required ?? p.qty, opt: p.optional };
  });
  box.hidden = !list.length;
  const key = JSON.stringify([list, c?.sizes, done]);
  if (box.dataset.k === key) return;
  box.dataset.k = key;
  box.innerHTML = list.map((t) => {
    let [cls, txt, ic] = TILE[t.st] || TILE.NOT_RECEIVED;
    if (t.opt && !t.n && t.st === "NOT_RECEIVED") [cls, txt, ic] = ["optional", done ? "Not added" : "Optional", "info"];
    else if (done && !t.opt && t.n < t.req && t.st !== "DUPLICATE") [cls, txt, ic] = ["bad", "Missing", "x"];
    const z = c?.sizes?.[t.cls];
    let size = "";
    if (z) {
      const pct = z.length == null ? 0 : Math.min(100, Math.round((z.length / z.max) * 80));   // limit at 80 % of the bar
      if (z.ok === false) [cls, txt, ic] = ["bad", `Wrong ${z.label}`, "x"];
      size = `<div class="pk-size" title="${esc(z.label)} length ${z.length ?? "not measured yet"} (limit ${z.max})">
        <div class="pk-gauge"><i style="width:${pct}%"></i><b></b></div>
        <span>${z.length == null ? (done ? "Not measured" : "Measuring…") : `Length ${z.ok ? "OK" : "too long"} · ${z.length}`}</span></div>`;
    }
    return `<div class="pk-tile pk-${cls}" role="status" aria-label="${esc(t.short)} ${esc(txt)}" title="${esc(t.name || t.short)}">
      <div class="pk-top"><b class="pk-id">${esc(t.short)}</b><span class="pk-count">${t.n}/${t.req}</span></div>
      <div class="pk-state">${icon(ic).__raw}<span>${esc(txt)}</span></div>${size}</div>`;
  }).join("");
}

// ==================================================================== result console
const fmtS = (s) => (s == null ? "" : s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, "0")} s`);

/** What the operator sees and can do right now, from the engine state and the camera state. */
export function consoleModel(live, { camLive, connecting, canRun, needVideo }) {
  const e = engineOf(live), c = e?.cycle;
  const done = c?.status === "CYCLE_COMPLETED", running = c?.status === "CYCLE_IN_PROGRESS" && e?.running && camLive;
  if (done) {
    const ready = e.box_state === "READY_FOR_NEXT_CYCLE";
    const step = !camLive ? "start" : e.auto_next_cycle ? "auto" : ready ? "next" : e.box_confirmed ? "wait" : "box";
    return { mode: "done", result: c.result, c, step, box: e.box_state, canNext: ready };
  }
  if (running) return { mode: "running", c };
  if (connecting) return { mode: "connecting" };
  if (camLive) return { mode: "arming" };
  return { mode: "idle", canStart: canRun && !needVideo, needVideo, canRun };
}

export function consoleKey(m) {
  return JSON.stringify([m.mode, m.result, m.step, m.box, m.canStart, m.c?.cycle_id, m.c?.confirmed, m.c?.reason]);
}

function reasonsHtml(c) {
  if (c.result === "PASS") return `<div class="op-why ok">${icon("check").__raw}<span>All required packets confirmed once.${c.reason?.includes("(") ? ` <span class="muted">${esc(c.reason.slice(c.reason.indexOf("(")))}</span>` : ""}</span></div>`;
  const parts = String(c.reason || "").split(";").map((x) => x.trim()).filter(Boolean);
  const nice = (x) => x.charAt(0).toUpperCase() + x.slice(1);
  return `<ul class="op-why-list">${parts.map((x) => `<li>${icon("x").__raw}<span>${esc(nice(x))}</span></li>`).join("")}</ul>`;
}

export function renderConsole(m) {
  const trial = m.result === "TRIAL_PASS";
  let head;
  if (m.mode === "done") {
    head = `<div class="verdict op-verdict ${trial ? "UNCERTAIN" : esc(m.result)}" id="verdict" role="status" aria-live="assertive">${esc(trial ? "TRIAL PASS" : m.result)}</div>
      <div class="op-meta"><span>Cycle ${esc(String(m.c.cycle_id).slice(-8))}</span>${m.c.duration_s != null ? `<span>${fmtS(m.c.duration_s)}</span>` : ""}${m.c.corrections ? `<span>Auto-corrected ${m.c.corrections}×</span>` : ""}</div>
      ${reasonsHtml(m.c)}`;
  } else if (m.mode === "running") {
    const pct = m.c.required_total ? Math.round((m.c.confirmed / m.c.required_total) * 100) : 0;
    const identifying = m.c.unknown?.length || 0;
    head = `<div class="verdict op-verdict INSPECTING" id="verdict" role="status">INSPECTING</div>
      <div class="op-progress" role="progressbar" aria-valuenow="${m.c.confirmed}" aria-valuemin="0" aria-valuemax="${m.c.required_total}"><i style="width:${pct}%"></i></div>
      <div class="op-meta"><span><b>${m.c.confirmed} of ${m.c.required_total}</b> packets</span><span id="op-elapsed">${elapsedText(m.c)}</span>${m.c.corrections ? `<span>Auto-corrected ${m.c.corrections}×</span>` : ""}</div>
      <div class="small muted" id="reasons">${identifying ? `Still identifying ${identifying} packet(s)…` : "Place the packets in any order. Each is counted once."}</div>`;
  } else {
    const label = { connecting: "CONNECTING", arming: "STARTING" }[m.mode] || (m.canRun ? "READY" : "NOT READY");
    head = `<div class="verdict op-verdict IDLE ${m.mode === "idle" && !m.canRun ? "FAIL" : ""}" id="verdict" role="status">${label}</div>
      <div class="small muted" id="reasons">${m.mode === "idle" ? (m.needVideo ? "Choose a test video below." : m.canRun ? "Press Start to open the camera and begin." : "Inspection is blocked. See Setup below.") : "One moment…"}</div>`;
  }
  const stop = `<button class="btn" id="op-stop">${icon("stop").__raw} Stop camera</button>`;
  let main = "";
  if (m.mode === "idle") main = `<button class="btn btn-primary btn-xl" id="op-start" ${m.canStart ? "" : "disabled"}>${icon("play").__raw} Start</button>`;
  else if (m.mode === "running") main = `<button class="btn btn-xl" id="op-finish">Finish cycle</button>${stop}`;
  else if (m.mode === "done" && m.step === "start") main = `<button class="btn btn-primary btn-xl" id="op-start">${icon("play").__raw} Start next</button>`;
  else if (m.mode === "done" && m.step === "box") main = `<button class="btn btn-primary btn-xl" id="op-box">Box removed</button>${stop}`;
  else if (m.mode === "done" && m.step === "wait") main = `<button class="btn btn-xl" disabled>Waiting for a clear view…</button>${stop}`;
  else if (m.mode === "done" && m.step === "auto") main = stop;
  else if (m.mode === "done" && m.step === "next") main = `<button class="btn btn-primary btn-xl" id="op-next">Next cycle</button>${stop}`;
  else main = stop;
  const stepTxt = m.mode !== "done" ? "" : { auto: "Take the finished box away — the next cycle starts automatically when the area is clear.", box: "Take the finished box away, then confirm.", wait: "Clear the view so the camera can see the area is empty.", next: "Ready for the next box.", start: "" }[m.step];
  mount("#op-run", `<div class="op-console">${head}<div class="op-actions">${main}</div>
    ${stepTxt ? `<div class="small muted">${stepTxt}</div>` : ""}<div id="op-msg"></div></div>`);
}

// "12 s / 30 s" with the operator's cycle time limit; red in the last 5 s
const elapsedText = (c) => (c?.elapsed_s == null ? "" : c.time_limit_s ? `${fmtS(c.elapsed_s)} / ${fmtS(c.time_limit_s)}` : fmtS(c.elapsed_s));
export function updateElapsed(live) {
  const el = $("#op-elapsed");
  const c = engineOf(live)?.cycle;
  if (!el || c?.elapsed_s == null) return;
  el.textContent = elapsedText(c);
  el.style.color = c.time_limit_s && c.time_limit_s - c.elapsed_s <= 5 ? "var(--bad, #d33)" : "";
}

// ==================================================================== status strip + technical table
export function renderStrip(live, sourceLabel) {
  const box = $("#op-strip"), rec = $("#stage-rec");
  const e = engineOf(live);
  if (rec) rec.hidden = !e?.recording?.file;
  if (!box) return;
  if (!e) { if (box.dataset.k) { box.dataset.k = ""; box.innerHTML = ""; } return; }
  const h = e.model_health || {}, sp = e.specialist_health || {}, st = live.stats || {};
  const flowing = st.ai_fps > 0;
  const fs = st.frame_size ? `${st.frame_size[0]}×${st.frame_size[1]}` : "";
  const items = [
    [h.ready ? "ok" : "bad", `${h.ready ? "Model" : "Model NOT ready"} v${h.version ?? ""}`, `${h.name || ""}${h.error ? " - " + h.error : ""}`],
    [h.device?.includes("gpu") ? "ok" : "warn", `${h.runtime || "runtime ?"} ${h.device || ""}`.trim(), "Detector runtime"],
    [sp.ready ? "ok" : "", sp.ready ? `Classifier ${sp.mode === "correct" ? "auto-correct" : sp.mode}` : `Classifier ${sp.mode || "off"}`, sp.ready && !sp.calibrated ? "Acceptance thresholds not calibrated on enough validation crops" : (sp.error || "")],
    ["", sourceLabel || "", "Input"], ["", fs, "Frame size"],
    [flowing && st.ai_fps < 5 ? "warn" : "", flowing ? `${st.ai_fps} fps` : "", "Frames analysed per second (last few seconds)"],
    [flowing && st.inference_ms > 200 ? "warn" : "", flowing ? `${Math.round(st.inference_ms)} ms` : "", "Analysis time of the last frame"],
  ].filter((x) => x[1]);
  const html = items.map(([k, t, tip]) => `<span class="op-s ${k}" title="${esc(tip)}">${esc(t)}</span>`).join("");
  if (box.dataset.k !== html) { box.dataset.k = html; box.innerHTML = html; }
}

export function renderTracks(live) {
  const e = engineOf(live), card = $("#v2-card");
  if (!card) return;
  card.hidden = !e;
  if (!e) return;
  const n = $("#v2-count");
  if (n) n.textContent = (e.tracks || []).length;
  if (!card.open) return;
  const rows = (e.tracks || []).map((t) => {
    const s = t.specialist;
    const spc = s ? `${esc(s.status)}${s.top_prob != null ? ` ${Math.round(s.top_prob * 100)}%` : ""}` : "—";
    return `<tr><td>${t.track_id}</td><td><b>${esc((t.identity || t.class || "").split("_")[0])}</b>${t.identity ? "" : "?"}</td><td class="num">${t.conf ?? ""}</td><td>${esc((t.state || "").replaceAll("_", " ").toLowerCase())}</td><td>${spc}${t.corrected_votes ? ' <span class="badge b-info">corrected</span>' : ""}</td><td class="small muted">${esc(t.vote_reason || "")}</td></tr>`;
  }).join("");
  const c = e.cycle || {};
  const html = `<div class="small muted">Cycle <b>${esc(c.cycle_id || "—")}</b> · recipe rev ${esc(e.recipe_revision ?? "—")} · ${esc(e.box_state || "")}</div>
    <div class="table-wrap"><table class="t small"><thead><tr><th>Track</th><th>Packet</th><th class="num">Conf.</th><th>State</th><th>Classifier</th><th>Reason</th></tr></thead>
    <tbody>${rows || '<tr><td colspan="6" class="muted">No packet in view.</td></tr>'}</tbody></table></div>
    <div class="row mt-s"><button class="btn btn-sm" id="v2-reset">Reset / recovery…</button></div>`;
  const body = $("#v2");
  if (body.dataset.h !== html) {
    body.dataset.h = html; body.innerHTML = html;
    $("#v2-reset").onclick = resetDialog;
  }
}

async function resetDialog() {
  const r = await formDialog({
    title: "Reset / recovery", submitText: "Reset cycle",
    intro: '<p class="small">The current cycle is closed as FAIL and kept in the history. The reset is recorded in the audit log.</p>',
    fields: [{ name: "reason", label: "Reason", required: true, full: true },
      { name: "pin", label: "Supervisor PIN", type: "password", hint: "only if one is configured", full: true }],
    onSubmit: (v) => api.post("/api/engine/reset", v),
  }).catch(toastError);
  if (r) toast("Cycle reset - recorded in the audit log");
}

// ==================================================================== today's numbers + cycle history
export const localDay = () => {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
};

export async function loadToday(ctx) {
  const day = localDay(), q = `day=${day}&product_id=${encodeURIComponent(ctx.product_id)}&variant_id=${encodeURIComponent(ctx.variant_id)}`;
  const x = `from=${day}&to=${day}&product_id=${encodeURIComponent(ctx.product_id)}&variant_id=${encodeURIComponent(ctx.variant_id)}`;
  const h = await api.get(`/api/engine/history?${q}&limit=15`);
  const s = h.summary;
  const tile = (v, l, cls = "") => `<div class="op-stat ${cls}"><b>${v}</b><span>${l}</span></div>`;
  mount("#op-today", tile(s.cycles, "Cycles") + tile(s.pass, "Pass", s.pass ? "ok" : "") + tile(s.fail, "Fail", s.fail ? "bad" : "")
    + tile(s.pass_rate != null ? `${Math.round(s.pass_rate * 100)}%` : "—", "Pass rate") + tile(s.mean_duration_s != null ? `${Math.round(s.mean_duration_s)} s` : "—", "Avg. cycle"));
  const ex = $("#op-exports");
  if (ex) ex.innerHTML = `<a class="btn btn-sm" href="/api/history/export?format=xlsx&${x}" download>${icon("download").__raw} Excel</a><a class="btn btn-sm" href="/api/history/export?format=csv&${x}" download>CSV</a>`;
  const badge = (r) => `<span class="badge ${r === "PASS" ? "b-pass" : r === "TRIAL_PASS" ? "b-warn" : "b-fail"}">${esc(r === "TRIAL_PASS" ? "TRIAL" : r)}</span>`;
  const rows = h.rows.map((r) => `<tr><td>${esc(r.Time)}</td><td>${badge(r["Cycle Result"])}</td><td class="op-reason-cell">${esc(r["Failure Reason"] || "—")}</td><td class="num">${r["Cycle Duration (s)"] === "" ? "—" : Math.round(+r["Cycle Duration (s)"])}</td></tr>`).join("");
  mount("#records", rows ? `<div class="table-wrap"><table class="t"><thead><tr><th>Time</th><th>Result</th><th>Reason</th><th class="num">Sec</th></tr></thead><tbody>${rows}</tbody></table></div>`
    : '<div class="empty small">No cycles yet today.</div>');
}
