// Inspection engine v2 panel (live inspection page). State comes from /api/live/state -> engine_v2 (polled by the
// page every 500 ms); every control calls a backend API - the browser never computes counts or PASS / FAIL.
import { api } from "./api.js";
import { $, esc, html, mount, raw, toast, toastError } from "./ui.js";

const IND = { NOT_RECEIVED: ["", "Not received"], DETECTED: ["pill-info", "Detected"], CONFIRMED: ["pill-ok", "Confirmed"],
              DUPLICATE: ["pill-err", "Duplicate"], UNKNOWN: ["pill-warn", "Unknown"] };
const BOX = { BOX_PRESENT: "Box / packets present", BOX_EMPTY: "Placement area clear - confirm the box was removed",
              BOX_REMOVED: "Box removed", READY_FOR_NEXT_CYCLE: "Ready for the next cycle" };
let lastKey = "", busy = false, historyLoaded = false;

export function renderEngineV2(live, onState) {
  const card = $("#v2-card");
  if (!card) return;
  const e = live?.open && live.inspection_engine === "inspection_engine_v2" ? live.engine_v2 : null;
  card.hidden = !e;
  document.body.classList.toggle("engine-v2", !!e);   // its panel replaces the legacy packet / detection panels
  if (!e) return;
  const c = e.cycle || {};
  const key = JSON.stringify([c.cycle_id, c.status, c.result, c.counts, c.duplicates, c.unknown?.length, e.box_state,
                              e.running, Object.values(e.indicators || {}).map((x) => x.state), e.model_health?.ready,
                              (e.tracks || []).map((t) => [t.track_id, t.state, t.identity_status, t.specialist?.status])]);
  if (key === lastKey) return;                     // render only when the state changed (keeps the page responsive)
  lastKey = key;
  const h = e.model_health || {};
  const ind = Object.entries(e.indicators || {}).map(([cls, x]) => {
    const [pill, txt] = IND[x.state] || ["", x.state];
    return `<div class="v2-ind"><span class="pill ${pill}"><b>${esc(x.short)}</b>&nbsp;${esc(txt)}</span><span class="small muted">${x.count}/${x.required}</span></div>`;
  }).join("");
  const resCls = { PASS: "pill-ok", TRIAL_PASS: "pill-warn" }[c.result] || "pill-err";
  const res = c.result ? `<span class="pill ${resCls}" style="font-size:1.3em">${esc(c.result === "TRIAL_PASS" ? "TRIAL PASS (not released)" : c.result)}</span>` : "";
  const sp = e.specialist_health || {};
  const spTxt = sp.ready ? `Classifier ${esc(sp.mode === "correct" ? "auto-correct" : sp.mode)} · ${esc(sp.device)}` : `Classifier ${esc(sp.mode || "off")}${sp.error ? ": " + esc(sp.error) : ""}`;
  const tracks = (e.tracks || []).map((t) => {
    const s = t.specialist;
    const spc = s ? `${esc(s.status)}${s.top_prob != null ? ` ${Math.round(s.top_prob * 100)}%` : ""}${s.margin != null ? ` m${s.margin}` : ""}` : "-";
    return `<tr><td>${t.track_id}</td><td>${esc((t.identity || t.class || "").split("_")[0])}${t.identity ? "" : "?"}</td><td>${esc(t.identity_status || "")}${t.corrected_votes ? ` <span class="pill pill-info">auto-corrected</span>` : ""}</td><td>${esc((t.context || "").replace("_", " "))}</td><td>${esc((t.state || "").replaceAll("_", " ").toLowerCase())}</td><td>${spc}</td><td class="small muted">${esc((s && ["OTHER_UNKNOWN", "UNKNOWN", "ABSTAIN"].includes(s.status) ? s.reason : t.vote_reason) || "")}</td></tr>`;
  }).join("");
  const warn = [];
  if (c.duplicates?.length) warn.push(`Duplicate: ${c.duplicates.map((x) => esc(x.split("_")[0])).join(", ")}`);
  if (c.unknown?.length) warn.push(`${c.unknown.length} packet(s) placed with UNKNOWN identity`);
  if (c.unexpected?.length) warn.push(`Wrong packet: ${c.unexpected.map((x) => esc(x.split("_")[0])).join(", ")}`);
  if (c.status === "CYCLE_COMPLETED" && Object.keys(c.missing || {}).length) warn.push(`Missing: ${Object.keys(c.missing).map((x) => esc(x.split("_")[0])).join(", ")}`);
  if (c.recovered) warn.push("This cycle was recovered after a restart");
  const [canNext, whyNot] = e.can_start_next || [false, ""];
  mount("#v2", html`
    <div class="v2-top">
      <span class="pill ${h.ready ? "pill-ok" : "pill-err"}">Model ${h.ready ? "ready" : "NOT ready"}: ${h.name || ""} v${h.version ?? ""}${h.runtime ? ` · ${h.runtime}${h.device ? " " + h.device : ""}` : ""}</span>
      <span class="pill ${sp.ready ? "pill-ok" : sp.error ? "pill-err" : ""}" title="${sp.ready && !sp.calibrated ? "acceptance thresholds not calibrated on enough validation crops" : ""}">${raw(spTxt)}</span>
      <span class="pill">Recipe rev ${e.recipe_revision ?? "-"}</span>
      ${e.candidate_test ? raw('<span class="pill pill-warn">CANDIDATE TEST - not production</span>') : ""}
      <span class="pill">${e.running ? "Inspecting" : "Stopped"}</span>
      ${e.recording?.file ? raw('<span class="pill" title="raw camera frames of this cycle are recorded for replay">● REC</span>') : ""}
      ${raw(res)}
    </div>
    ${h.error ? raw(`<div class="op-status err">${esc(h.error)}</div>`) : ""}
    <div class="small">Cycle <b>${c.cycle_id || "-"}</b> · ${(c.status || "no cycle").replace("CYCLE_", "").replaceAll("_", " ").toLowerCase()} · confirmed <b>${c.confirmed ?? 0}/${c.required_total ?? 6}</b></div>
    <div class="v2-grid">${raw(ind)}</div>
    ${warn.length ? raw(`<div class="op-status warn">${warn.join("<br>")}</div>`) : ""}
    ${c.corrections ? raw(`<div class="small muted">Auto-corrected ${c.corrections} time(s) in this cycle</div>`) : ""}
    ${c.reason && c.result ? raw(`<div class="small"><b>Reason:</b> ${esc(c.reason)}</div>`) : ""}
    ${tracks ? raw(`<table class="tbl small"><thead><tr><th>Track</th><th>Packet</th><th>Identity</th><th>Context</th><th>Transfer</th><th>Specialist</th><th>Reason</th></tr></thead><tbody>${tracks}</tbody></table>`) : ""}
    <div class="small muted">${BOX[e.box_state] || e.box_state}${!canNext && c.status === "CYCLE_COMPLETED" ? ` - ${esc(whyNot)}` : ""}</div>
    <div class="v2-actions">
      <button class="btn btn-sm" data-v2="start" ${e.running ? "disabled" : ""}>Start inspection</button>
      <button class="btn btn-sm" data-v2="stop" ${e.running ? "" : "disabled"}>Stop inspection</button>
      <button class="btn btn-sm" data-v2="finish" ${c.status === "CYCLE_IN_PROGRESS" ? "" : "disabled"}>Finish cycle</button>
      <button class="btn btn-sm" data-v2="clear" ${c.status === "CYCLE_COMPLETED" && e.box_state !== "READY_FOR_NEXT_CYCLE" ? "" : "disabled"}>Box removed</button>
      <button class="btn btn-sm btn-primary" data-v2="next" ${canNext && c.status === "CYCLE_COMPLETED" ? "" : "disabled"}>Next cycle</button>
      <button class="btn btn-sm" data-v2="reset">Reset / recovery…</button>
    </div>
    <div class="v2-actions small">Export today:
      <a class="btn btn-sm" href="/api/engine/export?format=csv&day=${today()}">CSV</a>
      <a class="btn btn-sm" href="/api/engine/export?format=xlsx&day=${today()}">Excel</a>
      <button class="btn btn-sm" data-v2="hist">Today's cycles</button></div>
    <div id="v2-hist"></div>`);
  document.querySelectorAll("[data-v2]").forEach((b) => (b.onclick = () => act(b.dataset.v2, onState)));
  if (historyLoaded) loadHistory();
}

const today = () => new Date().toISOString().slice(0, 10);

async function act(what, onState) {
  if (busy) return;
  busy = true;
  try {
    let r;
    if (what === "start") r = await api.post("/api/live/start");
    else if (what === "stop") r = await api.post("/api/engine/stop");
    else if (what === "finish") r = await api.post("/api/live/finish");
    else if (what === "clear") r = await api.post("/api/engine/confirm-box-cleared");
    else if (what === "next") r = await api.post("/api/live/next");
    else if (what === "hist") { historyLoaded = true; await loadHistory(); return; }
    else if (what === "reset") {
      const reason = prompt("Reset / recovery: the current cycle is closed as FAIL (kept in history).\nReason:");
      if (!reason) return;
      const pin = prompt("Supervisor PIN (leave empty if none is configured):") || "";
      r = await api.post("/api/engine/reset", { reason, pin });
      toast("Cycle reset - recorded in the audit log");
    }
    lastKey = "";
    if (onState) onState();
  } catch (e) { toastError(e); } finally { busy = false; }
}

async function loadHistory() {
  try {
    const h = await api.get(`/api/engine/history?day=${today()}&limit=50`);
    const s = h.summary;
    const rows = h.rows.map((r) => `<tr><td>${esc(r.Time)}</td><td>${esc(r["Cycle ID"])}</td><td class="${r["Cycle Result"] === "PASS" ? "cell-good" : ""}"><b>${esc(r["Cycle Result"])}</b></td><td>${esc(r["Failure Reason"] || "")}</td><td>${esc(r["Cycle Duration (s)"])}</td></tr>`).join("");
    mount("#v2-hist", `<div class="small">${s.cycles} cycles · ${s.pass} PASS · ${s.fail} FAIL${s.pass_rate != null ? ` (${Math.round(s.pass_rate * 100)}% pass)` : ""}</div>
      <table class="tbl"><thead><tr><th>Time</th><th>Cycle</th><th>Result</th><th>Reason</th><th>s</th></tr></thead><tbody>${rows || '<tr><td colspan="5" class="muted">No cycles today.</td></tr>'}</tbody></table>`);
  } catch (e) { toastError(e); }
}
