import { api } from "./api.js";
import {
  $, alertBox, badge, bindRows, checksList, confirmDialog, emptyBox, errorBox, esc, fmtBytes, fmtTime, formDialog, html, icon,
  loadingBox, markdown, modal, mount, raw, readHash, runTaskDialog, setBusy, setHash, table, tabs, toast, toastError,
} from "./ui.js";
import { useContext } from "./app.js";
import { localDay } from "./engine_v2.js";

const TABS = [{ id: "reports", label: "Reports" }, { id: "records", label: "Inspection history" }, { id: "datalog", label: "Data log" }, { id: "training", label: "Training logs" },
  { id: "audit", label: "Audit trail" }, { id: "applog", label: "Application log" }, { id: "health", label: "Health" }, { id: "backup", label: "Backups" }];

// the header product / variant selector filters history, training logs and the audit trail ("All products" = no filter)
let CTX = { product_id: "", variant_id: "" }, PRODS = [], TAB = null, BODY = null, SEQ = 0;
const render = () => { SEQ++; ({ reports, records, datalog, training, audit, applog, health, backup })[TAB](BODY); };
const stale = (seq) => seq !== SEQ;                          // the product / tab changed while loading: drop the answer
const prodName = (pid) => PRODS.find((p) => p.id === pid)?.name || pid;
const varName = (pid, vid) => PRODS.find((p) => p.id === pid)?.variants.find((v) => v.id === vid)?.name || vid;
const scopeText = () => (CTX.product_id ? `${prodName(CTX.product_id)}${CTX.variant_id ? " — " + varName(CTX.product_id, CTX.variant_id) : ""}` : "all products");
const today = localDay;

async function init() {
  const h = readHash();
  let started = false;
  await useContext((c, list) => { CTX = c; PRODS = list; if (started) render(); }, { allowAll: true });
  started = true;
  tabs($("#tabs-host"), TABS, h.tab || "reports", (id, body) => {
    setHash({ tab: id });
    TAB = id; BODY = body;
    render();
  });
}

// ------------------------------------------------------------------ reports
async function reports(body) {
  body.innerHTML = `<div class="card-b stack"><div class="row"><button class="btn" id="ev">${icon("file").__raw} Evidence report</button>
    <button class="btn" id="bench">${icon("cpu").__raw} Run CPU benchmark…</button><span class="small muted">P2/P3 comparison reports are saved from an evaluation report.</span></div>
    <div id="rlist">${loadingBox().__raw}</div></div>`;
  $("#ev").onclick = async () => {
    try { const t = await runTaskDialog("Building evidence report", () => api.post("/api/reports/evidence", {}), { cancellable: false }); open("reports", t.result.path); reports(body); }
    catch (e) { toastError(e); }
  };
  $("#bench").onclick = async () => {
    const v = await formDialog({ title: "CPU benchmark (this PC)", submitText: "Run",
      intro: alertBox("info", "Measures decode / YOLO / specialist / end-to-end latency, real-time video throughput through the live core, CPU and memory, and checks the failure paths. Optional: camera capture rate and training contention (starts and cancels short training jobs). Takes 1–5 minutes; the result is saved under workspace/benchmarks.").__raw,
      fields: [{ name: "images", label: "Images", type: "number", value: 40, min: 5, max: 500 },
        { name: "camera_index", label: "Camera index (empty = skip)", type: "number", value: "", min: 0, max: 9 },
        { name: "with_training", label: "Measure live throughput while a training job runs", type: "checkbox", value: false, full: true },
        { name: "failure_paths", label: "Check failure paths (camera unavailable, invalid video, corrupt model, CSV write failure)", type: "checkbox", value: true, full: true }],
      onSubmit: async (x) => x });
    if (!v) return;
    try {
      const t = await runTaskDialog("Benchmarking on this PC", () => api.post("/api/benchmark", { ...v, camera_index: v.camera_index === null ? null : v.camera_index }), { cancellable: false });
      toast(`Benchmark saved: ${t.result.checks.filter((c) => !c.ok).length} check(s) over the assumed limits`, "info");
      open("benchmarks", t.result.path); reports(body);
    } catch (e) { toastError(e); }
  };
  try {
    const list = await api.get("/api/reports");
    mount("#rlist", table([{ label: "Report", render: (r) => r.name }, { label: "Kind", render: (r) => badge("info", r.kind) },
      { label: "Folder", render: (r) => r.folder }, { label: "Saved", render: (r) => fmtTime(r.modified) }], list, { onRow: () => {}, empty: "No reports yet." }).__raw);
    bindRows($("#rlist"), list, (r) => open(r.folder, r.name));
  } catch (e) { mount("#rlist", errorBox(e).__raw); }
}
async function open(folder, name) {
  try { const r = await api.get(`/api/reports/${folder}/${name}`); modal({ title: name, size: "xwide", body: markdown(r.markdown) }); }
  catch (e) { toastError(e); }
}

// ------------------------------------------------------------------ inspection history
const HF = { range: "today", from: "", to: "", result: "" };
const shiftDay = (n) => { const d = new Date(); d.setDate(d.getDate() + n); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };
const RANGES = { today: ["Today", () => [today(), today()]], yesterday: ["Yesterday", () => [shiftDay(-1), shiftDay(-1)]],
  week: ["Last 7 days", () => [shiftDay(-6), today()]], month: ["Last 30 days", () => [shiftDay(-29), today()]], all: ["All history", () => ["", ""]] };

function packetChips(x, names) {
  return names.filter((k) => k in x.expected).map((k) => {
    const n = x.packets[k] ?? 0, q = x.expected[k], opt = x.optional.includes(k);
    const cls = !n && opt ? "opt" : n > q ? "over" : n < q && !opt ? "bad" : "ok";
    const tip = !n && opt ? "optional, not added" : `${n} of ${q}`;
    return `<span class="hist-pk ${cls}" title="${esc(k)}: ${tip}">${esc(k)}</span>`;
  }).join("");
}

async function records(body) {
  const seq = SEQ;
  const stat = (v, l, cls = "") => `<div class="op-stat ${cls}"><b>${v}</b><span>${l}</span></div>`;
  body.innerHTML = `<div class="card-b stack"><div class="row filters hist-filters">
      <div class="hist-ranges" role="group" aria-label="Period">${Object.entries(RANGES).map(([id, [l]]) => `<button class="btn btn-sm" data-range="${id}">${l}</button>`).join("")}</div>
      <label class="field"><span>From</span><input type="date" id="h-from" max="${today()}"></label>
      <label class="field"><span>To</span><input type="date" id="h-to" max="${today()}"></label>
      <label class="field"><span>Result</span><select id="h-res"><option value="">All results</option><option value="PASS">Pass</option><option value="FAIL">Fail</option><option value="OTHER">Other</option></select></label>
      <span class="grow"></span><div class="row" id="h-exports"></div></div>
    <div class="op-today hist-stats" id="h-stats"></div><div class="small muted" id="h-scope"></div><div id="h-rows">${loadingBox().__raw}</div></div>`;
  const load = async () => {
    body.querySelectorAll("[data-range]").forEach((b) => b.classList.toggle("btn-primary", b.dataset.range === HF.range));
    const q = new URLSearchParams();
    if (HF.from) q.set("from", HF.from);
    if (HF.to) q.set("to", HF.to);
    if (HF.result) q.set("result", HF.result);
    if (CTX.product_id) { q.set("product_id", CTX.product_id); if (CTX.variant_id) q.set("variant_id", CTX.variant_id); }
    $("#h-from").value = HF.from; $("#h-to").value = HF.to; $("#h-res").value = HF.result;
    try {
      const r = await api.get(`/api/history?${q}`);
      if (stale(seq)) return;
      const s = r.summary;
      mount("#h-stats", stat(s.cycles, "Inspections") + stat(s.pass, "Passed", s.pass ? "ok" : "") + stat(s.fail, "Failed", s.fail ? "bad" : "")
        + stat(s.pass_rate != null ? `${(s.pass_rate * 100).toFixed(1)}%` : "—", "Pass rate") + stat(s.mean_duration_s != null ? `${s.mean_duration_s.toFixed(1)} s` : "—", "Avg. cycle"));
      mount("#h-exports", r.total ? `<a class="btn btn-sm btn-primary" id="h-xlsx" href="/api/history/export?format=xlsx&${q}" download>${icon("download").__raw} Excel report</a><a class="btn btn-sm" id="h-csv" href="/api/history/export?format=csv&${q}" download>${icon("download").__raw} CSV</a>`
        : '<button class="btn btn-sm" disabled>Excel report</button><button class="btn btn-sm" disabled>CSV</button>');
      $("#h-scope").textContent = `${scopeText()}${s.other ? ` · ${s.other} with another result (uncertain or trial)` : ""}${r.total > r.rows.length ? ` · newest ${r.rows.length} of ${r.total} shown here, all ${r.total} are in the downloads` : ""}`;
      mount("#h-rows", table([{ label: "Date", render: (x) => raw(`<span class="hist-nowrap">${esc(new Date(`${x.date}T12:00:00`).toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" }))}</span>`) }, { label: "Time", render: (x) => x.time }, { label: "Product", render: (x) => `${x.product} / ${x.variant}` },
        { label: "Result", render: (x) => badge(x.result) }, { label: "Packets", render: (x) => raw(`<span class="hist-pks">${packetChips(x, r.packets)}</span>`) },
        { label: "Failure reason", render: (x) => x.reason || "—" }, { label: "Cycle (s)", render: (x) => (x.duration_s != null ? x.duration_s.toFixed(1) : "—") },
        { label: "Cycle ID", render: (x) => raw(`<span class="small muted hist-nowrap">${esc(x.cycle_id || "—")}</span>`) }], r.rows,
      { empty: `No inspection of ${scopeText()} in this period.` }).__raw);
    } catch (e) { mount("#h-rows", errorBox(e).__raw); mount("#h-exports", ""); }
  };
  const setRange = (id) => { HF.range = id; [HF.from, HF.to] = RANGES[id][1](); load(); };
  body.querySelectorAll("[data-range]").forEach((b) => b.onclick = () => setRange(b.dataset.range));
  const custom = () => { HF.range = "custom"; HF.from = $("#h-from").value; HF.to = $("#h-to").value; load(); };
  $("#h-from").onchange = custom; $("#h-to").onchange = custom;
  $("#h-res").onchange = () => { HF.result = $("#h-res").value; load(); };
  if (HF.range === "custom") load(); else setRange(HF.range);
}

// ------------------------------------------------------------------ data log (visual evidence: PASS / FAIL with frame + boxes)
const DF = { range: "today", from: "", to: "" };
async function datalog(body) {
  const seq = SEQ;
  body.innerHTML = `<div class="card-b stack"><div class="row filters hist-filters">
      <div class="hist-ranges" role="group" aria-label="Period">${Object.entries(RANGES).map(([id, [l]]) => `<button class="btn btn-sm" data-range="${id}">${l}</button>`).join("")}</div>
      <label class="field"><span>From</span><input type="date" id="d-from" max="${today()}"></label>
      <label class="field"><span>To</span><input type="date" id="d-to" max="${today()}"></label>
      <span class="grow"></span><div class="row" id="d-exports"></div></div>
    <div class="small muted">Every decided cycle with the frame of the decision and its packet boxes (green counted · red duplicate · orange wrong · dashed not confirmed / moved / in view). Click a card to open it.</div>
    <div id="d-body">${loadingBox().__raw}</div></div>`;
  const q = () => {
    const p = new URLSearchParams();
    if (DF.from) p.set("from", DF.from);
    if (DF.to) p.set("to", DF.to);
    if (CTX.product_id) { p.set("product_id", CTX.product_id); if (CTX.variant_id) p.set("variant_id", CTX.variant_id); }
    return p;
  };
  const card = (x) => `<button class="dl-card" type="button" data-id="${esc(x.cycle_id)}" title="${esc(x.reason)}">
      <img loading="lazy" alt="cycle ${esc(x.cycle_id)}" src="/api/engine/datalog/${encodeURIComponent(x.cycle_id)}.svg?thumb=1">
      <div class="dl-b"><span class="dl-id">${esc(x.cycle_id)}</span>
        <span class="dl-meta"><span>${esc(x.date)} ${esc(x.time)}</span>${x.duration_s != null ? `<span>· ${x.duration_s.toFixed(1)} s</span>` : ""}${x.evidence === "decision" ? "" : `<span class="dl-tag">${x.evidence === "recording" ? "frame from recording" : "no frame"}</span>`}</span>
        <span class="dl-why">${esc(x.reason || "—")}</span></div></button>`;
  const col = (kind, title, rows, total, p) => `<section class="dl-col ${kind}"><div class="dl-col-h"><h3>${title}</h3><span class="dl-n">${total}</span><span class="grow"></span>
      ${total ? `<a class="btn btn-sm" href="/api/engine/datalog/export?${p}&result=${kind.toUpperCase()}" download>${icon("download").__raw} ZIP</a>` : ""}</div>
      ${rows.length ? `<div class="dl-grid">${rows.map(card).join("")}</div>` : `<div class="card-b small muted">No ${title} cycle in this period.</div>`}
      ${total > rows.length ? `<div class="card-b small muted">Newest ${rows.length} of ${total} shown · all are in the ZIP.</div>` : ""}</section>`;
  const load = async () => {
    body.querySelectorAll("[data-range]").forEach((b) => b.classList.toggle("btn-primary", b.dataset.range === DF.range));
    $("#d-from").value = DF.from; $("#d-to").value = DF.to;
    const p = q();
    try {
      const r = await api.get(`/api/engine/datalog?${p}`);
      if (stale(seq)) return;
      const n = r.total_pass + r.total_fail;
      mount("#d-exports", n ? `<a class="btn btn-sm btn-primary" href="/api/engine/datalog/export?${p}" download>${icon("download").__raw} Export data log (ZIP)</a>`
        : '<button class="btn btn-sm" disabled>Export data log (ZIP)</button>');
      mount("#d-body", `<div class="small muted mb-s">${esc(scopeText())} · ${n} decided cycle${n === 1 ? "" : "s"} · ZIP = PASS/ and FAIL/ folders, one SVG per cycle ID + index.csv</div>
        <div class="dl-cols">${col("fail", "FAIL", r.fail, r.total_fail, p)}${col("pass", "PASS", r.pass, r.total_pass, p)}</div>`);
      body.querySelectorAll(".dl-card").forEach((b) => b.onclick = () => {
        const id = b.dataset.id, src = `/api/engine/datalog/${encodeURIComponent(id)}.svg`;
        modal({ title: `Cycle ${id}`, size: "xwide", body: raw(`<div class="dl-view"><img alt="cycle ${esc(id)}" src="${src}"></div>`),
          footer: raw(`<a class="btn btn-primary" href="${src}?download=1" download>${icon("download").__raw} Download SVG</a><button class="btn" data-close>Close</button>`) });
      });
    } catch (e) { mount("#d-body", errorBox(e).__raw); mount("#d-exports", ""); }
  };
  const setRange = (id) => { DF.range = id; [DF.from, DF.to] = RANGES[id][1](); load(); };
  body.querySelectorAll("[data-range]").forEach((b) => b.onclick = () => setRange(b.dataset.range));
  const custom = () => { DF.range = "custom"; DF.from = $("#d-from").value; DF.to = $("#d-to").value; load(); };
  $("#d-from").onchange = custom; $("#d-to").onchange = custom;
  if (DF.range === "custom") load(); else setRange(DF.range);
}

// ------------------------------------------------------------------ training logs
async function training(body) {
  const seq = SEQ, st = $("#tst")?.value || "";
  body.innerHTML = `<div class="card-b stack"><div class="row filters"><label class="field"><span>Status</span><select id="tst">${["", "running", "completed", "failed", "cancelled"].map((x) => `<option value="${x}" ${x === st ? "selected" : ""}>${x || "All"}</option>`).join("")}</select></label>
    <span class="small muted" id="tj-scope"></span></div>
    <div class="grid grid-2" style="grid-template-columns: minmax(0,380px) minmax(0,1fr)"><div id="tj">${loadingBox().__raw}</div><div id="tlog"></div></div></div>`;
  $("#tst").onchange = () => training(body);
  try {
    const all = await api.get("/api/training/jobs");
    if (stale(seq)) return;
    const jobs = all.filter((j) => (!CTX.product_id || (j.dataset_scope?.product_id === CTX.product_id && (!CTX.variant_id || j.dataset_scope?.variant_id === CTX.variant_id)))
      && (!st || j.status === st));
    $("#tj-scope").textContent = `${jobs.length} training job(s) · ${scopeText()}`;
    mount("#tj", table([{ label: "Job", render: (j) => j.name }, { label: "Status", render: (j) => badge(j.status) }, { label: "Started", render: (j) => fmtTime(j.created_at) }],
      jobs, { onRow: () => {}, empty: `No training job for ${scopeText()}.` }).__raw);
    bindRows($("#tj"), jobs, async (j) => {
      const d = await api.get(`/api/training/jobs/${j.id}`);
      mount("#tlog", html`<div class="row between"><b>${d.name}</b><a class="btn btn-sm" href="/training#job=${d.id}">Open</a></div><pre class="log mt-s">${d.log || "(empty)"}</pre>`);
    });
  } catch (e) { mount("#tj", errorBox(e).__raw); }
}

// ------------------------------------------------------------------ audit / app log
const AF = { type: "", status: "", from: "", to: "", platform: true };
async function audit(body) {
  const seq = SEQ;
  let types = [];
  try { types = await api.get("/api/audit/types"); } catch { /* the list below shows the error */ }
  if (stale(seq)) return;
  body.innerHTML = `<div class="card-b stack"><div class="row filters">
    <label class="field"><span>Event type</span><select id="a-type"><option value="">All events</option>${types.map((t) => `<option ${t === AF.type ? "selected" : ""}>${esc(t)}</option>`).join("")}</select></label>
    <label class="field"><span>Status</span><select id="a-status">${["", "failed", "passed", "approved", "rejected", "deployed", "annotated"].map((x) => `<option value="${x}" ${x === AF.status ? "selected" : ""}>${x || "Any"}</option>`).join("")}</select></label>
    <label class="field"><span>From</span><input type="date" id="a-from" value="${AF.from}" max="${today()}"></label>
    <label class="field"><span>To</span><input type="date" id="a-to" value="${AF.to}" max="${today()}"></label>
    <label class="check"><input type="checkbox" id="a-plat" ${AF.platform ? "checked" : ""}> Include platform-wide events</label></div>
    <div class="small muted" id="a-scope"></div><div id="al-audit">${loadingBox().__raw}</div></div>`;
  const load = async () => {
    Object.assign(AF, { type: $("#a-type").value, status: $("#a-status").value, from: $("#a-from").value, to: $("#a-to").value, platform: $("#a-plat").checked });
    const q = new URLSearchParams({ limit: 500, platform: AF.platform ? "1" : "0" });
    if (CTX.product_id) { q.set("product_id", CTX.product_id); if (CTX.variant_id) q.set("variant_id", CTX.variant_id); }
    for (const k of ["type", "status", "from", "to"]) if (AF[k]) q.set(k, AF[k]);
    try {
      const rows = await api.get(`/api/audit?${q}`);
      if (stale(seq)) return;
      $("#a-scope").textContent = `${rows.length}${rows.length >= 500 ? "+ (newest 500 shown)" : ""} event(s) · ${scopeText()}`;
      mount("#al-audit", table([{ label: "When", render: (r) => fmtTime(r.at) }, { label: "Event", render: (r) => r.summary },
        { label: "Product", render: (r) => (r.product_id ? `${prodName(r.product_id)}${r.variant_id ? " — " + varName(r.product_id, r.variant_id) : ""}` : raw('<span class="muted">platform</span>')) },
        { label: "User", render: (r) => r.user },
        { label: "Details", render: (r) => raw(`<details class="diag"><summary class="small">${esc(r.action)}</summary><pre class="log small">${esc(JSON.stringify(Object.fromEntries(Object.entries(r).filter(([k]) => !["summary", "type"].includes(k))), null, 1))}</pre></details>`) }],
      rows, { empty: `No matching event for ${scopeText()}.` }).__raw);
    } catch (e) { mount("#al-audit", errorBox(e).__raw); }
  };
  for (const id of ["#a-type", "#a-status", "#a-from", "#a-to", "#a-plat"]) $(id).onchange = load;
  load();
}
async function applog(body) {
  body.innerHTML = `<div class="card-b stack"><div class="row"><select id="lvl"><option value="">All levels</option><option>ERROR</option><option>WARNING</option><option>INFO</option></select>
    <button class="btn btn-sm" id="rl">${icon("refresh").__raw} Refresh</button><span class="small muted">This session's server log (also written to workspace/logs/web_&lt;date&gt;.log)</span></div><div id="al"></div></div>`;
  const load = async () => {
    try {
      const rows = await api.get(`/api/logs/app?level=${$("#lvl").value}`);
      mount("#al", table([{ label: "When", render: (r) => r.at }, { label: "Level", render: (r) => badge(r.level === "ERROR" ? "error" : r.level === "WARNING" ? "warning" : "info", r.level) },
        { label: "Message", render: (r) => raw(`<span class="small mono">${esc(r.message).slice(0, 2000)}</span>`) }], rows, { empty: "No log entries." }).__raw);
    } catch (e) { mount("#al", errorBox(e).__raw); }
  };
  $("#lvl").onchange = load; $("#rl").onclick = load; load();
}

// ------------------------------------------------------------------ health
async function health(body) {
  body.innerHTML = `<div class="card-b stack"><div class="row"><button class="btn" id="hc">${icon("shield").__raw} Run health check</button></div><div id="hr">${loadingBox().__raw}</div></div>`;
  const load = async () => {
    mount("#hr", loadingBox("Checking workspace files…").__raw);
    try {
      const h = await api.get("/api/health");
      const items = [...h.issues.map((i) => ({ level: i.level === "error" ? "blocker" : "warning", check: i.file, message: i.message })),
        ...h.settings_problems.map((m) => ({ level: "warning", check: "settings.json", message: m }))];
      mount("#hr", html`${items.length ? checksList(items) : alertBox("ok", "No storage problem: all JSON readable, referenced weights / images / videos present, deployment pointers valid, CSV rows complete.")}
        <p class="small muted">Checked ${fmtTime(h.checked_at)}. Corrupted files are skipped by listings (never crash the station) and reported here; restore them from a backup.</p>`);
    } catch (e) { mount("#hr", errorBox(e).__raw); }
  };
  $("#hc").onclick = load; load();
  ownership(body);
}

// packet-type ownership: every product uses its own packets (shared only by an explicit, recorded decision)
async function ownership(body) {
  const host = document.createElement("div");
  host.className = "card-b stack";
  host.id = "own";
  body.appendChild(host);
  let a;
  try { a = await api.get("/api/ownership/audit"); } catch (e) { mount(host, errorBox(e).__raw); return; }
  const s = a.summary, clean = !s.packet_types_to_fix && !s.packet_types_unresolved && !s.recipes && !s.annotation_groups && !s.contaminated_versions && !s.contaminated_models;
  const li = (xs, f) => xs.map((x) => `<li>${f(x)}</li>`).join("");
  mount(host, html`<div class="section-title">Packet ownership</div>
    ${clean ? alertBox("ok", "Every recipe, annotation, dataset version and model uses its own product's packets.") : raw(alertBox("warn", raw(`<b>Packets of another product are in use.</b> A packet type belongs to one product; nothing is shared unless decided explicitly.<ul class="small">
      ${li(a.packet_types.filter((t) => t.action), (t) => `${esc(t.code)} <code>${esc(t.class)}</code>: ${esc(t.action.replaceAll("_", " "))}${t.to ? ` (${esc(t.to)})` : ""} — ${esc(t.evidence)}`)}
      ${li(a.recipes, (r) => `recipe ${esc(r.product_id)}/${esc(r.variant_id)} r${r.revision} (${esc(r.status)}) uses ${r.foreign.map((x) => `${esc(x.slot)} = <code>${esc(x.class)}</code> of ${esc(x.owner || "no product")}`).join(", ")} → ${esc(r.action.replaceAll("_", " "))}`)}
      ${li(a.annotations, (e) => `${e.images} image(s) of ${esc(e.product_id)}/${esc(e.variant_id)} use <code>${esc(e.class)}</code> of ${esc(e.owner || "no product")} (${e.boxes} box(es), ${e.labels} label(s), ${e.tags} tag(s)) → ${e.action === "relabel_to_owned" ? "relabel to the product's own class (needs your confirmation)" : "UNRESOLVED - decide by hand"}: ${esc(e.evidence)}`)}
      ${li(a.dataset_versions, (v) => `dataset version ${v.version} (${esc(v.product_id)}) contains ${esc(v.foreign_classes.join(", "))} → flagged contaminated`)}
      ${li(a.models, (m) => `model ${esc(m.model_id)} → flagged contaminated (${esc(m.reason)})`)}</ul>`)).__raw)}
    ${clean ? "" : raw(`<div class="row"><button class="btn" id="own-apply">Back up and fix (no relabelling)</button><button class="btn btn-primary" id="own-apply-relabel" ${a.annotations.some((e) => e.action === "relabel_to_owned") ? "" : "disabled"}>Back up, fix and relabel annotations…</button></div>
      <div class="small muted">Every touched file is copied to workspace/backups/ownership_&lt;time&gt; first. Relabelling writes NEW annotation revisions (history kept). Frozen dataset versions and models are never changed - only flagged.</div>`)}`);
  for (const [id, relabel] of [["#own-apply", false], ["#own-apply-relabel", true]]) {
    const b = $(id);
    if (!b) continue;
    b.onclick = async () => {
      if (!(await confirmDialog({ title: "Packet ownership", message: relabel ? "Back up, give every product its own packet types and relabel the listed annotations to the product's own classes (new revisions)?" : "Back up and give every product its own packet types (annotations stay as they are and remain listed)?", confirmText: "Apply" }))) return;
      setBusy(b, true);
      try { const r = await api.post("/api/ownership/apply", { confirm_relabel: relabel, reason: relabel ? "packet ownership migration (annotations relabelled)" : "packet ownership migration" }); toast(`${r.actions.length} change(s); backup ${r.backup}`); host.remove(); ownership(body); }
      catch (e) { toastError(e); setBusy(b, false); }
    };
  }
}

// ------------------------------------------------------------------ backups
async function backup(body) {
  body.innerHTML = `<div class="card-b stack"><div class="row"><button class="btn btn-primary" id="mk">${icon("save").__raw} Create backup</button><span class="small muted" id="bdir"></span></div>
    ${alertBox("info", raw("A backup contains catalog, recipe revisions, dataset images / annotations / history / versions / videos, every detector and specialist version, the deployment registry, evaluation reports, CSV records and the audit log, with a SHA-256 manifest. <b>Restore</b> writes into a NEW folder (never over the workspace); switching the workspace to it is a deliberate step (Settings → workspace path / POC_PLATFORM_WORKSPACE).")).__raw}
    <div id="bl">${loadingBox().__raw}</div></div>`;
  $("#mk").onclick = async (ev) => {
    setBusy(ev.target, true);
    try { const t = await runTaskDialog("Creating and verifying backup", () => api.post("/api/backups")); toast(`Backup ${t.result.path}: ${t.result.files} files, ${fmtBytes(t.result.bytes)}, checksums verified`); backup(body); }
    catch (e) { toastError(e, "Backup failed: "); } finally { setBusy(ev.target, false); }
  };
  try {
    const b = await api.get("/api/backups");
    $("#bdir").textContent = `Backup folder: ${b.dir}`;
    mount("#bl", table([{ label: "Backup", render: (x) => x.name }, { label: "Size", render: (x) => fmtBytes(x.bytes) }, { label: "Created", render: (x) => fmtTime(x.modified) },
      { label: "", render: (x) => raw(`<button class="btn btn-sm" data-verify="${esc(x.name)}">Verify</button> <button class="btn btn-sm" data-restore="${esc(x.name)}">Restore to new folder…</button>`) }],
    b.backups, { empty: "No backup yet." }).__raw);
    body.querySelectorAll("[data-verify]").forEach((btn) => btn.onclick = async () => {
      setBusy(btn, true);
      try { const r = await api.post(`/api/backups/${btn.dataset.verify}/verify`); r.ok ? toast(`${btn.dataset.verify}: ${r.files} files, all checksums OK`) : toast(`DAMAGED: ${r.problems.slice(0, 3).join("; ")}`, "err"); }
      catch (e) { toastError(e); } finally { setBusy(btn, false); }
    });
    body.querySelectorAll("[data-restore]").forEach((btn) => btn.onclick = async () => {
      if (!(await confirmDialog({ title: "Restore backup", message: `Restore ${btn.dataset.restore} into a NEW folder next to the backups? The current workspace is not touched.`, confirmText: "Restore" }))) return;
      try { const t = await runTaskDialog("Restoring + verifying", () => api.post(`/api/backups/${btn.dataset.restore}/restore`)); modal({ title: "Restored", body: raw(`<p>Restored and verified ${t.result.files} files into:</p><p><code>${esc(t.result.restored_to)}</code></p><p class="small muted">To use it: stop the server, set POC_PLATFORM_WORKSPACE (or workspace: in platform_config.yaml) to this folder, start again and run the health check.</p>`) }); }
      catch (e) { toastError(e); }
    });
  } catch (e) { mount("#bl", errorBox(e).__raw); }
}

init();
