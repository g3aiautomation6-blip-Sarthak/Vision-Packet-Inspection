import { api } from "./api.js";
import { loadCycles } from "./cycles.js";
import { getContext, products as loadProducts, setContext, dsv, setPageStatus } from "./app.js";
import {
  $, $$, alertBox, badge, checksList, confirmDialog, emptyBox, errorBox, esc, fmtNum, fmtTime, html, icon, loadingBox, modal, mount,
  raw, readHash, reasonDialog, runTaskDialog, setBusy, setHash, table, tabs, toast, toastError,
} from "./ui.js";

let MODELS = [], VERSIONS = [], PRODUCTS = [], PTS = [], SPECS = [], HIST = [], REP = null, DEPLOYED = null, CAPS = null;
const compareSel = new Set();

async function init() {
  const h = readHash();
  try {
    const [m, opt, prods, pts, specs, caps] = await Promise.all([api.get("/api/models"), api.get("/api/training/options"), loadProducts(true),
      api.get("/api/packet-types"), api.get("/api/specialists"), api.get("/api/platform/capabilities")]);
    MODELS = m.models; DEPLOYED = m.deployed_by_task || {}; VERSIONS = opt.versions; PRODUCTS = prods; PTS = pts; SPECS = specs.specialists;
    CAPS = caps;
  } catch (e) { mount("#runner", errorBox(e).__raw); return; }
  renderRunner(h);
  if (["recipe", "appearance"].includes(h.scope) || h.model) $("#adv-run").open = true;   // links from technical pages
  renderSimple();
  await loadHistory();
  if (h.id) openReport(h.id);
}

// ==================================================================== simple workflow: product -> data -> run
let RES = null;
async function renderSimple() {
  const c = getContext();
  const opts = PRODUCTS.flatMap((p) => p.variants.map((v) => `<option value="${esc(p.id)}|${esc(v.id)}" ${p.id === c.product_id && v.id === c.variant_id ? "selected" : ""}>${esc(p.name)}${p.variants.length > 1 ? " — " + esc(v.name) : ""}</option>`)).join("");
  mount("#simple", `<div class="row" style="align-items:flex-end;gap:16px;flex-wrap:wrap">
      <label class="field" style="margin:0"><span>1 · Product</span><select id="s-prod">${opts || '<option value="">No products</option>'}</select></label>
      <div class="field" style="margin:0"><span>2 · Data</span><div class="row" id="s-data"></div></div>
      <button class="btn btn-primary btn-xl" id="s-run" disabled>${icon("play").__raw} Run Model Check</button></div>
    <div class="small mt-s" id="s-info"></div>`);
  $("#s-prod").onchange = () => { const [p, v] = $("#s-prod").value.split("|"); setContext({ product_id: p, variant_id: v }); setPageStatus(null); resolveSimple(); loadHistory(); };
  $("#s-run").onclick = runSimple;
  resolveSimple();
}

async function resolveSimple() {
  const [pid, vid] = ($("#s-prod").value || "|").split("|");
  if (!pid) return;
  mount("#s-info", loadingBox("Finding the model and data for this product…").__raw);
  try { RES = await api.get(`/api/evaluation/resolve?product_id=${encodeURIComponent(pid)}&variant_id=${encodeURIComponent(vid)}`); }
  catch (e) { mount("#s-info", errorBox(e).__raw); return; }
  const r = RES, sp = r.splits;
  mount("#s-data", `<label class="check"><input type="radio" name="s-split" value="test" ${r.default_split === "test" ? "checked" : ""} ${sp.test ? "" : "disabled"}> Independent test set — recommended (${sp.test} images)</label>
    <label class="check"><input type="radio" name="s-split" value="val" ${r.default_split === "val" ? "checked" : ""} ${sp.val ? "" : "disabled"}> Validation set — for development (${sp.val} images)</label>`);
  const models = r.models;
  const mpick = models.length > 1 ? `<label class="field" style="margin:0;display:inline-flex;gap:6px;align-items:center"><span>Model</span><select id="s-model">${models.map((m) => `<option value="${esc(m.id)}">${esc(m.name)} v${m.version} · ${esc(m.deployed ? "in use" : m.status)}</option>`).join("")}</select></label>` : "";
  mount("#s-info", r.ready
    ? `<div class="row">${models.length === 1 ? `<span class="muted">Model: <b>${esc(models[0].name)} v${models[0].version}</b> (${esc(models[0].deployed ? "in use" : models[0].status)})</span>` : mpick}
       <span class="muted">· Data: dataset ${dsv(r.dataset_version)} of ${esc(r.label)} · packets ${esc(r.classes.length)}</span></div>
       ${!sp.test ? '<div class="small">This dataset has no test images yet — a validation run is useful for development, but it is not an independent result.</div>' : ""}`
    : alertBox("warn", raw(r.problems.map(esc).join("<br>"))).__raw);
  $("#s-run").disabled = !r.ready;
}

async function runSimple(ev) {
  const r = RES;
  if (!r?.ready) return;
  const split = document.querySelector('input[name="s-split"]:checked')?.value;
  if (!split) { toast("Choose the evaluation data", "warn"); return; }
  const model = $("#s-model")?.value || r.models[0].id;
  setBusy(ev.target, true);
  try {
    const t = await runTaskDialog(`Evaluating ${r.label} on its ${split === "test" ? "test" : "validation"} images`, () => api.post("/api/evaluations",
      { model_id: model, scope: { type: "dataset_version", version: r.dataset_version, splits: [split] }, include_videos: true }));
    if (t.status === "cancelled") { toast("Evaluation cancelled", "warn"); return; }
    await loadHistory();
    openReport(t.result.id);
  } catch (e) { toastError(e, "Evaluation failed: "); }
  finally { setBusy(ev.target, false); }
}

// the SIMPLE evaluation result (services/simple_eval.py, same as the Model Registry): PASS / WARNING / FAIL,
// a compact metrics table with thresholds, per-class rows (YOLO and YOLO + MobileNet separately), N/A where a metric
// does not exist. The detailed diagnostic gates stay under "View details" (informational).
const CHECK = { PASS: ["ok", "GOOD"], WARNING: ["warning", "NEEDS ATTENTION"], FAIL: ["info", "INSUFFICIENT DATA"] };
function checkBadge(s) { const c = CHECK[s]; return c ? badge(c[0], c[1]) : badge(s); }

function summaryHtml(o, r) {
  const s = r.simple;
  const ap = r.approval || {};
  if (!s) return alertBox("warn", raw(`<b>${esc(o?.headline || "")}</b>`)).__raw;
  const kind = { PASS: "ok", WARNING: "warn", FAIL: "info" }[s.status];
  const fmt = (m) => (m.value == null ? "N/A" : m.unit === "%" ? `${(100 * m.value).toFixed(1)} %` : m.unit === "pp" ? `${m.value.toFixed(1)} points` : m.unit === "ratio" ? m.value.toFixed(3) : String(m.value));
  const res = (x) => (x === "PASS" ? badge("ok", "OK").__raw : x === "WARNING" ? badge("warning", "ATTENTION").__raw : x === "N/A" ? '<span class="muted">N/A</span>' : '<span class="muted">—</span>');
  const p = (x) => (x == null ? "N/A" : `${(100 * x).toFixed(1)} %`);
  const head = s.check || { PASS: "GOOD", WARNING: "NEEDS ATTENTION", FAIL: "INSUFFICIENT DATA" }[s.status];
  return `<div class="stack">${alertBox(kind, raw(`<b style="font-size:16px">Model Check: ${esc(head)}</b> <span class="small muted">${esc(o?.product || "")} · ${esc(s.split || "")} · ${s.images ?? 0} images · ${esc(r.pipeline || "")}</span>
      <div class="small">${esc(s.reason)}</div>
      <div class="small muted">Informational only — approval in Model Registry and live inspection do not depend on this result. High accuracy or mAP alone is not proof that the model is safe for production.</div>`)).__raw}
    ${s.status === "FAIL" ? "" : `<table class="tbl"><thead><tr><th>Metric</th><th class="num">Value</th><th>Threshold</th><th>Result</th></tr></thead><tbody>
      ${s.metrics.map((m) => `<tr><td>${esc(m.metric)}</td><td class="num">${esc(fmt(m))}</td><td class="small">${esc(m.threshold)}</td><td>${res(m.result)}${m.note ? ` <span class="small muted">${esc(m.note)}</span>` : ""}</td></tr>`).join("")}</tbody></table>
    ${s.pipelines.map((pl) => `<div><div class="section-title">${esc(pl.name)} — per class</div><table class="tbl"><thead><tr><th>Class</th><th class="num">Annotated</th><th class="num">Correct</th><th class="num">False</th><th class="num">Missed</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">Difference</th><th>Result</th></tr></thead><tbody>
      ${pl.classes.map((c) => `<tr><td><code>${esc(c.class)}</code></td><td class="num">${c.gt}</td><td class="num">${c.tp}</td><td class="num">${c.fp}</td><td class="num">${c.fn}</td><td class="num">${p(c.precision)}</td><td class="num">${p(c.recall)}</td><td class="num">${c.difference_pp == null ? "N/A" : `${c.difference_pp.toFixed(1)} pts`}</td><td>${res(c.result)}${c.note ? ` <span class="small muted">${esc(c.note)}</span>` : ""}</td></tr>`).join("")}</tbody></table></div>`).join("")}`}
    ${s.warnings.length ? `<div class="small"><b>Needs attention</b><ul>${s.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul></div>` : ""}
    ${r.model_id ? `<div class="row"><a class="btn" href="/models#${esc(r.model_id)}">Open in Model Registry</a><span class="small muted">${esc(ap.model_status ? `model status: ${ap.model_status}` : "")}</span></div>` : ""}
</div>`;
}

// ==================================================================== runner
function renderRunner(h) {
  const modelOpts = MODELS.map((m) => `<option value="${esc(m.id)}">${esc(m.name)} v${m.version} · ${esc(m.task_type)} · ${Object.values(DEPLOYED).includes(m.id) ? "DEPLOYED" : esc(m.status)}</option>`).join("");
  const specIn = SPECS.find((s) => s.in_use);
  mount("#runner", MODELS.length ? `<div class="form-grid" style="grid-template-columns: repeat(4, minmax(0,1fr))">
      <label class="field"><span>Model</span><select id="e-model">${modelOpts}</select></label>
      <label class="field"><span>Scope</span><select id="e-scope"><option value="dataset_version">Dataset version (val + test) — model approval</option>
        <option value="recipe">Recipe revision — verifies the recipe</option><option value="appearance">Packet appearance revision</option></select></label>
      <label class="field"><span>Identity specialist (detection)</span><select id="e-spec"><option value="deployed">in use: ${esc(specIn ? specIn.name : "none (detector only)")}</option>
        ${SPECS.filter((s) => !s.in_use).map((s) => `<option value="${esc(s.id)}">${esc(s.name)} · ${esc(s.status)}</option>`).join("")}<option value="none">none — detector only (diagnostic)</option></select></label>
      <label class="check" style="align-self:end;height:34px"><input type="checkbox" id="e-videos" checked> include recorded cycles (live engine)</label>
    </div><div class="row mt-s" id="e-detail"></div>
    <div class="row mt-s between"><div class="small muted" id="e-crit"></div><button class="btn btn-primary" id="e-run">${icon("play").__raw} Run evaluation</button></div>`
    : emptyBox("No model registered", "Import the POC2 baseline on the Dashboard, import a model, or train one.").__raw);
  if (!MODELS.length) return;
  const sel = (id, v) => { if (v && [...$(id).options].some((o) => o.value === v)) $(id).value = v; };
  sel("#e-model", h.model || (["recipe", "appearance"].includes(h.scope) ? DEPLOYED.detection : null));
  sel("#e-scope", h.scope);
  $("#e-scope").onchange = () => scopeDetail({});
  scopeDetail(h);
  $("#e-run").onclick = run;
  const crit = () => {
    const m = MODELS.find((x) => x.id === $("#e-model").value), task = m ? m.task_type : "detection";
    const r = CAPS.requirements, t = r.task_types[task] || { acceptance: {}, evidence: {} }, prof = r.profiles;
    const dr = r.detection_rule || { profile: "precision_recall_balance_v1", max_difference_pp: 10 };
    const pr = Object.entries(prof).map(([n, p]) => `${n}: ≥ ${p.acceptance.min_eval_instances} held-out per class recommended; recipe evidence ≥ ${p.evidence.min_heldout_instances} in ≥ ${p.evidence.min_heldout_sessions} session(s)`).join(" · ");
    const det = task === "detection" ? `Detection classes: ${dr.profile} — PASS when |precision % − recall %| ≤ ${dr.max_difference_pp} points, FAIL above, NOT EVALUATED when precision or recall cannot be calculated (each class on its own). ` : "";
    mount("#e-crit", esc(`${det}${task} gates (platform_config.yaml + product requirement sets, recorded with every result): ${t.acceptance.iou ? `IoU ≥ ${t.acceptance.iou}, ` : ""}conf ≥ ${t.acceptance.conf}; verdict accuracy ≥ ${t.acceptance.min_verdict_accuracy}; false PASS ≤ ${t.acceptance.max_false_pass}; required held-out scenarios (recipes): ${(t.evidence.required_scenarios || []).join(", ") || "none"}. Profiles per class risk — ${pr}. Held-out images only.`));
  };
  $("#e-model").addEventListener("change", crit);
  crit();
}

function scopeDetail(h) {
  const s = $("#e-scope").value;
  if (s === "dataset_version") {
    const c = getContext();
    const vs = c.product_id ? VERSIONS.filter((v) => v.scope && v.scope.product_id === c.product_id && v.scope.variant_id === c.variant_id) : VERSIONS;
    mount("#e-detail", `<label class="field"><span>Dataset version</span><select id="e-version">${vs.map((v) => `<option value="${v.version}">${dsv(v.version)} · ${esc(v.scope?.label || "")} · ${esc(v.task_type)} · ${v.images} images · val ${v.split_counts.val} · test ${v.split_counts.test}</option>`).join("") || '<option value="">no version of this product — create one in Datasets</option>'}</select></label>
      <label class="field"><span>Held-out splits</span><select id="e-splits"><option value="val,test">val + test</option><option value="test">test only (independent: the trainer used val to pick the checkpoint)</option><option value="val">val only</option></select></label>`);
    if (h.version) $("#e-version").value = h.version;
    if (h.splits) $("#e-splits").value = h.splits;
  } else if (s === "recipe") {
    const opts = PRODUCTS.flatMap((p) => p.variants.map((v) => `<option value="${esc(p.id)}|${esc(v.id)}">${esc(p.name)} / ${esc(v.name)}</option>`)).join("");
    mount("#e-detail", `<label class="field"><span>Product / variant</span><select id="e-pv">${opts}</select></label><label class="field"><span>Revision</span><select id="e-rev"></select></label>`);
    const c = getContext(), key = h.p ? `${h.p}|${h.v}` : `${c.product_id}|${c.variant_id}`;
    if ([...$("#e-pv").options].some((o) => o.value === key)) $("#e-pv").value = key;   // the shared product context
    const fill = () => {
      const [pid, vid] = $("#e-pv").value.split("|"), v = PRODUCTS.find((p) => p.id === pid)?.variants.find((x) => x.id === vid);
      mount("#e-rev", (v?.revisions || []).map((r) => `<option value="${r.revision}" ${r.status === "draft" ? "disabled" : ""}>r${r.revision} · ${esc(r.status)}</option>`).join(""));
      if (h.rev) $("#e-rev").value = h.rev;
    };
    $("#e-pv").onchange = () => { h = {}; const [p, v] = $("#e-pv").value.split("|"); setContext({ product_id: p, variant_id: v }); fill(); };
    fill();
  } else {
    mount("#e-detail", `<label class="field"><span>Packet type</span><select id="e-pt">${PTS.map((p) => `<option value="${esc(p.id)}">${esc(p.code)} · ${esc(p.name)}</option>`).join("")}</select></label><label class="field"><span>Appearance</span><select id="e-arev"></select></label>`);
    if (h.pt) $("#e-pt").value = h.pt;
    const fill = () => {
      const p = PTS.find((x) => x.id === $("#e-pt").value);
      mount("#e-arev", [...(p?.appearance_revisions || [])].reverse().map((a) => `<option value="${a.rev}">r${a.rev} · ${esc(a.status)} · ${esc(a.description)}</option>`).join(""));
      if (h.arev) $("#e-arev").value = h.arev;
    };
    $("#e-pt").onchange = () => { h = {}; fill(); };
    fill();
  }
}

function currentScope() {
  const s = $("#e-scope").value;
  if (s === "dataset_version") return $("#e-version").value ? { type: s, version: +$("#e-version").value, splits: $("#e-splits").value.split(",") } : null;
  if (s === "recipe") { const [pid, vid] = ($("#e-pv").value || "|").split("|"); return $("#e-rev").value ? { type: s, product_id: pid, variant_id: vid, revision: +$("#e-rev").value } : null; }
  return $("#e-arev").value ? { type: s, packet_type_id: $("#e-pt").value, rev: +$("#e-arev").value } : null;
}

async function run(ev) {
  const scope = currentScope();
  if (!scope) { toast("Complete the scope first", "warn"); return; }
  setBusy(ev.target, true);
  try {
    const t = await runTaskDialog("Evaluating on CPU (held-out images + recorded cycles)", () => api.post("/api/evaluations",
      { model_id: $("#e-model").value, scope, specialist_id: $("#e-spec").value, include_videos: $("#e-videos").checked }));
    if (t.status === "cancelled") { toast("Evaluation cancelled", "warn"); return; }
    toast(`Evaluation finished: ${String(t.result.status).replaceAll("_", " ")}`, ["PASS", "PASS_WITH_WARNINGS", "VALIDATED"].includes(t.result.status) ? "ok" : "warn");
    await loadHistory();
    openReport(t.result.id);
  } catch (e) { toastError(e, "Evaluation failed: "); }
  finally { setBusy(ev.target, false); }
}

// ==================================================================== history / compare
async function loadHistory() {
  const c = getContext(), q = c.product_id ? `?product_id=${encodeURIComponent(c.product_id)}&variant_id=${encodeURIComponent(c.variant_id || "")}` : "";
  let h;
  try { h = await api.get(`/api/evaluations${q}`); } catch (e) { mount("#history", errorBox(e).__raw); return; }
  const now = getContext();
  if (`${now.product_id}|${now.variant_id}` !== `${c.product_id}|${c.variant_id}`) return;   // product changed meanwhile
  HIST = h;
  mount("#history", table([
    { label: "", render: (e) => raw(`<input type="checkbox" data-cmp="${esc(e.id)}" ${compareSel.has(e.id) ? "checked" : ""} aria-label="compare">`) },
    { label: "Finished", render: (e) => fmtTime(e.finished_at) }, { label: "Model", render: (e) => `v${e.model_version}` },
    { label: "Scope", render: (e) => raw(`<span class="small">${esc(e.scope.label)}</span>`) }, { label: "Result", render: (e) => (e.simple_status ? checkBadge(e.simple_status) : badge(e.status)) },
  ], HIST, { onRow: () => {}, rowClass: (e) => (REP && e.id === REP.id ? "selected" : ""), empty: "No evaluation yet." }).__raw);
  $$("#history tbody tr").forEach((tr) => tr.addEventListener("click", (ev) => { if (ev.target.matches("input")) return; openReport(HIST[+tr.dataset.i].id); }));
  $$("#history [data-cmp]").forEach((c) => c.onchange = () => {
    c.checked ? compareSel.add(c.dataset.cmp) : compareSel.delete(c.dataset.cmp);
    $("#compare").disabled = compareSel.size !== 2;
  });
  $("#compare").onclick = compare;
}

async function compare() {
  const [a, b] = await Promise.all([...compareSel].map((id) => api.get(`/api/evaluations/${id}`)));
  const classes = [...new Set([...Object.keys(a.per_class), ...Object.keys(b.per_class)])].sort();
  const d = (x, y) => (typeof x === "number" && typeof y === "number" ? raw(`<span class="${y > x ? "cell-good" : y < x ? "cell-bad" : ""}">${(y - x >= 0 ? "+" : "") + (y - x).toFixed(3)}</span>`) : "—");
  modal({ title: "Compare evaluations", size: "xwide", body: html`<p class="small muted">A = ${a.scope.label} · model v${a.model_version} · ${a.pipeline} · ${fmtTime(a.finished_at)}<br>
      B = ${b.scope.label} · model v${b.model_version} · ${b.pipeline} · ${fmtTime(b.finished_at)}</p>
    <p>A ${badge(a.acceptance.status)} → B ${badge(b.acceptance.status)}</p>
    ${a.scope.label !== b.scope.label ? alertBox("warn", "Different scopes: compare with care (different evaluation images).") : ""}
    ${table([{ label: "Class", render: (c) => raw(`<code>${esc(c)}</code>`) }, { label: "GT (A/B)", render: (c) => `${a.per_class[c]?.gt ?? 0} / ${b.per_class[c]?.gt ?? 0}` },
      { label: "Precision A", num: true, render: (c) => fmtNum(a.per_class[c]?.precision) }, { label: "Precision B", num: true, render: (c) => fmtNum(b.per_class[c]?.precision) },
      { label: "Δ", num: true, render: (c) => d(a.per_class[c]?.precision, b.per_class[c]?.precision) },
      { label: "Recall A", num: true, render: (c) => fmtNum(a.per_class[c]?.recall) }, { label: "Recall B", num: true, render: (c) => fmtNum(b.per_class[c]?.recall) },
      { label: "Δ", num: true, render: (c) => d(a.per_class[c]?.recall, b.per_class[c]?.recall) }], classes)}` });
}

// ==================================================================== report
const OUTCOME_TEXT = {
  PASS: "every mandatory gate passed on valid held-out data with the required evidence. Approval is still a separate, manual decision.",
  PASS_WITH_WARNINGS: "every mandatory gate passed, but recommended targets / statistical confidence / non-critical evidence are not met. May proceed to more testing; approval needs an explicit acknowledgement of the warnings.",
  FAIL: "a mandatory gate is conclusively not met (the whole 95 % interval is below the threshold), a false PASS occurred, or the model cannot output a required class.",
  INSUFFICIENT_EVIDENCE: "no mandatory gate is proven failed, but there are too few held-out samples (or required evidence is missing) to decide. Not a verdict on model quality.",
  NOT_EVALUATED: "the evaluation could not measure the model (technical error, class-mapping / configuration mismatch, or no held-out data). Not a verdict on model quality.",
};
const LEGACY = { VALIDATED: "PASS", FAILED: "FAIL", BLOCKED: "INSUFFICIENT_EVIDENCE" };
function outcomeOf(a) { return OUTCOME_TEXT[a.status] ? a.status : LEGACY[a.status] || (a.passed ? "PASS" : "FAIL"); }

function gatesHtml(a) {
  const order = { fail: 0, not_evaluated: 1, inconclusive: 2, insufficient: 3, warning: 4, pass: 5, not_applicable: 6 };
  const gs = [...a.gates].sort((x, y) => order[x.status] - order[y.status]);
  const val = (g) => (g.observed == null ? "—" : typeof g.observed === "number" ? `${fmtNum(g.observed)}${g.k != null ? ` <span class="small muted">(${g.k}/${g.n})</span>` : g.n != null ? ` <span class="small muted">n=${g.n}</span>` : ""}` : esc(g.observed));
  const row = (g) => `<tr><td>${badge(g.status).__raw}</td><td><b>${esc(g.gate)}</b>${g.class ? ` <code>${esc(g.class)}</code>` : ""}</td><td class="num">${val(g)}</td>
    <td class="num nowrap">${g.interval ? `${fmtNum(g.interval[0], 2)}–${fmtNum(g.interval[1], 2)}` : "—"}</td><td class="num nowrap">${g.threshold == null ? "—" : `${esc(g.comparison || "")} ${esc(g.threshold)}`}</td>
    <td>${g.level === "mandatory" ? "<b>mandatory</b>" : "recommended"}</td><td>${esc(g.category || "")}</td></tr>
    <tr class="sub"><td></td><td colspan="6" class="small muted">${g.source ? `source: ${esc(g.source)}` : ""}${g.next_step ? `${g.source ? " · " : ""}<b>next:</b> ${esc(g.next_step)}` : ""}</td></tr>`;
  const bad = gs.filter((g) => g.status !== "pass"), good = gs.filter((g) => g.status === "pass");
  const head = "<tr><th>Status</th><th>Gate · class</th><th>Observed</th><th>95 % interval</th><th>Threshold</th><th>Level</th><th>Category</th></tr>";
  return `<div class="section-title">Decision gates (${a.gates.length}) · interval = Wilson ${Math.round((a.confidence_level || 0.95) * 100)} %</div>
    <div class="table-wrap"><table class="t"><thead>${head}</thead><tbody>${bad.map(row).join("") || '<tr><td colspan="7" class="muted">no failed, undecided or warning gate</td></tr>'}</tbody></table></div>
    ${good.length ? `<details class="mt-s"><summary class="small">${good.length} passed gate(s)</summary><div class="table-wrap"><table class="t"><thead>${head}</thead><tbody>${good.map(row).join("")}</tbody></table></div></details>` : ""}`;
}
async function openReport(id) {
  mount("#report", loadingBox("Loading report…").__raw);
  try { REP = await api.get(`/api/evaluations/${id}`); } catch (e) { mount("#report", errorBox(e).__raw); return; }
  setHash({ id });
  $$("#history tbody tr").forEach((tr) => tr.classList.toggle("selected", HIST[+tr.dataset.i]?.id === id));
  const r = REP, a = r.acceptance, st = outcomeOf(a);
  const kind = { PASS: "ok", PASS_WITH_WARNINGS: "warn", FAIL: "err", INSUFFICIENT_EVIDENCE: "warn", NOT_EVALUATED: "info" }[st];
  const dsc = r.versions?.dataset_scope;
  const sst = r.simple ? checkBadge(r.simple.status).__raw : badge(st).__raw;
  setPageStatus(`Model Check: ${r.simple ? (r.simple.check || r.simple.status) : st} · model v${r.model_version}${dsc && dsc.label ? " · " + dsc.label : ""}`,
    r.simple ? ({ PASS: "ok", WARNING: "warn", FAIL: "err" }[r.simple.status] || "") : "", r.scope.label);
  mount("#report", html`<div class="card-h"><h2>${raw(sst)} ${dsc && dsc.label ? `${dsc.label} · ` : ""}${r.scope.label} · model v${r.model_version}${dsc && dsc.split_revision != null ? ` · split r${dsc.split_revision}` : ""}</h2>
      ${r.scope.type === "dataset_version" ? raw(`<a class="btn btn-sm" href="/models#${esc(r.model_id)}">Approve / reject in registry</a>`) : ""}
      ${r.scope.type === "recipe" && a.passed ? raw(`<button class="btn btn-sm btn-primary" id="verify">Verify recipe revision</button>`) : ""}
      ${r.scope.type === "appearance" && a.passed && r.model_id === DEPLOYED.detection ? raw(`<button class="btn btn-sm btn-primary" id="app-ok">Accept appearance…</button>`) : ""}
      ${r.scope.type === "appearance" && !a.passed ? raw(`<button class="btn btn-sm btn-danger" id="app-retrain">Mark needs retraining…</button>`) : ""}
      ${r.p2p3?.boxes ? raw(`<button class="btn btn-sm" id="p2p3rep">${icon("file").__raw} Save specialist report</button>`) : ""}</div>
    ${r.simple ? raw(`<div class="card-b">${summaryHtml(r.operator, r)}</div>`) : r.operator ? raw(`<div class="card-b">${alertBox("info", r.operator.headline).__raw}</div>`) : ""}
    <details id="rep-details" ${r.simple ? "" : "open"}><summary class="card-b small"><b>View details</b> — diagnostic gates (informational), per image, confusion, data quality</summary>
    <div class="card-b">${alertBox(kind, raw(`<b>${esc(st.replaceAll("_", " "))}</b> — ${esc(OUTCOME_TEXT[st])}${a.reason ? `<div class="small mt-s"><b>Why:</b> ${esc(a.reason)}</div>` : ""}<div class="small muted">${esc(a.summary)}</div>${!a.rules_version ? `<div class="small mt-s">Computed under evaluation rules v1 (stored status ${esc(a.status)}) — kept unchanged as history. Re-run the evaluation for the current rules (gates, intervals, mAP, inspection decisions).</div>` : ""}`))}</div><div id="rep-tabs"></div></details>`);
  tabs($("#rep-tabs"), [{ id: "sum", label: "Decision" }, { id: "layA", label: "Detector (A)" }, { id: "layB", label: "Inspection decisions (B)" }, { id: "cls", label: "Per class" }, ...(r.specialist_id ? [{ id: "p2p3", label: "Specialist" }] : []),
    { id: "vid", label: "Recorded cycles", count: r.videos?.length || 0 }, { id: "ev", label: "Evidence" },
    { id: "diag", label: "Diagnosis" }, { id: "dg", label: "Diagnostics" },
    { id: "img", label: "Per image", count: (r.per_image || []).filter((x) => x.errors).length },
    { id: "fail", label: "Failed scenarios", count: r.failures.length }, { id: "dq", label: "Data quality" }, { id: "rules", label: "Rule checks" }], "sum", renderTab);
  $("#verify")?.addEventListener("click", verifyRecipe);
  $("#app-ok")?.addEventListener("click", () => appearance("verified"));
  $("#app-retrain")?.addEventListener("click", () => appearance("needs_retraining"));
  $("#p2p3rep")?.addEventListener("click", async (ev) => {
    setBusy(ev.target, true);
    try { const x = await api.post(`/api/evaluations/${r.id}/p2p3-report`); toast(`Saved reports/${x.name}`); modal({ title: "Specialist conclusion", body: raw(`<p>${esc(x.conclusion)}</p><p class="small muted">Full report on Logs & Reports.</p>`) }); }
    catch (e) { toastError(e); } finally { setBusy(ev.target, false); }
  });
}

function renderTab(id, body) {
  const r = REP, a = r.acceptance, s = r.summary, v = s.verdicts;
  const pad = (x) => `<div class="card-b">${x.__raw !== undefined ? x.__raw : x}</div>`;
  if (id === "sum") {
    body.innerHTML = pad(html`${a.gates ? raw(gatesHtml(a)) : ""}<div class="grid grid-2 mt"><div class="stack">
      ${!a.gates && a.missing_evidence?.length ? alertBox("warn", raw(`<b>Missing evidence:</b><ul>${a.missing_evidence.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`)) : ""}
      ${a.gates ? "" : a.failures.length ? alertBox("err", raw(`<b>Failed criteria (full pipeline):</b><ul>${a.failures.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`)) : alertBox("ok", "All acceptance criteria met by the full pipeline.")}
      ${r.detector_acceptance && r.pipeline !== "not run" ? alertBox("info", raw(`<b>Detector-only diagnostic</b> (not used for decisions) would fail on: ${esc(r.detector_acceptance.failures.join("; ") || "nothing")}`)) : ""}
      ${r.notes.length ? alertBox("info", raw(r.notes.map(esc).join("<br>"))) : ""}</div>
      <dl class="kv"><dt>Task type</dt><dd>${r.task_type || "detection"}</dd><dt>Pipeline</dt><dd>${r.pipeline}</dd><dt>Model</dt><dd>${r.model_id} · md5 <code>${r.model_md5}</code></dd>
        <dt>Specialist</dt><dd>${r.specialist_id || "none"} ${r.specialist_md5 ? raw(`· md5 <code>${esc(r.specialist_md5)}</code>`) : ""}</dd>
        <dt>Scope</dt><dd>${r.scope.label}${r.scope.type === "dataset_version" ? " (frozen dataset version, val + test splits)" : ""}</dd>
        <dt>Held-out data</dt><dd>${s.images} images · ${s.videos_held_out ?? 0} held-out recorded cycles (+${s.videos_training ?? 0} training cycles, not evidence)</dd>
        <dt>Excluded</dt><dd>${Object.entries(r.excluded).filter(([, n]) => n).map(([k, n]) => `${n} ${k.replaceAll("_", " ")}`).join(" · ") || "none"}</dd>
        <dt>Count agreement</dt><dd>${fmtNum(s.count_agreement)}</dd>
        <dt>Inspection-cycle verdicts</dt><dd>${s.cycle_metrics && !s.cycle_metrics.available ? raw(`<b>UNAVAILABLE</b> — ${esc(s.cycle_metrics.reason)}`) : raw(`${s.verdict_cases ?? s.verdict_images} case(s)${s.cycle_metrics ? ` (${s.cycle_metrics.single_image_cases} labelled / full-arrangement image(s), ${s.cycle_metrics.image_cycles} image cycle(s), ${s.cycle_metrics.recorded_cycles} recorded cycle(s))` : ""} · correct PASS ${v.TP_PASS} · correct FAIL ${v.TN_FAIL} · <b>false PASS ${v.FALSE_PASS}</b> · false FAIL ${v.FALSE_FAIL} · UNCERTAIN ${v.UNCERTAIN ?? 0}${v.BLOCKED ? ` · BLOCKED ${v.BLOCKED}` : ""} · accuracy ${fmtNum(s.verdict_accuracy)}`)}</dd>
        ${s.image_level ? raw(`<dt>Image-level rule check</dt><dd>${s.image_level.images} image(s): ${s.image_level.agree} agree of ${s.image_level.judged ?? s.image_level.images} judged · false PASS ${s.image_level.false_pass} · false FAIL ${s.image_level.false_fail}${s.image_level.gt_undetermined ? ` · ${s.image_level.gt_undetermined} undetermined (hidden packet, no label)` : ""} <span class="small muted">— diagnostic, not cycle evidence</span></dd>`) : ""}
        ${s.cases ? raw(`<dt>Scenario cases</dt><dd>complete ${s.cases.pass} · missing ${s.cases.missing} · duplicate ${s.cases.duplicate}</dd>`) : ""}
        <dt>Reproducibility</dt><dd>${r.inputs?.images ?? "?"} image ids + annotation revisions, ${r.inputs?.videos ?? 0} video sha256 stored in the report · criteria snapshot stored</dd>
        <dt>Run</dt><dd>${fmtTime(r.finished_at)} by ${r.started_by} · ${s.seconds}s · <code>${r.id}</code></dd></dl></div>`);
  } else if (id === "layA") {
    const L = r.layer_a;
    if (!L) { body.innerHTML = pad(emptyBox("No detector layer in this report", r.task_type === "classification" ? "Classification: see Per class." : "Report from evaluation rules v1, or the evaluation did not run — re-run it.")); return; }
    const mp = L.map || { per_class: {} }, op = L.operating_point, cd = L.confidence_distribution;
    const bins = cd.bins.slice(0, -1).map((b, i) => `${b}–${cd.bins[i + 1]}`);
    body.innerHTML = pad(html`<p class="small muted">The detector alone on ${L.images} held-out images (inference: imgsz ${op.imgsz}, NMS IoU ${op.nms_iou}${op.agnostic_nms ? ", class-agnostic" : ""}). P / R at the operating point conf ≥ ${op.conf}, IoU ≥ ${op.iou}; mAP from detections ≥ ${op.map_conf} (101-point interpolation, IoU 0.50 and 0.50:0.95). A high mAP does not prove correct inspection decisions — see Layer B.</p>
      <div class="row"><span class="chip">mAP50 <b>${fmtNum(mp.map50)}</b></span><span class="chip">mAP50-95 <b>${fmtNum(mp.map50_95)}</b></span></div>
      ${table([{ label: "Class", render: ([k]) => raw(`<code>${esc(k)}</code>`) }, { label: "GT objects", num: true, render: ([, x]) => x.gt },
        { label: "P", num: true, render: ([, x]) => fmtNum(x.precision) }, { label: "R", num: true, render: ([, x]) => fmtNum(x.recall) },
        { label: "TP", num: true, render: ([, x]) => x.tp }, { label: "False det.", num: true, render: ([, x]) => x.fp }, { label: "Missed", num: true, render: ([, x]) => x.fn },
        { label: "mAP50", num: true, render: ([k]) => fmtNum(mp.per_class[k]?.map50) }, { label: "mAP50-95", num: true, render: ([k]) => fmtNum(mp.per_class[k]?.map50_95) }],
      Object.entries(L.per_class).sort())}
      <div class="section-title mt">Confidence distribution of the detector's outputs (≥ the inference floor)</div>
      ${table([{ label: "Class", render: ([k]) => raw(`<code>${esc(k)}</code>`) }, { label: "Kind", render: ([, , kind]) => kind.replace("_", " ") },
        ...bins.map((b, i) => ({ label: b, num: true, render: ([, h, kind]) => h[kind][i] || "" }))],
      Object.entries(cd.per_class).sort().flatMap(([k, h]) => ["correct", "wrong_class", "false_positive"].map((kind) => [k, h, kind])))}
      ${raw(confusionHtml({ ...r, confusion: L.confusion }))}`);
  } else if (id === "layB") {
    const I = r.inspection;
    if (!I) { body.innerHTML = pad(emptyBox("No inspection-decision layer", "Report from evaluation rules v1, or the evaluation did not run — re-run it.")); return; }
    const rows = [["Complete arrangement (should PASS)", I.complete_accepted], ["Missing packet (should FAIL)", I.missing_packet], ["Duplicate packet (should FAIL)", I.duplicate_packet], ["Other defect (should FAIL)", I.other_defect], ["FAIL-outcome class (classification)", I.fail_outcome]].filter(([n, x]) => x && (x.cases || !/Other|classification/.test(n)));
    const cv = I.coverage || {};
    const mc = I.misclassified_images;
    body.innerHTML = pad(html`<p class="small muted">${I.note}</p>
      ${I.coverage ? raw(`<p class="small">Inspection cases: <b>${cv.image_cases || 0}</b> labelled / full-arrangement image(s) · <b>${cv.image_cycles || 0}</b> image cycle(s) · <b>${cv.videos || 0}</b> recorded cycle(s). Not cases: <b>${cv.partial_images || 0}</b> partial image(s) (detector metrics only)${cv.no_recipe ? ` · ${cv.no_recipe} image(s) without a recipe` : ""}.${(cv.label_conflicts || []).length ? ` <span class="cell-bad">${cv.label_conflicts.length} label conflict(s)</span> (label contradicts the annotations — excluded).` : ""}</p>`) : ""}
      ${(r.summary.cycle_metrics && !r.summary.cycle_metrics.available) ? raw(alertBox("warn", raw(`<b>Inspection-cycle metrics UNAVAILABLE</b> — ${esc(r.summary.cycle_metrics.reason)}. Label images (Datasets → Inspection case…: complete / missing / duplicate), group the images of one physical cycle, or evaluate recorded cycles. No PASS / FAIL decision accuracy is claimed.`)).__raw) : ""}
      <div class="row"><span class="chip">cases <b>${I.verdict_cases}</b></span>${I.blocked ? raw(`<span class="chip chip-warn">BLOCKED <b>${I.blocked}</b> (not a model verdict)</span>`) : ""}<span class="chip ${I.false_pass ? "chip-bad" : ""}">false PASS <b>${I.false_pass}</b></span><span class="chip">false FAIL <b>${I.false_fail}</b></span><span class="chip">UNCERTAIN <b>${I.uncertain}</b></span><span class="chip">verdict accuracy <b>${fmtNum(I.verdict_accuracy)}</b></span>${I.defects_identified_correctly != null ? raw(`<span class="chip">defects identified correctly <b>${I.defects_identified_correctly} / ${I.defect_cases}</b></span>`) : ""}</div>
      ${rows.length ? table([{ label: "Case", render: ([n]) => n }, { label: "Cases", num: true, render: ([, x]) => x.cases }, { label: "Correct verdict", num: true, render: ([, x]) => x.correct },
        { label: "…for the right reason", num: true, render: ([, x]) => x.right_reason ?? "—" }, { label: "False PASS", num: true, render: ([, x]) => x.false_pass }, { label: "False FAIL", num: true, render: ([, x]) => x.false_fail }, { label: "UNCERTAIN", num: true, render: ([, x]) => x.uncertain }, { label: "BLOCKED", num: true, render: ([, x]) => x.blocked ?? 0 },
        { label: "Evidence", render: ([, x]) => (x.cases ? "available" : badge("insufficient", "insufficient evidence")) }], rows) : emptyBox("No verdict cases", "")}
      ${I.image_level && I.image_level.images ? raw(`<div class="section-title mt">Image-level rule check — diagnostic, not inspection-cycle evidence</div>
        <p class="small">The recipe rules on each of the <b>${I.image_level.images}</b> evaluated image(s) with a recipe (partial images included), ground truth from the image's annotations: <b>${I.image_level.agree}</b> agree (${I.image_level.right_reason} for the right reason) · <b>false PASS ${I.image_level.false_pass}</b> · false FAIL ${I.image_level.false_fail} · UNCERTAIN ${I.image_level.uncertain} · BLOCKED ${I.image_level.blocked} · ground truth: ${I.image_level.gt_pass} PASS / ${I.image_level.gt_fail} FAIL.${I.image_level.false_pass_images?.length ? ` False PASS: ${I.image_level.false_pass_images.map((x) => esc(x.name)).join(", ")}.` : ""}</p>
        <p class="small muted">A single partial image is not a packing cycle: these numbers check the counting on single images; they never decide the cycle-level gates above.</p>`) : ""}
      ${mc && mc.images ? raw(`<p class="small mt-s">Images with a <b>wrong packet classification</b>: ${mc.images} · verdicts ${mc.verdicts} · still correct ${mc.verdict_correct} · false PASS ${mc.false_pass} · false FAIL ${mc.false_fail} · UNCERTAIN ${mc.uncertain}</p>`) : ""}`);
  } else if (id === "dg") {
    body.innerHTML = pad(diagnosticsHtml(r));
  } else if (id === "cls") {
    const pd = r.per_class_detector || {};
    const bal = Object.fromEntries((((r.acceptance || {}).detection_acceptance || {}).classes || []).map((x) => [x.class, x]));
    const balCell = (k) => { const b = bal[k]; if (!b) return "—"; return raw(`${b.difference_pp == null ? "—" : `${b.difference_pp.toFixed(1)} pts`} ${badge(b.status === "pass" ? "PASS" : b.status === "fail" ? "FAIL" : "NOT_EVALUATED").__raw}`); };
    body.innerHTML = pad(html`<p class="small muted">Acceptance uses the FULL PIPELINE columns. Detector-only columns show where errors originate. mAP is computed by Ultralytics during training (see the model in the registry); this evaluation scores the operating point (IoU ≥ ${r.params.iou}, conf ≥ ${r.params.conf}).</p>
      ${table([{ label: "Class", render: ([k]) => raw(`<code>${esc(k)}</code>`) }, { label: "GT boxes", num: true, render: ([, x]) => x.gt },
        { label: "Pipeline P", num: true, render: ([, x]) => fmtNum(x.precision) },
        { label: "Pipeline R", num: true, render: ([, x]) => fmtNum(x.recall) },
        { label: "|P − R|", render: ([k]) => balCell(k) },
        { label: "Detector P", num: true, render: ([k]) => fmtNum(pd[k]?.precision) },
        { label: "Detector R", num: true, render: ([k]) => fmtNum(pd[k]?.recall) },
        { label: "TP", num: true, render: ([, x]) => x.tp }, { label: "FP", num: true, render: ([, x]) => x.fp }, { label: "FN", num: true, render: ([, x]) => x.fn },
        { label: "Profile", render: ([k]) => { const q = (r.requirements || {})[k]; return q ? raw(`<span title="${esc((q.reasons || []).join("; "))}">${esc(q.profile)}</span>`) : "—"; } },
        { label: "Model has class", render: ([, x]) => (x.supported ? "yes" : badge("error", "no")) }], Object.entries(r.per_class).sort())}`);
    if (r.confusion) body.insertAdjacentHTML("beforeend", pad(confusionHtml(r)));
  } else if (id === "diag") {
    body.innerHTML = pad(loadingBox("Diagnosing from this evaluation's evidence…"));
    renderDiagnosis(body, r);
  } else if (id === "img") {
    const rows = r.per_image || [];
    if (!rows.length) { body.innerHTML = pad(emptyBox("No per-image diagnosis", "This report predates per-image diagnosis - re-run the evaluation.")); return; }
    const kinds = (x, k) => x.outcomes.filter((o) => o.outcome === k);
    const lab = (o) => `${esc(o.gt)} → ${esc(o.pred)}`;
    body.innerHTML = pad(html`<p class="small muted">Class-agnostic matching (IoU ≥ ${r.params.iou}, conf ≥ ${r.params.conf}): a packet found with the wrong class is a <b>confusion</b>, not a miss + a false positive. Click a row for the image: green = correct, orange = wrong class, red = missed, magenta = false positive.</p>
      <div class="row"><label class="check"><input type="checkbox" id="only-err" checked> only images with errors</label></div><div id="img-tbl"></div>`);
    const draw = () => {
      const list = $("#only-err").checked ? rows.filter((x) => x.errors) : rows;
      mount("#img-tbl", table([{ label: "Image", render: (x) => raw(`<b>${esc(x.name)}</b><div class="small muted">${esc(x.split)}${x.group ? " · " + esc(x.group) : " · no group"}</div>`) },
        { label: "Correct", num: true, render: (x) => x.correct },
        { label: "Wrong class", render: (x) => raw(kinds(x, "wrong_class").map((o) => `<span class="chip chip-warn">${lab(o)} ${fmtNum(o.conf, 2)}</span>`).join(" ")) },
        { label: "Missed", render: (x) => raw(kinds(x, "missed").map((o) => `<span class="chip chip-bad">${esc(o.gt)}</span>`).join(" ")) },
        { label: "False positive", render: (x) => raw(kinds(x, "false_positive").map((o) => `<span class="chip chip-bad">${esc(o.pred)} ${fmtNum(o.conf, 2)}</span>`).join(" ")) }],
      list, { onRow: () => {}, empty: "No image with errors." }).__raw);
      $$("#img-tbl tbody tr").forEach((tr) => tr.onclick = () => showDiagnosis(list[+tr.dataset.i]));
    };
    $("#only-err").onchange = draw; draw();
  } else if (id === "p2p3") {
    const p = r.p2p3;
    if (!p || !p.boxes) { body.innerHTML = pad(emptyBox("No ground truth of specialist-checked classes in this evaluation", r.task_type === "classification" ? "Identity specialists apply to detection tasks." : "")); return; }
    const labs = p.labels || Object.keys(p.final || {});
    const mat = (title, m, cols) => `<div><div class="section-title">${esc(title)}</div><table class="matrix"><tr><th>GT \\ output</th>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>${labs.map((g) => `<tr><th>${esc(g)}</th>${cols.map((c) => `<td class="${c === g ? "hit" : (m[g] || {})[c] ? "miss" : ""}">${(m[g] || {})[c] || 0}</td>`).join("")}</tr>`).join("")}</table></div>`;
    body.innerHTML = pad(html`<p class="small muted">${p.boxes} ground-truth boxes of specialist-checked classes · labels ${labs.join(", ")} · ${p.specialist_calls} specialist crops · ${fmtNum(p.specialist_ms_per_image, 2)} ms/image · ${r.specialist_status}</p>
      <div class="grid grid-3">${raw(mat("1. Detector", p.yolo, [...labs, "other", "missed"]) + mat("2. Specialist alone (ground-truth box)", p.specialist_on_gt_box, [...labs, "crop_failed"]) + mat("3. Final pipeline", p.final, [...labs, "other", "missed"]))}</div>
      ${p.fusion ? raw(`<div class="section-title mt">Identity fusion</div><p class="small">${p.fusion.decisions} specialist identity decision(s) · ${p.fusion.class_changed} changed the detector's class · ${p.fusion.lifted} raised the confidence · <b>${p.fusion.would_cross_operating_point}</b> weak detection(s) whose identity confidence crosses the operating point while the detector's existence score does not (existence score: <code>${esc(p.fusion.existence_score)}</code> — ${p.fusion.existence_score === "detector" ? "they are NOT counted as objects" : "legacy: they ARE counted"}).</p><p class="small muted">${esc(p.what || "")}</p>`) : ""}
      <div class="section-title mt">Origin of the remaining final errors</div>
      ${Object.keys(p.error_origins).length ? checksList(Object.entries(p.error_origins).map(([k, n]) => ({ level: "warning", message: `${k}: ${n}` }))) : alertBox("ok", "No remaining P2/P3 error.")}`);
  } else if (id === "vid") {
    body.innerHTML = pad(html`<p class="small muted">Each recorded cycle runs through the live engine (tracking, specialist, cycle rules). Only HELD-OUT cycles count as evidence.</p>
      ${table([{ label: "Video", render: (x) => x.name }, { label: "Role", render: (x) => badge(x.role) },
        { label: "Truth", render: (x) => (x.truth ? badge(x.truth) : "—") }, { label: "Pipeline", render: (x) => (x.predicted ? badge(x.predicted) : raw(`<span class="cell-bad">${esc(x.error || "—")}</span>`)) },
        { label: "Reasons", render: (x) => (x.reasons || []).join("; ") }, { label: "AI frames", num: true, render: (x) => x.ai_frames ?? "" },
        { label: "ms/frame", num: true, render: (x) => x.mean_ai_ms ?? "" }], r.videos || [], { empty: "No recorded cycles in this scope." })}
      ${raw((r.videos || []).filter((x) => x.packet_states).map((x) => packetStatesHtml(x.name, x.packet_states)).join(""))}`);
  } else if (id === "ev") {
    const items = r.evidence?.items || [];
    body.innerHTML = pad(items.length ? table([{ label: "Evidence", render: (x) => x.item }, { label: "Risk", render: (x) => x.risk },
      { label: "Have", num: true, render: (x) => x.have }, { label: "Need", num: true, render: (x) => x.need }, { label: "", render: (x) => badge(x.ok ? "ok" : "blocker", x.ok ? "ok" : "missing") }], items)
      : emptyBox("Evidence gates apply to recipe evaluations", "Model approval uses the dataset-version criteria; recipe verification additionally needs held-out evidence."));
  } else if (id === "fail") {
    body.innerHTML = pad(table([{ label: "Image", render: (f) => f.name }, { label: "Split", render: (f) => f.split },
      { label: "GT", render: (f) => (f.gt_verdict ? badge(f.gt_verdict) : "—") }, { label: "Predicted", render: (f) => (f.pred_verdict ? badge(f.pred_verdict) : "—") },
      { label: "Issues", render: (f) => f.issues.join("; ") }], r.failures, { onRow: () => {}, empty: "No failed scenario." }));
    $$("tbody tr", body).forEach((tr) => tr.onclick = () => showFailure(+tr.dataset.i));
  } else if (id === "dq") {
    body.innerHTML = pad(checksList(r.data_quality.length ? r.data_quality : [{ level: "ok", message: "no data-quality issues found" }]));
  } else {
    body.innerHTML = pad(r.rule_checks.length ? table([{ label: "Rule scenario", render: (c) => c.case }, { label: "Expected", render: (c) => badge(c.expect) },
      { label: "Got", render: (c) => badge(c.got) }, { label: "", render: (c) => badge(c.ok ? "ok" : "blocker", c.ok ? "ok" : "wrong") }], r.rule_checks)
      : emptyBox("Rule checks run for recipe evaluations"));
  }
}

const CAT = { data: ["warning", "data"], annotation: ["warning", "annotation"], model: ["blocker", "model"],
  configuration: ["warning", "configuration"], inference: ["blocker", "inference"], evidence: ["info", "evidence"] };

async function renderDiagnosis(body, r) {
  let d;
  try { d = await api.get(`/api/evaluations/${r.id}/diagnosis`); } catch (e) { body.innerHTML = `<div class="card-b">${errorBox(e).__raw}</div>`; return; }
  const bd = r.error_breakdown || {}, ver = r.versions || {};
  const f = (x) => `<div class="finding"><div class="row">${badge(...(CAT[x.category] || ["info", x.category])).__raw}<b>${esc(x.title)}</b><span class="small muted">${esc(x.criterion)}</span></div>
    <ul class="small">${x.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}</ul>
    <div class="small"><b>Recommended:</b><ul>${x.recommendations.map((e) => `<li>${esc(e)}</li>`).join("")}</ul></div>
    ${x.examples.length ? `<div class="small"><a class="btn btn-sm" href="/annotation#${new URLSearchParams({ ids: x.examples.join(","), id: x.examples[0] })}">Open ${x.examples.length} example image(s)</a></div>` : ""}</div>`;
  body.innerHTML = `<div class="card-b stack">
    ${alertBox(d.findings.length ? "warn" : "ok", raw(d.findings.length ? `<b>${d.findings.length} finding(s)</b> — ${Object.entries(d.categories).map(([k, n]) => `${esc(k)} ${n}`).join(" · ")}. ${esc(d.note)}` : "No failed criterion to diagnose.")).__raw}
    ${d.findings.map(f).join("")}
    <div class="section-title">Next steps (guided retraining)</div>
    <ol class="steps">${d.next_actions.map((x) => `<li><a href="${esc(x.link)}">${esc(x.action)}</a> <span class="small muted">— ${esc(x.why)}</span></li>`).join("")}</ol>
    <div class="section-title">Why errors happened, per class</div>
    <div class="table-wrap">${table([{ label: "Class", render: ([c]) => raw(`<code>${esc(c)}</code>`) }, { label: "Correct", num: true, render: ([, b]) => b.correct },
      { label: "Not detected", num: true, render: ([, b]) => b.not_detected }, { label: "Below threshold", num: true, render: ([, b]) => b.below_threshold },
      { label: "Localisation", num: true, render: ([, b]) => b.localisation },
      { label: "Wrong class", render: ([, b]) => Object.entries(b.wrong_class || {}).map(([k, n]) => `${k} ${n}`).join(", ") || "—" },
      { label: "FP background", num: true, render: ([, b]) => b.fp_background }, { label: "FP duplicate / mis-placed", num: true, render: ([, b]) => b.fp_localisation_or_duplicate },
      { label: "FP confused from", render: ([, b]) => Object.entries(b.fp_confused_from || {}).map(([k, n]) => `${k} ${n}`).join(", ") || "—" }],
    Object.entries(bd).sort()).__raw}</div>
    <div class="grid grid-2"><div><div class="section-title">By product variant</div>${table([{ label: "Variant", render: ([k]) => k }, { label: "Images", num: true, render: ([, x]) => x.images },
      { label: "Counts correct", num: true, render: ([, x]) => x.counts_correct }, { label: "Verdicts correct", render: ([, x]) => `${x.verdicts_correct}/${x.verdicts}` },
      { label: "False PASS", num: true, render: ([, x]) => x.false_pass }, { label: "Recipe rev", render: ([, x]) => x.revision ?? "—" }], Object.entries(r.per_variant || {})).__raw}</div>
    <div><div class="section-title">By required scenario</div>${table([{ label: "Scenario", render: ([k]) => k }, { label: "Cases", num: true, render: ([, x]) => x.cases },
      { label: "Correct", num: true, render: ([, x]) => x.correct }, { label: "False PASS", num: true, render: ([, x]) => x.false_pass }, { label: "Uncertain", num: true, render: ([, x]) => x.uncertain }], Object.entries(r.per_scenario || {}), { empty: "No recipe verdicts in this scope." }).__raw}</div></div>
    <div class="section-title">Exactly what was evaluated</div>
    <dl class="kv small"><dt>Model</dt><dd>${esc(ver.model ? `${ver.model.id} v${ver.model.version} · ${ver.model.adapter} · md5 ${ver.model.md5} · trained on dataset ${ver.model.dataset_version != null ? dsv(ver.model.dataset_version, true) : "?"}` : r.model_id)}</dd>
      <dt>Lineage</dt><dd>${esc(JSON.stringify((ver.model || {}).lineage || {}))}</dd><dt>Dataset version</dt><dd>${esc(dsv(ver.dataset_version))}</dd>
      <dt>Specialist</dt><dd>${esc(ver.specialist ? `${ver.specialist.id} · ${ver.specialist.adapter} · md5 ${ver.specialist.md5}` : "none")}</dd>
      <dt>Recipe</dt><dd>${esc(ver.recipe ? `r${ver.recipe.revision}` : JSON.stringify(ver.recipe_revisions_by_variant || {}))}</dd>
      <dt>Requirement sets</dt><dd>${esc(Object.values(ver.requirement_sets || {}).join(", ") || "none (profiles only)")}</dd></dl></div>`;
}

function confusionHtml(r) {
  const NONE = "(none)";
  const mat = (title, cm) => {
    const rows = Object.keys(cm).filter((k) => k !== NONE).sort().concat(cm[NONE] ? [NONE] : []);
    const cols = [...new Set(Object.values(cm).flatMap((x) => Object.keys(x)))].filter((k) => k !== NONE).sort().concat([NONE]);
    return `<div><div class="section-title">${esc(title)}</div><div class="table-wrap"><table class="matrix"><tr><th>GT \ predicted</th>${cols.map((c) => `<th>${esc(c === NONE ? "missed / none" : c)}</th>`).join("")}</tr>
      ${rows.map((g) => `<tr><th>${esc(g === NONE ? "background (FP)" : g)}</th>${cols.map((c) => { const n = (cm[g] || {})[c] || 0; return `<td class="${c === g && n ? "hit" : n ? "miss" : ""}">${n || ""}</td>`; }).join("")}</tr>`).join("")}</table></div></div>`;
  };
  return `<div class="section-title mt">Confusion (class-agnostic matching)</div><div class="grid grid-2">${mat("Full pipeline", r.confusion)}${mat("Detector only (diagnostic)", r.confusion_detector || {})}</div>`;
}

function showDiagnosis(x) {
  const o = x.outcomes;
  modal({ title: `${x.name} — ${x.split}`, size: "xwide", body: html`<div class="stack">
    <div class="small">${raw(o.map((y) => `<span class="chip ${y.outcome === "correct" ? "" : y.outcome === "wrong_class" ? "chip-warn" : "chip-bad"}">${esc(y.outcome.replace("_", " "))}: ${esc(y.gt)} → ${esc(y.pred)}${y.conf != null ? " " + fmtNum(y.conf, 2) : ""}${y.yolo_class && y.yolo_class !== y.pred ? ` (YOLO ${esc(y.yolo_class)}, specialist P(P3) ${fmtNum(y.spec_p3, 2)})` : ""}</span>`).join(" "))}</div>
    <div class="stage"><img src="/api/evaluations/${REP.id}/images/${x.image_id}/diagnosis.jpg" alt="diagnosis"></div>
    <div class="row end"><a class="btn" href="/annotation#id=${x.image_id}">Open in annotation</a></div></div>` });
}

function showFailure(i) {
  const f = REP.failures[i];
  modal({ title: `Failed scenario — ${f.name}`, size: "xwide", body: html`<div class="stack"><div>${raw(f.issues.map(esc).join("<br>"))}</div>
    <div class="small muted">green = ground truth · coloured = pipeline predictions · GT ${JSON.stringify(f.gt_counts)} · predicted ${JSON.stringify(f.pred_counts)}</div>
    <div class="stage"><img src="/api/evaluations/${REP.id}/failures/${i}/image.jpg" alt="ground truth vs predictions"></div>
    <div class="row end"><a class="btn" href="/annotation#id=${f.image_id}">Open in annotation</a></div></div>` });
}

async function verifyRecipe() {
  const s = REP.scope;
  if (!(await confirmDialog({ title: "Verify recipe", message: `Mark ${s.label} as VERIFIED with this VALIDATED evaluation? Release it in Products to make it ACTIVE.`, confirmText: "Verify" }))) return;
  try { await api.post(`/api/products/${s.product_id}/variants/${s.variant_id}/revisions/${s.revision}/verify`, { evaluation_id: REP.id }); toast("Recipe revision verified"); }
  catch (e) { toastError(e); }
}

async function appearance(status) {
  const s = REP.scope;
  const r = await reasonDialog({ title: status === "verified" ? "Accept appearance" : "Needs retraining", danger: status !== "verified",
    message: status === "verified" ? "The deployed model met the criteria on the new appearance — no retraining needed." : "The model did not meet the criteria on the new appearance.",
    confirmText: status === "verified" ? "Accept" : "Mark needs retraining" });
  if (!r) return;
  try { await api.post(`/api/packet-types/${s.packet_type_id}/appearances/${s.rev}/status`, { status, reason: r.reason, evaluation_id: REP.id }); toast("Appearance status updated"); }
  catch (e) { toastError(e); }
}

init();

// evaluation kinds A-D, dataset integrity, F1 and the detector threshold sweep (informational - the saved result and its
// operating point are unchanged)
function diagnosticsHtml(r) {
  const pct = (x) => (x == null ? "—" : `${(100 * x).toFixed(1)} %`);
  const et = r.evaluation_types || {};
  const di = r.dataset_integrity;
  const dg = r.diagnostics || {};
  const sw = (dg.threshold_sweep || {}).classes || {};
  const ths = Object.values(sw)[0]?.map((x) => x.conf) || [];
  const f1 = dg.f1_pipeline || {};
  return `<div class="stack">
    <div><div class="section-title">Evaluation kinds in this report</div><table class="tbl"><tbody>${Object.entries(et).map(([k, v]) => `<tr><td><b>${esc(k.replace("_", " "))}</b></td><td>${esc(v.status)}</td><td class="small muted">${esc(v.what)}${v.note ? " — " + esc(v.note) : ""}</td></tr>`).join("") || '<tr><td class="muted">not recorded (report written before the evaluation contract)</td></tr>'}</tbody></table></div>
    <div><div class="section-title">Dataset integrity</div>${di ? alertBox(di.independence === "verified" ? "ok" : di.independence === "violated" ? "err" : "warn", raw(`<b>Split independence: ${esc(di.independence)}</b> — ${esc(di.note || di.error || "")}${(di.leakage || []).length ? `<div class="small">leakage: ${esc(di.leakage.join(", "))}</div>` : ""}<div class="small">${di.blockers ?? 0} blocker(s) · ${di.warnings ?? 0} warning(s) — details: Datasets → versions → Integrity</div>`)).__raw : '<span class="muted">not recorded for this report</span>'}</div>
    <div><div class="section-title">Per-class F1 (judged pipeline)</div><table class="tbl"><thead><tr><th>Class</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th></tr></thead><tbody>${Object.entries(f1).map(([c, v]) => `<tr><td><code>${esc(c)}</code></td><td class="num">${pct(v.precision)}</td><td class="num">${pct(v.recall)}</td><td class="num">${pct(v.f1)}</td></tr>`).join("") || '<tr><td class="muted">not recorded</td></tr>'}</tbody></table></div>
    ${ths.length ? `<div><div class="section-title">Confidence-threshold sensitivity (detector alone, IoU 0.5)</div><div class="small muted">${esc(dg.threshold_sweep.note)} · operating point ${dg.threshold_sweep.operating_conf}</div>
      <table class="tbl"><thead><tr><th>Class</th>${ths.map((t) => `<th class="num">conf ≥ ${t}${t === dg.threshold_sweep.operating_conf ? " ★" : ""}</th>`).join("")}</tr></thead><tbody>
      ${Object.entries(sw).map(([c, rows]) => `<tr><td><code>${esc(c)}</code></td>${rows.map((x) => `<td class="num small">P ${pct(x.precision)} · R ${pct(x.recall)}<br><span class="${x.balance === "fail" ? "cell-bad" : "muted"}">${x.balance === "not_evaluated" ? "not evaluated" : `${(x.difference_pp ?? 0).toFixed(1)} pts ${x.balance}`}</span></td>`).join("")}</tr>`).join("")}</tbody></table></div>` : ""}
    ${diagExtraHtml(dg, pct)}
    ${r.manifest ? `<details><summary class="small">Evaluation manifest (fingerprint ${esc(r.manifest.fingerprint)})</summary><pre class="small" style="white-space:pre-wrap">${esc(JSON.stringify(r.manifest, null, 1))}</pre></details>` : ""}
  </div>`;
}

// why per-frame numbers can differ from live: threshold recommendation (validation only), recall per capture unit,
// localisation-tolerant matching, box-convention suspects and false detections on background-only images
function diagExtraHtml(dg, pct) {
  const tr = dg.threshold_recommendation, uw = dg.unit_weighted_recall || {}, lt = dg.localisation_tolerant;
  const bc = dg.box_convention, ng = dg.negative_images;
  const strict = dg.f1_detector || {};
  let h = "";
  if (tr) h += `<div><div class="section-title">Threshold recommendation (validation only — not applied)</div>${tr.available ? `<div class="small muted">${esc(tr.note)}</div><table class="tbl"><thead><tr><th>Class</th><th class="num">Instances</th><th class="num">Best conf</th><th class="num">F1 there</th><th class="num">F1 at operating point</th><th></th></tr></thead><tbody>${Object.entries(tr.classes).map(([c, v]) => `<tr><td><code>${esc(c)}</code></td><td class="num">${v.instances}</td><td class="num">${v.conf ?? "—"}</td><td class="num">${pct(v.f1)}</td><td class="num">${pct(v.operating_f1)}</td><td class="small ${v.sufficient ? "muted" : "cell-bad"}">${esc(v.note || "")}</td></tr>`).join("")}</tbody></table>` : `<span class="muted">${esc(tr.reason)}</span>`}</div>`;
  if (Object.keys(uw).length) h += `<div><div class="section-title">Recall per capture unit (each session counts once)</div><div class="small muted">A long static scene of near-identical frames dominates the frame-weighted number; live inspection confirms a packet once per cycle.</div><table class="tbl"><thead><tr><th>Class</th><th class="num">Units</th><th class="num">Instances</th><th class="num">Frame-weighted recall</th><th class="num">Unit-weighted recall</th></tr></thead><tbody>${Object.entries(uw).map(([c, v]) => `<tr><td><code>${esc(c)}</code></td><td class="num">${v.units}</td><td class="num">${v.instances}</td><td class="num">${pct(v.frame_weighted_recall)}</td><td class="num">${pct(v.unit_weighted_recall)}</td></tr>`).join("")}</tbody></table></div>`;
  if (lt) h += `<div><div class="section-title">Localisation-tolerant matching (IoU ≥ ${lt.iou})</div><div class="small muted">${esc(lt.note)}</div><table class="tbl"><thead><tr><th>Class</th><th class="num">Recall (strict)</th><th class="num">Recall (IoU ≥ ${lt.iou})</th></tr></thead><tbody>${Object.entries(lt.per_class).map(([c, v]) => `<tr><td><code>${esc(c)}</code></td><td class="num">${pct((strict[c] || {}).recall)}</td><td class="num">${pct(v.recall)}</td></tr>`).join("")}</tbody></table></div>`;
  if (bc) h += `<div><div class="section-title">Annotation box convention</div>${bc.suspects.length ? alertBox("warn", raw(`<b>${bc.suspects.length} capture unit(s) to review</b><ul class="small">${bc.suspects.map((s) => `<li><code>${esc(s.class)}</code> unit <code>${esc(String(s.unit))}</code>: detector/annotation area ${s.median_ratio} (${s.boxes} boxes; other units ${s.other_units_median ?? "—"}) — ${esc(s.reading)}</li>`).join("")}</ul><div class="small">${esc(bc.note)}</div>`)).__raw : `<span class="muted">no unit outside ${bc.range[0]}–${bc.range[1]}</span>`}</div>`;
  if (ng) h += `<div><div class="section-title">Background-only images</div>${ng.negative_images ? `${ng.with_false_detection} of ${ng.negative_images} background image(s) with a false detection (${pct(ng.rate)})` : alertBox("warn", esc(ng.note)).__raw}</div>`;
  return h;
}

// packet-by-packet result of one recorded cycle (the verdict's own per-packet records)
export function packetStatesHtml(title, ps) {
  const cls = (st) => (st === "VERIFIED" ? "cell-good" : ["MISSING", "DUPLICATE"].includes(st) ? "cell-bad" : "");
  return `<div class="mt"><div class="section-title">${esc(title)} — packet by packet</div><table class="tbl"><thead><tr><th>Packet</th><th class="num">Confirmed / required</th><th>Status</th><th class="num">Confidence</th><th>Reason</th></tr></thead><tbody>${Object.entries(ps).map(([c, x]) => `<tr><td><code>${esc(c)}</code></td><td class="num">${x.count} / ${x.required}</td><td class="${cls(x.status)}">${esc(x.status || x.state || "")}</td><td class="num">${x.confidence ? `${Math.round(x.confidence * 100)} %` : "—"}</td><td class="small">${esc(x.reason || "")}</td></tr>`).join("")}</tbody></table></div>`;
}

// cycle-level evaluation panel: loaded when opened (product = the page's product context)
document.getElementById("cyc-panel")?.addEventListener("toggle", (e) => { if (e.target.open) loadCycles(document.getElementById("cycles")); });
