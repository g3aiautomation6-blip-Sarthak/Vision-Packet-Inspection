import { api, uploadFiles, waitTask } from "./api.js";
import { useContext, dsv, getContext, setPageStatus } from "./app.js";
import {
  $, $$, alertBox, badge, bindRows, confirmDialog, dropzone, emptyBox, errorBox, esc, fmtTime, formDialog, html, icon,
  loadingBox, modal, mount, raw, reasonDialog, runTaskDialog, setBusy, table, tabs, toast, toastError,
} from "./ui.js";

let REG = null, SEL = null, Q = "", CAPS = null, FIT = null, FIT_NAME = "", SHOW_ALL = false, CTX_SEQ = 0;

// the SELECTED product's deployment only (what Live Inspection loads for it) - never another product's status
function renderDeployed() {
  const cx = getContext(), d = (REG?.deployments || []).find((x) => x.product_id === cx.product_id && x.variant_id === cx.variant_id);
  if (!d) { setPageStatus(null); mount("#deployed", ""); return; }
  setPageStatus(d.model ? `${d.label}: ${d.model.name} v${d.model.version} deployed` : d.engine === "poc2" ? `${d.label}: POC2 pipeline deployed` : `${d.label}: no model deployed`,
    d.model || d.engine === "poc2" ? "ok" : "warn");
  mount("#deployed", html`<div class="card-h"><h2>Deployed for ${d.label}</h2><span class="small muted">what Live Inspection loads for this product</span></div><div class="card-b">${raw(
    d.model ? `<div class="row">${badge("deployed").__raw}<b>${esc(d.model.name)} v${d.model.version}</b><span class="muted small">${esc(d.model.id)}${d.source === "production" ? " · deployed before per-product deployment (trained for this product)" : ""}</span></div>`
      : d.engine === "poc2" ? `<div class="row">${badge("deployed").__raw}<b>Proven POC2 pipeline</b></div>`
      : `<div class="row">${badge("error", "none").__raw}<span class="small muted">No deployed model — Live Inspection of ${esc(d.label)} is unavailable until a model is approved and deployed to it.</span></div>`)}</div>`);
}

async function load() {
  try { [REG, CAPS] = await Promise.all([api.get("/api/models"), api.get("/api/platform/capabilities")]); } catch (e) { mount("#deployed", errorBox(e).__raw); return false; }
  renderDeployed();
  return true;
}

async function init() {
  if (!(await load())) return;
  await useContext(async (c, prods) => {                // the shared product context: its models and deployment
    const seq = ++CTX_SEQ;
    FIT = null;
    renderDeployed();
    const p = prods.find((x) => x.id === c.product_id);
    FIT_NAME = p ? `${p.name}${p.variants.length > 1 ? " / " + (p.variants.find((v) => v.id === c.variant_id)?.name || "") : ""}` : "";
    if (c.product_id && c.variant_id) {
      try {
        const e = await api.get(`/api/inspection/engines?product_id=${encodeURIComponent(c.product_id)}&variant_id=${encodeURIComponent(c.variant_id)}`);
        if (seq !== CTX_SEQ) return;                     // another product was selected meanwhile: ignore
        FIT = Object.fromEntries((e.engines[1].models || []).map((m) => [m.id, m]));
      } catch { FIT = null; }
    }
    if (seq !== CTX_SEQ) return;
    if ($("#mlist")) { list(); const first = visibleModels()[0]; if (!visibleModels().some((m) => m.id === SEL)) { if (first) show(first.id); else mount("#mdetail", '<div class="empty"><h3>No model for this product</h3><p class="small muted">Train one with Augment &amp; Train, or tick “Show all models”.</p></div>'); } }
  });
  SEL = location.hash.replace("#", "") || null;
  tabs($("#tabs-host"), [{ id: "models", label: "Models", count: REG.models.length }, { id: "spec", label: "Identity specialist" }, { id: "hist", label: "Deployment history" }],
    "models", (id, body) => ({ models: renderModels, spec: renderSpecialists, hist: renderHistory })[id](body));
}

// ==================================================================== models
function renderModels(body) {
  body.innerHTML = `<div class="split-l" style="padding:16px;grid-template-columns:380px minmax(0,1fr)"><div class="card">
      <div class="card-h"><input type="search" id="q" placeholder="Search name, id, status…" style="flex:1;min-width:0" aria-label="Search models"><button class="btn btn-sm" id="import">${icon("upload").__raw} Import model…</button></div>
      <div class="card-b small" style="padding-top:8px;padding-bottom:8px"><label class="check"><input type="checkbox" id="all-models" ${SHOW_ALL ? "checked" : ""}> Show all models (also those that cannot inspect this product)</label></div>
      <div class="card-b flush" id="mlist"></div></div><div class="card" id="mdetail"><div class="empty"><h3>Select a model</h3></div></div></div>`;
  $("#q").value = Q;
  $("#q").oninput = () => { Q = $("#q").value.toLowerCase(); list(); };
  $("#import").onclick = importModel;
  $("#all-models").onchange = (e) => { SHOW_ALL = e.target.checked; list(); };
  list();
  const vis = visibleModels();
  const target = vis.find((m) => m.id === SEL) || vis.find((m) => m.deployed) || vis[0];
  if (target) show(target.id);
}

// the selected product's models: those that can inspect it (its packet classes) - unless "show all" is ticked
function visibleModels() {
  return REG.models.filter((m) => (SHOW_ALL || !FIT || (FIT[m.id] && FIT[m.id].compatible)) &&
    (!Q || `${m.name} ${m.id} ${m.status} v${m.version}`.toLowerCase().includes(Q)));
}

function list() {
  const rows = visibleModels(), cx = getContext();
  const here = (m) => (m.deployed_to || []).some((d) => d.product_id === cx.product_id && d.variant_id === cx.variant_id);
  mount("#mlist", table([{ label: "Ver", render: (m) => `v${m.version}` }, { label: "Name", render: (m) => m.name }, { label: "Task", render: (m) => m.task_type },
    { label: "Approval", render: (m) => badge(m.status) },
    { label: "Deployed here", render: (m) => (here(m) ? badge("deployed", "yes") : "—") },
    ...(FIT ? [{ label: `Fits ${FIT_NAME}`, render: (m) => (!FIT[m.id] ? "—" : FIT[m.id].compatible ? badge("ok", "yes") : raw(`<span title="${esc((FIT[m.id].problems || []).join("; "))}">${badge("error", "no").__raw}</span>`)) }] : []),
    { label: "Data", render: (m) => (m.dataset_version != null ? `${dsv(m.dataset_version)}` : m.origin.type) }],
  rows, { onRow: () => {}, rowClass: (m) => (m.id === SEL ? "selected" : ""), empty: FIT && !SHOW_ALL ? "No model can inspect this product yet — train one with Augment & Train." : "No models. Train one, or import a .pt file." }).__raw);
  bindRows($("#mlist"), rows, (m) => show(m.id));
}

async function show(id) {
  SEL = id; history.replaceState(null, "", `#${id}`);
  $$("#mlist tbody tr").forEach((tr) => tr.classList.remove("selected"));
  mount("#mdetail", loadingBox().__raw);
  let m;
  try { m = await api.get(`/api/models/${id}`); } catch (e) { mount("#mdetail", errorBox(e).__raw); return; }
  const tm = m.training_metrics || {}, best = tm.best_epoch || tm.best_pt_revalidated;
  // passing = every MANDATORY gate passed (PASS or PASS WITH WARNINGS); FAIL / INSUFFICIENT EVIDENCE / NOT EVALUATED never
  const EL = m.eligibility || { eligible: false, blockers: [], approve_reason: "eligibility unknown" };   // server-side policy
  mount("#mdetail", html`<div class="card-h"><h2>${m.name} v${m.version}</h2>${m.deployed ? badge("deployed") : badge(m.status)}</div>
    <div class="card-b stack">
      <div class="row">
        <a class="btn" href="/evaluation#model=${m.id}&scope=dataset_version${m.dataset_version != null ? "&version=" + m.dataset_version : ""}">${icon("chart")} Model Check</a>
        <button class="btn btn-primary" id="approve" ${raw(m.status === "candidate" ? "" : `disabled title="${esc(m.status === "approved" ? "already approved" : "only candidates can be approved")}"`)}>${icon("check")} Approve</button>
        ${m.status === "candidate" ? raw(`<button class="btn" id="outmap" title="Declare which platform class each model output is (models trained under another class taxonomy)">Class mapping…</button>`) : ""}
        <button class="btn btn-danger" id="reject" ${raw(m.status === "rejected" || (m.deployed_to || []).length ? "disabled" : "")}>${icon("x")} Reject…</button>
        <button class="btn btn-primary" id="deploy" ${raw(m.status === "approved" ? "" : 'disabled title="approve the model first"')}>Deploy to product…</button>
        ${m.task_type === "detection" && m.status !== "rejected" && !m.deployed ? raw(`<button class="btn" id="cand-test" title="Watch this model on live camera frames of a compatible product - test output only; it does not approve, deploy or change production inspection">${icon("camera").__raw} Test live (candidate)…</button>`) : ""}
      </div>
      ${raw(lifecycleHtml(EL))}
      <details id="m-diag"><summary class="small"><b>Training diagnosis</b> — training vs validation curves (development evidence)</summary><div id="m-diag-b" class="small mt-s">${loadingBox()}</div></details>
      ${(m.class_mappings || []).length ? alertBox("info", raw(`Output-class mapping: ${Object.entries(m.class_mappings[m.class_mappings.length - 1].mapping).map(([a, b]) => `<code>${esc(a)}</code> → <code>${esc(b)}</code>`).join(", ")} <span class="small muted">(${esc(m.class_mappings[m.class_mappings.length - 1].reason)}; weights unchanged)</span>`)) : ""}
      ${(m.deployed_to || []).length ? alertBox("ok", `Deployed for: ${m.deployed_to.map((x) => x.label).join(", ")} — Live Inspection of ${m.deployed_to.length > 1 ? "these products" : "this product"} loads this model.`) : ""}
      <dl class="kv"><dt>Model id</dt><dd><code>${m.id}</code></dd><dt>Capability</dt><dd>${m.task_type} · adapter <code>${m.adapter}</code>${m.preprocessing && Object.keys(m.preprocessing).length ? raw(` · <span class="small muted">${esc(JSON.stringify(m.preprocessing))}</span>`) : ""}</dd>
        <dt>State</dt><dd>${badge(m.lifecycle === "EXPERIMENTAL" || m.lifecycle === "REJECTED" ? "warning" : m.lifecycle === "DEPLOYED" || m.lifecycle === "APPROVED" || m.lifecycle === "QUALIFIED" ? "ok" : "info", m.lifecycle || m.status)}${m.lifecycle === "EXPERIMENTAL" ? raw(' <span class="small">not production qualified - cannot be approved or deployed</span>') : ""}</dd>
        <dt>Qualification</dt><dd>${m.qualification ? raw(`${badge(m.qualification.qualified ? "ok" : "warning", m.qualification.qualified ? "qualified" : "not qualified").__raw} <span class="small">${esc(m.qualification.summary || "")}</span>${m.qualification.test_evaluation_id ? ` · <a href="/evaluation#id=${esc(m.qualification.test_evaluation_id)}">test evaluation</a>` : ""}`) : "not qualified yet (no Augment &amp; Train qualification on its test split)"}</dd>
        <dt>Lineage</dt><dd>${m.lineage && Object.keys(m.lineage).length ? Object.entries(m.lineage).filter(([, v]) => v != null).map(([k, v]) => `${k} ${v}`).join(" · ") : "—"}</dd>
        <dt>Artifact</dt><dd><code>${m.artifact}</code> · md5 <code>${m.md5}</code></dd>
        <dt>Origin</dt><dd>${m.origin.type}${m.training_job_id ? raw(` · job <a href="/training#job=${esc(m.training_job_id)}">${esc(m.training_job_id)}</a>`) : ""}${m.origin.source_path ? " · " + m.origin.source_path : ""}</dd>
        <dt>Dataset version</dt><dd>${m.dataset_version != null ? dsv(m.dataset_version) : "— (imported; training set " + (m.origin.note ? "documented in note" : "unknown") + ")"}</dd>
        <dt>Training config</dt><dd>${m.origin.params ? Object.entries(m.origin.params).map(([k, v]) => `${k} ${v}`).join(" · ") : "—"}</dd>
        <dt>Training metrics</dt><dd>${best ? raw(Object.entries(best).map(([k, v]) => `${esc(k)} <b>${esc(typeof v === "number" ? +v.toFixed(4) : v)}</b>`).join(" · ") + `<br><span class="small muted">${esc(tm.note || tm.source || "recorded by the training run — not an acceptance test")}</span>`) : "—"}</dd>
        <dt>Live engine</dt><dd>${m.live_detector_mode}</dd>
        <dt>Classes (${m.classes.length})</dt><dd>${raw(m.classes.map((c) => `<span class="chip">${esc(c)}</span>`).join(" "))}</dd>
        <dt>Created</dt><dd>${fmtTime(m.created_at)} by ${m.created_by}</dd>${m.origin.note ? raw(`<dt>Note</dt><dd>${esc(m.origin.note)}</dd>`) : ""}</dl>
      <div id="m-evals"><div class="section-title">Model Check results (informational)</div>${table([{ label: "When", render: (e) => fmtTime(e.at) }, { label: "Scope", render: (e) => e.scope },
        { label: "Check", render: (e) => checkBadge(e.simple_status) },
        { label: "Rule", render: (e) => raw(`<span class="small">${e.acceptance_profile ? esc(e.acceptance_profile) : `rules v${e.rules_version} <span class="muted">(history)</span>`}</span>`) },
        { label: "Data / pipeline", render: (e) => raw(`<span class="small">${esc((e.splits || ["val", "test"]).join("+"))} · ${esc(e.pipeline || "")}${e.verification_candidate ? " (candidate verification)" : ""}</span>`) },
        { label: "Failures", render: (e) => e.failures.join("; ") }], m.evaluation_reports, { onRow: () => {}, empty: "Not evaluated yet." })}</div>
      <div><div class="section-title">Compare &amp; lineage (same held-out scope)</div><div id="m-compare">${loadingBox()}</div></div>
      <div><div class="section-title">Decisions (audit)</div>${table([{ label: "When", render: (d) => fmtTime(d.at) }, { label: "Action", render: (d) => badge(d.action === "reject" ? "rejected" : d.action === "approve" ? "approved" : "deployed", d.action) },
        { label: "By", render: (d) => d.by }, { label: "Reason", render: (d) => d.reason }], [...m.decisions].reverse(), { empty: "No decision yet." })}</div></div>`);
  bindRows($("#m-evals"), m.evaluation_reports, (e) => { location.href = `/evaluation#id=${e.id}`; });
  loadCompare(m);
  $("#approve").onclick = () => approve(m);
  $("#m-diag").addEventListener("toggle", () => { if ($("#m-diag").open && !$("#m-diag").dataset.done) { $("#m-diag").dataset.done = "1"; loadDiagnosis(m); } });
  $("#cand-test")?.addEventListener("click", () => candidateTest(m));
  $("#outmap")?.addEventListener("click", () => outputMapping(m));
  $("#reject").onclick = () => decide(m, "reject");
  $("#deploy").onclick = () => deployToProduct(m);
  list();
}

async function loadCompare(m) {
  let c;
  try { c = await api.get(`/api/models/${m.id}/compare`); } catch (e) { mount("#m-compare", errorBox(e).__raw); return; }
  const classes = [...new Set(c.rows.flatMap((r) => Object.keys(r.per_class || {})))].sort();
  mount("#m-compare", html`<div class="small muted">Latest evaluation of each model on dataset ${dsv(c.dataset_version)} (val + test). The gates are the same for every model; nothing is approved or deployed from here.</div>
    ${c.note ? alertBox("warn", c.note) : ""}${c.missing.length ? alertBox("info", raw(`Not evaluated on this scope yet: ${c.missing.map(esc).join(", ")} — <a href="/evaluation#scope=dataset_version&version=${c.dataset_version}">run the evaluation</a>`)) : ""}
    ${table([{ label: "Model", render: (r) => raw(`<b>${esc(r.name)} v${r.version}</b><div class="small muted">${esc(r.role)} · ${esc(r.status)}</div>`) },
      { label: "Result", render: (r) => (r.acceptance ? badge(r.acceptance) : "—") }, { label: "Images", num: true, render: (r) => r.images ?? "—" },
      ...classes.map((k) => ({ label: k, render: (r) => { const x = (r.per_class || {})[k]; return x ? raw(`<span class="small">P ${fmtN(x.precision)} · R ${fmtN(x.recall)}</span>`) : "—"; } })),
      { label: "Lineage", render: (r) => raw(`<span class="small">${r.lineage.map((x) => `${esc(x.name)} v${x.version}${x.dataset_version != null ? ` (data ${dsv(x.dataset_version)})` : ""}`).join(" ← ")}</span>`) }], c.rows)}`);
}
function fmtN(x) { return typeof x === "number" ? x.toFixed(2) : "—"; }

async function candidateTest(m) {
  let targets;
  try { targets = await api.get(`/api/models/${encodeURIComponent(m.id)}/test-targets`); } catch (e) { toastError(e); return; }
  const ok = targets.filter((t) => t.compatible);
  const { root, close } = modal({ title: `Test ${m.name} v${m.version} live`, body: raw(`<div class="stack">
      <p class="small">Runs this model on live camera frames for a product it can detect. The output is labelled <b>CANDIDATE TEST</b>, recorded apart from production records, and never approves, deploys or replaces the production inspection.</p>
      ${ok.length ? `<label class="field"><span>Product</span><select data-t>${ok.map((t) => `<option value="${esc(t.product_id)}|${esc(t.variant_id)}">${esc(t.label)}</option>`).join("")}</select></label>` : alertBox("warn", "No compatible product: the model cannot detect every packet of any product.").__raw}
      ${targets.filter((t) => !t.compatible).map((t) => `<div class="small muted">${esc(t.label)}: not compatible — ${esc(t.reasons.join("; "))}</div>`).join("")}
      <label class="field" data-vrow hidden><span>Identity verification (optional)</span><select data-v></select></label>
      <label class="small"><input type="checkbox" data-diag> Save frames for diagnosis (1 per second, test records only — never added to a dataset)</label>
      <div data-chk></div></div>`), footer: raw(`<button class="btn" data-close>Cancel</button><button class="btn btn-primary" data-yes disabled>Open Live Inspection</button>`) });
  const diag = root.querySelector("[data-diag]");
  const sel = root.querySelector("[data-t]"), yes = root.querySelector("[data-yes]");
  const vsel = root.querySelector("[data-v]");
  const loadVerifiers = async () => {
    const [pid, vid] = sel.value.split("|");
    let vs = [];
    try { vs = await api.get(`/api/inspection/candidate-test/verifiers?product_id=${encodeURIComponent(pid)}&variant_id=${encodeURIComponent(vid)}&model_id=${encodeURIComponent(m.id)}`); } catch { vs = []; }
    vsel.innerHTML = `<option value="">YOLO only</option>${vs.map((x) => `<option value="${esc(x.calibration_id)}">YOLO + ${esc(x.classifier)} (${esc(x.status)}, calibrated ${esc(fmtTime(x.at))}${x.sufficient ? "" : ", few samples"})</option>`).join("")}`;
    root.querySelector("[data-vrow]").hidden = !vs.length;
  };
  const check = async () => {
    if (!sel) return;
    const [pid, vid] = sel.value.split("|");
    yes.disabled = true;
    try {
      const c = await api.get(`/api/inspection/candidate-test?product_id=${encodeURIComponent(pid)}&variant_id=${encodeURIComponent(vid)}&model_id=${encodeURIComponent(m.id)}${vsel.value ? `&verification_calibration=${encodeURIComponent(vsel.value)}` : ""}`);
      root.querySelector("[data-chk]").innerHTML = c.ready ? alertBox("ok", raw(`Ready · packet list r${c.revision.revision} (${esc(c.revision.status)}) · ${esc(c.verification)}${c.verification_note ? ` <div class="small">${esc(c.verification_note)}</div>` : ""}`)).__raw
        : alertBox("err", raw(`<b>Cannot be tested yet:</b><ul>${c.blockers.map((b) => `<li>${esc(b)}</li>`).join("")}</ul>`)).__raw;
      yes.disabled = !c.ready;
    } catch (e) { root.querySelector("[data-chk]").innerHTML = alertBox("err", e.message).__raw; }
  };
  if (sel) { sel.onchange = async () => { await loadVerifiers(); check(); }; vsel.onchange = check; loadVerifiers().then(check); }
  yes.onclick = () => { const [pid, vid] = sel.value.split("|"); close(); location.href = `/inspection#candidate=${encodeURIComponent(m.id)}&product=${encodeURIComponent(pid)}&variant=${encodeURIComponent(vid)}${vsel.value ? `&verifier=${encodeURIComponent(vsel.value)}` : ""}${diag.checked ? "&diag=1" : ""}`; };
}

// the registry policy's result (GET /api/models/<id>/eligibility) - this page never decides eligibility itself
const CHECK = { PASS: ["ok", "GOOD"], WARNING: ["warning", "NEEDS ATTENTION"], FAIL: ["error", "INSUFFICIENT DATA"] };
function checkBadge(s) { const c = CHECK[s]; return c ? badge(c[0], c[1]) : "—"; }

function lifecycleHtml(el) {
  const ev = el.evidence;
  const kind = ["APPROVED", "DEPLOYED"].includes(el.state) ? "ok" : el.state === "REJECTED" ? "err" : "info";
  const state = { CANDIDATE: "Candidate — can be approved", APPROVED: "Approved — not deployed (deploy it to a product to use it in Live Inspection)", DEPLOYED: "Approved and deployed", REJECTED: "Rejected" }[el.state] || el.state_text || el.state;
  const chk = el.simple ? (CHECK[el.simple.status] || ["", el.simple.status])[1] : null;
  const sm = el.simple && el.simple.metrics ? el.simple.metrics.filter((x) => x.value != null).map((x) => `${x.metric}: ${x.unit === "%" ? (100 * x.value).toFixed(1) + " %" : x.unit === "pp" ? x.value.toFixed(1) + " points" : x.value.toFixed(3)}`).join(" · ") : "";
  return alertBox(kind, raw(`<b>${esc(state)}</b>
    <div class="small">Model Check (informational, never required): ${chk ? `<b>${esc(chk)}</b> · ${esc(ev.id)} · dataset ${esc(dsv(ev.dataset_version))} ${esc((ev.splits || ["val", "test"]).join("+"))}` : "not run"}</div>
    ${sm ? `<div class="small">${esc(sm)}</div>` : ""}
    ${(el.warnings || []).length ? `<div class="small">Needs attention: ${el.warnings.slice(0, 4).map(esc).join("; ")}</div>` : ""}
    ${(el.blockers || []).length ? `<ul class="small mt-s">${el.blockers.slice(0, 8).map((b) => `<li>${esc(b.gate || "")}: ${esc(b.detail || "")}${b.next_step ? ` <span class="muted">→ ${esc(b.next_step)}</span>` : ""}</li>`).join("")}</ul>` : ""}`)).__raw;
}

async function loadDiagnosis(m) {
  let d;
  try { d = await api.get(`/api/models/${encodeURIComponent(m.id)}/diagnostics`); } catch (e) { mount("#m-diag-b", errorBox(e).__raw); return; }
  if (!d.available) { mount("#m-diag-b", `<span class="muted">${esc(d.reason)}</span>`); return; }
  const sev = { ok: "ok", info: "info", warning: "warn", error: "err" };
  const rows = d.curves.filter((c, i) => i % Math.max(1, Math.round(d.curves.length / 12)) === 0 || i === d.curves.length - 1);
  const f = (x) => (x == null ? "—" : x.toFixed(3));
  mount("#m-diag-b", `${d.signals.map((s) => alertBox(sev[s.severity] || "info", raw(`<b>${esc(s.signal)}</b> — ${esc(s.evidence)}<div class="small">${esc(s.meaning)}${s.next_step ? ` → ${esc(s.next_step)}` : ""}</div>`)).__raw).join("")}
    <div class="muted">${esc(d.note)} · ${d.epochs} epochs · saved checkpoint: epoch ${esc(d.best_epoch ?? "?")}</div>
    <table class="tbl mt-s"><thead><tr><th>Epoch</th><th class="num">train box / cls loss</th><th class="num">val box / cls loss</th><th class="num">val P / R</th><th class="num">val mAP50</th><th class="num">val mAP50-95</th></tr></thead><tbody>
    ${rows.map((c) => `<tr${c.epoch === d.best_epoch ? ' class="selected"' : ""}><td>${c.epoch}</td><td class="num">${f(c.train_box)} / ${f(c.train_cls)}</td><td class="num">${f(c.val_box)} / ${f(c.val_cls)}</td><td class="num">${f(c.precision)} / ${f(c.recall)}</td><td class="num">${f(c.map50)}</td><td class="num">${f(c.map50_95)}</td></tr>`).join("")}</tbody></table>`);
}

async function approve(m) {
  // immediate: the user's click approves the candidate (Model Check is informational). Approval never deploys.
  try { await api.post(`/api/models/${m.id}/approve`, {}); toast("Model approved — deploy it to a product to use it in Live Inspection"); await load(); show(m.id); }
  catch (e) { toastError(e); }
}

// Deploy to ONE product: every product is listed with ITS OWN checks (another product's recipe never blocks this one);
// failing checks name the check or optional feature that causes them; compatible products can be chosen.
async function deployToProduct(m) {
  let targets;
  try { targets = await api.get(`/api/models/${m.id}/deploy-targets`); } catch (e) { toastError(e); return; }
  const ok = targets.filter((t) => t.compatible);
  const now = (t) => (t.current ? `${t.current.name} v${t.current.version}` : t.current_engine === "poc2" ? "POC2 pipeline" : "none");
  const fix = (t, c) => (c.check === "recipe" ? ` <a href="/products#${encodeURIComponent(t.product_id)}">Configure the packet list…</a>`
    : c.check === "verification" ? ` <a href="/products#${encodeURIComponent(t.product_id)}">Identity verification…</a>` : "");
  const rows = targets.map((t) => `<tr data-t="${esc(t.product_id)}|${esc(t.variant_id)}"><td><b>${esc(t.label)}</b>${t.trained_for ? ' <span class="small muted">(trained for it)</span>' : ""}<div class="small muted">now: ${esc(now(t))}</div></td>
    <td>${t.compatible ? badge("ok", "can deploy").__raw : badge("error", "cannot").__raw}
      ${t.checks.filter((c) => !c.ok).map((c) => `<div class="small"><b>${esc(c.label)}${c.optional ? " (optional feature)" : ""}:</b> ${c.messages.map(esc).join("; ")}${fix(t, c)}</div>`).join("")}
      ${(t.warnings || []).filter((w) => /identity verification|detector-only/.test(w)).map((w) => `<div class="small cell-warn">⚠ ${esc(w)}</div>`).join("")}</td></tr>`).join("");
  const r = await formDialog({ title: `Deploy ${m.name} v${m.version}`, size: "wide",
    intro: `<p class="small muted">Only the chosen product is checked and changed: Live Inspection of it then loads this model automatically; other products keep their deployments. A running live session is closed first.</p>
      <table class="tbl"><thead><tr><th>Product</th><th>Checks for this product</th></tr></thead><tbody>${rows}</tbody></table>
      ${ok.length ? "" : '<p class="small"><b>No product can use this model yet</b> — the reasons are listed per product above.</p>'}`,
    fields: ok.length ? [{ name: "target", label: "Deploy to", type: "select", value: `${ok[0].product_id}|${ok[0].variant_id}`, full: true,
      options: ok.map((t) => ({ value: `${t.product_id}|${t.variant_id}`, label: `${t.label}${t.trained_for ? " (trained for it)" : ""} — now: ${now(t)}` })) }] : [],
    submitText: ok.length ? "Deploy" : "Close",
    onSubmit: (x) => { if (!ok.length) return Promise.resolve(null); const [pid, vid] = x.target.split("|"); return api.post(`/api/models/${m.id}/deploy`, { product_id: pid, variant_id: vid }); } });
  if (r) { toast("Model deployed"); await load(); show(m.id); }
}

async function outputMapping(m) {
  let classes;
  try { classes = (await api.get("/api/classes")).map((c) => c.name); } catch (e) { toastError(e); return; }
  const outs = m.weights_classes || m.classes;
  const r = await formDialog({ title: `Class mapping — ${m.name} v${m.version}`, size: "wide",
    intro: `<p class="small muted">Declare which platform class each model OUTPUT is, when the model was trained under another class taxonomy (the same physical objects with other names). Without a mapping the evaluation reports NOT EVALUATED (configuration), never a model failure. The weights are not modified; the decision is recorded with your reason and can be changed while the model is a candidate. Never map different physical objects onto one class.</p>`,
    fields: [...outs.map((o, i) => ({ name: `o${i}`, label: o, type: "select", value: m.classes[i] !== o ? m.classes[i] : "",
      options: [{ value: "", label: `(keep: ${o})` }].concat(classes.map((c) => ({ value: c, label: c }))) })),
      { name: "reason", label: "Reason / evidence (e.g. the source's own class table)", required: true, full: true }],
    submitText: "Save mapping",
    onSubmit: (x) => api.post(`/api/models/${m.id}/output-mapping`, { reason: x.reason, mapping: Object.fromEntries(outs.map((o, i) => [o, x[`o${i}`] || null])) }) });
  if (r) { toast("Output mapping saved — re-run the evaluation"); await load(); show(m.id); }
}

async function decide(m, action) {
  const dep = REG.models.find((x) => x.id === (REG.deployed_by_task || {})[m.task_type]);
  const msg = { reject: `Reject ${m.name} v${m.version}? It stays recorded but can never be deployed.`,
    deploy: `Deploy ${m.name} v${m.version} to production? Currently deployed: ${dep ? `${dep.name} v${dep.version}` : "none"}. A running live session is closed. Live engine: ${m.live_detector_mode}.`,
    rollback: `Roll back production to ${m.name} v${m.version}? Currently deployed: ${dep ? `${dep.name} v${dep.version}` : "none"}.` }[action];
  if (action !== "reject" && !(await confirmDialog({ title: action === "deploy" ? "Deploy model" : "Roll back", message: msg, confirmText: "Continue" }))) return;
  const r = await reasonDialog({ title: { reject: "Reject model", deploy: "Deploy model", rollback: "Roll back" }[action], message: msg, danger: action === "reject",
    confirmText: { reject: "Reject", deploy: "Deploy", rollback: "Roll back" }[action] });
  if (!r) return;
  try {
    if (action === "reject") await api.post(`/api/models/${m.id}/reject`, { reason: r.reason });
    else await api.post(`/api/models/${m.id}/deploy`, { reason: r.reason, rollback: action === "rollback" });
    toast({ reject: "Model rejected", deploy: "Model deployed", rollback: "Rolled back" }[action]);
    await load(); show(m.id);
  } catch (e) { toastError(e); }
}

function importModel() {
  const ads = CAPS.adapters.filter((a) => a.available);
  const { root, close } = modal({ title: "Import model", body: raw(`<div class="stack"><p class="small muted">Registered as a CANDIDATE through its model adapter (class names read from the weights or their config.json). Its training images are unknown unless it is a recognised POC2 model, so evaluations note that results may be optimistic.</p>
    <label class="field"><span>Model type (adapter)</span><select data-ad>${ads.map((a) => `<option value="${esc(a.id)}">${esc(a.label)} — ${esc(a.task_type)} (${a.suffixes.join(", ")})</option>`).join("")}</select></label>
    <label class="field"><span>Name</span><input type="text" data-name placeholder="model name"></label><div class="dropzone" data-dz tabindex="0">${icon("upload").__raw}<div>Drop the weights (+ config.json for ONNX) or click</div></div><div data-out></div></div>`) });
  dropzone(root.querySelector("[data-dz]"), { accept: ".pt,.onnx,.json", multiple: true, onFiles: async (files) => {
    try {
      const up = await uploadFiles("model", files);
      if (!up.saved) throw new Error(up.rejected.join("; ") || "no model file");
      const t = await waitTask(await api.post("/api/models/import", { upload_id: up.upload_id, adapter: root.querySelector("[data-ad]").value, name: root.querySelector("[data-name]").value || null }));
      close(); toast(`Registered candidate v${t.result.version} (${t.result.classes} classes)`); await load(); renderModels($("[data-tabbody]"));
    } catch (e) { root.querySelector("[data-out]").innerHTML = alertBox("err", e.message).__raw; }
  } });
}

// ==================================================================== specialists
async function renderSpecialists(body) {
  body.innerHTML = `<div class="card-b stack">${alertBox("info", "An identity specialist is an optional crop classifier that re-checks the detector's boxes of the classes bound to it (Products → packet type) and is fused with the detector. The POC2 P2/P3 MobileNet ONNX is kept unchanged as BASELINE and stays recoverable. A new specialist is a CANDIDATE until a full-pipeline evaluation run WITH it is VALIDATED and it is approved.").__raw}
    <div class="row end"><button class="btn" id="sp-import">${icon("upload").__raw} Register ONNX…</button></div><div id="sp-list">${loadingBox().__raw}</div></div>`;
  $("#sp-import").onclick = importSpecialist;
  let d, evs;
  try { [d, evs] = await Promise.all([api.get("/api/specialists"), api.get("/api/evaluations")]); } catch (e) { mount("#sp-list", errorBox(e).__raw); return; }
  mount("#sp-list", table([{ label: "Name", render: (s) => s.name }, { label: "Adapter", render: (s) => `${s.adapter || "poc2_p2p3"}${(s.classes || []).length ? " · " + s.classes.join("/") : ""}` }, { label: "Status", render: (s) => (s.in_use ? raw(`${badge("in use").__raw} ${badge(s.status).__raw}`) : badge(s.status)) },
    { label: "MD5", render: (s) => raw(`<code>${esc(s.md5)}</code>`) }, { label: "Created", render: (s) => fmtTime(s.created_at) },
    { label: "Last decision", render: (s) => { const x = s.decisions[s.decisions.length - 1]; return x ? `${x.action} by ${x.by}: ${x.reason}` : "—"; } },
    { label: "", render: (s) => raw(`${s.status === "candidate" ? `<button class="btn btn-sm" data-approve="${esc(s.id)}">Approve…</button>` : ""}
      ${!s.in_use && s.status !== "rejected" ? `<button class="btn btn-sm btn-danger" data-reject="${esc(s.id)}">Reject…</button>` : ""}
      ${!s.in_use && ["approved", "baseline"].includes(s.status) ? `<button class="btn btn-sm btn-primary" data-use="${esc(s.id)}">${s.rollback_target ? "Roll back to this…" : "Use this…"}</button>` : ""}`) }],
  d.specialists, { empty: "No specialist registered (import the POC2 baseline on the Dashboard)." }).__raw);
  $$("[data-approve]").forEach((b) => b.onclick = async () => {
    const passing = evs.filter((e) => e.specialist_id === b.dataset.approve && e.passed);
    if (!passing.length) { toast("Run a full-pipeline evaluation with this specialist selected first (Evaluation page). Its mandatory gates must all pass.", "warn"); return; }
    const r = await reasonDialog({ title: "Approve specialist", message: "Approve this specialist? It is not used until you select “Use this”.", confirmText: "Approve" });
    if (r) spAct(() => api.post(`/api/specialists/${b.dataset.approve}/approve`, { reason: r.reason, evaluation_id: passing[0].id }), body);
  });
  $$("[data-reject]").forEach((b) => b.onclick = async () => {
    const r = await reasonDialog({ title: "Reject specialist", message: "Reject this specialist?", confirmText: "Reject", danger: true });
    if (r) spAct(() => api.post(`/api/specialists/${b.dataset.reject}/reject`, { reason: r.reason }), body);
  });
  $$("[data-use]").forEach((b) => b.onclick = async () => {
    const r = await reasonDialog({ title: "Use specialist", message: "Use this specialist for inspection? The previous one stays recoverable. A running live session is closed.", confirmText: "Use" });
    if (r) spAct(() => api.post(`/api/specialists/${b.dataset.use}/deploy`, { reason: r.reason }), body);
  });
}
async function spAct(fn, body) { try { await fn(); toast("Done"); renderSpecialists(body); } catch (e) { toastError(e); } }

function importSpecialist() {
  const { root, close } = modal({ title: "Register identity specialist (ONNX)", body: raw(`<div class="stack"><p class="small muted">It is loaded with its adapter to validate it. POC2 format = a 2-output (P2, P3) model loaded with POC2's own loader; ONNX classifier = any classifier with a config.json (classes, input size, preprocessing).</p>
    <label class="field"><span>Format</span><select data-ad><option value="poc2_p2p3">POC2 P2/P3 specialist format</option><option value="onnx_classifier">ONNX classifier + config.json</option></select></label>
    <label class="field"><span>Name</span><input type="text" data-name placeholder="candidate specialist"></label><div class="dropzone" data-dz tabindex="0">${icon("upload").__raw}<div>Drop the .onnx file (+ json) or click</div></div><div data-out></div></div>`) });
  dropzone(root.querySelector("[data-dz]"), { accept: ".onnx,.json", onFiles: async (files) => {
    try {
      const up = await uploadFiles("specialist", files);
      const t = await waitTask(await api.post("/api/specialists/import", { upload_id: up.upload_id, adapter: root.querySelector("[data-ad]").value, name: root.querySelector("[data-name]").value || "candidate specialist" }));
      close(); toast(`Registered specialist (md5 ${t.result.md5.slice(0, 10)})`); renderSpecialists($("[data-tabbody]"));
    } catch (e) { root.querySelector("[data-out]").innerHTML = alertBox("err", e.message).__raw; }
  } });
}

// ==================================================================== history
function renderHistory(body) {
  body.innerHTML = `<div class="card-b stack"><div class="section-title">Model deployments (per product)</div><div id="h0"></div><div class="section-title">Earlier global deployments (per task type)</div><div id="h1"></div><div class="section-title">Specialist</div><div id="h2"></div></div>`;
  mount("#h0", table([{ label: "When", render: (h) => fmtTime(h.at) }, { label: "Product", render: (h) => `${h.product_id} / ${h.variant_id}` },
    { label: "Model", render: (h) => h.model_id }, { label: "Previous", render: (h) => h.previous_model_id || "—" }, { label: "By", render: (h) => h.by }, { label: "Reason", render: (h) => h.reason }],
  REG.product_deployments || [], { empty: "Nothing deployed to a product yet." }).__raw);
  mount("#h1", table([{ label: "When", render: (h) => fmtTime(h.at) }, { label: "Task", render: (h) => h.task_type || "detection" }, { label: "Action", render: (h) => badge(h.action === "rollback" ? "interrupted" : "deployed", h.action) },
    { label: "Model", render: (h) => h.model_id }, { label: "Previous", render: (h) => h.previous_model_id || "—" }, { label: "By", render: (h) => h.by }, { label: "Reason", render: (h) => h.reason }],
  REG.history, { empty: "Nothing deployed yet." }).__raw);
  mount("#h2", table([{ label: "When", render: (h) => fmtTime(h.at) }, { label: "Action", render: (h) => h.action }, { label: "Specialist", render: (h) => h.specialist_id },
    { label: "Previous", render: (h) => h.previous || "—" }, { label: "By", render: (h) => h.by }, { label: "Reason", render: (h) => h.reason }],
  REG.specialist_history, { empty: "No specialist change." }).__raw);
}

init();
