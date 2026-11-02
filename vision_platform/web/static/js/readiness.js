// Readiness & versions: actionable checks (status, count, reason, affected records, recommended action) and an
// inline repair panel. A repair is reported as fixed only after the backend saved it AND a re-run readiness check
// no longer lists the image.
import { dsv, loadVersionLabels } from "./app.js";
import { api, ApiError, waitTask } from "./api.js";
import {
  $, $$, alertBox, badge, confirmDialog, emptyBox, errorBox, esc, fmtTime, formDialog, html, icon, loadingBox, markdown, modal, mount, raw,
  runTaskDialog, setBusy, table, toast, toastError,
} from "./ui.js";

const IMAGE_CHECKS = new Set(["label validity", "label completeness", "tag consistency", "annotation backlog"]);
const ST = { PASS: ["ok", "PASS"], WARNING: ["warning", "WARNING"], BLOCKED: ["blocker", "BLOCKED"] };
let REP = null, OPEN = new Set(), AUTO = false, PTS = [], CLASSES = [], ENV = {}, TASK = "detection", TASKS = [];

const sq = () => { const s = ENV.scope?.() || {}; return s.product_id ? `&product_id=${encodeURIComponent(s.product_id)}&variant_id=${encodeURIComponent(s.variant_id)}` : ""; };
const sb = () => { const s = ENV.scope?.() || {}; return s.product_id ? { product_id: s.product_id, variant_id: s.variant_id } : {}; };

export async function renderReadiness(body, h, env) {
  ENV = env;
  body.innerHTML = `<div class="card-b stack">
      <div class="row between"><h2>Training readiness</h2><div class="row"><label class="field" style="margin:0"><span class="sr-only">Task type</span><select id="r-task" aria-label="Task type"></select></label><button class="btn" id="ev-rep">${icon("file").__raw} Evidence report</button>
      <button class="btn btn-primary" id="run-ready">${icon("refresh").__raw} Run check</button></div></div>
      <div class="small muted">${env.scope?.()?.label ? `Product: <b>${esc(env.scope().label)}</b> — only its dataset is checked and frozen` : "No product selected: the workspace's dataset (refused when several products have data)"} · classes: <span id="tclasses"></span> · requirements per class come from its requirement profile (Settings)</div>
      <div id="ready">${loadingBox().__raw}</div><div id="repair"></div></div>
    <div class="card-b stack" style="border-top:1px solid var(--line)"><div class="row between"><h2>Dataset versions</h2>
      <button class="btn btn-primary" id="new-ver">${icon("plus").__raw} Create version…</button></div><div id="versions">${loadingBox().__raw}</div></div>`;
  mount("#tclasses", "…");
  $("#run-ready").onclick = () => rerun();
  $("#ev-rep").onclick = async () => {
    try {
      const t = await runTaskDialog("Building evidence report", () => api.post("/api/reports/evidence", {}), { cancellable: false });
      const r = await api.get(`/api/reports/reports/${t.result.path}`);
      modal({ title: "Evidence report", size: "xwide", body: markdown(r.markdown) });
    } catch (e) { toastError(e); }
  };
  $("#new-ver").onclick = newVersion;
  let caps = null;
  [PTS, CLASSES, caps] = await Promise.all([api.get("/api/packet-types"), api.get("/api/classes"), api.get("/api/platform/capabilities")]).catch(() => [[], [], null]);
  TASKS = (caps?.task_types || [{ id: "detection", label: "detection", supported: true }]);
  TASK = TASKS.some((t) => t.id === h.task) ? h.task : "detection";
  mount("#r-task", TASKS.map((t) => `<option value="${esc(t.id)}" ${t.id === TASK ? "selected" : ""} ${t.supported ? "" : "disabled"}>${esc(t.label)}${t.supported ? "" : " (not supported)"}</option>`).join(""));
  $("#r-task").onchange = async (e) => { TASK = e.target.value; OPEN.clear(); AUTO = false; await loadReady(); };
  if (h.focus) { OPEN.add(h.focus); AUTO = true; }
  if (h.recheck) await rerun(true); else await loadReady();
  loadVersions();
}

async function rerun(quiet = false) {
  try {
    const start = () => api.post("/api/datasets/readiness", { task_type: TASK, ...sb() });
    if (quiet) await waitTask(await start());
    else await runTaskDialog("Checking dataset readiness", start, { cancellable: false });
  } catch (e) { toastError(e); }
  await loadReady();
  ENV.onChange?.();
}

async function loadReady() {
  try { REP = await api.get(`/api/datasets/readiness/latest?task_type=${encodeURIComponent(TASK)}${sq()}`); } catch (e) { mount("#ready", errorBox(e).__raw); return; }
  if (REP) mount("#tclasses", esc((REP.classes || []).join(", ") || "none"));
  if (REP && !REP.fingerprint && !REP.__rerun) {
    // a report written by an older platform version has no affected-image records: re-run it once (the current
    // backend returns filenames, ids, expected / actual classes and the reason for every affected image)
    mount("#ready", loadingBox("The saved report is from an older version without the affected-image list — re-running the check…").__raw);
    try { await waitTask(await api.post("/api/datasets/readiness", { task_type: TASK })); REP = await api.get(`/api/datasets/readiness/latest?task_type=${encodeURIComponent(TASK)}`); } catch (e) { mount("#ready", errorBox(e).__raw); return; }
    if (REP && !REP.fingerprint) { mount("#ready", alertBox("err", raw("The server still runs an older version of the platform and cannot list the affected images. <b>Restart it</b> (close it and run <code>python run_platform.py</code> again).")).__raw); return; }
  }
  if (!REP) { mount("#ready", emptyBox(`Not checked yet for ${TASK}`, "Run the check: label validity, completeness, per-class coverage and capture sessions, split integrity, leakage and held-out scenarios.").__raw); return; }
  const order = { BLOCKED: 0, WARNING: 1, PASS: 2 };
  const checks = [...REP.checks].map((c, i) => ({ ...c, status: c.status || { ok: "PASS", warning: "WARNING", blocker: "BLOCKED" }[c.level], key: `${c.check}#${i}` }))
    .sort((a, b) => order[a.status] - order[b.status]);
  if (!AUTO) { AUTO = true; const first = checks.find((c) => c.status === "BLOCKED" && c.count); if (first) OPEN.add(first.check); }
  const blocked = checks.filter((c) => c.status === "BLOCKED"), other = checks.filter((c) => c.status !== "BLOCKED");
  const nNotes = other.filter((c) => c.status === "WARNING").length;
  mount("#ready", html`${raw(statusHeader(REP))}
    ${REP.stale ? raw(`<div class="small muted mt-s">The dataset changed since this check. <button class="btn btn-sm" id="stale-rerun">${icon("refresh").__raw} Re-run</button></div>`) : ""}
    ${blocked.length ? raw(`<div class="checks mt-s">${blocked.map(checkRow).join("")}</div>`) : ""}
    <details class="notes" id="ready-notes" ${raw(NOTES_OPEN ? "open" : "")}><summary>Details: ${other.length} checks${raw(nNotes ? `, ${nNotes} notes` : "")}</summary>
      ${raw(productionNote(REP))}
      <div class="checks mt-s">${raw(other.map(checkRow).join(""))}</div>
      ${REP.class_table ? raw(`<div class="section-title mt">Per-class dataset targets</div>${targetsTable(REP.class_table)}`) : ""}
      <details class="mt-s"><summary class="small muted">Per-class usable instances</summary>${table([{ label: "Class", render: ([c]) => raw(`<code>${esc(c)}</code>`) },
      { label: "Train", num: true, render: ([, v]) => v.train }, { label: "Val", num: true, render: ([, v]) => v.val }, { label: "Test", num: true, render: ([, v]) => v.test },
      { label: "Images", num: true, render: ([, v]) => v.images }], Object.entries(REP.per_class))}</details></details>`);
  $("#ready-notes").addEventListener("toggle", (e) => { NOTES_OPEN = e.target.open; });
  $("#stale-rerun")?.addEventListener("click", () => rerun());
  $$(".chk-h.clickable").forEach((el) => {
    const toggle = () => { const c = el.dataset.check; OPEN.has(c) ? OPEN.delete(c) : OPEN.add(c); loadReady(); };
    el.onclick = toggle;
    el.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } };
  });
  $$("[data-repair]").forEach((b) => b.onclick = () => openRepair(b.dataset.repair, b.dataset.check));
  $$("[data-to-train]").forEach((b) => b.onclick = () => moveToTrain(b.dataset.toTrain, b.dataset.name));
  $$("[data-remap]").forEach((b) => b.onclick = () => remap(b.dataset.remap, b.dataset.target));
}

let NOTES_OPEN = false;
const SCOPE_TXT = { training: "", evaluation: "affects evaluation evidence", info: "info" };

function statusHeader(r) {
  const ts = r.training_status || { status: r.passed ? "READY" : "BLOCKED", blockers: r.checks.filter((c) => c.level === "blocker").map((c) => `${c.check}: ${c.message}`) };
  if (ts.status === "BLOCKED") return alertBox("err", raw(`<b>Training blocked</b><ul class="small">${ts.blockers.map((b) => `<li>${esc(b)}</li>`).join("")}</ul>`)).__raw;
  const label = ts.status === "EXPERIMENTAL_ONLY" ? "Ready for an experimental run" : "Ready to train";
  return alertBox(ts.status === "EXPERIMENTAL_ONLY" ? "info" : "ok", raw(`<b>${label}</b> · ${r.usable_images} usable images · checked ${esc(fmtTime(r.checked_at))}`)).__raw;
}

function productionNote(r) {
  const ps = r.production_status;
  return ps ? `<div class="small"><b>Production evidence:</b> ${esc(ps.message)} ${esc(ps.note || "")}</div>` : "";
}

function checkRow(c) {
  const [lvl, label] = ST[c.status];
  const open = OPEN.has(c.check);
  const clickable = c.status !== "PASS" && (c.details?.length || c.action);
  return `<div class="chk chk-${lvl}" data-chk="${esc(c.check)}"><div class="chk-h ${clickable ? "clickable" : ""}" data-check="${esc(c.check)}" ${clickable ? 'role="button" tabindex="0"' : ""}>
      ${badge(lvl, label).__raw}<b class="chk-name">${esc(c.check)}</b>${c.status !== "PASS" && c.count ? `<span class="chip">${c.count} affected</span>` : ""}${c.status !== "PASS" && SCOPE_TXT[c.scope] ? `<span class="chip">${SCOPE_TXT[c.scope]}</span>` : ""}
      <span class="grow small">${esc(c.message)}</span>${clickable ? `<span class="small muted">${open ? "hide ▲" : "show ▼"}</span>` : ""}</div>
    ${open && clickable ? `<div class="chk-b">${c.action ? `<div class="small"><b>Recommended action:</b> ${esc(c.action)}${c.link ? ` <a class="btn btn-sm" href="${esc(c.link)}">Open</a>` : ""}</div>` : ""}${detailsHtml(c)}</div>` : ""}</div>`;
}

function chips(list, cls = "") { return (list || []).map((x) => `<span class="chip ${cls}">${esc(x)}</span>`).join(" ") || '<span class="muted">—</span>'; }

function targetsTable(rows) {
  const t = (x, sp) => (x && x[sp] != null ? x[sp] : "—");
  const cell = (r, sp) => {
    const have = r[sp], need = r[`need_${sp}`], rec = (r.recommended || {})[sp];
    const mand = (r.mandatory || {})[`min_${sp}_instances`];
    // red only for a MANDATORY minimum (it blocks training); amber for targets / recommendations (guidance)
    const cls = mand != null && have < mand ? "cell-bad" : have < need || (rec != null && have < rec) ? "cell-warn" : "";
    const imgs = r.images_split ? `<div class="small muted">${r.images_split[sp]} img · ${r.sessions_split[sp]} ses</div>` : "";
    return raw(`<span class="${cls}"><b>${have}</b></span> <span class="small muted">/ ${need}${mand != null ? " (mandatory)" : ""}${rec != null ? ` · rec ${rec}` : ""}</span>${imgs}`);
  };
  return `<div class="table-wrap mt-s">${table([{ label: "Class", render: (r) => raw(`<code>${esc(r.class)}</code>`) },
    { label: "Status", render: (r) => badge(r.status === "PASS" ? "ok" : r.status === "WARNING" ? "warning" : "blocker", r.status) },
    { label: "Train (have / target · rec)", render: (r) => cell(r, "train") }, { label: "Val", render: (r) => cell(r, "val") }, { label: "Test", render: (r) => cell(r, "test") },
    { label: "Sessions train / held-out", render: (r) => raw(`<span class="${r.sessions_train < r.need_sessions_train || r.sessions_eval < r.need_sessions_eval ? "cell-warn" : ""}">${r.sessions_train} / ${r.sessions_eval}</span> <span class="small muted">target ${r.need_sessions_train} / ${r.need_sessions_eval}</span>${r.leaked_session_count ? `<div class="small cell-warn">${r.leaked_session_count} session(s) in train AND val/test</div>` : ""}`) },
    { label: "Approval evidence", render: (r) => r.evidence_status ? raw(`${badge(r.evidence_status === "SUFFICIENT" ? "ok" : "warning", r.evidence_status === "SUFFICIENT" ? "enough" : "insufficient").__raw} <span class="small muted">${r.heldout_independent} / ${r.need_heldout} independent held-out</span>`) : "—" },
    { label: "Profile / set", render: (r) => raw(`<span title="${esc((r.profile_reasons || []).join("; "))}">${esc(r.profile)}</span>${(r.sources || []).length ? `<div class="small muted">${esc(r.sources.join(", "))}</div>` : ""}`) }], rows).__raw}
    <div class="small muted">Counted from valid labels only. <b>Targets are guidance</b>: below a target is a warning (amber) and training is allowed; only a minimum configured as <b>mandatory</b> (red) blocks training. Counts never guarantee accuracy — only the held-out evaluation gates decide approval. “Independent held-out” excludes val/test images from training sessions and near-duplicates of training images.</div></div>`;
}

async function remap(source, target) {
  let plan;
  try { plan = await api.post("/api/datasets/remap/plan", { source, target }); } catch (e) { toastError(e); return; }
  if (!(await confirmDialog({ title: "Remap class", message: `Relabel ${plan.n_boxes} box(es) and ${plan.n_labels} image label(s) from ${source} to ${target} on ${plan.boxes.length + plan.labels.length} image(s)? Every changed image gets a NEW annotation revision; the earlier revision stays in its history.`, confirmText: "Remap" }))) return;
  try { const r = await api.post("/api/datasets/remap/apply", { plan_id: plan.id }); toast(`Remapped ${r.images} image(s) — re-checking`); await rerun(true); }
  catch (e) { toastError(e); }
}

function detailsHtml(c) {
  const d = c.details || [];
  if (!d.length) return "";
  if (c.check === "class mapping") {
    return `<div class="stack mt-s">${d.map((x) => `<div class="row"><code>${esc(x.class)}</code> → <code>${esc(x.suggested)}</code> <span class="small muted">${x.images} image(s)</span>
      <button class="btn btn-sm btn-primary" data-remap="${esc(x.class)}" data-target="${esc(x.suggested)}">Remap…</button></div>`).join("")}</div>`;
  }
  if (["class coverage", "missing class", "capture sessions", "recommended targets", "training data"].includes(c.check) && d[0].class !== undefined && d[0].need_train !== undefined) return targetsTable(d);
  if (IMAGE_CHECKS.has(c.check)) {
    const ids = d.map((x) => x.id).join(",");
    return `<div class="table-wrap mt-s"><table class="t"><thead><tr><th></th><th>Image</th><th>Tagged packets (expected)</th><th>Boxes found</th><th>Missing / mismatched</th><th>Why it failed</th><th></th></tr></thead><tbody>
      ${d.map((x) => `<tr><td><img class="mini" loading="lazy" src="/api/datasets/images/${esc(x.id)}/thumb" alt=""></td>
        <td><b>${esc(x.name)}</b><div class="small muted mono">${esc(x.id)} · ${esc(x.split)} · ${esc(x.status)}${x.revision ? " r" + x.revision : ""}</div></td>
        <td>${chips(x.expected)}</td><td>${chips(Object.entries(x.actual || {}).map(([k, n]) => `${k} ×${n}`))}</td>
        <td>${x.missing?.length ? chips(x.missing.map((m) => "missing " + m), "chip-bad") : ""} ${x.unexpected?.length ? chips(x.unexpected.map((m) => "untagged " + m), "chip-warn") : ""}${x.unknown_tags?.length ? chips(x.unknown_tags.map((m) => "unknown tag " + m), "chip-bad") : ""}</td>
        <td class="small">${esc(x.explanation)}${x.validity_errors?.length ? "<br>" + esc(x.validity_errors.join("; ")) : ""}</td>
        <td class="nowrap"><button class="btn btn-sm" data-repair="${esc(x.id)}" data-check="${esc(c.check)}" title="Fix it in a panel on this page">Quick fix here</button>
          <a class="btn btn-sm btn-primary" title="Open this image in the annotation editor (only the affected images are listed there)" href="/annotation#${new URLSearchParams({ id: x.id, ids, return: "readiness", focus: c.check })}" data-open-fix="${esc(x.id)}">Open &amp; Fix</a></td></tr>`).join("")}
      </tbody></table></div>`;
  }
  if (c.check === "recording groups") {
    return `<div class="table-wrap mt-s"><table class="t"><thead><tr><th></th><th>Image</th><th>Split</th></tr></thead><tbody>
      ${d.map((x) => `<tr><td><img class="mini" loading="lazy" src="/api/datasets/images/${esc(x.id)}/thumb" alt=""></td><td><b>${esc(x.name)}</b><div class="small muted mono">${esc(x.id)}</div></td><td>${esc(x.split)}</td></tr>`).join("")}
      </tbody></table></div>`;
  }
  if (c.check === "split integrity") {
    return `<div class="stack mt-s">${d.map((g) => `<div class="small"><b>Group ${esc(g.group)}</b>: ${Object.entries(g.splits).map(([s, ids]) => `${esc(s)} ${ids.length} image(s)`).join(" · ")}
      <div class="muted mono">${Object.entries(g.splits).map(([s, ids]) => `${esc(s)}: ${ids.slice(0, 6).map(esc).join(", ")}${ids.length > 6 ? " …" : ""}`).join("<br>")}</div></div>`).join("")}</div>`;
  }
  if (c.check === "near duplicates") {
    return `<div class="table-wrap mt-s"><table class="t"><thead><tr><th>Val / test image</th><th></th><th>Near-identical train image</th><th class="num">dHash distance</th><th></th></tr></thead><tbody>
      ${d.map((x) => `<tr><td><img class="mini" loading="lazy" src="/api/datasets/images/${esc(x.eval_id)}/thumb" alt=""> ${esc(x.eval_name)} <span class="muted">(${esc(x.eval_split)})</span></td><td>≈</td>
        <td><img class="mini" loading="lazy" src="/api/datasets/images/${esc(x.train_id)}/thumb" alt=""> ${esc(x.train_name)}</td><td class="num">${x.distance}</td>
        <td><button class="btn btn-sm" data-to-train="${esc(x.eval_id)}" data-name="${esc(x.eval_name)}">Move to train…</button></td></tr>`).join("")}</tbody></table></div>`;
  }
  if (d[0].class !== undefined) {
    return `<div class="mt-s">${table([{ label: "Class", render: (x) => raw(`<code>${esc(x.class)}</code>`) }, { label: "Train", num: true, render: (x) => x.train ?? "" },
      { label: "Val", num: true, render: (x) => x.val ?? "" }, { label: "Test", num: true, render: (x) => x.test ?? "" },
      { label: "Needed (train / val / test)", render: (x) => (x.need_train !== undefined ? `${x.need_train} / ${x.need_val} / ${x.need_test ?? 0}${x.unit ? " " + x.unit : ""}` : x.images !== undefined ? `${x.images} image(s)` : "") },
      { label: "Capture sessions (train / held-out)", render: (x) => (x.sessions_train !== undefined ? raw(`<span class="${x.sessions_train < x.need_sessions_train || x.sessions_eval < x.need_sessions_eval ? "cell-bad" : ""}">${x.sessions_train} / ${x.sessions_eval}</span> <span class="small muted">need ${x.need_sessions_train} / ${x.need_sessions_eval}</span>`) : "") },
      { label: "Profile", render: (x) => (x.profile ? raw(`<span title="${esc((x.profile_reasons || []).join("; "))}">${esc(x.profile)}</span>`) : "") }], d).__raw}</div>`;
  }
  return "";
}

async function moveToTrain(id, name) {
  if (!(await confirmDialog({ title: "Move to train", message: `Move ${name} from val/test to train? It is then used for training, not evaluation. Images in a frozen dataset version cannot be moved.`, confirmText: "Move" }))) return;
  try { await api.post("/api/datasets/images/tags", { ids: [id], changes: { split: "train" } }); toast("Moved to train"); await rerun(true); }
  catch (e) { toastError(e); }
}

// ==================================================================== inline repair
let R = null;                                   // {id, check, meta, ann, diag, boxes, sel, drawing, cls}

async function openRepair(id, check) {
  mount("#repair", `<div class="card mt">${loadingBox("Loading image…").__raw}</div>`);
  let d;
  try { d = await api.get(`/api/datasets/images/${id}`); } catch (e) { mount("#repair", errorBox(e).__raw); return; }
  R = { id, check, meta: d.meta, ann: d.annotation, diag: d.diagnosis, boxes: (d.annotation?.boxes || []).map((b) => ({ ...b })),
    sel: -1, cls: d.diagnosis.missing[0] || d.diagnosis.expected[0] || CLASSES[0]?.name, drawing: null };
  renderRepair();
  $("#repair").scrollIntoView({ behavior: "smooth", block: "start" });
}

function affectedIds(check) {
  const c = REP?.checks.find((x) => x.check === check);
  return c ? c.images : [];
}

function color(name) {
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i) * (i + 7)) % 360;
  return `hsl(${h}, 78%, 48%)`;
}

function renderRepair(message = "") {
  const m = R.meta, dg = R.diag, list = affectedIds(R.check), pos = list.indexOf(R.id);
  const tagSet = new Set(m.packet_type_ids || []);
  const dirtyBoxes = JSON.stringify(R.boxes) !== JSON.stringify(R.ann?.boxes || []);
  const W = m.width, H = m.height, sw = Math.max(2, W / 400), fs = Math.max(14, W / 60);
  mount("#repair", html`<div class="card mt" id="repair-card"><div class="card-h"><h2>Repair: ${m.original_name}</h2>
      <span class="small muted mono">${m.id}${pos >= 0 ? ` · ${pos + 1} of ${list.length} affected` : ""}</span>
      <button class="btn btn-sm" id="r-next" ${raw(list.filter((x) => x !== R.id).length ? "" : "disabled")}>Next affected image ${icon("right")}</button>
      <button class="btn btn-sm btn-ghost" id="r-close" aria-label="Close repair panel">${icon("x")}</button></div>
    <div class="card-b grid grid-2" style="grid-template-columns:minmax(0,1.4fr) minmax(0,1fr)">
      <div class="stack"><div class="repair-stage">
        <svg id="r-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="image with boxes">
          <image href="/api/datasets/images/${m.id}/file" x="0" y="0" width="${W}" height="${H}"/>
          ${raw(R.boxes.map((b, i) => `<g class="r-box" data-i="${i}"><rect x="${b.x1}" y="${b.y1}" width="${b.x2 - b.x1}" height="${b.y2 - b.y1}" fill="${color(b.class_name)}" fill-opacity="0.12" stroke="${color(b.class_name)}" stroke-width="${i === R.sel ? sw * 2 : sw}" ${i === R.sel ? `stroke-dasharray="${sw * 4} ${sw * 2}"` : ""}/>
            <rect x="${b.x1}" y="${Math.max(0, b.y1 - fs * 1.4)}" width="${(b.class_name.length + 3) * fs * 0.6}" height="${fs * 1.4}" fill="${color(b.class_name)}"/>
            <text x="${b.x1 + fs * 0.3}" y="${Math.max(fs * 1.1, b.y1 - fs * 0.35)}" font-size="${fs}" fill="#fff" font-family="Segoe UI, sans-serif" font-weight="600">${i + 1} ${esc(b.class_name)}</text></g>`).join(""))}
          <rect id="r-draw" x="0" y="0" width="0" height="0" fill="none" stroke="#22c55e" stroke-width="${sw}" stroke-dasharray="${sw * 3} ${sw * 2}" visibility="hidden"/>
        </svg></div>
        <div class="small muted">Drag on the image to draw a box of class <b>${R.cls || "—"}</b> · click a box to select it.</div></div>
      <div class="stack">
        ${alertBox(dg.complete ? "ok" : "warn", raw(`<b>${esc(dg.category.replaceAll("_", " "))}:</b> ${esc(dg.explanation)}`))}
        <div><div class="section-title">Image tags — packets shown in this image</div>
          <div class="chips">${raw(PTS.map((p) => `<label class="check chip"><input type="checkbox" data-tag="${esc(p.id)}" ${tagSet.has(p.id) ? "checked" : ""}> ${esc(p.code)} <code>${esc(p.class_name)}</code></label>`).join(""))}</div>
          <button class="btn btn-sm mt-s" id="r-save-tags">Save tags</button>
          <span class="small muted">Change tags only if they are genuinely wrong.</span></div>
        <div><div class="section-title">Boxes (${R.boxes.length}) — saved annotation ${R.ann ? `r${R.ann.revision} (${R.ann.status})` : "none"}</div>
          ${raw(R.boxes.map((b, i) => `<div class="box-row ${i === R.sel ? "active" : ""}"><span class="sw" style="background:${color(b.class_name)}"></span>
            <select data-relabel="${i}" aria-label="Class of box ${i + 1}">${CLASSES.map((c) => `<option ${c.name === b.class_name ? "selected" : ""}>${esc(c.name)}</option>`).join("")}</select>
            <button class="btn btn-ghost btn-sm btn-icon" data-del="${i}" aria-label="Delete box ${i + 1}">${icon("trash").__raw}</button></div>`).join("") || '<div class="small muted">No boxes.</div>')}
          <label class="field mt-s"><span>Class for new boxes</span><select id="r-cls">${raw(CLASSES.map((c) => `<option ${c.name === R.cls ? "selected" : ""}>${esc(c.name)}</option>`).join(""))}</select></label>
          <div class="row mt-s"><button class="btn btn-primary" id="r-save" ${raw(dirtyBoxes ? "" : "disabled")}>${icon("save")} Save labels</button>
            <button class="btn" id="r-undo" ${raw(dirtyBoxes ? "" : "disabled")}>Discard changes</button>
            <a class="btn" href="/annotation#${new URLSearchParams({ id: m.id, ids: list.join(","), return: "readiness", focus: R.check })}">Open in full editor</a></div>
          ${dirtyBoxes ? raw(`<div class="small" style="color:var(--warn);margin-top:6px">● Unsaved label changes</div>`) : ""}</div>
        <div id="r-msg">${raw(message)}</div></div></div></div>`);
  $("#r-close").onclick = () => { R = null; mount("#repair", ""); };
  $("#r-next").onclick = () => { const l = affectedIds(R.check).filter((x) => x !== R.id); if (l.length) openRepair(l[(Math.max(0, list.indexOf(R.id))) % l.length], R.check); };
  $("#r-cls").onchange = (e) => { R.cls = e.target.value; renderRepair(); };
  $$("[data-relabel]").forEach((s) => s.onchange = () => { R.boxes[+s.dataset.relabel].class_name = s.value; R.sel = +s.dataset.relabel; renderRepair(); });
  $$("[data-del]").forEach((b) => b.onclick = () => { R.boxes.splice(+b.dataset.del, 1); R.sel = -1; renderRepair(); });
  $("#r-undo").onclick = () => { R.boxes = (R.ann?.boxes || []).map((b) => ({ ...b })); R.sel = -1; renderRepair(); };
  $("#r-save").onclick = saveLabels;
  $("#r-save-tags").onclick = saveTags;
  bindDrawing();
}

function bindDrawing() {
  const svg = $("#r-svg"), draw = $("#r-draw");
  const pt = (e) => { const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; const q = p.matrixTransform(svg.getScreenCTM().inverse());
    return [Math.max(0, Math.min(R.meta.width, q.x)), Math.max(0, Math.min(R.meta.height, q.y))]; };
  $$(".r-box", svg).forEach((g) => g.addEventListener("pointerdown", (e) => { e.stopPropagation(); R.sel = +g.dataset.i; renderRepair(); }));
  svg.addEventListener("pointerdown", (e) => { if (!R.cls) return; svg.setPointerCapture(e.pointerId); R.drawing = pt(e); });
  svg.addEventListener("pointermove", (e) => {
    if (!R.drawing) return;
    const [x, y] = pt(e), [x0, y0] = R.drawing;
    draw.setAttribute("x", Math.min(x, x0)); draw.setAttribute("y", Math.min(y, y0));
    draw.setAttribute("width", Math.abs(x - x0)); draw.setAttribute("height", Math.abs(y - y0)); draw.setAttribute("visibility", "visible");
  });
  svg.addEventListener("pointerup", (e) => {
    if (!R.drawing) return;
    const [x, y] = pt(e), [x0, y0] = R.drawing;
    R.drawing = null;
    if (Math.abs(x - x0) >= 4 && Math.abs(y - y0) >= 4) {
      R.boxes.push({ class_name: R.cls, x1: +Math.min(x, x0).toFixed(1), y1: +Math.min(y, y0).toFixed(1), x2: +Math.max(x, x0).toFixed(1), y2: +Math.max(y, y0).toFixed(1) });
      R.sel = R.boxes.length - 1;
    }
    renderRepair();
  });
}

async function afterSave(what) {
  // 1) backend confirmed the save; 2) re-run readiness; 3) report what the NEW check says about this image
  mount("#r-msg", alertBox("info", `${what} saved by the backend — re-running the readiness check…`).__raw);
  await rerun(true);
  const d = await api.get(`/api/datasets/images/${R.id}`);
  R.meta = d.meta; R.ann = d.annotation; R.diag = d.diagnosis; R.boxes = (d.annotation?.boxes || []).map((b) => ({ ...b })); R.sel = -1;
  const still = affectedIds(R.check).includes(R.id);
  const remaining = affectedIds(R.check).length;
  renderRepair(still ? alertBox("warn", raw(`${esc(what)} saved, but the re-run check still flags this image: ${esc(R.diag.explanation)}`)).__raw
    : alertBox("ok", raw(`<b>Fixed</b> — ${esc(what)} saved${R.ann ? ` (annotation r${R.ann.revision})` : ""} and the re-run readiness check no longer flags this image. ${remaining ? `${remaining} image(s) still affected in “${esc(R.check)}”.` : `No image left in “${esc(R.check)}”.`}`)).__raw);
}

async function saveLabels(ev) {
  setBusy(ev.target, true);
  try {
    await api.put(`/api/annotations/${R.id}`, { boxes: R.boxes, negative: false, expected_revision: R.ann ? R.ann.revision : null });
    await afterSave("Labels");
  } catch (e) {
    if (e instanceof ApiError && e.code === "conflict") { toast("The annotation changed elsewhere — reloaded; your unsaved edits were discarded.", "err"); openRepair(R.id, R.check); }
    else mount("#r-msg", alertBox("err", `Not saved: ${e.message}`).__raw);
    setBusy(ev.target, false);
  }
}

async function saveTags(ev) {
  const ids = $$("[data-tag]").filter((c) => c.checked).map((c) => c.dataset.tag);
  setBusy(ev.target, true);
  try { await api.post("/api/datasets/images/tags", { ids: [R.id], changes: { packet_type_ids: ids } }); await afterSave("Tags"); }
  catch (e) { mount("#r-msg", alertBox("err", `Tags not saved: ${e.message}`).__raw); setBusy(ev.target, false); }
}

// ==================================================================== versions
async function newVersion() {
  const s = ENV.summary;
  const sc = ENV.scope?.() || {};
  const cls = (REP && REP.classes) || s.training_classes;
  const r = await formDialog({ title: `Create ${TASK} dataset version — ${sc.label || ""}`, submitText: "Freeze version",
    intro: `<p class="small muted">Freezes the dataset of <b>${esc(sc.label || "")}</b> only: every one of its images with a valid, complete ${TASK === "detection" ? "box annotation" : "label"} (with its revision and split), with this product's classes as the class map: <b>${esc(cls.join(", "))}</b>. Only a version that passes the readiness checks of its task type can be trained.</p>`,
    fields: [{ name: "note", label: "Note", full: true }], onSubmit: async (v) => (await waitTask(await api.post("/api/datasets/versions", { ...v, task_type: TASK, ...sb() }))).result });
  if (r) await loadVersionLabels();
  if (r) { toast(`Version ${dsv(r.version)} created (${r.images} images, ${r.trainable ? "trainable" : "NOT trainable — readiness failed"})`, r.trainable ? "ok" : "warn"); loadVersions(); }
}

async function loadVersions() {
  try {
    const vs = await api.get(`/api/datasets/versions?x=1${sq()}`);
    mount("#versions", table([{ label: "Version", render: (v) => `${dsv(v.version)}` }, { label: "Task", render: (v) => v.task_type || "detection" }, { label: "Created", render: (v) => `${fmtTime(v.created_at)} · ${v.created_by}` },
      { label: "Images", num: true, render: (v) => v.images }, { label: "Train/val/test", render: (v) => `${v.split_counts.train}/${v.split_counts.val}/${v.split_counts.test}` },
      { label: "Trainable", render: (v) => (v.trainable ? badge("ok", "yes") : raw(`${badge("blocker", "no").__raw} <span class="small">${esc(v.blockers.slice(0, 2).join("; "))}</span>`)) },
      { label: "", render: (v) => raw(`<button class="btn btn-sm" data-integrity="${v.version}">Integrity</button> <a class="btn btn-sm" href="/training#version=${v.version}">Train</a> <a class="btn btn-sm" href="/evaluation#scope=dataset_version&version=${v.version}">Evaluate</a>`) }],
    vs, { empty: "No version of this product yet." }).__raw);
    document.querySelectorAll("#versions [data-integrity]").forEach((b) => (b.onclick = () => showIntegrity(+b.dataset.integrity)));
  } catch (e) { mount("#versions", errorBox(e).__raw); }
}

// integrity audit of a frozen version (services/integrity.py): blockers, warnings, split independence
async function showIntegrity(n) {
  const { root } = modal({ title: `Dataset ${dsv(n, true)} — integrity`, body: raw(loadingBox("Auditing the frozen version…").__raw), size: "wide" });
  let d;
  try { d = await api.get(`/api/datasets/versions/${n}/integrity`); } catch (e) { root.querySelector(".modal-b").innerHTML = errorBox(e).__raw; return; }
  const lvl = { blocker: "err", warning: "warn", info: "info" };
  const html = `${alertBox(d.independence === "verified" ? "ok" : d.independence === "violated" ? "err" : "warn", raw(`<b>Split independence: ${esc(d.independence)}</b> — ${esc(d.note)}<div class="small">${d.blockers} blocker(s) · ${d.warnings} warning(s) · class imbalance ${d.imbalance_ratio}×</div>`)).__raw}
    <table class="tbl mt-s"><thead><tr><th>Class</th><th class="num">train</th><th class="num">val</th><th class="num">test</th></tr></thead><tbody>${d.classes.map((c) => `<tr><td><code>${esc(c)}</code></td>${["train", "val", "test"].map((s) => `<td class="num">${d.counts[s][c] || 0}</td>`).join("")}</tr>`).join("")}</tbody></table>
    ${d.findings.map((f) => alertBox(lvl[f.level] || "info", raw(`<b>${esc(f.check)}</b> — ${esc(f.message)}${f.examples.length ? `<div class="small muted">${f.examples.map(esc).join(" · ")}</div>` : ""}${f.how_to_fix ? `<div class="small">→ ${esc(f.how_to_fix)}</div>` : ""}`)).__raw).join("")}`;
  root.querySelector(".modal-b").innerHTML = html;
}

// automation hook (read-only) for the browser tests
window.__ready = { report: () => REP, repair: () => R && { id: R.id, boxes: R.boxes, diag: R.diag } };
