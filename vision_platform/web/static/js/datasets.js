import { api, qs, uploadFiles, waitTask } from "./api.js";
import { useContext } from "./app.js";
import { renderReadiness as renderReadinessTab } from "./readiness.js";
import {
  $, $$, alertBox, badge, checksList, confirmDialog, dropzone, emptyBox, errorBox, esc, fmtBytes, fmtTime, formDialog, html,
  icon, loadingBox, markdown, modal, mount, progressBar, raw, readHash, reasonDialog, runTaskDialog, setBusy, setHash, table, tabs, toast,
  toastError,
} from "./ui.js";

let CTX = { product_id: "", variant_id: "" };
let SUMMARY = null, PRODUCTS = [];
const PAGE = 120;
const state = { filters: { packet_type_id: "", status: "", split: "", q: "", review: "", case: "" }, offset: 0, items: [], total: 0, selected: new Set() };
let TAB = "browse", tabSelect = null;

async function init() {
  const h = readHash();
  TAB = (h.tab !== "split" && h.tab) || (h.import ? "import" : "browse");
  mount("#tabs-host", loadingBox("Loading the dataset…").__raw);
  await useContext((c, list) => {
    CTX = c; PRODUCTS = list;
    if (!tabSelect) return;
    if (TAB === "browse") reloadBrowse();
    else if (TAB === "readiness") tabSelect(TAB);          // re-render for the new product
  }, { allowAll: true });
  SUMMARY = await api.get("/api/datasets/summary");
  refreshKpis();
  tabSelect = tabs($("#tabs-host"), [{ id: "browse", label: "Images" }, { id: "import", label: "Import" },
    { id: "readiness", label: "Readiness & versions" }, { id: "videos", label: "Recorded cycles" }], TAB, (id, body) => {
    TAB = id; setHash({ tab: id });
    ({ browse: renderBrowse, import: renderImport, readiness: renderReadiness, videos: renderVideos })[id](body, h);
  });
}

function filterLabel() {
  const f = state.filters, parts = [];
  const prod = PRODUCTS.find((p) => p.id === CTX.product_id);
  if (prod) parts.push(prod.name + (CTX.variant_id ? " / " + (prod.variants.find((v) => v.id === CTX.variant_id)?.name || "") : ""));
  if (f.packet_type_id) parts.push(f.packet_type_id);
  if (f.status) parts.push(f.status);
  if (f.split) parts.push(f.split);
  if (f.q) parts.push(`“${f.q}”`);
  if (f.review === "defect") parts.push("boxes need work");
  if (f.review === "tags") parts.push("tags list a packet without a box");
  if (f.case) parts.push(f.case === "unlabelled" ? "no inspection-case label" : f.case === "cycle" ? "in an inspection cycle" : `inspection case: ${f.case}`);
  return parts.length ? `Images · ${esc(parts.join(" · "))}` : "Images · whole dataset";
}

async function refreshKpis() {
  try { renderKpis((await api.get(`/api/datasets/images?${filterQuery()}&limit=1`)).stats); }
  catch (e) { mount("#kpis", errorBox(e).__raw); }
}

function renderKpis(s) {
  const k = (v, l, sub = "") => `<div class="card kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${sub}</div></div>`;
  mount("#kpis", [k(s.total, filterLabel(), `train ${s.per_split.train} · val ${s.per_split.val} · test ${s.per_split.test}`),
    k(s.annotated, "Annotated", `${s.negative} confirmed negative`), k(s.remaining, "Remaining to annotate", ""),
    k(s.invalid, "Invalid annotations", s.invalid ? "fix before a version can include them" : ""),
    k(s.boxes, "Boxes", `${Object.keys(s.per_class).length} classes annotated`)].join(""));
}

// ==================================================================== browse
function renderBrowse(body) {
  const pts = SUMMARY.packet_types;
  body.innerHTML = `<div class="card-b"><div class="row">
      <select id="f-pt" aria-label="Packet type"><option value="">All packet types</option>${pts.map((p) => `<option value="${esc(p.id)}">${esc(p.code)} · ${esc(p.name)}</option>`).join("")}</select>
      <select id="f-status" aria-label="Annotation status"><option value="">All statuses</option><option value="unannotated">unannotated</option><option value="annotated">annotated</option><option value="negative">negative</option></select>
      <select id="f-split" aria-label="Split"><option value="">All splits</option><option>train</option><option>val</option><option>test</option></select>
      <input type="search" id="f-q" placeholder="file name or group contains…" style="width:240px">
      <select id="f-review" aria-label="Review" title="Object annotation review - separate from inspection-case labels"><option value="">Review: all images</option><option value="defect">Boxes need work (annotation defects)</option><option value="tags">Tags list a packet without a box</option></select>
      <select id="f-case" aria-label="Inspection case" title="Inspection-case labels (cycle-level evaluation) - optional, separate from boxes"><option value="">Inspection case: any</option><option value="unlabelled">no inspection-case label</option><option value="labelled">labelled</option><option value="complete">complete</option><option value="missing">missing</option><option value="duplicate">duplicate</option><option value="partial">partial</option><option value="undetermined">undetermined</option><option value="cycle">in an inspection cycle</option></select>
      <span class="grow"></span><span class="muted small" id="sel-info"></span>
      <button class="btn btn-sm" id="b-annotate" title="Open the filtered images in the annotation workspace">${icon("pen").__raw} Annotate</button>
      <button class="btn btn-sm" id="b-tags" disabled>Edit tags…</button>
      <button class="btn btn-sm" id="b-sync" disabled title="Set the packet tags of the selected images to the packets they have boxes of - metadata only, no box changes">Make tags match boxes…</button>
      <button class="btn btn-sm" id="b-case" disabled title="What the selected images show for the inspection DECISION (evaluation): a labelled scenario and / or one physical inspection cycle">Inspection case…</button>
      <button class="btn btn-sm" id="b-session" disabled title="The recording session these images were captured in (one session = one split unit; changes are recorded)">Set recording session…</button>
      <button class="btn btn-sm btn-danger" id="b-del" disabled>${icon("trash").__raw} Delete</button>
      <button class="btn btn-sm" id="b-clean" title="Keep only chosen classes and remove unannotated images of the selected product / variant">Clean dataset…</button></div></div>
    <div id="grid"></div><div class="card-b row" id="more"></div>`;
  const f = state.filters;
  $("#f-pt").value = f.packet_type_id; $("#f-status").value = f.status; $("#f-split").value = f.split; $("#f-q").value = f.q; $("#f-review").value = f.review || ""; $("#f-case").value = f.case || "";
  const onF = () => { Object.assign(f, { packet_type_id: $("#f-pt").value, status: $("#f-status").value, split: $("#f-split").value, q: $("#f-q").value.trim(), review: $("#f-review").value, case: $("#f-case").value }); reloadBrowse(); };
  ["#f-pt", "#f-status", "#f-split", "#f-review", "#f-case"].forEach((s) => $(s).onchange = onF);
  let t; $("#f-q").oninput = () => { clearTimeout(t); t = setTimeout(onF, 350); };
  $("#b-annotate").onclick = () => {
    const ids = [...state.selected];
    location.href = `/annotation#${new URLSearchParams({ ...(ids.length ? { id: ids[0] } : {}), filter: filterQuery() }).toString()}`;
  };
  $("#b-tags").onclick = editTags;
  $("#b-case").onclick = editCase;
  $("#b-sync").onclick = syncTags;
  $("#b-session").onclick = setSession;
  $("#b-del").onclick = deleteSel;
  $("#b-clean").onclick = cleanDataset;
  reloadBrowse();
}

function filterQuery() {
  return qs({ product_id: CTX.product_id, variant_id: CTX.variant_id, ...state.filters }).slice(1);
}

async function reloadBrowse() {
  if (!$("#grid")) return;
  state.offset = 0; state.items = []; state.selected.clear();
  mount("#grid", loadingBox("Loading images…").__raw);
  await loadPage();
}

async function loadPage() {
  let r;
  try { r = await api.get(`/api/datasets/images?${filterQuery()}&offset=${state.offset}&limit=${PAGE}`); }
  catch (e) { if ($("#grid")) mount("#grid", errorBox(e).__raw); return; }
  if (!$("#grid")) return;                       // the user switched tab while the page was loading
  state.total = r.total;
  state.items.push(...r.items);
  state.offset += r.items.length;
  if (!state.items.length) {
    mount("#grid", emptyBox("No images match", "Import images, a labelled YOLO dataset, video frames or camera captures on the Import tab.").__raw);
  } else {
    mount("#grid", `<div class="thumb-grid">${state.items.map(thumbHtml).join("")}</div>`);
    $$("#grid .thumb").forEach((el) => {
      const id = el.dataset.id;
      el.querySelector(".sel").onclick = (e) => { e.stopPropagation(); toggleSel(id, e.target.checked); };
      el.onclick = () => showImage(id);
      el.onkeydown = (e) => { if (e.key === "Enter") showImage(id); };
    });
  }
  mount("#more", state.offset < state.total ? `<span class="muted small">${state.items.length} of ${state.total} shown</span><button class="btn btn-sm" id="load-more">Load ${Math.min(PAGE, state.total - state.offset)} more</button>`
    : `<span class="muted small">${state.total} image(s). Image count alone does not make a dataset ready — see “Readiness & versions”.</span>`);
  $("#load-more")?.addEventListener("click", loadPage);
  renderKpis(r.stats);
  selInfo();
}

function thumbHtml(m) {
  const st = { annotated: "b-ok", negative: "", unannotated: "b-warn" }[m.status];
  return `<div class="thumb ${state.selected.has(m.id) ? "selected" : ""}" data-id="${esc(m.id)}" tabindex="0" title="${esc(m.name)}">
    <img loading="lazy" src="/api/datasets/images/${esc(m.id)}/thumb" alt="">
    <span class="badge ${st} st">${esc(m.status)}</span><input type="checkbox" class="sel" ${state.selected.has(m.id) ? "checked" : ""} aria-label="select">
    <div class="cap"><div class="n">${esc(m.name)}</div><div class="muted">${m.width}×${m.height} · ${esc(m.split)} · ${m.boxes} box(es)</div>
      <div class="small">${m.review === "defect" ? '<span class="chip chip-bad">boxes need work</span>' : m.review === "tags" ? '<span class="chip chip-warn">tag without box</span>' : ""}${m.scenario ? `<span class="chip">case: ${esc(m.scenario)}</span>` : ""}${m.inspection_cycle ? `<span class="chip">cycle ${esc(m.inspection_cycle)}</span>` : ""}</div></div></div>`;
}

function toggleSel(id, on) {
  on ? state.selected.add(id) : state.selected.delete(id);
  $(`#grid .thumb[data-id="${CSS.escape(id)}"]`)?.classList.toggle("selected", on);
  selInfo();
}
function selInfo() {
  const n = state.selected.size;
  $("#sel-info").textContent = n ? `${n} selected` : "";
  ["#b-tags", "#b-case", "#b-sync", "#b-session", "#b-del"].forEach((s) => { $(s).disabled = !n; });
}

async function showImage(id) {
  let d;
  try { d = await api.get(`/api/datasets/images/${id}`); } catch (e) { toastError(e); return; }
  const m = d.meta, a = d.annotation;
  const counts = {};
  (a?.boxes || []).forEach((b) => { counts[b.class_name] = (counts[b.class_name] || 0) + 1; });
  modal({ title: m.original_name, size: "wide", body: html`<div class="grid grid-2"><div class="stage" style="min-height:260px"><img src="/api/datasets/images/${m.id}/file" alt=""></div>
    <div class="stack"><dl class="kv"><dt>Size</dt><dd>${m.width} × ${m.height}</dd><dt>Split</dt><dd>${badge(m.split)}</dd>
      <dt>Recording session</dt><dd>${m.recording_session_id || m.group || "— (independence not recorded)"}</dd>
      <dt>Import batch</dt><dd>${m.import_batch_id || "legacy / unknown"} (batch membership does not imply a shared capture)</dd>
      <dt>Source</dt><dd>${m.source} · imported ${fmtTime(m.imported_at)} by ${m.imported_by}</dd>
      <dt>Product</dt><dd>${m.product_id ? `${m.product_id} / ${m.variant_id}` : "—"}</dd>
      <dt>Packets shown</dt><dd>${(m.packet_type_ids || []).join(", ") || "—"}</dd>
      <dt>Inspection case</dt><dd>${m.scenario || m.inspection_cycle ? `${m.scenario || "unlabelled"}${m.inspection_cycle ? ` · cycle ${m.inspection_cycle}` : ""}` : "— (a partial image unless every recipe packet is annotated)"}</dd>
      <dt>Annotation</dt><dd>${a ? raw(`${badge(a.status).__raw} r${a.revision} · ${a.boxes.length} box(es) · ${esc(fmtTime(a.updated_at))} by ${esc(a.updated_by)} · ${d.history} earlier revision(s)`) : badge("unannotated")}</dd>
      <dt>Class counts</dt><dd>${raw(Object.entries(counts).map(([c, n]) => `<span class="chip">${esc(c)} × ${n}</span>`).join(" ") || "—")}</dd>
      <dt>Dataset versions</dt><dd>${d.in_versions.length ? d.in_versions.map((v) => "v" + v).join(", ") : "none"}</dd></dl>
      ${d.issues.length || d.incomplete.length ? checksList([...d.issues.map((x) => ({ level: "blocker", message: x })), ...d.incomplete.map((x) => ({ level: "warning", message: x }))]) : ""}
      <div class="row"><a class="btn btn-primary" href="/annotation#id=${m.id}&filter=${encodeURIComponent(filterQuery())}">${icon("pen")} Annotate</a></div></div></div>` });
}

async function syncTags() {
  const ids = [...state.selected];
  const r = await reasonDialog({ title: `Make tags match boxes — ${ids.length} image(s)`,
    message: raw(`<p>Each selected image's <b>packet tags</b> become the packets it has <b>boxes</b> of. Use this when a tagged packet is simply <b>not in the image</b>. <b>No box is added, moved or removed</b>; annotation revisions, history and frozen dataset versions stay unchanged. Tags of packets configured <i>hidden after placement</i> are kept.</p>
      <p class="small muted">If a tagged packet IS visible but has no box, do not use this — open the image and add just that box instead.</p>`),
    confirmText: "Make tags match boxes" });
  if (!r) return;
  try { const x = await api.post("/api/datasets/images/sync-tags", { ids, reason: r.reason }); toast(`Tags updated on ${x.changed} image(s) — no box changed`); reloadBrowse(); }
  catch (e) { toastError(e); }
}

async function editCase() {
  const ids = [...state.selected];
  const r = await formDialog({ title: `Inspection case — ${ids.length} image(s)`,
    intro: `<p class="small muted">Only <b>inspection cases</b> judge the PASS / FAIL decision in evaluations. An unlabelled image that shows only part of the recipe is a <b>partial image</b> (detector metrics only). Label what the images show — the ground truth stays the annotated boxes (a label that contradicts them is reported, never used). Images of ONE physical packing cycle (e.g. before and after a packet is placed out of view) share an <b>inspection cycle</b> id.</p>`,
    fields: [{ name: "scenario", label: "Scenario", type: "select", value: "", options: [{ value: "", label: "— (no label)" }, { value: "complete", label: "complete arrangement" }, { value: "missing", label: "missing packet(s)" }, { value: "duplicate", label: "duplicate packet(s)" }, { value: "partial", label: "partial image (not an inspection case)" }, { value: "undetermined", label: "undetermined (cannot be decided from these images)" }] },
      { name: "cycle", label: "Inspection cycle id (empty = none)", value: "" }],
    submitText: "Save labels",
    onSubmit: (v) => api.post("/api/datasets/images/tags", { ids, changes: { scenario: v.scenario || null, inspection_cycle: v.cycle || null } }) });
  if (r) { toast("Inspection case labels saved"); reloadBrowse(); }
}

async function editTags() {
  const ids = [...state.selected];
  const r = await tagsDialog(`Edit tags of ${ids.length} image(s)`, false);
  if (!r) return;
  try { await api.post("/api/datasets/images/tags", { ids, changes: r.changes }); toast("Tags updated"); reloadBrowse(); }
  catch (e) { toastError(e); }
}
async function setSession() {
  const ids = [...state.selected];
  const r = await formDialog({ title: `Recording session of ${ids.length} image(s)`, submitText: "Save",
    intro: '<p class="small muted">Images captured in ONE continuous recording belong to one session - they always stay in one split. Separately captured photographs get different sessions. Importing files together does not make them one session. Empty = no recorded session (the planner then groups by video name / capture time / near-duplicates). Every change is recorded.</p>',
    fields: [{ name: "group", label: "Session name", value: "", placeholder: "e.g. 2026-10-27 P1 hand-held session 2", full: true }],
    onSubmit: (v) => api.post("/api/datasets/images/tags", { ids, changes: { group: (v.group || "").trim() || null } }) });
  if (r) { toast("Recording session saved - re-plan the split"); reloadBrowse(); }
}
// keep only chosen classes of ONE product / variant and drop images without a valid annotation (preview -> confirm;
// the backend takes a verified workspace backup before changing anything)
async function cleanDataset() {
  if (!CTX.product_id || !CTX.variant_id) { toast("Select a product AND a variant at the top first", "warn"); return; }
  const prod = PRODUCTS.find((p) => p.id === CTX.product_id), v = prod?.variants.find((x) => x.id === CTX.variant_id);
  const latest = v?.revisions?.[0];
  let rev = null;
  try { if (latest) rev = await api.get(`/api/products/${prod.id}/variants/${v.id}/revisions/${latest.revision}`); } catch { /* none */ }
  const classes = await api.get("/api/classes");
  const def = new Set(rev ? rev.packets.map((x) => x.class_name) : []);
  const r = await formDialog({ title: `Clean dataset — ${prod.name} / ${v.name}`, size: "wide",
    intro: `<p class="small muted">Keeps only the ticked classes for this variant: boxes of other classes are removed (new annotation revisions), images without a valid annotation or with only other classes leave the working dataset. Other variants, frozen dataset versions and models are not changed. You see a preview first.</p>`,
    fields: [{ name: "keep", label: "Classes to keep", type: "html", full: true, html: `<div class="chips">${classes.map((c) => `<label class="check chip"><input type="checkbox" name="keep" value="${esc(c.name)}" ${def.has(c.name) ? "checked" : ""}> ${esc(c.name)}</label>`).join("")}</div>` },
      { name: "untagged", label: "Also include images WITHOUT any product tag (e.g. a YOLO import); kept ones get tagged with this variant", type: "checkbox", value: false, full: true }],
    submitText: "Preview",
    onSubmit: async (x, root) => {
      const keep = [...root.querySelectorAll("input[name=keep]:checked")].map((i) => i.value);
      return api.post("/api/datasets/cleanup/plan", { product_id: prod.id, variant_id: v.id, keep, include_untagged: !!x.untagged });
    } });
  if (!r) return;
  const del = r.classes.filter((c) => c.delete_definition).map((c) => c.class), stay = r.classes.filter((c) => !c.delete_definition);
  const summary = `<div class="stack small">
    <div><b>${r.images_in_scope}</b> image(s) in scope${r.untagged_in_scope ? ` (incl. ${r.untagged_in_scope} untagged)` : ""} → <b>${r.images_after}</b> after cleanup</div>
    <div>Remove <b>${r.remove.length}</b> image(s): ${r.remove_permanently} deleted permanently, ${r.remove_from_dataset_only} only removed from the dataset (used by a frozen version / model) · reasons: ${esc(Object.entries(r.remove.reduce((a, x) => ({ ...a, [x.reason]: (a[x.reason] || 0) + 1 }), {})).map(([k, n]) => `${k} ${n}`).join(", ") || "—")}</div>
    <div>Strip other-class boxes from <b>${r.strip.length}</b> image(s) · <b>${r.boxes_removed}</b> box(es) removed in total of ${r.boxes_before}</div>
    ${r.untagged_to_tag ? `<div>Tag <b>${r.untagged_to_tag}</b> untagged image(s) with this variant</div>` : ""}
    <div>Class definitions deleted: ${esc(del.join(", ") || "none")}${stay.length ? ` · kept (used elsewhere): ${esc(stay.map((c) => `${c.class} — ${c.kept_because}`).join("; "))}` : ""}</div>
    <div>${esc(r.frozen_versions_note)}</div>
    <div class="muted">A verified backup of the whole workspace is created first (restorable from Logs &amp; Reports → backups).</div></div>`;
  const ok_ = await reasonDialog({ title: "Apply dataset cleanup", message: raw(summary), confirmText: "Back up and apply", danger: true });
  if (!ok_) return;
  try {
    const t = await runTaskDialog("Backing up and cleaning the dataset", () => api.post("/api/datasets/cleanup/apply", { plan_id: r.id, reason: ok_.reason }), { cancellable: false });
    const x = t.result;
    modal({ title: "Dataset cleanup applied", body: raw(`<div class="stack small"><div><b>${x.images_after}</b> image(s) and <b>${x.boxes_after}</b> box(es) remain in this variant.</div>
      <div>${x.deleted_images} image(s) deleted · ${x.removed_from_dataset} removed from the dataset only · ${x.stripped_images} image(s) stripped of other classes${x.tagged_untagged_images ? ` · ${x.tagged_untagged_images} untagged image(s) tagged` : ""}</div>
      <div>Class definitions deleted: ${esc(x.deleted_classes.join(", ") || "none")}</div>
      ${x.zero_in_split.length ? alertBox("warn", `Kept classes with no box in a split: ${x.zero_in_split.join(", ")} — collect / re-split; nothing was duplicated or invented.`).__raw : ""}
      <div class="muted">Backup: ${esc(x.backup)}<br>Report: ${esc(x.report_path)}</div></div>`) });
    SUMMARY = await api.get("/api/datasets/summary"); refreshKpis(); reloadBrowse();
  } catch (e) { toastError(e, "Cleanup not applied: "); }
}

async function deleteSel() {
  const ids = [...state.selected];
  if (!(await confirmDialog({ title: "Delete images", message: `Delete ${ids.length} image(s) and their annotations? Images in a frozen dataset version are protected and cannot be deleted.`, confirmText: "Delete", danger: true }))) return;
  try { await api.post("/api/datasets/images/delete", { ids }); toast(`${ids.length} image(s) deleted`); reloadBrowse(); }
  catch (e) { toastError(e); }
}

/** Tag form shared by import + edit. Returns {changes|tags, split}. */
async function tagsDialog(title, withSplit, preset = {}) {
  const pid = preset.product_id || CTX.product_id, vid = preset.variant_id || CTX.variant_id;
  if (!pid || !vid) {
    modal({ title, body: raw(alertBox("warn", "Choose the product and variant at the top first — images are added to that product's dataset.").__raw) });
    return null;
  }
  let cfg;
  try { cfg = await api.get(`/api/products/${encodeURIComponent(pid)}/variants/${encodeURIComponent(vid)}/packet-types`); }
  catch (e) { toastError(e); return null; }
  const pre = new Set(preset.packet_type_ids || []);
  const chips = cfg.packet_types.map((p) => `<label class="check chip"><input type="checkbox" name="pt" value="${esc(p.id)}" ${pre.has(p.id) ? "checked" : ""}> ${esc(p.code)}${p.name && p.name !== p.code ? " " + esc(p.name) : ""}</label>`).join("");
  return formDialog({ title, size: "wide", submitText: withSplit ? "Upload" : "Save", fields: [
    { name: "pv", type: "html", full: true, html: `<div class="field"><span>${withSplit ? "Adding to" : "Images of"}</span><div><b>${esc(cfg.label)}</b></div></div>` },
    { name: "pts", type: "html", full: true, html: cfg.configured
      ? `<div class="field"><span>Packets visible in these images <span class="hint">optional</span></span><div class="chips">${chips}</div>
         <div class="small muted">Only used to check that each image's boxes are complete — it does not replace drawing the boxes in Annotation.</div></div>`
      : `<div class="small muted">${esc(cfg.label)} has no packets configured yet (Products &amp; Recipes), so packets cannot be tagged. ${withSplit ? "You can still upload the images." : ""}</div>` },
    ...(cfg.configured ? [{ name: "appearance", label: "These images show a NEW appearance of the ticked packets", type: "checkbox", value: !!preset.current_appearance, full: true }] : []),
    ...(withSplit ? [{ name: "split", label: "Split", type: "select", value: "auto", options: [{ value: "auto", label: "automatic (keeps recordings together)" }, { value: "train", label: "train" }, { value: "val", label: "val" }, { value: "test", label: "test" }] },
      { name: "group", label: "Recording group", hint: "optional — keeps these images in one split", placeholder: "e.g. 2026-10-12 session A" }] : []),
  ], onSubmit: async (v, root) => {
    const ptids = Array.from(root.querySelectorAll("input[name=pt]:checked")).map((i) => i.value);
    const tags = { product_id: cfg.product.id, variant_id: cfg.variant.id, packet_type_ids: ptids, current_appearance: !!v.appearance };
    if (withSplit) return { tags: { ...tags, group: v.group || undefined }, split: v.split };
    return { changes: { packet_type_ids: ptids } };                    // bulk tagging never moves images
  } });
}

// ==================================================================== import
function renderImport(body, h) {
  body.innerHTML = `<div class="card-b grid grid-2">
    ${importCard("images", "Images or a folder of images", "JPG / PNG / BMP. Exact duplicates within this product/variant are skipped. Tag them with product, packets shown and split.", "image/*")}
    ${importCard("yolo", "Labelled YOLO dataset (folder)", "A folder with data.yaml + images/&lt;split&gt; + labels/&lt;split&gt;. Labels are converted, never generated; a manifest CSV with image_path + product is used for tags.", "", true)}
    ${importCard("frames", "Video → frames", "Every n-th frame becomes an image; all frames share one recording group so they stay in one split.", "video/*")}
    ${importCard("cycle", "Recorded packing cycle (evaluation evidence)", "One complete packing cycle + its TRUE packet list (incl. deliberate missing / duplicate faults). Run through the live engine during evaluation.", "video/*")}
    <div class="card"><div class="card-h"><h2>Camera capture</h2></div><div class="card-b stack">
      <div class="small muted">The backend owns the camera (one owner at a time). Capture is refused while live inspection uses it.</div>
      <div class="row"><label class="field"><span>Camera</span><input type="number" id="cap-idx" min="0" max="9" value="0" style="width:80px"></label>
      <label class="field"><span>Frames</span><input type="number" id="cap-n" min="1" max="50" value="1" style="width:80px"></label>
      <label class="field"><span>Interval ms</span><input type="number" id="cap-int" min="50" max="10000" value="500" style="width:100px"></label></div>
      <div class="row"><button class="btn" id="cap-preview">${icon("camera").__raw} Preview</button><button class="btn btn-primary" id="cap-go">Capture into dataset…</button></div>
      <div id="cap-out"></div></div></div>
  </div><div class="card-b" id="import-result"></div>`;
  const zones = { images: { kind: "images", accept: "image/*", folder: false }, yolo: { kind: "yolo", folder: true }, frames: { kind: "video", accept: "video/*", multiple: false }, cycle: { kind: "video", accept: "video/*", multiple: false } };
  Object.entries(zones).forEach(([id, z]) => {
    dropzone($(`#dz-${id}`), { accept: z.accept || "", folder: z.folder, multiple: z.multiple !== false, onFiles: (files) => startImport(id, z.kind, files) });
    $(`#dz-${id}-folder`)?.addEventListener("click", (e) => {
      e.stopPropagation();
      const inp = document.createElement("input"); inp.type = "file"; inp.webkitdirectory = true; inp.multiple = true;
      inp.onchange = () => startImport(id, z.kind, Array.from(inp.files).map((f) => ({ file: f, path: f.webkitRelativePath || f.name })));
      inp.click();
    });
  });
  $("#cap-preview").onclick = () => {
    mount("#cap-out", `<div class="stage" style="min-height:200px"><img alt="camera preview" src="/api/camera/snapshot.jpg?index=${+$("#cap-idx").value}&t=${Date.now()}"></div>`);
    $("#cap-out img").onerror = async () => {
      try { await api.get(`/api/camera/snapshot.jpg?index=${+$("#cap-idx").value}`); }
      catch (e) { mount("#cap-out", alertBox("err", `Camera unavailable: ${e.message}`).__raw); }
    };
  };
  $("#cap-go").onclick = async (ev) => {
    const t = await tagsDialog("Tags for captured frames", true, { product_id: CTX.product_id, variant_id: CTX.variant_id });
    if (!t) return;
    setBusy(ev.target, true);
    try {
      const r = await api.post("/api/datasets/capture", { camera_index: +$("#cap-idx").value, count: +$("#cap-n").value, interval_ms: +$("#cap-int").value, tags: t.tags, split: t.split });
      mount("#cap-out", alertBox("ok", `${r.imported.length} frame(s) captured into group ${r.group}.`).__raw);
      SUMMARY = await api.get("/api/datasets/summary"); refreshKpis();
    } catch (e) { mount("#cap-out", alertBox("err", e.message).__raw); }
    finally { setBusy(ev.target, false); }
  };
  if (h.import === "images" && h.pt) {
    mount("#import-result", alertBox("info", raw(`Importing images of a new appearance: choose the files above — packet <b>${esc(h.pt)}</b> will be pre-selected with its current appearance revision.`)).__raw);
    window.__preset = { packet_type_ids: [h.pt], current_appearance: h.appearance === "1" };
  }
}

function importCard(id, title, text, accept, folder = false) {
  return `<div class="card"><div class="card-h"><h2>${title}</h2></div><div class="card-b stack"><div class="small muted">${text}</div>
    <div class="dropzone" id="dz-${id}" tabindex="0" role="button" aria-label="${esc(title)}">${icon("upload").__raw}<div>Drop ${folder ? "a folder" : "files"} here or click to choose</div>
    ${id === "images" ? `<button class="btn btn-sm mt-s" id="dz-${id}-folder" type="button">Choose a folder…</button>` : ""}</div></div></div>`;
}

async function startImport(id, kind, files) {
  if (!files.length) return;
  const out = $("#import-result");
  let opts = {};
  if (id === "images" || id === "frames") {
    const t = await tagsDialog(id === "frames" ? `Tags for frames of ${files[0].file.name}` : `Tags for ${files.length} image(s)`, true,
      { product_id: CTX.product_id, variant_id: CTX.variant_id, ...(window.__preset || {}) });
    if (!t) return;
    opts = t;
    if (id === "frames") {
      const ev = await formDialog({ title: "Frame extraction", submitText: "Extract", fields: [{ name: "every_n", label: "Every n-th frame", type: "number", value: 15, min: 1, max: 1000 },
        { name: "max_frames", label: "Maximum frames", type: "number", value: 300, min: 1, max: 5000 }], onSubmit: async (v) => v });
      if (!ev) return;
      Object.assign(opts, ev);
    }
  } else if (id === "yolo") {
    const r = await formDialog({ title: "Import YOLO dataset", submitText: "Import", fields: [
      { name: "register_unknown", label: "Register classes from data.yaml that the platform does not know yet (otherwise the import is refused)", type: "checkbox", value: false, full: true }],
      onSubmit: async (v) => v });
    if (!r) return;
    opts = r;
  } else if (id === "cycle") {
    opts = await cycleDialog(files[0].file.name);
    if (!opts) return;
  }
  const total = files.reduce((s, f) => s + f.file.size, 0);
  const ctrl = new AbortController();
  mount(out, html`<div class="card"><div class="card-b stack"><div class="row between"><b>Uploading ${files.length} file(s) · ${fmtBytes(total)}</b><button class="btn btn-sm btn-danger" id="up-cancel">Cancel</button></div><div id="up-bar">${progressBar(0, total)}</div></div></div>`);
  $("#up-cancel").onclick = () => ctrl.abort();
  let up;
  try {
    up = await uploadFiles(kind, files, (s, t) => mount("#up-bar", progressBar(s, t).__raw), ctrl.signal);
  } catch (e) { mount(out, alertBox(e.name === "AbortError" ? "warn" : "err", e.name === "AbortError" ? "Upload cancelled." : e.message).__raw); return; }
  const rej = up.rejected.length ? `<div class="small mt-s">Rejected: ${up.rejected.slice(0, 8).map(esc).join("; ")}${up.rejected.length > 8 ? " …" : ""}</div>` : "";
  if (!up.saved) { mount(out, alertBox("err", raw(`No accepted file in the upload.${rej}`)).__raw); return; }
  try {
    if (id === "cycle") {
      const v = await api.post("/api/datasets/videos", { upload_id: up.upload_id, ...opts });
      mount(out, alertBox("ok", raw(`Recorded cycle <b>${esc(v.original_name)}</b> registered: ${v.frames} frames @ ${v.fps} fps, true packets ${esc(Object.entries(v.true_counts).map(([c, q]) => `${c}×${q}`).join(", "))}.${rej}`)).__raw);
      return;
    }
    const url = { images: "/api/datasets/import/images", yolo: "/api/datasets/import/yolo", frames: "/api/datasets/import/video-frames" }[id];
    const t = await runTaskDialog("Importing into the dataset", () => api.post(url, { upload_id: up.upload_id, ...opts }));
    const r = t.result || {};
    const parts = [`<b>${r.imported ?? 0}</b> added to ${esc(scopeLabel() || "the dataset")}`,
      `${r.duplicates ?? 0} skipped as duplicates in this product/variant`];
    if (r.also_in_other_products) parts.push(`${r.also_in_other_products} of the added images are also in another product — stored once, annotated and split separately here`);
    if (r.annotated !== undefined) parts.push(`${r.annotated} with labels, ${r.negative} negative, ${r.unannotated} unannotated`);
    if (r.frames_extracted) parts.push(`${r.frames_extracted} frames extracted (group ${esc(r.group)})`);
    if (r.cancelled || t.status === "cancelled") parts.push("<b>cancelled</b>");
    const errs = (r.errors || []).length ? `<div class="small mt-s">Errors:<br>${r.errors.map(esc).join("<br>")}</div>` : "";
    mount(out, alertBox(r.errors?.length && !r.imported ? "err" : r.errors?.length || (r.duplicates && !r.imported) ? "warn" : "ok", raw(parts.join(" · ") + errs + rej)).__raw);
    SUMMARY = await api.get("/api/datasets/summary"); refreshKpis();
  } catch (e) { mount(out, alertBox("err", e.message).__raw); }
}

function cycleDialog(name) {
  return new Promise((resolve) => {
    const opts = PRODUCTS.flatMap((p) => p.variants.map((v) => ({ value: `${p.id}|${v.id}`, label: `${p.name} / ${v.name}` })));
    if (!opts.length) { toast("Create a product first", "warn"); resolve(null); return; }
    const { root, close } = modal({ title: `Recorded cycle — ${name}`, size: "wide", body: raw(`<div class="stack">
      <label class="field"><span>Product / variant *</span><select data-pv>${opts.map((o) => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join("")}</select></label>
      <div class="form-grid"><label class="field"><span>Recording group</span><input type="text" data-group placeholder="session / video name"></label>
      <label class="field"><span>Notes</span><input type="text" data-notes placeholder="e.g. fault test: P3 placed twice"></label></div>
      <div class="section-title">True packet list of this recorded cycle <span class="muted">(defaults = the recipe; change for missing / duplicate fault tests)</span></div>
      <div data-counts>${loadingBox().__raw}</div><div data-err></div></div>`),
      footer: raw(`<button class="btn" data-close>Cancel</button><button class="btn btn-primary" data-yes>Register</button>`) });
    const fill = async () => {
      const [pid, vid] = root.querySelector("[data-pv]").value.split("|");
      const prod = PRODUCTS.find((p) => p.id === pid), v = prod.variants.find((x) => x.id === vid);
      let exp = {};
      const rev = v.active_revision || v.revisions[0]?.revision;
      if (rev) { try { const r = await api.get(`/api/products/${pid}/variants/${vid}/revisions/${rev}`); r.packets.forEach((x) => { exp[x.class_name] = x.expected_qty; }); } catch { /* defaults stay 0 */ } }
      const classes = await api.get("/api/classes");
      mount(root.querySelector("[data-counts]"), `<div class="table-wrap" style="max-height:300px"><table class="t"><thead><tr><th>Class</th><th class="num">Really placed</th></tr></thead><tbody>${classes.map((c) => `<tr><td><code>${esc(c.name)}</code></td><td class="num"><input type="number" min="0" max="99" value="${exp[c.name] || 0}" data-cls="${esc(c.name)}" style="width:80px"></td></tr>`).join("")}</tbody></table></div>`);
    };
    root.querySelector("[data-pv]").onchange = fill; fill();
    root.querySelector("[data-yes]").onclick = () => {
      const [pid, vid] = root.querySelector("[data-pv]").value.split("|");
      const counts = {};
      root.querySelectorAll("[data-cls]").forEach((i) => { if (+i.value > 0) counts[i.dataset.cls] = +i.value; });
      if (!Object.keys(counts).length) { root.querySelector("[data-err]").innerHTML = alertBox("err", "The cycle must contain at least one packet.").__raw; return; }
      close(); resolve({ product_id: pid, variant_id: vid, true_counts: counts, group: root.querySelector("[data-group]").value || null, notes: root.querySelector("[data-notes]").value });
    };
    root.querySelector("[data-close]").addEventListener("click", () => resolve(null));
  });
}

// ==================================================================== split
export function scopeLabel() {
  const prod = PRODUCTS.find((p) => p.id === CTX.product_id), v = prod?.variants.find((x) => x.id === CTX.variant_id);
  return prod && v ? `${prod.name}${prod.variants.length > 1 ? " / " + v.name : ""}` : null;
}
const scopeQuery = () => `product_id=${encodeURIComponent(CTX.product_id || "")}&variant_id=${encodeURIComponent(CTX.variant_id || "")}`;
function needScope(body, what) {
  return false;                 // the server decides: without a product it refuses as soon as two products have data
}
function scopeNote(what) {
  return scopeLabel() ? alertBox("ok", raw(`Only the dataset of <b>${esc(scopeLabel())}</b> is used for ${esc(what)}. Images of other products are never included; images shared with this product keep their split.`)).__raw
    : alertBox("warn", raw(`No product selected: ${esc(what)} covers the workspace's dataset. This is refused as soon as two products have data — choose the <b>product and variant</b> at the top.`)).__raw;
}
function renderReadiness(body, h) {
  if (needScope(body, "the readiness check and dataset versions")) return;
  return renderReadinessTab(body, h, { summary: SUMMARY, scope: () => ({ ...CTX, label: scopeLabel() }),
    onChange: async () => { SUMMARY = await api.get("/api/datasets/summary"); refreshKpis(); } });
}

// ==================================================================== recorded cycles
async function renderVideos(body) {
  body.innerHTML = `<div class="card-b stack">${alertBox("info", "Each recorded cycle is ONE complete packing cycle with its TRUE packet list. Evaluation runs it through the live engine (tracking, P2/P3 specialist, cycle rules). Cycles whose frames a model was trained on count as training data for that model, never as evidence. Import new ones on the Import tab.").__raw}<div id="vids">${loadingBox().__raw}</div></div>`;
  try {
    const vs = await api.get("/api/datasets/videos");
    mount("#vids", table([{ label: "Video", render: (v) => v.original_name }, { label: "Variant", render: (v) => v.variant_label },
      { label: "True packet list", render: (v) => Object.entries(v.true_counts).map(([c, q]) => `${c}×${q}`).join(", ") },
      { label: "Frames", num: true, render: (v) => `${v.frames} @ ${v.fps}` }, { label: "Size", render: (v) => `${v.width}×${v.height}` },
      { label: "Group", render: (v) => v.group }, { label: "Notes", render: (v) => v.notes }, { label: "Imported", render: (v) => fmtTime(v.imported_at) }],
    vs, { empty: "No recorded cycles." }).__raw);
  } catch (e) { mount("#vids", errorBox(e).__raw); }
}

init().catch((e) => mount("#tabs-host", errorBox(e).__raw));
