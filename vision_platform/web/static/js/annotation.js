// Annotation workspace: interactive bounding-box canvas. Boxes are kept in IMAGE pixels; the backend stores them
// (and converts to YOLO normalised labels on export with the frozen class order). Nothing is shown as saved until
// the backend confirms the new annotation revision.
import { api, ApiError, waitTask } from "./api.js";
import { getContext, guardUnsaved, products as loadProducts } from "./app.js";
import { $, $$, alertBox, badge, esc, fmtTime, formDialog, html, icon, modal, mount, raw, readHash, toast, toastError } from "./ui.js";
let PRODS = null;                                   // product names for the stable ids on images
loadProducts().then((x) => { PRODS = x; }).catch(() => {});

const HANDLE = 7;              // handle half-size in screen px
const MIN_BOX = 4;             // image px
const S = {
  ids: [], idx: -1, filter: "", statusFilter: "",
  meta: null, ann: null, expected: [], tagged: [], affected: [], ret: null, classes: [], cls: null,
  boxes: [], saved: "[]", sel: -1, undo: [], redo: [],
  img: null, scale: 1, ox: 0, oy: 0, tool: "draw", spaceDown: false,
  drag: null, hover: null, saving: false, listMeta: {},
};
const canvas = $("#canvas"), stage = $("#stage"), ctx = canvas.getContext("2d");

// ------------------------------------------------------------------ colours (stable per class name)
function color(name) {
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i) * (i + 7)) % 360;
  return `hsl(${h}, 78%, 52%)`;
}
const dirty = () => JSON.stringify(S.boxes) !== S.saved;
guardUnsaved(dirty);

// ------------------------------------------------------------------ geometry
const toImg = (sx, sy) => [(sx - S.ox) / S.scale, (sy - S.oy) / S.scale];
const toScr = (ix, iy) => [ix * S.scale + S.ox, iy * S.scale + S.oy];
const clampX = (x) => Math.max(0, Math.min(S.meta.width, x));
const clampY = (y) => Math.max(0, Math.min(S.meta.height, y));
function norm(b) {
  return { class_name: b.class_name, x1: Math.min(b.x1, b.x2), y1: Math.min(b.y1, b.y2), x2: Math.max(b.x1, b.x2), y2: Math.max(b.y1, b.y2), ...(b.held ? { held: true } : {}) };
}
function handles(b) {
  const [x1, y1] = toScr(b.x1, b.y1), [x2, y2] = toScr(b.x2, b.y2), mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  return { nw: [x1, y1], n: [mx, y1], ne: [x2, y1], e: [x2, my], se: [x2, y2], s: [mx, y2], sw: [x1, y2], w: [x1, my] };
}
function hitHandle(sx, sy) {
  if (S.sel < 0) return null;
  for (const [k, [hx, hy]] of Object.entries(handles(S.boxes[S.sel]))) {
    if (Math.abs(sx - hx) <= HANDLE + 2 && Math.abs(sy - hy) <= HANDLE + 2) return k;
  }
  return null;
}
function hitBox(sx, sy) {
  const [ix, iy] = toImg(sx, sy);
  const inside = (b) => ix >= b.x1 && ix <= b.x2 && iy >= b.y1 && iy <= b.y2;
  if (S.sel >= 0 && inside(S.boxes[S.sel])) return S.sel;
  let best = -1, area = Infinity;                      // smallest box under the cursor wins (nested packets)
  S.boxes.forEach((b, i) => { const a = (b.x2 - b.x1) * (b.y2 - b.y1); if (inside(b) && a < area) { best = i; area = a; } });
  return best;
}

// ------------------------------------------------------------------ rendering
function resize() {
  const r = stage.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
function fit() {
  if (!S.img) return;
  const r = stage.getBoundingClientRect(), pad = 16;
  S.scale = Math.min((r.width - 2 * pad) / S.meta.width, (r.height - 2 * pad) / S.meta.height);
  S.ox = (r.width - S.meta.width * S.scale) / 2; S.oy = (r.height - S.meta.height * S.scale) / 2;
  draw();
}
function zoomAt(f, sx, sy) {
  const ns = Math.max(0.05, Math.min(20, S.scale * f));
  const [ix, iy] = toImg(sx, sy);
  S.scale = ns; S.ox = sx - ix * ns; S.oy = sy - iy * ns;
  draw();
}
function draw() {
  const r = stage.getBoundingClientRect();
  ctx.clearRect(0, 0, r.width, r.height);
  if (!S.img) return;
  ctx.imageSmoothingEnabled = S.scale < 2;
  ctx.drawImage(S.img, S.ox, S.oy, S.meta.width * S.scale, S.meta.height * S.scale);
  const fs = 12;
  ctx.font = `600 ${fs}px Segoe UI, system-ui, sans-serif`;
  const all = S.drag?.mode === "draw" ? [...S.boxes, norm(S.drag.box)] : S.boxes;
  all.forEach((b, i) => {
    const [x1, y1] = toScr(b.x1, b.y1), [x2, y2] = toScr(b.x2, b.y2);
    const c = color(b.class_name), active = i === S.sel;
    ctx.fillStyle = c.replace("hsl", "hsla").replace(")", ", 0.12)");
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.lineWidth = active ? 2.5 : 1.8;
    ctx.strokeStyle = c;
    ctx.setLineDash(active ? [6, 4] : []);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
    const label = b.class_name + (b.held ? " ✋" : ""), tw = ctx.measureText(label).width + 8;
    const ty = y1 - fs - 6 < 0 ? y1 : y1 - fs - 6;
    ctx.fillStyle = c; ctx.fillRect(x1, ty, tw, fs + 6);
    ctx.fillStyle = "#fff"; ctx.fillText(label, x1 + 4, ty + fs + 1);
  });
  if (S.sel >= 0 && !(S.drag?.mode === "draw")) {
    Object.values(handles(S.boxes[S.sel])).forEach(([hx, hy]) => {
      ctx.fillStyle = "#fff"; ctx.strokeStyle = "#1d4ed8"; ctx.lineWidth = 1.5;
      ctx.fillRect(hx - HANDLE / 2 - 1, hy - HANDLE / 2 - 1, HANDLE + 2, HANDLE + 2);
      ctx.strokeRect(hx - HANDLE / 2 - 1, hy - HANDLE / 2 - 1, HANDLE + 2, HANDLE + 2);
    });
  }
}

// ------------------------------------------------------------------ edit history
function snapshot() { S.undo.push(JSON.stringify(S.boxes)); if (S.undo.length > 200) S.undo.shift(); S.redo = []; }
function undo() { if (!S.undo.length) return; S.redo.push(JSON.stringify(S.boxes)); S.boxes = JSON.parse(S.undo.pop()); S.sel = -1; changed(); }
function redo() { if (!S.redo.length) return; S.undo.push(JSON.stringify(S.boxes)); S.boxes = JSON.parse(S.redo.pop()); S.sel = -1; changed(); }
function changed() { draw(); renderBoxes(); renderSaveState(); }

function setClassForSelected(name) {
  if (S.sel < 0 || S.boxes[S.sel].class_name === name) return;
  snapshot(); S.boxes[S.sel].class_name = name; changed();
}
function deleteSelected() {
  if (S.sel < 0) return;
  snapshot(); S.boxes.splice(S.sel, 1); S.sel = -1; changed();
}

// ------------------------------------------------------------------ pointer interaction
const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", (e) => {
  if (!S.img) return;
  stage.focus();
  canvas.setPointerCapture(e.pointerId);
  const [sx, sy] = pos(e);
  if (e.button === 1 || S.tool === "pan" || S.spaceDown) { S.drag = { mode: "pan", sx, sy, ox: S.ox, oy: S.oy }; return; }
  if (e.button !== 0) return;
  const h = hitHandle(sx, sy);
  if (h) { S.drag = { mode: "resize", handle: h, before: JSON.stringify(S.boxes), orig: { ...S.boxes[S.sel] } }; return; }
  const hit = hitBox(sx, sy);
  if (hit >= 0) {
    S.sel = hit; const [ix, iy] = toImg(sx, sy);
    S.drag = { mode: "move", before: JSON.stringify(S.boxes), ix, iy, orig: { ...S.boxes[hit] } };
    changed(); return;
  }
  if (!S.cls) { toast("Choose a class first", "warn"); return; }
  const [ix, iy] = toImg(sx, sy);
  S.sel = -1;
  S.drag = { mode: "draw", box: { class_name: S.cls, x1: clampX(ix), y1: clampY(iy), x2: clampX(ix), y2: clampY(iy) } };
});
canvas.addEventListener("pointermove", (e) => {
  const [sx, sy] = pos(e);
  const d = S.drag;
  if (!d) {
    const h = hitHandle(sx, sy);
    canvas.style.cursor = S.tool === "pan" || S.spaceDown ? "grab" : h ? ({ nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize" })[h]
      : hitBox(sx, sy) >= 0 ? "move" : "crosshair";
    if (S.img) { const [ix, iy] = toImg(sx, sy); $("#status-line").textContent = `x ${Math.round(ix)}  y ${Math.round(iy)}  ·  zoom ${(S.scale * 100).toFixed(0)}%`; }
    return;
  }
  if (d.mode === "pan") { S.ox = d.ox + sx - d.sx; S.oy = d.oy + sy - d.sy; draw(); return; }
  const [ix, iy] = toImg(sx, sy);
  if (d.mode === "draw") { d.box.x2 = clampX(ix); d.box.y2 = clampY(iy); draw(); return; }
  const b = S.boxes[S.sel], o = d.orig;
  if (d.mode === "move") {
    const w = o.x2 - o.x1, h = o.y2 - o.y1;
    const nx = Math.max(0, Math.min(S.meta.width - w, o.x1 + ix - d.ix)), ny = Math.max(0, Math.min(S.meta.height - h, o.y1 + iy - d.iy));
    Object.assign(b, { x1: nx, y1: ny, x2: nx + w, y2: ny + h });
  } else if (d.mode === "resize") {
    const k = d.handle;
    if (k.includes("w")) b.x1 = clampX(ix);
    if (k.includes("e")) b.x2 = clampX(ix);
    if (k.includes("n")) b.y1 = clampY(iy);
    if (k.includes("s")) b.y2 = clampY(iy);
  }
  draw();
});
canvas.addEventListener("pointerup", (e) => {
  const d = S.drag; S.drag = null;
  if (!d) return;
  if (d.mode === "draw") {
    const b = norm(d.box);
    if (b.x2 - b.x1 >= MIN_BOX && b.y2 - b.y1 >= MIN_BOX) { snapshot(); S.boxes.push(round(b)); S.sel = S.boxes.length - 1; }
    changed(); return;
  }
  if (d.mode === "move" || d.mode === "resize") {
    S.boxes[S.sel] = round(norm(S.boxes[S.sel]));
    if (S.boxes[S.sel].x2 - S.boxes[S.sel].x1 < MIN_BOX || S.boxes[S.sel].y2 - S.boxes[S.sel].y1 < MIN_BOX) { S.boxes = JSON.parse(d.before); toast("Box too small — change reverted", "warn"); }
    else if (JSON.stringify(S.boxes) !== d.before) { S.undo.push(d.before); S.redo = []; }
    changed();
  }
  if (d.mode === "pan") draw();
});
const round = (b) => ({ class_name: b.class_name, x1: +b.x1.toFixed(1), y1: +b.y1.toFixed(1), x2: +b.x2.toFixed(1), y2: +b.y2.toFixed(1), ...(b.held ? { held: true } : {}) });
canvas.addEventListener("wheel", (e) => { e.preventDefault(); const [sx, sy] = pos(e); zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, sx, sy); }, { passive: false });
canvas.addEventListener("dblclick", fit);

document.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName) || document.querySelector(".modal-backdrop")) return;
  const k = e.key;
  if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === "s") { e.preventDefault(); save(); return; }
  if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
  if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === "y") { e.preventDefault(); redo(); return; }
  if (k === "Delete" || k === "Backspace") { e.preventDefault(); deleteSelected(); return; }
  if (k === " ") { S.spaceDown = true; e.preventDefault(); return; }
  if (k === "Escape") { S.sel = -1; changed(); return; }
  if (k === "PageDown") { e.preventDefault(); go(S.idx + 1); return; }
  if (k === "PageUp") { e.preventDefault(); go(S.idx - 1); return; }
  if (k.toLowerCase() === "f") { fit(); return; }
  if (k === "+" || k === "=") { const r = stage.getBoundingClientRect(); zoomAt(1.2, r.width / 2, r.height / 2); return; }
  if (k === "-") { const r = stage.getBoundingClientRect(); zoomAt(1 / 1.2, r.width / 2, r.height / 2); return; }
  if (k.toLowerCase() === "b") setTool("draw");
  if (k.toLowerCase() === "h") setTool("pan");
  if (k.toLowerCase() === "g") toggleHeld();
  if (/^[1-9]$/.test(k)) { const c = orderedClasses()[+k - 1]; if (c) pickClass(c.name); }
});
document.addEventListener("keyup", (e) => { if (e.key === " ") S.spaceDown = false; });
function setTool(t) { S.tool = t; $$(".tool").forEach((b) => b.classList.toggle("active", b.dataset.tool === t)); }

// ------------------------------------------------------------------ panels
function orderedClasses() {
  const rank = (n) => (S.tagged.includes(n) ? 2 : S.expected.includes(n) ? 1 : 0);
  return [...S.classes].sort((a, b) => (rank(b.name) - rank(a.name)) || a.name.localeCompare(b.name));
}
function pickClass(name) { S.cls = name; renderClasses(); setClassForSelected(name); }
function renderActiveClass() {
  const el = $("#active-cls");
  if (!el) return;
  const warn = S.cls && S.tagged.length && !S.tagged.includes(S.cls);
  el.innerHTML = S.cls ? `Drawing: <span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${color(S.cls)}"></span> <b class="mono">${esc(S.cls)}</b>${warn ? ' <span style="color:var(--warn)" title="Not one of the packets tagged on this image">(not tagged here)</span>' : ""}` : "";
}
function renderClasses() {
  const counts = {};
  S.boxes.forEach((b) => { counts[b.class_name] = (counts[b.class_name] || 0) + 1; });
  mount("#classes", orderedClasses().map((c, i) => `<div class="cls ${c.name === S.cls ? "active" : ""}" data-c="${esc(c.name)}" tabindex="0" role="button" title="${esc(c.description || c.kind)} · ${c.boxes} box(es) in the dataset">
    <span class="k">${i < 9 ? i + 1 : ""}</span><span class="sw" style="background:${color(c.name)}"></span>
    <span class="n">${S.tagged.includes(c.name) ? "★ " : S.expected.includes(c.name) ? "☆ " : ""}${esc(c.name)}</span><span class="c">${counts[c.name] ? "×" + counts[c.name] : ""}</span></div>`).join("")
    || '<div class="empty small">No classes. Create packet types in Products, or add a defect class.</div>');
  renderActiveClass();
  $$("#classes .cls").forEach((el) => { el.onclick = () => pickClass(el.dataset.c); el.onkeydown = (e) => { if (e.key === "Enter") pickClass(el.dataset.c); }; });
}
// a packet in the operator's hand is labelled like any visible packet, and marked "in hand" (presentation condition)
function toggleHeld(on) {
  if (S.sel < 0) return;
  snapshot();
  const b = S.boxes[S.sel], v = on === undefined ? !b.held : !!on;
  if (v) b.held = true; else delete b.held;
  changed();
}
async function scopedClasses() {
  const c = getContext();
  if (!c.product_id || !c.variant_id) return [];
  return api.get(`/api/classes?product_id=${encodeURIComponent(c.product_id)}&variant_id=${encodeURIComponent(c.variant_id)}`);
}
function renderBoxes() {
  $("#box-count").textContent = `(${S.boxes.length})`;
  const opts = (sel) => S.classes.map((c) => `<option ${c.name === sel ? "selected" : ""}>${esc(c.name)}</option>`).join("");
  mount("#boxes", S.boxes.map((b, i) => `<div class="box-row ${i === S.sel ? "active" : ""}" data-i="${i}"><span class="sw" style="background:${color(b.class_name)}"></span>
    <select data-i="${i}" aria-label="Class of box ${i + 1}">${opts(b.class_name)}</select>
    <label class="check small" title="The packet is in the operator's hand (G) - visible packets are labelled whether held or placed"><input type="checkbox" data-held="${i}" ${b.held ? "checked" : ""}> in hand</label>
    <button class="btn btn-ghost btn-sm btn-icon" data-del="${i}" aria-label="Delete box ${i + 1}">${icon("trash").__raw}</button></div>`).join("")
    || '<div class="empty small">No boxes. Drag on the image to draw one.</div>');
  $$("#boxes .box-row").forEach((r) => r.addEventListener("click", (e) => { if (e.target.tagName !== "SELECT" && !e.target.closest("button")) { S.sel = +r.dataset.i; changed(); } }));
  $$("#boxes select").forEach((s) => s.onchange = () => { S.sel = +s.dataset.i; setClassForSelected(s.value); });
  $$("#boxes [data-del]").forEach((b) => b.onclick = () => { S.sel = +b.dataset.del; deleteSelected(); });
  $$("#boxes [data-held]").forEach((c) => c.onchange = () => { S.sel = +c.dataset.held; toggleHeld(c.checked); });
  renderClasses();
}
function renderSaveState(msg, kind) {
  const el = $("#save-state");
  if (msg) { el.textContent = msg; el.className = `save-state ${kind || ""}`; return; }
  if (!S.meta) { el.textContent = ""; return; }
  if (dirty()) { el.textContent = "● Unsaved changes"; el.className = "save-state dirty"; }
  else if (S.ann) { el.textContent = `✓ Saved · r${S.ann.revision}`; el.className = "save-state saved"; }
  else { el.textContent = "Not annotated yet"; el.className = "save-state"; }
  $("#undo").disabled = !S.undo.length; $("#redo").disabled = !S.redo.length; $("#del-box").disabled = S.sel < 0;
}
function renderInfo(extra = {}) {
  const m = S.meta, a = S.ann;
  const pv = PRODS && m.product_id ? PRODS.find((p) => p.id === m.product_id) : null;
  const prodTxt = m.product_id ? `${pv ? pv.name : m.product_id}${pv && m.variant_id ? " / " + (pv.variants.find((v) => v.id === m.variant_id)?.name || m.variant_id) : ""}` : "no product (shared image)";
  mount("#info", html`${m.product_id && !S.classes.length ? raw(alertBox("warn", raw(`<b>${esc(prodTxt)}</b> has no classes configured yet — define its expected packets in Products &amp; Recipes before drawing boxes.`)).__raw) : ""}<dl class="kv"><dt>Product</dt><dd><b>${prodTxt}</b>${(m.shared_with || []).length ? raw(` <span class="small muted">shared with ${esc(m.shared_with.map((s) => s.product_id).join(", "))}</span>`) : ""}</dd><dt>File</dt><dd>${m.original_name}</dd><dt>Size</dt><dd>${m.width} × ${m.height}</dd>
    <dt>Tags</dt><dd>${(extra.diagnosis?.tags || []).length ? raw(extra.diagnosis.tags.map((t) => `<span class="chip">${esc(t.code)} <code>${esc(t.class_name)}</code></span>`).join(" ")) : "none (no packet expected)"}${(extra.diagnosis?.unknown_tags || []).length ? raw(` <span class="chip" style="color:var(--err)">unknown: ${esc(extra.diagnosis.unknown_tags.join(", "))}</span>`) : ""}</dd>
    <dt>Split</dt><dd>${badge(m.split)}</dd><dt>Group</dt><dd>${m.group || "—"}</dd>
    <dt>Saved</dt><dd>${a ? raw(`${badge(a.status).__raw} r${a.revision} · ${a.boxes.length} box(es)<br><span class="small muted">${esc(fmtTime(a.updated_at))} by ${esc(a.updated_by)} · ${esc(a.source)} · ${extra.history ?? 0} earlier revision(s)</span>`) : "not annotated"}</dd>
    ${m.provenance ? raw(`<dt>Source</dt><dd class="small">${esc(m.provenance.source)} · ${esc(m.provenance.source_image)}${m.provenance.source_type ? " · " + esc(m.provenance.source_type) : ""}</dd>`) : ""}
    <dt>Versions</dt><dd>${(extra.in_versions || []).length ? extra.in_versions.map((v) => "v" + v).join(", ") + " (frozen copies keep their revision)" : "none"}</dd></dl>
    <div class="mt-s">${(extra.issues || []).length ? alertBox("err", raw(`<b>Validation errors:</b><br>${extra.issues.map(esc).join("<br>")}`)) : ""}
    ${(extra.incomplete || []).length ? alertBox("warn", raw(`<b>Incomplete:</b> ${extra.incomplete.map(esc).join("; ")} (a readiness warning; it blocks only when readiness.tags_require_boxes is on)`)) : ""}
    ${extra.diagnosis && !(extra.incomplete || []).length && extra.diagnosis.category === "untagged_classes" ? alertBox("info", extra.diagnosis.explanation) : ""}</div>`);
}

// ------------------------------------------------------------------ load / navigate / save
async function loadList() {
  const h = readHash();
  S.filter = h.filter || "";
  S.idsParam = h.ids || "";
  S.ret = h.return === "readiness" ? { focus: h.focus || "" } : null;
  const q = new URLSearchParams(S.filter);
  const ctx = getContext();
  if (!S.filter && !S.idsParam && !h.id && ctx.product_id && ctx.variant_id) {   // same scope as the Dataset page
    q.set("product_id", ctx.product_id); q.set("variant_id", ctx.variant_id);
    S.filter = q.toString();
  }
  if (S.idsParam) q.set("ids", S.idsParam);
  if (S.statusFilter) q.set("status", S.statusFilter);
  q.set("ids_only", "1");
  const r = await api.get(`/api/datasets/images?${q.toString()}`);
  S.ids = r.ids;
  const rows = await api.get(`/api/datasets/images?${new URLSearchParams({ ...Object.fromEntries(q), ids_only: "", limit: "1000" }).toString()}`);
  S.listMeta = Object.fromEntries(rows.items.map((x) => [x.id, x]));
  $("#list-count").textContent = `${S.ids.length}`;
  renderList();
  return h.id;
}
function renderList() {
  mount("#list", S.ids.slice(0, 1000).map((id, i) => {
    const m = S.listMeta[id] || { name: id, status: "unannotated" };
    return `<div class="annot-item ${i === S.idx ? "active" : ""}" data-i="${i}" role="option" tabindex="0" title="${esc(m.name)}"><span class="st st-${esc(m.status)}"></span><span class="nm">${esc(m.name)}</span></div>`;
  }).join("") + (S.ids.length > 1000 ? `<div class="small muted" style="padding:8px">first 1000 shown — narrow the filter on the Datasets page</div>` : "")
    || '<div class="empty small">No images. Import images on the Datasets page.</div>');
  $$("#list .annot-item").forEach((el) => { el.onclick = () => go(+el.dataset.i); el.onkeydown = (e) => { if (e.key === "Enter") go(+el.dataset.i); }; });
  $("#list .annot-item.active")?.scrollIntoView({ block: "nearest" });
}

async function askUnsaved() {
  if (!dirty()) return "discard";
  return new Promise((resolve) => {
    const { root, close } = modal({ title: "Unsaved annotation", body: raw("<p>Save the changes to this image first?</p>"),
      footer: raw(`<button class="btn" data-a="cancel">Cancel</button><button class="btn btn-danger" data-a="discard">Discard</button><button class="btn btn-primary" data-a="save">Save</button>`) });
    root.querySelectorAll("[data-a]").forEach((b) => b.onclick = () => { close(); resolve(b.dataset.a); });
    root.querySelector("[data-close]")?.addEventListener("click", () => resolve("cancel"));
  });
}

async function go(i, force = false) {
  if (i < 0 || i >= S.ids.length || (i === S.idx && !force)) return;
  if (!force) {
    const a = await askUnsaved();
    if (a === "cancel") return;
    if (a === "save" && !(await save())) return;
  }
  S.idx = i;
  renderList();
  await loadImage(S.ids[i]);
}

async function loadImage(id) {
  $("#stage-msg").textContent = "Loading…"; $("#stage-msg").hidden = false;
  let d;
  try { d = await api.get(`/api/datasets/images/${id}`); }
  catch (e) { $("#stage-msg").textContent = e.message; return; }
  // the class palette is the class configuration of THIS image's product variant (never every product's classes);
  // loaded BEFORE the image's state is set, so a half-loaded image (new revision, old boxes) is never visible
  const owner = `${d.meta.product_id || ""}|${d.meta.variant_id || ""}|${(d.meta.shared_with || []).length}`;
  if (owner !== S.classOwner) {
    try { S.classes = await api.get(`/api/classes?image_id=${encodeURIComponent(id)}`); S.classOwner = owner; } catch (e) { toastError(e); }
  }
  S.meta = d.meta; S.ann = d.annotation; S.expected = d.expected_classes;
  S.boxes = (d.annotation?.boxes || []).map((b) => ({ ...b }));
  S.saved = JSON.stringify(S.boxes); S.undo = []; S.redo = []; S.sel = -1;
  // a box SUGGESTION (detector box, class from the image's import tag) for an unannotated image: pre-filled UNSAVED -
  // it becomes an annotation only when a person checks / adjusts it and presses Save
  S.suggested = !d.annotation && d.suggestion && d.suggestion.class_name ? d.suggestion : null;
  if (S.suggested) S.boxes = [{ class_name: S.suggested.class_name, ...S.suggested.box }];
  S.tagged = d.diagnosis?.expected || [];
  history.replaceState(null, "", `#${new URLSearchParams({ id, ...(S.filter ? { filter: S.filter } : {}), ...(S.idsParam ? { ids: S.idsParam } : {}),
    ...(S.ret ? { return: "readiness", focus: S.ret.focus } : {}) }).toString()}`);
  const img = new Image();
  img.onload = () => {
    S.img = img; $("#stage-msg").hidden = true;
    if (img.naturalWidth !== S.meta.width || img.naturalHeight !== S.meta.height) toast("Image size differs from its metadata", "warn");
    fit();
  };
  img.onerror = () => { S.img = null; $("#stage-msg").textContent = "The image file cannot be displayed."; $("#stage-msg").hidden = false; };
  img.src = `/api/datasets/images/${id}/file`;
  // default drawing class: a packet tagged on THIS image that still lacks a box (never silently the first class of the list)
  if (S.tagged.length && !S.tagged.includes(S.cls)) S.cls = d.diagnosis.missing[0] || S.tagged[0];
  else if (S.tagged.length && d.diagnosis.missing.length) S.cls = d.diagnosis.missing[0];
  if (!S.cls || !S.classes.some((c) => c.name === S.cls)) S.cls = orderedClasses()[0]?.name || null;
  $("#pos").textContent = `${S.idx + 1} / ${S.ids.length}`;
  renderBoxes(); renderInfo(d); renderSaveState(); renderNextAffected();
  if (S.suggested) renderSaveState(`Suggested box (detector ${Math.round(S.suggested.detector_conf * 100)} %, class from the import tag ${S.suggested.class_name}) - check it covers the WHOLE packet, adjust, then Save`, "dirty");
  loadLabel(id);
}

// ------------------------------------------------------------------ classification label (separate layer)
async function loadLabel(id) {
  const sel = $("#img-label");
  if (!sel) return;
  let r;
  try { r = await api.get(`/api/labels/${id}`); } catch (e) { $("#label-state").textContent = e.message; return; }
  S.label = r.label;
  sel.innerHTML = `<option value="">— no label —</option>` + S.classes.map((c) => `<option ${r.label && r.label.label === c.name ? "selected" : ""}>${esc(c.name)}</option>`).join("");
  $("#label-state").textContent = r.label ? `✓ Saved · r${r.label.revision} · ${r.history} earlier revision(s)` : "not labelled";
}
async function saveLabel() {
  const v = $("#img-label").value;
  if (!v) { toast("Choose a class first", "warn"); return; }
  try {
    const r = await api.put(`/api/labels/${S.meta.id}`, { label: v, expected_revision: S.label ? S.label.revision : null });
    S.label = r.label;
    $("#label-state").textContent = `✓ Saved · r${r.label.revision} · ${r.history} earlier revision(s)`;
    toast(`Label saved (r${r.label.revision})`);
  } catch (e) {
    if (e instanceof ApiError && e.code === "conflict") { toast("The label was changed elsewhere — reloaded.", "err"); loadLabel(S.meta.id); }
    else toastError(e, "Label not saved: ");
  }
}

async function save(negative = false) {
  if (!S.meta || S.saving) return false;
  // any number of boxes can be saved - including none: label only what is visible (the recipe lists the classes
  // that MAY appear, not what every image must show)
  S.saving = true;
  renderSaveState("Saving…", "");
  $("#save").disabled = true;
  try {
    const r = await api.put(`/api/annotations/${S.meta.id}`, { boxes: negative ? [] : S.boxes, negative, expected_revision: S.ann ? S.ann.revision : null });
    S.ann = r.annotation;
    S.boxes = r.annotation.boxes.map((b) => ({ ...b }));
    S.saved = JSON.stringify(S.boxes);
    S.listMeta[S.meta.id] = { ...(S.listMeta[S.meta.id] || {}), status: r.annotation.status, name: S.meta.original_name };
    renderList(); changed();
    const d = await api.get(`/api/datasets/images/${S.meta.id}`);
    renderInfo(d);
    const what = r.annotation.boxes.length ? `${r.annotation.boxes.length} box(es)` : "no objects in this image";
    toast(`Saved r${r.annotation.revision} · ${what}${r.incomplete.length ? ` · note: ${r.incomplete.join("; ")} (not required)` : ""}`, "ok");
    if (S.ret) recheck();                                     // opened from readiness: re-run the check now
    return true;
  } catch (e) {
    renderSaveState("Not saved", "err");
    if (e instanceof ApiError && e.code === "conflict") {
      toast("Conflict: the annotation was changed elsewhere. Reloading the image (your edits are discarded).", "err");
      await loadImage(S.meta.id);
    } else toastError(e, "Not saved: ");
    return false;
  } finally { S.saving = false; $("#save").disabled = false; }
}

// ------------------------------------------------------------------ readiness repair mode (#return=readiness)
// After each save the readiness check is re-run on the backend; the image counts as fixed only when the NEW report
// no longer lists it. S.affected = ids the latest report still lists for the focused check.
async function recheck() {
  const el = $("#ready-progress"), check = S.ret.focus || "label completeness", id = S.meta.id;
  el.hidden = false; el.className = "small"; el.textContent = "Saved — re-running the readiness check…";
  try {
    await waitTask(await api.post("/api/datasets/readiness"));
    const rep = await api.get("/api/datasets/readiness/latest");
    const c = rep.checks.find((x) => x.check === check);
    if (!c) throw new Error(`the readiness report has no check named “${check}”`);   // never report "fixed" blindly
    S.affected = c.images;
    const still = S.affected.includes(id);
    el.className = `small ${still ? "warn-text" : "ok-text"}`;
    el.textContent = `${still ? "✗ Still flagged by" : "✓ Fixed — no longer flagged by"} “${check}” · ${S.affected.length} image(s) remaining${rep.passed ? " · dataset READY" : ""}`;
    renderNextAffected();
  } catch (e) { el.className = "small warn-text"; el.textContent = `Saved, but the readiness check could not be re-run: ${e.message}`; }
}
function nextAffectedIndex() {
  const n = S.ids.length;
  for (let k = 1; k <= n; k++) { const i = (S.idx + k) % n; if (S.affected.includes(S.ids[i]) && i !== S.idx) return i; }
  return -1;
}
function renderNextAffected() {
  const b = $("#next-affected");
  if (!S.ret) return;
  b.hidden = false;
  const i = nextAffectedIndex();
  b.disabled = i < 0;
  b.title = i < 0 ? "No other image is listed by the readiness check" : `Next: ${S.listMeta[S.ids[i]]?.name || S.ids[i]}`;
}

// ------------------------------------------------------------------ delete / remove the current image
async function deleteImage() {
  if (!S.meta) return;
  let u;
  try { u = await api.get(`/api/datasets/images/${S.meta.id}/usage`); } catch (e) { toastError(e); return; }
  const used = [u.versions.length ? `frozen dataset version(s) ${u.versions.map((v) => "v" + v).join(", ")}` : "",
    u.trained_models.length ? `training data of ${u.trained_models.map((m) => m.name).join(", ")}` : "",
    u.evaluations ? `${u.evaluations} evaluation report(s)` : ""].filter(Boolean);
  const choice = await new Promise((resolve) => {
    const { root, close } = modal({ title: "Delete image", body: raw(`<div class="stack">
      <div><b>${esc(u.name)}</b><div class="small muted mono">${esc(u.id)} · ${u.annotation_revision ? `annotation r${u.annotation_revision}` : "not annotated"}${u.label ? ` · label ${esc(u.label)}` : ""}</div></div>
      ${used.length ? alertBox("warn", raw(`Used in: ${used.map(esc).join("; ")}.<br>${esc(u.explanation)}`)).__raw : alertBox("info", "Not used by any dataset version or model.").__raw}
      <div class="small"><b>Delete permanently</b> removes the image, its annotation and all annotation revisions, its label and thumbnail from the workspace (the original file you imported from is not touched).<br>
      <b>Remove from dataset</b> keeps every file: the image disappears from the image list, readiness and new versions, and can be restored.</div>
      ${u.trained_models.length && u.can_delete ? `<label class="check"><input type="checkbox" data-lin> I understand the models keep only its fingerprint (SHA-1) in their lineage</label>` : ""}
      <label class="field"><span>Reason (for “remove from dataset”)</span><input type="text" data-reason placeholder="e.g. blurred / wrong product"></label></div>`),
      footer: raw(`<button class="btn" data-a="cancel">Cancel</button><button class="btn" data-a="archive">Remove from dataset</button>
        <button class="btn btn-danger-solid" data-a="delete" ${u.can_delete ? "" : `disabled title="${esc(u.explanation)}"`}>Delete permanently</button>`) });
    root.querySelectorAll("[data-a]").forEach((b) => b.onclick = () => {
      const lin = root.querySelector("[data-lin]");
      if (b.dataset.a === "delete" && lin && !lin.checked) { toast("Tick the lineage confirmation first", "warn"); return; }
      const reason = root.querySelector("[data-reason]").value.trim();
      if (b.dataset.a === "archive" && !reason) { toast("Give a reason for removing it", "warn"); return; }
      close(); resolve({ a: b.dataset.a, reason, lineage: !!(lin && lin.checked) });
    });
  });
  if (!choice || choice.a === "cancel") return;
  try {
    if (choice.a === "delete") await api.post("/api/datasets/images/delete", { ids: [S.meta.id], confirm_lineage: choice.lineage });
    else await api.post("/api/datasets/images/archive", { ids: [S.meta.id], reason: choice.reason });
  } catch (e) { toastError(e, choice.a === "delete" ? "Not deleted: " : "Not removed: "); return; }
  toast(choice.a === "delete" ? `Deleted ${u.name}` : `Removed ${u.name} from the dataset (restorable)`);
  S.saved = JSON.stringify(S.boxes);                         // nothing unsaved to protect any more
  const i = S.idx;
  S.ids.splice(i, 1);
  delete S.listMeta[u.id];
  $("#list-count").textContent = `${S.ids.length}`;
  if (!S.ids.length) { S.idx = -1; S.meta = null; renderList(); $("#stage-msg").textContent = "No images left in this selection."; $("#stage-msg").hidden = false; return; }
  S.idx = -1;
  await go(Math.min(i, S.ids.length - 1), true);
}

async function markNegative() {
  if (S.boxes.length) {
    const a = await new Promise((resolve) => {
      const { root, close } = modal({ title: "Mark negative", body: raw("<p>Remove all boxes and record that this image shows <b>none</b> of the classes?</p>"),
        footer: raw(`<button class="btn" data-a="0">Cancel</button><button class="btn btn-danger-solid" data-a="1">Mark negative</button>`) });
      root.querySelectorAll("[data-a]").forEach((b) => b.onclick = () => { close(); resolve(b.dataset.a === "1"); });
    });
    if (!a) return;
    snapshot(); S.boxes = []; S.sel = -1;
  }
  await save(true);
}

async function init() {
  window.addEventListener("resize", resize);
  new ResizeObserver(resize).observe(stage);
  $$(".tool").forEach((b) => b.onclick = () => setTool(b.dataset.tool));
  $("#zoom-in").onclick = () => { const r = stage.getBoundingClientRect(); zoomAt(1.2, r.width / 2, r.height / 2); };
  $("#zoom-out").onclick = () => { const r = stage.getBoundingClientRect(); zoomAt(1 / 1.2, r.width / 2, r.height / 2); };
  $("#fit").onclick = fit;
  $("#undo").onclick = undo; $("#redo").onclick = redo; $("#del-box").onclick = deleteSelected;
  $("#prev").onclick = () => go(S.idx - 1); $("#next").onclick = () => go(S.idx + 1);
  $("#save").onclick = () => save(false);
  $("#negative").onclick = markNegative;
  $("#del-image").onclick = deleteImage;
  $("#save-label").onclick = saveLabel;
  $("#list-status").onchange = async (e) => { S.statusFilter = e.target.value; S.idx = -1; await loadList(); if (S.ids.length) go(0, true); };
  $("#add-class").onclick = async () => {
    const r = await formDialog({ title: "New model class", intro: '<p class="small muted">Packet classes normally come with their packet type (Products). Use this for defect classes.</p>',
      fields: [{ name: "name", label: "Name", required: true, placeholder: "DEFECT_TORN_BAG" },
        { name: "kind", label: "Kind", type: "select", value: "defect", options: [{ value: "defect", label: "defect" }, { value: "packet", label: "packet" }] },
        { name: "description", label: "Description", full: true }], onSubmit: (v) => api.post("/api/classes", v) });
    if (r) { S.classes = await scopedClasses(); pickClass(r.name); toast(`Class ${r.name} added`); }
  };
  const h0 = readHash();
  if (h0.return === "readiness") {
    S.affected = (h0.ids || "").split(",").filter(Boolean);
    $("#next-affected").onclick = () => { const i = nextAffectedIndex(); if (i >= 0) go(i); };
    const b = $("#back-ready");
    b.href = `/datasets#${new URLSearchParams({ tab: "readiness", recheck: "1", ...(h0.focus ? { focus: h0.focus } : {}) })}`;
    b.hidden = false;
    b.onclick = async (e) => { e.preventDefault(); const a = await askUnsaved(); if (a === "cancel") return; if (a === "save" && !(await save())) return; S.saved = JSON.stringify(S.boxes); location.href = b.href; };
  }
  resize();
  try {
    S.classes = await scopedClasses();                    // the selected product/variant's classes - never all products'
    const want = await loadList();
    if (!S.ids.length) { $("#stage-msg").textContent = "No images in this selection."; renderClasses(); return; }
    const i = want ? S.ids.indexOf(want) : 0;
    await go(i >= 0 ? i : 0, true);
  } catch (e) { $("#stage-msg").textContent = e.message; toastError(e); }
}

// test / automation hook (read-only view of the editor state + coordinate mapping)
window.__annot = { state: () => ({ boxes: S.boxes, sel: S.sel, cls: S.cls, dirty: dirty(), revision: S.ann?.revision ?? null, id: S.meta?.id }),
  toScreen: (x, y) => { const r = canvas.getBoundingClientRect(); const [sx, sy] = toScr(x, y); return [sx + r.left, sy + r.top]; } };

init();
