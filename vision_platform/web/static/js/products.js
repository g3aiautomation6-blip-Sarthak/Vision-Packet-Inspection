import { api, waitTask } from "./api.js";
import { products as loadProducts, setContext } from "./app.js";
import { loadVerification } from "./verification.js";
import {
  $, $$, alertBox, badge, bindRows, confirmDialog, errorBox, esc, fmtTime, formDialog, html, icon, loadingBox, modal,
  mount, raw, readHash, reasonDialog, runTaskDialog, setBusy, setHash, table, tabs, toast, toastError,
} from "./ui.js";

let META = null, PTS = [], PRODUCTS = [], SEL = { p: null, v: null, rev: null }, CAPS = null, TRK = [];
// the recipe being edited (null = not editing). Bound to ONE product variant: switching product / variant drops it.
let EDIT = null;

async function init() {
  [META, CAPS, TRK] = await Promise.all([api.get("/api/catalog/meta"), api.get("/api/platform/capabilities"),
    api.get("/api/tracking-settings").catch(() => [])]);
  const h = readHash();
  SEL = { p: h.p || null, v: h.v || null, rev: h.rev ? +h.rev : null };
  tabs($("#tabs-host"), [{ id: "recipes", label: "Products" }, { id: "packets", label: "All packet types" },
    { id: "classes", label: "Model classes" }], ["recipes", "packets", "classes"].includes(h.tab) ? h.tab : h.pt ? "packets" : "recipes", (id, body) => {
    if (id === "recipes") renderRecipes(body);
    else if (id === "packets") renderPackets(body, h.pt);
    else renderClasses(body);
  });
}

// ==================================================================== products (one clean view)
async function renderRecipes(body) {
  body.innerHTML = `<div class="split-l" style="padding:16px"><div class="card"><div class="card-h"><h2>Products</h2>
    <button class="btn btn-sm btn-primary" id="add-product">${icon("plus").__raw} New product</button></div>
    <div id="tree">${loadingBox().__raw}</div></div><div id="detail">${loadingBox().__raw}</div></div>`;
  $("#add-product").onclick = addProduct;
  try {
    [PRODUCTS, PTS] = await Promise.all([loadProducts(true), api.get("/api/packet-types")]);
  } catch (e) { mount("#tree", errorBox(e).__raw); return; }
  if (!PRODUCTS.length) {
    mount("#tree", `<div class="empty"><h3>No products yet</h3><div>Create your first product.</div></div>`);
    mount("#detail", "");
    return;
  }
  if (!SEL.p || !PRODUCTS.some((p) => p.id === SEL.p)) { SEL.p = PRODUCTS[0].id; SEL.v = PRODUCTS[0].variants[0]?.id; }
  const prod = PRODUCTS.find((p) => p.id === SEL.p);
  if (!SEL.v || !prod.variants.some((v) => v.id === SEL.v)) SEL.v = prod.variants[0]?.id;
  if (EDIT && (EDIT.pid !== SEL.p || EDIT.vid !== SEL.v)) EDIT = null;       // never carry rows to another variant
  mount("#tree", `<ul class="tree">${PRODUCTS.map((p) => `<li><div class="ti" data-p="${esc(p.id)}">${icon("box").__raw}<b>${esc(p.name)}</b></div>
    <ul>${p.variants.map((v) => `<li><div class="ti ${p.id === SEL.p && v.id === SEL.v ? "active" : ""}" data-p="${esc(p.id)}" data-v="${esc(v.id)}">
      <span class="grow">${esc(v.name)}</span>${v.active_revision ? badge("active", "in use").__raw : ""}</div></li>`).join("")}
    <li><div class="ti small muted" data-addvariant="${esc(p.id)}">${icon("plus").__raw} Add variant</div></li></ul></li>`).join("")}</ul>`);
  const go = async (p, v) => {
    if (EDIT?.dirty && !(await confirmDialog({ title: "Discard changes?", message: "The packet list has unsaved changes.", confirmText: "Discard" }))) return;
    EDIT = null; SEL = { p, v, rev: null }; renderRecipes(body);
  };
  $$("#tree .ti[data-v]").forEach((el) => el.onclick = () => go(el.dataset.p, el.dataset.v));
  $$("#tree .ti[data-p]:not([data-v])").forEach((el) => el.onclick = () => { const p = PRODUCTS.find((x) => x.id === el.dataset.p); go(p.id, p.variants[0]?.id); });
  $$("#tree [data-addvariant]").forEach((el) => el.onclick = () => addVariant(el.dataset.addvariant));
  setHash({ p: SEL.p, v: SEL.v });
  setContext({ product_id: SEL.p, variant_id: SEL.v });
  renderVariant(prod, prod.variants.find((v) => v.id === SEL.v));
}

const STATUS_TEXT = { draft: "Draft — not submitted", pending_verification: "Waiting for verification", verified: "Verified — ready to release",
  active: "In use", superseded: "Replaced" };

function workingRevision(v) {
  // the revision the packet list shows: an open draft, else the newest non-replaced one
  return v.revisions.find((r) => r.status === "draft") || v.revisions.find((r) => r.status !== "superseded") || null;
}

async function renderVariant(prod, v) {
  if (!v) { mount("#detail", `<div class="card"><div class="empty"><h3>No variant</h3><div>Add a variant to this product.</div></div></div>`); return; }
  const wr = workingRevision(v);
  mount("#detail", html`<div class="stack">
    <section class="card"><div class="card-h"><h2>${prod.name}${prod.variants.length > 1 ? ` — ${v.name}` : ""}</h2>
      <button class="btn btn-sm" id="edit-prod">Rename product</button><button class="btn btn-sm" id="edit-var">Rename variant</button>
      <button class="btn btn-sm btn-ghost" id="del-var">${icon("trash")} Delete variant</button>
      <button class="btn btn-sm btn-ghost" id="del-prod">${icon("trash")} Delete product</button></div>
      <div class="card-b"><div class="row" id="pv-status">${loadingBox("Checking status…")}</div></div></section>
    <section class="card" id="packets-card"></section>
    <section class="card" id="verif-card"></section>
    <details class="card" id="tech"><summary class="card-h"><h2>Technical details</h2><span class="small muted">versions, verification, model assignment, data requirements</span></summary>
      <div class="card-b stack"><div id="tech-revs"></div><section id="rev-detail"></section><section class="card" id="setup"></section>
        <section class="card"><div class="card-h"><h2>Dataset &amp; evaluation requirements</h2><button class="btn btn-sm" id="edit-req">Edit…</button></div><div class="card-b" id="req-view"></div></section>
        <div class="row"><button class="btn btn-sm" id="poc2-import">Import POC2 products…</button></div></div></details></div>`);
  $("#edit-prod").onclick = () => editProduct(prod);
  $("#edit-var").onclick = () => editVariant(prod, v);
  $("#del-var").onclick = () => deleteVariant(prod, v);
  $("#del-prod").onclick = () => deleteProduct(prod);
  $("#poc2-import").onclick = importPoc2;
  $("#edit-req").onclick = () => editRequirements(prod, v);
  loadVerification($("#verif-card"), prod, v);
  $("#tech").addEventListener("toggle", () => { if ($("#tech").open && !$("#tech").dataset.loaded) { $("#tech").dataset.loaded = "1"; renderTech(prod, v); } }, { once: false });
  api.get(`/api/products/${encodeURIComponent(prod.id)}/variants/${encodeURIComponent(v.id)}/progress`).then((g) => {
    const ok = g.inspection.ready;
    mount("#pv-status", html`<span class="badge ${ok ? "b-ok" : "b-info"}">${g.status}</span><span class="small muted">${ok ? "Ready for inspection" : "Not ready for inspection yet"}${wr ? ` · packet list: ${STATUS_TEXT[wr.status] || wr.status}` : " · no packets defined yet"}</span>`);
  }).catch(() => mount("#pv-status", ""));
  if (EDIT && EDIT.pid === prod.id && EDIT.vid === v.id) { renderEditor(prod, v); return; }
  if (!wr) {
    mount("#packets-card", html`<div class="card-h"><h2>Packets</h2></div><div class="card-b"><div class="empty small">No packets defined for this variant yet.</div>
      <button class="btn btn-primary mt-s" id="start-edit">${icon("plus")} Define packets</button></div>`);
    $("#start-edit").onclick = () => startEdit(prod, v, null);
    return;
  }
  let r;
  try { r = await api.get(`/api/products/${prod.id}/variants/${v.id}/revisions/${wr.revision}`); }
  catch (e) { mount("#packets-card", errorBox(e).__raw); return; }
  const cls = r.task_type === "classification";
  mount("#packets-card", html`<div class="card-h"><h2>Packets</h2><span class="small muted">${STATUS_TEXT[r.status] || r.status}</span>
      ${r.status === "draft" ? raw(`<button class="btn btn-sm btn-primary" id="submit">Submit for verification</button>`) : ""}
      <button class="btn btn-sm" id="start-edit">${icon("pen")} ${r.status === "draft" ? "Edit" : "Change packets"}</button></div>
    <div class="card-b flush">${table([
      { label: "Packet", render: (x) => raw(`<b>${esc(x.packet_code)}</b> <span class="muted">${esc(x.packet_name)}</span>`) },
      { label: "Slot label", render: (x) => x.slot },
      cls ? { label: "Outcome", render: (x) => (x.outcome === "pass" ? "PASS" : "FAIL") } : { label: "Quantity", num: true, render: (x) => x.expected_qty },
      ...(cls ? [] : [{ label: "Required", render: (x) => (x.required === false ? "optional" : "required") }]),
    ], r.packets, { empty: "No packets." })}</div>
    ${r.status !== "draft" ? raw('<div class="card-b small muted">Changing the packets creates a new draft; the current list stays in use until the new one is verified and released.</div>') : ""}`);
  $("#start-edit").onclick = () => startEdit(prod, v, r);
  const sub = $("#submit");
  if (sub) sub.onclick = async () => {
    if (!(await confirmDialog({ title: "Submit for verification", message: "The packet list can no longer be edited after submitting. It is used for inspection only after it is verified and released.", confirmText: "Submit" }))) return;
    setBusy(sub, true);
    try { await api.post(`/api/products/${prod.id}/variants/${v.id}/revisions/${r.revision}/submit`); toast("Submitted for verification"); renderRecipes($("[data-tabbody]")); }
    catch (e) { toastError(e); setBusy(sub, false); }
  };
}

async function renderTech(prod, v) {
  mount("#tech-revs", table([
    { label: "Version", render: (r) => `r${r.revision}` }, { label: "Status", render: (r) => badge(r.status) },
    { label: "Note", render: (r) => r.note }, { label: "Created", render: (r) => fmtTime(r.created_at) },
  ], v.revisions, { onRow: () => {}, empty: "No versions." }).__raw);
  bindRows($("#tech-revs"), v.revisions, (r) => loadRevision(prod, v, r.revision));
  if (v.revisions[0]) loadRevision(prod, v, v.revisions[0].revision);
  loadSetup(prod, v);
  loadRequirements(prod, v);
}

// ==================================================================== packet list editor
async function startEdit(prod, v, rev) {
  let src = rev;
  if (!src && v.revisions.length) src = await api.get(`/api/products/${prod.id}/variants/${v.id}/revisions/${workingRevision(v).revision}`).catch(() => null);
  EDIT = { pid: prod.id, vid: v.id, draft: src && src.status === "draft" ? src.revision : null, dirty: false, msg: "",
    task: src?.task_type || "detection", rules: { ...META.default_rules, ...(src?.rules || {}) },
    rows: (src?.packets || []).map((x) => ({ packet_type_id: x.packet_type_id, code: x.packet_code, name: x.packet_name,
      slot: x.slot, qty: x.expected_qty || 1, required: x.required !== false, outcome: x.outcome || "pass" })) };
  delete EDIT.rules.optional;
  renderEditor(prod, v);
}

function renderEditor(prod, v) {
  const E = EDIT, cls = E.task === "classification";
  mount("#packets-card", html`<div class="card-h"><h2>Packets — editing</h2><span class="small muted">${E.draft ? "draft" : "new draft (saved only when you press Save)"}</span></div>
    <div class="card-b flush"><table class="t"><thead><tr><th>Packet</th><th>Slot label</th>${raw(cls ? "<th>Outcome</th>" : "<th>Quantity</th><th>Required</th>")}<th></th></tr></thead>
      <tbody>${raw(E.rows.map((x, i) => `<tr data-i="${i}"><td><b>${esc(x.code)}</b> <span class="muted">${esc(x.name)}</span> <button class="btn btn-ghost btn-sm" data-change="${i}" title="Use another packet type for this row">change</button></td>
        <td><input type="text" data-slot="${i}" value="${esc(x.slot)}" style="width:120px" aria-label="Slot label"></td>
        ${cls ? `<td><select data-outcome="${i}"><option value="pass" ${x.outcome !== "fail" ? "selected" : ""}>PASS</option><option value="fail" ${x.outcome === "fail" ? "selected" : ""}>FAIL</option></select></td>`
        : `<td><input type="number" data-qty="${i}" min="1" max="99" value="${x.qty}" style="width:80px" aria-label="Quantity"></td>
           <td><label class="check"><input type="checkbox" data-req="${i}" ${x.required ? "checked" : ""}> required</label></td>`}
        <td><button class="btn btn-ghost btn-sm btn-icon" data-rm="${i}" aria-label="Remove from the list" title="Remove from this list (the packet type itself is kept)">${icon("x").__raw}</button></td></tr>`).join("")
        || `<tr><td colspan="5" class="muted small">No packets yet — add the first one.</td></tr>`)}</tbody></table></div>
    <div class="card-b stack">
      <div><button class="btn" id="add-pk">${icon("plus")} Add packet</button></div>
      <details><summary class="small">Inspection limits</summary><div class="form-grid mt-s">
        <label class="field"><span>Minimum detection confidence</span><input type="number" id="r-mc" min="0.05" max="0.99" step="0.05" value="${E.rules.min_confidence}"></label>
        <label class="field"><span>Finish the inspection automatically after</span><select id="r-af">${raw(META.auto_finish_choices.map((s) => `<option value="${s}" ${s === E.rules.auto_finish_s ? "selected" : ""}>${s ? s + " s" : "never (operator presses Finish)"}</option>`).join(""))}</select></label>
        <label class="check full"><input type="checkbox" id="r-fu" ${E.rules.fail_on_unexpected ? "checked" : ""}> Fail when a packet that is not in this list is seen</label></div></details>
      ${E.task === "detection" && TRK.length ? raw(`<details id="r-trk"><summary class="small">Detection &amp; tracking (live engine: NMS, ByteTrack, IoU, confirmation, auto-correction, duplicates) — empty = engine default</summary><div class="form-grid mt-s">
        ${TRK.map((s) => { const cur = (E.rules.tracking || {})[s.key]; const def = s.default == null ? "" : String(s.default);
          const ctl = s.key === "nms_mode" ? `<select data-trk="${s.key}"><option value="">default (${esc(def)})</option>${["class_agnostic", "class_aware"].map((o) => `<option ${cur === o ? "selected" : ""}>${o}</option>`).join("")}</select>`
            : s.type === "bool" ? `<select data-trk="${s.key}"><option value="">default (${esc(def)})</option><option value="true" ${cur === true ? "selected" : ""}>on</option><option value="false" ${cur === false ? "selected" : ""}>off</option></select>`
            : `<input type="number" data-trk="${s.key}" min="${s.min}" max="${s.max}" step="${s.type === "int" ? 1 : 0.01}" placeholder="${esc(def)}" value="${cur ?? ""}">`;
          return `<label class="field"><span>${esc(s.key)} <span class="hint">${esc(s.unit)}</span></span>${ctl}<span class="small muted">${esc(s.meaning)}</span></label>`; }).join("")}</div></details>`) : ""}
      <div class="row"><span class="grow small" id="ed-msg" role="alert">${E.msg}</span>
        ${E.draft ? raw(`<button class="btn btn-ghost" id="ed-discard">Discard draft</button>`) : ""}
        <button class="btn" id="ed-cancel">Cancel</button><button class="btn btn-primary" id="ed-save">Save</button></div></div>`);
  const mark = () => { E.dirty = true; };
  $$("[data-slot]").forEach((el) => el.oninput = () => { E.rows[+el.dataset.slot].slot = el.value; mark(); });
  $$("[data-qty]").forEach((el) => el.oninput = () => { E.rows[+el.dataset.qty].qty = +el.value; mark(); });
  $$("[data-req]").forEach((el) => el.onchange = () => { E.rows[+el.dataset.req].required = el.checked; mark(); });
  $$("[data-outcome]").forEach((el) => el.onchange = () => { E.rows[+el.dataset.outcome].outcome = el.value; mark(); });
  $$("[data-rm]").forEach((el) => el.onclick = () => { E.rows.splice(+el.dataset.rm, 1); mark(); E.msg = ""; renderEditor(prod, v); });
  $$("[data-change]").forEach((el) => el.onclick = () => packetPicker(prod, v, +el.dataset.change));
  $("#add-pk").onclick = () => packetPicker(prod, v, null);
  $("#r-mc").oninput = (e) => { E.rules.min_confidence = +e.target.value; mark(); };
  $("#r-af").onchange = (e) => { E.rules.auto_finish_s = +e.target.value; mark(); };
  $("#r-fu").onchange = (e) => { E.rules.fail_on_unexpected = e.target.checked; mark(); };
  $$("[data-trk]").forEach((el) => el.onchange = () => {
    const t = { ...(E.rules.tracking || {}) }, k = el.dataset.trk;
    if (el.value === "") delete t[k];
    else t[k] = el.tagName === "SELECT" ? (el.value === "true" ? true : el.value === "false" ? false : el.value) : +el.value;
    E.rules.tracking = t; mark();
  });
  $("#ed-cancel").onclick = async () => {
    if (E.dirty && !(await confirmDialog({ title: "Discard changes?", message: "Your changes to the packet list are not saved.", confirmText: "Discard" }))) return;
    EDIT = null; renderVariant(prod, v);
  };
  const disc = $("#ed-discard");
  if (disc) disc.onclick = async () => {
    if (!(await confirmDialog({ title: "Discard draft", message: "Delete this draft packet list? The list in use is not affected.", confirmText: "Discard draft", danger: true }))) return;
    try { await api.del(`/api/products/${prod.id}/variants/${v.id}/revisions/${E.draft}`); EDIT = null; toast("Draft discarded"); renderRecipes($("[data-tabbody]")); }
    catch (e) { showMsg(e.message); }
  };
  $("#ed-save").onclick = (ev) => saveRecipe(prod, v, ev.target);
}

function showMsg(text) { EDIT.msg = esc(text); const el = $("#ed-msg"); if (el) { el.textContent = text; el.className = "grow small cell-bad"; } }

function validate(E) {
  if (!E.rows.length) return "Add at least one packet.";
  const seen = new Set();
  for (const x of E.rows) {
    if (seen.has(x.packet_type_id)) return `${x.code} is already in the list — change its quantity instead.`;
    seen.add(x.packet_type_id);
    if (!String(x.slot || "").trim()) return `Enter a slot label for ${x.code}.`;
    if (E.task !== "classification" && !(x.qty >= 1 && x.qty <= 99)) return `Quantity of ${x.code} must be between 1 and 99.`;
  }
  const slots = E.rows.map((x) => x.slot.trim().toLowerCase());
  if (new Set(slots).size !== slots.length) return "Two packets have the same slot label.";
  return "";
}

async function saveRecipe(prod, v, btn) {
  const E = EDIT, err = validate(E);
  if (err) { showMsg(err); return; }
  const packets = E.rows.map((x) => ({ packet_type_id: x.packet_type_id, slot: x.slot.trim(),
    ...(E.task === "classification" ? { outcome: x.outcome } : { expected_qty: x.qty, required: x.required }) }));
  const payload = { packets, task_type: E.task, rules: { min_confidence: E.rules.min_confidence, auto_finish_s: E.rules.auto_finish_s, fail_on_unexpected: E.rules.fail_on_unexpected, tracking: E.rules.tracking || {} },
    ...(E.draft ? {} : { change_type: v.revisions.length ? "packet_list" : "new_product", note: "" }) };
  setBusy(btn, true);
  try {
    const url = `/api/products/${prod.id}/variants/${v.id}/revisions`;
    const out = E.draft ? await api.put(`${url}/${E.draft}`, payload) : await api.post(url, payload);
    EDIT = null;
    toast(`Saved as a draft (${out.packets.length} packet${out.packets.length === 1 ? "" : "s"}).`);   // after the backend confirmed
    renderRecipes($("[data-tabbody]"));
  } catch (e) { showMsg(e.message); setBusy(btn, false); }
}

// "Add packet" / "change": an explicit choice - never a silently pre-selected packet type
async function packetPicker(prod, v, replaceIndex) {
  const E = EDIT;
  let avail;
  try { avail = await api.get(`/api/products/${encodeURIComponent(prod.id)}/packet-types`); } catch (e) { toastError(e); return; }
  const inList = new Set(E.rows.map((x) => x.packet_type_id));
  const current = replaceIndex === null ? null : E.rows[replaceIndex].packet_type_id;
  const item = (p) => {
    const used = inList.has(p.id) && p.id !== current;
    return `<label class="pk-opt ${used ? "muted" : ""}" style="display:flex;gap:8px;align-items:center;padding:6px 4px;border-bottom:1px solid var(--line)">
      <input type="radio" name="pk" value="${esc(p.id)}" ${used ? "disabled" : ""}><b>${esc(p.code)}</b><span class="grow">${esc(p.name)}${p.shared ? ` <span class="small muted">(${esc(p.access || "shared explicitly")})</span>` : ""}</span>
      ${used ? '<span class="small">This packet is already included</span>' : ""}${!p.shared && !used ? `<button type="button" class="btn btn-ghost btn-sm" data-delpt="${esc(p.id)}" title="Delete this packet type">${icon("trash").__raw}</button>` : ""}</label>`;
  };
  const { root, close } = modal({
    title: replaceIndex === null ? "Add packet" : `Change packet ${E.rows[replaceIndex].code}`,
    body: raw(`<div class="stack">
      <div><div class="section-title">Packet types of this product</div>
        ${avail.length ? `<div data-list>${avail.map(item).join("")}</div>` : '<div class="small muted">This product has no packet types yet — create one below.</div>'}</div>
      <div><div class="section-title">Or create a new packet type</div>
        <div class="row"><label class="field" style="margin:0"><span>Name / code</span><input type="text" data-newcode placeholder="e.g. P7 or Cable kit" maxlength="40"></label>
        <label class="field" style="margin:0"><span>Description <span class="hint">optional</span></span><input type="text" data-newname maxlength="80"></label></div>
        <div class="small muted">A new packet type must be annotated and a model trained before inspections can recognise it.</div></div>
      <div class="small cell-bad" data-msg role="alert"></div></div>`),
    footer: raw(`<button class="btn" data-close>Cancel</button><button class="btn btn-primary" data-yes>${replaceIndex === null ? "Add" : "Use this packet"}</button>`),
  });
  const msg = (t) => { root.querySelector("[data-msg]").textContent = t; };
  root.querySelectorAll("[data-delpt]").forEach((b) => b.onclick = async (ev) => {
    ev.preventDefault();
    let u;
    try { u = await api.get(`/api/packet-types/${b.dataset.delpt}/usage`); } catch (e) { msg(e.message); return; }
    if (!u.can_delete) {
      msg(u.recipes.length ? `${u.packet.code} is used in ${u.recipes.join(", ")} — remove it from those packet lists first.`
        : `${u.annotated_images} annotated image(s) use ${u.packet.code} — relabel or remove those boxes first.`);
      return;
    }
    const r = await reasonDialog({ title: `Delete packet type ${u.packet.code}`, confirmText: "Delete", danger: true,
      message: `No packet list or annotation uses ${u.packet.code}.${u.models.length ? ` Trained models that know it keep it in their history.` : ""}` });
    if (!r) return;
    try { await api.del(`/api/packet-types/${b.dataset.delpt}`, { reason: r.reason }); close(); toast(`Packet type ${u.packet.code} deleted`); packetPicker(prod, v, replaceIndex); }
    catch (e) { toastError(e); }
  });
  root.querySelector("[data-yes]").onclick = async (ev) => {
    const code = root.querySelector("[data-newcode]").value.trim();
    const picked = root.querySelector('input[name="pk"]:checked')?.value;
    let pt;
    if (code) {
      if (picked) { msg("Choose an existing packet OR enter a new name — not both."); return; }
      setBusy(ev.target, true);
      try { pt = await api.post(`/api/products/${encodeURIComponent(prod.id)}/packet-types`, { code, name: root.querySelector("[data-newname]").value.trim() }); }
      catch (e) { msg(e.message); setBusy(ev.target, false); return; }
    } else {
      if (!picked) { msg("Select a packet, or enter a name to create a new one."); return; }
      pt = avail.find((p) => p.id === picked);
    }
    if (inList.has(pt.id) && pt.id !== current) { msg("This packet is already included."); return; }
    const row = { packet_type_id: pt.id, code: pt.code, name: pt.name };
    if (replaceIndex === null) E.rows.push({ ...row, slot: pt.code, qty: 1, required: true, outcome: "pass" });
    else E.rows[replaceIndex] = { ...E.rows[replaceIndex], ...row };
    E.dirty = true; E.msg = "";
    close(); renderEditor(prod, v);
  };
}

// ==================================================================== requirement sets (per product / variant / task)
function reqTask(v) { return (v.revisions[0] && v.revisions[0].task_type) || "detection"; }
function findSet(all, prod, v) {
  const task = reqTask(v);
  return all.sets.find((s) => s.product_id === prod.id && s.variant_id === v.id && s.task_type === task)
    || all.sets.find((s) => s.product_id === prod.id && !s.variant_id && s.task_type === task) || null;
}
async function loadRequirements(prod, v) {
  let all, res;
  try { [all, res] = await Promise.all([api.get("/api/requirements"), api.get(`/api/requirements/resolve?${new URLSearchParams({ product_id: prod.id, variant_id: v.id, task_type: reqTask(v) })}`)]); }
  catch (e) { mount("#req-view", errorBox(e).__raw); return; }
  const s = findSet(all, prod, v);
  const t = (x) => (x ? ["train", "val", "test"].map((k) => x[k] ?? "—").join(" / ") : "—");
  mount("#req-view", html`<div class="small muted">Dataset counts are TARGETS (guidance): below them readiness shows a warning and training with the available data is still allowed — unless a value is marked mandatory. They never guarantee accuracy or approval — only the held-out evaluation gates decide. Acceptance / evidence values here can only be STRICTER than the governed criteria.</div>
    ${s ? raw(`<dl class="kv mt-s"><dt>Set</dt><dd>${esc(s.label)} · updated ${esc(fmtTime(s.updated_at))} by ${esc(s.updated_by)}${s.note ? " · " + esc(s.note) : ""}</dd>
      <dt>Minimum</dt><dd>${t(s.minimum)} per class (train / val / test) · ${s.minimum_mandatory ? "<b>mandatory (blocks training)</b>" : "target (warning)"}</dd>
      <dt>Recommended</dt><dd>${t(s.recommended)} per class · ${s.recommended_mandatory ? "<b>mandatory</b>" : "guidance (warning)"}</dd>
      <dt>Capture sessions</dt><dd>${s.sessions && Object.keys(s.sessions).length ? `train ≥ ${s.sessions.min_train ?? "profile"} · held-out ≥ ${s.sessions.min_eval ?? "profile"}` : "profile defaults"}</dd>
      <dt>Stricter gates</dt><dd>${esc(JSON.stringify({ ...s.acceptance, ...s.evidence }) === "{}" ? "none (governed criteria apply)" : JSON.stringify({ ...s.acceptance, ...s.evidence }))}</dd></dl>`) : alertBox("info", "No requirement set for this product / variant: the requirement profiles of the task type and class risk apply.")}
    <div class="section-title mt-s">Effective requirements per class (${reqTask(v)})</div>
    ${table([{ label: "Class", render: ([c]) => raw(`<code>${esc(c)}</code>`) }, { label: "Profile", render: ([, q]) => q.profile },
      { label: "Target train / val / test", render: ([, q]) => `${q.readiness.min_train_instances} / ${q.readiness.min_val_instances} / ${q.readiness.min_test_instances}` },
      { label: "Blocks training below", render: ([, q]) => (q.mandatory && Object.keys(q.mandatory).length ? ["train", "val", "test"].map((k) => q.mandatory[`min_${k}_instances`] ?? "—").join(" / ") : raw('<span class="muted">nothing (targets only)</span>')) },
      { label: "Recommended", render: ([, q]) => t(Object.keys(q.recommended || {}).length ? q.recommended : null) },
      { label: "Sessions train / held-out", render: ([, q]) => `${q.readiness.min_train_sessions} / ${q.readiness.min_eval_sessions}` },
      { label: "Detection acceptance", render: () => "|precision − recall| ≤ 10 points" },
      { label: "Held-out evidence", render: ([, q]) => `${q.evidence.min_heldout_instances} in ${q.evidence.min_heldout_sessions} session(s)` }],
    Object.entries(res.classes), { empty: "No recipe classes yet." })}
    <div class="small muted">Scenarios required in held-out data: ${esc((res.task.evidence.required_scenarios || []).join(", ") || "none")}</div>`);
}
async function editRequirements(prod, v) {
  const all = await api.get("/api/requirements");
  const s = findSet(all, prod, v) || {};
  const n = (x, k) => (x && x[k] != null ? x[k] : "");
  const num = (name, label, value) => ({ name, label, type: "number", value, min: 0 });
  const r = await formDialog({ title: `Requirements — ${prod.name} / ${v.name} (${reqTask(v)})`, size: "wide",
    intro: `<p class="small muted">Per class. MINIMUM and RECOMMENDED are targets: falling short is a readiness WARNING and training with the available data stays allowed. Tick “mandatory” only when training must be refused below the value. Leave a field empty to use the requirement profile. Detection acceptance is the platform rule (precision and recall within 10 points of each other, per packet) — it is not set per product.</p>`,
    fields: [num("min_train", "Minimum train", n(s.minimum, "train")), num("min_val", "Minimum val", n(s.minimum, "val")), num("min_test", "Minimum test", n(s.minimum, "test")),
      num("rec_train", "Recommended train", n(s.recommended, "train")), num("rec_val", "Recommended val", n(s.recommended, "val")), num("rec_test", "Recommended test", n(s.recommended, "test")),
      { name: "min_mand", label: "Minimum is mandatory (blocks training below it)", type: "checkbox", value: !!s.minimum_mandatory },
      { name: "mand", label: "Recommended targets are mandatory", type: "checkbox", value: !!s.recommended_mandatory },
      num("ses_train", "Min. capture sessions (train)", n(s.sessions, "min_train")), num("ses_eval", "Min. capture sessions (held-out)", n(s.sessions, "min_eval")),
      { name: "note", label: "Note", value: s.note || "", full: true }, { name: "reason", label: "Reason for the change", required: true, full: true }],
    onSubmit: (x) => {
      const pick = (o) => Object.fromEntries(Object.entries(o).filter(([, val]) => val !== "" && val !== null && val !== undefined && !Number.isNaN(val)));
      const int = (val) => (val === "" ? "" : parseInt(val, 10));
      const set = { product_id: prod.id, variant_id: v.id, task_type: reqTask(v), note: x.note, recommended_mandatory: !!x.mand, minimum_mandatory: !!x.min_mand,
        minimum: pick({ train: int(x.min_train), val: int(x.min_val), test: int(x.min_test) }),
        recommended: pick({ train: int(x.rec_train), val: int(x.rec_val), test: int(x.rec_test) }),
        sessions: pick({ min_train: int(x.ses_train), min_eval: int(x.ses_eval) }),
        acceptance: s.acceptance || {}, evidence: s.evidence || {}, class_overrides: s.class_overrides || {} };
      return api.put("/api/requirements", { set, reason: x.reason });
    } });
  if (r) { toast("Requirements saved — re-run the readiness check"); loadRequirements(prod, v); }
}

async function loadRevision(prod, v, rev) {
  mount("#rev-detail", loadingBox().__raw);
  let r;
  try { r = await api.get(`/api/products/${prod.id}/variants/${v.id}/revisions/${rev}`); }
  catch (e) { mount("#rev-detail", errorBox(e).__raw); return; }
  const isCls = r.task_type === "classification";
  const passing = r.evaluations.filter((e) => e.passed);
  mount("#rev-detail", html`<div class="card-h"><h2>Revision r${r.revision} ${badge(r.status)}</h2>
      ${r.status === "draft" ? raw(`<button class="btn btn-sm" id="edit-draft">Edit draft</button><button class="btn btn-sm btn-danger" id="del-draft">${icon("trash").__raw} Delete draft</button><button class="btn btn-sm btn-primary" id="submit">Submit for verification</button>`) : ""}
      ${["pending_verification", "verified", "active"].includes(r.status) ? raw(`<a class="btn btn-sm" href="/evaluation#scope=recipe&p=${esc(r.product_id)}&v=${esc(r.variant_id)}&rev=${r.revision}">${icon("chart").__raw} Evaluate recipe</a>`) : ""}
      ${["pending_verification", "verified"].includes(r.status) ? raw(`<button class="btn btn-sm" id="verify" ${passing.length ? "" : "disabled title='needs a VALIDATED recipe evaluation'"}>Verify…</button>`) : ""}
      ${r.status === "verified" ? raw(`<button class="btn btn-sm btn-primary" id="release">Release to production</button>`) : ""}</div>
    <div class="card-b stack">
      <div class="grid grid-2">
        <div><div class="section-title">${isCls ? "Classes and their outcome" : "Expected packets"} · task type <b>${r.task_type || "detection"}</b></div>${table([
          { label: "Slot", render: (x) => x.slot },
          { label: "Packet type", render: (x) => `${x.packet_code} ${x.packet_name}` },
          { label: "Model class", render: (x) => raw(`<code>${esc(x.class_name)}</code>`) },
          isCls ? { label: "Outcome", render: (x) => badge(x.outcome === "pass" ? "ok" : "blocker", x.outcome.toUpperCase()) } : { label: "Qty", num: true, render: (x) => x.expected_qty },
          { label: "Appearance", render: (x) => raw(`r${x.appearance.rev} ${badge(x.appearance.status).__raw}`) },
          { label: "Deployed model", render: (x) => (x.model_detects === null ? raw('<span class="muted">none deployed</span>') : x.model_detects ? badge("ok", "detects") : badge("error", "cannot detect")) },
        ], r.packets)}
        <div class="small muted mt-s">Rules: min. confidence <b>${r.rules.min_confidence}</b> · unexpected packets <b>${r.rules.fail_on_unexpected ? "FAIL" : "reported only"}</b> ·
        live auto-finish <b>${r.rules.auto_finish_s ? r.rules.auto_finish_s + " s" : "off"}</b>${Object.keys(r.rules.tracking || {}).length ? ` · tracking overrides <b>${esc(Object.entries(r.rules.tracking).map(([k, x]) => `${k}=${x}`).join(", "))}</b>` : ""} · ${isCls ? `${r.packets.length} classes` : `${r.packets.reduce((s, x) => s + (x.expected_qty || 0), 0)} packets expected`} ·
        created by ${r.created_by || "?"} ${fmtTime(r.created_at)}${r.note ? raw(` · <i>${esc(r.note)}</i>`) : ""}</div></div>
        <div><div class="section-title">Change impact — model, data and evidence</div><div id="rev-impact">${loadingBox("Assessing…")}</div></div>
      </div>
      <div id="rev-evals"><div class="section-title">Recipe evaluations of r${r.revision}</div>${table([
        { label: "When", render: (e) => fmtTime(e.at) },
        { label: "Model", render: (e) => `v${e.model_version}` },
        { label: "Status", render: (e) => badge(e.status) },
        { label: "Details", render: (e) => e.missing_evidence.length ? `missing evidence: ${e.missing_evidence.join("; ")}` : e.failures.length ? e.failures.join("; ") : e.summary },
      ], r.evaluations, { onRow: () => {}, empty: "Not evaluated yet. A revision becomes VERIFIED only with a VALIDATED recipe evaluation (criteria met AND held-out evidence complete)." })}</div>
      <div><div class="section-title">History</div><div class="small">${raw(r.history.map((h) => `${fmtTime(h.at)} — ${esc(h.from || "created")} → <b>${esc(h.to)}</b>${h.by ? " by " + esc(h.by) : ""}`).join("<br>"))}</div></div>
    </div>`);
  bindRows($("#rev-evals"), r.evaluations, (e) => { location.href = `/evaluation#id=${e.id}`; });
  loadImpact(r);
  const on = (id, fn) => { const el = $(id); if (el) el.onclick = () => fn(el); };
  on("#edit-draft", () => { startEdit(prod, v, r); $("#packets-card").scrollIntoView(); });
  on("#del-draft", async (b) => {
    if (!(await confirmDialog({ title: "Delete draft", message: `Delete draft revision r${r.revision}? This cannot be undone.`, confirmText: "Delete", danger: true }))) return;
    await act(b, () => api.del(`/api/products/${prod.id}/variants/${v.id}/revisions/${r.revision}`), "Draft deleted");
    SEL.rev = null;
  });
  on("#submit", async (b) => {
    if (!(await confirmDialog({ title: "Submit for verification", message: `Submit r${r.revision}? It can no longer be edited. It becomes ACTIVE only after a VALIDATED recipe evaluation and release.`, confirmText: "Submit" }))) return;
    await act(b, () => api.post(`/api/products/${prod.id}/variants/${v.id}/revisions/${r.revision}/submit`), "Submitted for verification");
  });
  on("#verify", () => verifyDialog(prod, v, r, passing));
  on("#release", async (b) => {
    const active = v.active_revision;
    if (!(await confirmDialog({ title: "Release to production", message: `Release r${r.revision}?${active ? ` r${active} (ACTIVE) will be SUPERSEDED.` : ""}`, confirmText: "Release" }))) return;
    await act(b, () => api.post(`/api/products/${prod.id}/variants/${v.id}/revisions/${r.revision}/release`), "Released to production");
  });
}

const IMPACT_ICON = { retrain: ["lc-err", "x"], collect_data: ["lc-err", "x"], fix_annotations: ["lc-warn", "warn"],
  specialist_update: ["lc-warn", "warn"], blocked_evidence: ["lc-warn", "warn"], config_only: ["lc-ok", "check"] };

async function loadImpact(r) {
  try {
    const x = await api.get(`/api/products/${r.product_id}/variants/${r.variant_id}/revisions/${r.revision}/impact`);
    const [cls] = IMPACT_ICON[x.decision];
    mount("#rev-impact", html`<div class="impact-decision ${cls}"><b>${x.decision_label}</b> <span class="small muted">vs ${x.baseline_revision ? `active r${x.baseline_revision}` : "no active revision (new product / variant)"} · ${x.task_type} · deployed model ${x.model ? `${x.model.name} v${x.model.version}` : "none"}</span></div>
      <ul class="list-checks">${raw(x.recommendations.map((c) => {
        const [k, ic] = IMPACT_ICON[c.kind];
        return `<li class="${k}">${icon(ic).__raw}<div><b>${esc(c.label)}:</b> ${esc(c.reason)}${c.actions.length ? `<div class="small muted">→ ${c.actions.map(esc).join("; ")}</div>` : ""}</div></li>`;
      }).join(""))}</ul>
      <div class="small muted">Held-out scenarios for this variant: ${Object.entries(x.scenarios).map(([k, n]) => `${k} ${n}`).join(" · ") || "—"} (required: ${x.required_scenarios.join(", ") || "none"})</div>`);
  } catch (e) { mount("#rev-impact", errorBox(e).__raw); }
}

async function act(btn, fn, okMsg) {
  setBusy(btn, true);
  try { await fn(); toast(okMsg); renderRecipes($("[data-tabbody]")); }
  catch (e) { toastError(e); }
  finally { setBusy(btn, false); }
}

function verifyDialog(prod, v, r, passing) {
  const { root, close } = modal({
    title: `Verify r${r.revision}`,
    body: raw(`<p>Choose the VALIDATED recipe evaluation that verifies this revision:</p><select data-ev style="width:100%">${passing.map((e) => `<option value="${esc(e.id)}">${esc(fmtTime(e.at))} · model v${e.model_version} · ${esc(e.summary)}</option>`).join("")}</select>`),
    footer: raw(`<button class="btn" data-close>Cancel</button><button class="btn btn-primary" data-yes>Verify</button>`),
  });
  root.querySelector("[data-yes]").onclick = async (ev) => {
    setBusy(ev.target, true);
    try {
      await api.post(`/api/products/${prod.id}/variants/${v.id}/revisions/${r.revision}/verify`, { evaluation_id: root.querySelector("[data-ev]").value });
      close(); toast("Revision verified — release it to make it ACTIVE"); renderRecipes($("[data-tabbody]"));
    } catch (e) { toastError(e); setBusy(ev.target, false); }
  };
}

async function addProduct() {
  const r = await formDialog({ title: "New product", submitText: "Create", fields: [
    { name: "name", label: "Name", required: true, full: true },
    { name: "code", label: "Code", hint: "permanent id, optional" },
    { name: "variant_name", label: "First variant", value: "Standard", required: true },
    { name: "description", label: "Description", type: "textarea", full: true }],
    onSubmit: (v) => api.post("/api/products", v) });
  if (r) { SEL = { p: r.id, v: r.variants[0]?.id, rev: null }; toast("Product created — define its expected packets with “New revision”"); renderRecipes($("[data-tabbody]")); }
}
async function addVariant(pid) {
  const r = await formDialog({ title: "New variant", submitText: "Create", fields: [
    { name: "name", label: "Name", required: true, placeholder: "e.g. 12 kW" }, { name: "code", label: "Code" },
    { name: "description", label: "Description", type: "textarea", full: true }],
    onSubmit: (v) => api.post(`/api/products/${pid}/variants`, v) });
  if (r) { SEL = { p: pid, v: r.variants[r.variants.length - 1].id, rev: null }; toast("Variant created"); renderRecipes($("[data-tabbody]")); }
}
async function editProduct(p) {
  const r = await formDialog({ title: "Edit product", fields: [{ name: "name", label: "Name", value: p.name, required: true, full: true },
    { name: "description", label: "Description", type: "textarea", value: p.description, full: true }],
    onSubmit: (v) => api.put(`/api/products/${p.id}`, v) });
  if (r) { toast("Product saved"); renderRecipes($("[data-tabbody]")); }
}
async function editVariant(p, v) {
  const r = await formDialog({ title: "Edit variant", fields: [{ name: "name", label: "Name", value: v.name, required: true, full: true },
    { name: "description", label: "Description", type: "textarea", value: v.description, full: true }],
    onSubmit: (x) => api.put(`/api/products/${p.id}/variants/${v.id}`, x) });
  if (r) { toast("Variant saved"); renderRecipes($("[data-tabbody]")); }
}

// ==================================================================== packet types
async function renderPackets(body, focus) {
  body.innerHTML = `<div class="split-r" style="padding:16px"><div class="card"><div class="card-h"><h2>Packet types</h2>
    <button class="btn btn-sm btn-primary" id="add-pt">${icon("plus").__raw} Packet type</button></div><div class="card-b flush" id="pts">${loadingBox().__raw}</div></div>
    <div id="pt-detail" class="card"><div class="empty"><h3>Select a packet type</h3></div></div></div>`;
  $("#add-pt").onclick = addPacketType;
  try { PTS = await api.get("/api/packet-types"); } catch (e) { mount("#pts", errorBox(e).__raw); return; }
  mount("#pts", table([
    { label: "Code", render: (p) => p.code },
    { label: "Name", render: (p) => p.name },
    { label: "Model class", render: (p) => raw(`<code>${esc(p.class_name)}</code>`) },
    { label: "Appearance", render: (p) => { const a = p.appearance_revisions.find((x) => x.rev === p.current_appearance); return raw(`r${a.rev} ${badge(a.status).__raw}`); } },
    { label: "Used in", num: true, render: (p) => p.used_in.length },
    { label: "Deployed model", render: (p) => (p.model_detects === null ? "—" : p.model_detects ? badge("ok", "detects") : badge("error", "cannot detect")) },
  ], PTS, { onRow: () => {}, empty: "No packet types." }).__raw);
  bindRows($("#pts"), PTS, (p) => { setHash({ pt: p.id }); showPacket(p); $$("#pts tr").forEach((tr) => tr.classList.toggle("selected", PTS[+tr.dataset.i]?.id === p.id)); });
  const f = PTS.find((p) => p.id === focus);
  if (f) showPacket(f);
}

async function showPacket(p) {
  let evs = [];
  try { evs = (await api.get("/api/evaluations")).filter((e) => e.scope.type === "appearance" && e.scope.packet_type_id === p.id); } catch { /* listed below as none */ }
  const dep = (await api.get("/api/status")).deployed_model;
  mount("#pt-detail", html`<div class="card-h"><h2>${p.code} · ${p.name}</h2><button class="btn btn-sm" id="edit-pt">Edit</button></div>
    <div class="card-b stack">
      <dl class="kv"><dt>Model class</dt><dd><code>${p.class_name}</code></dd><dt>Description</dt><dd>${p.description || "—"}</dd>
      <dt>Used in</dt><dd>${p.used_in.length ? raw(p.used_in.map(esc).join("<br>")) : "no recipe"}</dd>
      <dt>Requirement profile</dt><dd><b>${(CAPS.class_profiles || {})[p.class_name] || "standard"}</b> ${p.risk ? raw(`<span class="small muted">(packet-type risk “${esc(p.risk)}”: ${esc((p.risk_history || []).slice(-1)[0]?.reason || "")})</span>`) : ""}
        <button class="btn btn-sm" id="risk">Change…</button></dd>
      <dt>Engine classes</dt><dd>${Object.keys(p.engine_classes || {}).length ? raw(Object.entries(p.engine_classes).map(([e, c]) => `${esc(e)}: <code>${esc(c)}</code>`).join(" · ")) : raw('<span class="muted">none — this packet can only be inspected by models that output its own class</span>')}
        <button class="btn btn-sm" id="eng-class">Change…</button></dd>
      <dt>Cycle placement</dt><dd>${p.placement === "hidden_after_placement" ? raw(`<b>hidden after placement</b> <span class="small muted">— counted once its placement is confirmed (≥ ${p.placement_min_frames || CAPS.cycle?.hidden_placement_min_frames || "?"} frame(s) at confidence ≥ ${p.placement_min_conf || CAPS.cycle?.hidden_placement_min_conf || "?"}), then kept for the cycle after it disappears; a single image cannot confirm it</span>`) : "visible until the next cycle"}
        <button class="btn btn-sm" id="placement">Change…</button></dd>
      <dt>Identity specialist</dt><dd>${p.specialist_alias ? raw(`bound to the deployed specialist's <code>${esc(p.specialist_alias)}</code> — specialist + fusion applied`) : "not bound (detector identity only)"}
        <button class="btn btn-sm" id="spec-map">${p.specialist_alias ? "Change…" : "Check & bind…"}</button></dd></dl>
      <div class="row between"><div class="section-title">Appearance revisions</div>
        <button class="btn btn-sm" id="add-app">Record appearance change…</button></div>
      ${table([
        { label: "Rev", render: (a) => `r${a.rev}` }, { label: "Status", render: (a) => badge(a.status) },
        { label: "Change", render: (a) => a.description },
        { label: "Colour / shape / packaging", render: (a) => [a.colour, a.shape, a.packaging].filter(Boolean).join(" · ") || "—" },
        { label: "Last decision", render: (a) => { const h = a.history[a.history.length - 1]; return h ? `${h.to} by ${h.by || "?"}: ${h.reason}` : "—"; } },
      ], [...p.appearance_revisions].reverse())}
      <div id="app-actions"></div></div>`);
  $("#edit-pt").onclick = () => editPacketType(p);
  $("#spec-map").onclick = () => specialistMap(p);
  $("#eng-class").onclick = async () => {
    const r = await formDialog({ title: `Engine class of ${p.code}`, intro: `<p class="small muted">Which output class of an inspection engine is the same physical packet as <code>${esc(p.class_name)}</code>. Used when that engine inspects a recipe containing this packet; without a mapping the engine refuses the recipe (never a misleading PASS).</p>`,
      fields: [{ name: "engine", label: "Engine", type: "select", value: "poc2", options: [{ value: "poc2", label: "poc2 (proven POC2 pipeline)" }] },
        { name: "engine_class", label: "Engine class (empty = remove)", value: (p.engine_classes || {}).poc2 || "" },
        { name: "reason", label: "Reason", required: true, full: true }],
      onSubmit: (v) => api.put(`/api/packet-types/${p.id}/engine-class`, { engine: v.engine, engine_class: v.engine_class || null, reason: v.reason }) });
    if (r) { toast("Engine class saved"); renderPackets($("[data-tabbody]"), p.id); }
  };
  $("#placement").onclick = async () => {
    const r = await formDialog({ title: `Cycle placement of ${p.code}`, intro: `<p class="small muted">How <code>${esc(p.class_name)}</code> behaves during one inspection cycle. <b>Visible</b>: stays in view until the next cycle (tracked, kept while briefly occluded). <b>Hidden after placement</b>: placed inside the product and then out of view — counted once its placement is confirmed by the evidence below, kept for the cycle, never counted twice; an unconfirmed placement is UNCERTAIN (never PASS). Empty evidence fields use the platform defaults (platform_config.yaml cycle).</p>`,
      fields: [{ name: "placement", label: "Placement", type: "select", value: p.placement || "visible", options: [{ value: "visible", label: "visible until the next cycle" }, { value: "hidden_after_placement", label: "hidden after placement" }] },
        { name: "min_conf", label: "Placement confidence (detector, 0-1)", type: "number", value: p.placement_min_conf ?? "", step: 0.05, min: 0.05, max: 1 },
        { name: "min_frames", label: "Placement frames (live)", type: "number", value: p.placement_min_frames ?? "", min: 1, max: 100 },
        { name: "reason", label: "Reason", required: true, full: true }],
      onSubmit: (v) => api.put(`/api/packet-types/${p.id}/placement`, { placement: v.placement, min_conf: v.min_conf, min_frames: v.min_frames, reason: v.reason }) });
    if (r) { toast("Placement saved"); renderPackets($("[data-tabbody]"), p.id); }
  };
  $("#risk").onclick = async () => {
    const prof = CAPS.requirements.profile_rank;
    const r = await formDialog({ title: `Requirement profile of ${p.code}`, intro: `<p class="small muted">The profile sets the dataset, acceptance and evidence minimums of class <code>${esc(p.class_name)}</code> (Settings shows every profile). A class always gets the STRICTEST applicable profile: a specialist binding or the configuration can keep it stricter than chosen here.</p>`,
      fields: [{ name: "risk", label: "Profile", type: "select", value: p.risk || "", options: [{ value: "", label: "default of the task type" }].concat(prof.map((x) => ({ value: x, label: x }))) },
        { name: "reason", label: "Reason", required: true, full: true }],
      onSubmit: (v) => api.put(`/api/packet-types/${p.id}/risk`, { risk: v.risk || null, reason: v.reason }) });
    if (r) { CAPS = await api.get("/api/platform/capabilities"); toast("Profile saved"); renderPackets($("[data-tabbody]"), p.id); }
  };
  $("#add-app").onclick = () => addAppearance(p);
  const open = p.appearance_revisions.filter((a) => ["pending_verification", "needs_retraining"].includes(a.status));
  if (!open.length) { mount("#app-actions", alertBox("ok", "No open appearance revision.").__raw); return; }
  const a = open[open.length - 1];
  const passing = evs.filter((e) => +e.scope.rev === a.rev && e.passed && dep && e.model_id === dep.id);
  mount("#app-actions", html`${alertBox("warn", raw(`Appearance r${a.rev} is <b>${esc(a.status.replaceAll("_", " "))}</b>: collect images of it, evaluate the DEPLOYED model on them, then accept it (no retraining) or mark it as needing retraining.`))}
    <div class="row mt-s"><a class="btn btn-sm" href="/datasets#import=images&pt=${p.id}&appearance=1">${icon("upload")} Collect images of r${a.rev}</a>
    <a class="btn btn-sm" href="/evaluation#scope=appearance&pt=${p.id}&arev=${a.rev}">${icon("chart")} Test deployed model on it</a>
    <button class="btn btn-sm btn-primary" id="app-accept" ${raw(passing.length ? "" : "disabled title='needs a VALIDATED appearance evaluation of the deployed model'")}>Accept with deployed model…</button>
    <button class="btn btn-sm btn-danger" id="app-retrain">Mark: needs retraining…</button></div>`);
  $("#app-accept").onclick = async () => {
    const r = await reasonDialog({ title: "Accept appearance", message: `Accept appearance r${a.rev} of ${p.code} with the deployed model (evaluation ${passing[0].id} validated)?`, confirmText: "Accept" });
    if (!r) return;
    try { await api.post(`/api/packet-types/${p.id}/appearances/${a.rev}/status`, { status: "verified", reason: r.reason, evaluation_id: passing[0].id }); toast("Appearance accepted"); renderPackets($("[data-tabbody]"), p.id); }
    catch (e) { toastError(e); }
  };
  $("#app-retrain").onclick = async () => {
    const r = await reasonDialog({ title: "Needs retraining", message: `Mark appearance r${a.rev} of ${p.code} as needing retraining? Dataset readiness will then require train images of it.`, confirmText: "Mark", danger: true });
    if (!r) return;
    try { await api.post(`/api/packet-types/${p.id}/appearances/${a.rev}/status`, { status: "needs_retraining", reason: r.reason }); toast("Marked as needing retraining"); renderPackets($("[data-tabbody]"), p.id); }
    catch (e) { toastError(e); }
  };
}

// An identity specialist only acts on the classes bound to its labels; a packet type is bound explicitly - after
// checking the unchanged, deployed specialist on its labelled boxes.
async function specialistMap(p) {
  let check = null;
  try {
    const t = await waitTask(await api.post(`/api/packet-types/${p.id}/specialist-check`));
    if (t.status !== "done") throw new Error(t.error || "check failed");
    check = t.result;
  } catch (e) { toastError(e, "Specialist check: "); }
  const classes = await api.get("/api/specialist/classes");
  if (!classes.length) { toast("No identity specialist is in use", "warn"); return; }
  const options = [{ value: "", label: "not bound — detector identity only" }].concat(classes.map(([c, f]) => ({ value: c, label: c === f ? c : `${c} (label ${f})` })));
  const votes = check ? check.labels.map((l) => `<b>${esc(l)} ${check.votes[l]}</b>`).join(" · ") : "";
  const ev = check ? `<p>The deployed, unchanged specialist on all <b>${check.boxes}</b> labelled ${esc(p.class_name)} boxes: ${votes}${check.votes.crop_failed ? ` · crop failed ${check.votes.crop_failed}` : ""} — ${Math.round(100 * check.agreement)}% say <b>${esc(check.majority)}</b> (mean probabilities ${esc(JSON.stringify(check.mean_prob))}).</p>` : "<p class='muted'>No specialist check available.</p>";
  const r = await formDialog({ title: `Identity specialist for ${p.code}`, size: "wide",
    intro: `${ev}<p class="small muted">Bind only if this packet type is physically what the specialist label means (a near-unanimous, consistent check is the evidence). The specialist file is not changed. Evaluations then run the full pipeline for this class, and it gets at least the "high" requirement profile.</p>`,
    fields: [{ name: "poc2_class", label: "Bind to specialist label / class", type: "select", value: p.specialist_alias || "", options },
      { name: "reason", label: "Reason / evidence", required: true, full: true, value: check ? `specialist check: ${check.labels.map((l) => `${check.votes[l]} ${l}`).join(" / ")} of ${check.boxes} labelled boxes` : "" }],
    onSubmit: (v) => api.put(`/api/packet-types/${p.id}/specialist-alias`, { poc2_class: v.poc2_class || null, reason: v.reason }) });
  if (r) { toast("Specialist mapping saved"); renderPackets($("[data-tabbody]"), p.id); }
}

async function addPacketType() {
  const r = await formDialog({ title: "New packet type", submitText: "Create", size: "wide",
    intro: alertBox("info", "A new model class is registered with it. The deployed model will NOT detect it until a model is trained on annotated images, approved and deployed to this product.").__raw,
    fields: [{ name: "code", label: "Code", required: true, placeholder: "e.g. B8" }, { name: "name", label: "Name", required: true },
      { name: "class_name", label: "Model class", required: true, hint: "one word, e.g. P9_12KW" }, { name: "description", label: "Description" },
      { name: "colour", label: "Colour" }, { name: "shape", label: "Shape" }, { name: "packaging", label: "Packaging", full: true }],
    onSubmit: (v) => api.post("/api/packet-types", v) });
  if (r) { toast(`Packet type ${r.code} created`); renderPackets($("[data-tabbody]"), r.id); }
}
async function editPacketType(p) {
  const r = await formDialog({ title: `Edit ${p.code}`, intro: `<p class="small muted">The model class <code>${esc(p.class_name)}</code> is fixed — annotations and models refer to it.</p>`,
    fields: [{ name: "code", label: "Code", value: p.code, required: true }, { name: "name", label: "Name", value: p.name, required: true },
      { name: "description", label: "Description", value: p.description, full: true }],
    onSubmit: (v) => api.put(`/api/packet-types/${p.id}`, v) });
  if (r) { toast("Saved"); renderPackets($("[data-tabbody]"), p.id); }
}
async function addAppearance(p) {
  const r = await formDialog({ title: `Appearance change — ${p.code}`, size: "wide",
    intro: alertBox("info", "The new appearance revision starts as PENDING VERIFICATION. Collect images of it and evaluate the deployed model; retrain only if it fails the acceptance criteria.").__raw,
    fields: [{ name: "description", label: "What changed", type: "textarea", required: true, full: true }, { name: "colour", label: "New colour" },
      { name: "shape", label: "New shape" }, { name: "packaging", label: "New packaging", full: true }],
    onSubmit: (v) => api.post(`/api/packet-types/${p.id}/appearances`, v) });
  if (r) { toast("Appearance revision recorded"); renderPackets($("[data-tabbody]"), p.id); }
}

// ==================================================================== classes
async function importPoc2() {
  const r = await reasonDialog({ title: "Import POC2 product configurations",
    message: raw(`<p>Reads POC2's <b>own</b> product table (<code>try-packet/packet_vision/products.py</code>) and, for each POC2 product:</p>
      <ul class="small"><li>an existing product with the same code keeps its packet types; each gets its POC2 class mapping by packet number (P1, P2, …);</li>
      <li>a missing product is created with its packet types and a recipe revision <b>submitted for verification</b> — nothing becomes ACTIVE, no model is approved or deployed;</li>
      <li>packets in POC2's hidden-packet rule (<code>p6.classes</code>) get <i>hidden after placement</i> unless already set.</li></ul>
      <p class="small muted">Safe to run again (idempotent). Every change is recorded with your reason.</p>`), confirmText: "Import",
    extra: `<label class="check"><input type="checkbox" data-data checked> Also bring in the annotated images of these products (<code>yolo_dataset_v2</code>: images, boxes mapped to each product's packets, POC2 split and capture groups; already-present images are left unchanged; the source is never modified)</label>
      <label class="check"><input type="checkbox" data-assign checked> Also assign the proven POC2 pipeline as the inspection configuration of these products (only where none is assigned yet; validated first; marked as demonstration until the recipe is verified)</label>` });
  if (!r) return;
  try {
    const rep = await api.post("/api/engines/poc2/import-products", { reason: r.reason, assign: r.root.querySelector("[data-assign]").checked });
    let data = null;
    if (r.root.querySelector("[data-data]").checked) {
      const t = await runTaskDialog("Importing the annotated product images", () => api.post("/api/engines/poc2/import-data", { reason: r.reason }), { cancellable: false });
      data = t?.result || null;
    }
    const dataHtml = data ? `<div class="section-title mt">Annotated images</div>${table([{ label: "Product", render: ([k]) => k },
      { label: "New images", num: true, render: ([, x]) => x.imported }, { label: "Already present (unchanged)", num: true, render: ([, x]) => x.already_present },
      { label: "Refused", num: true, render: ([, x]) => x.refused }, { label: "Boxes", num: true, render: ([, x]) => x.boxes },
      { label: "Train / val", render: ([, x]) => `${x.splits.train || 0} / ${x.splits.val || 0}` }], Object.entries(data.products)).__raw}
      ${data.refused.length ? alertBox("err", raw(`<b>${data.refused.length} image(s) refused:</b><ul>${data.refused.slice(0, 30).map((x) => `<li>${esc(x.image)} — ${esc(x.reason)}</li>`).join("")}</ul>`)).__raw : ""}
      ${Object.values(data.products).some((x) => x.conflicts.length) ? alertBox("warn", raw(Object.values(data.products).flatMap((x) => x.conflicts).slice(0, 20).map(esc).join("<br>"))).__raw : ""}
      <div class="small muted">Split source: ${esc(data.split_source)}</div>` : "";
    modal({ title: "Product configurations and data", size: "wide", body: raw(rep.map((x) => `<div class="mt-s"><b>${esc(x.poc2_product)}</b> → ${esc(x.product_id)} / ${esc(x.variant_id)} · recipe r${x.revision} (${esc(x.revision_status)}) ${x.created ? "· created" : "· updated"}${x.assigned ? ` · inspection configuration: ${esc(x.assigned)}` : ""}<div class="small muted">${x.changes.map(esc).join("<br>") || "no change"}</div></div>`).join("") + dataHtml),
      footer: raw('<button class="btn btn-primary" data-close>Close</button>') });
    toast("Product configurations imported");
    document.querySelector(".modal-backdrop [data-close]")?.addEventListener("click", () => location.reload());
  } catch (e) { toastError(e); }
}

function deletionHtml(pv) {
  // concise: what goes, what stays, and only the dependents that exist
  const d = pv.delete, dep = pv.dependents, n = (x, w) => `${x} ${w}${x === 1 ? "" : "s"}`;
  const deps = [dep.dataset_versions.length ? n(dep.dataset_versions.length, "dataset version") : "",
    dep.models.length ? n(dep.models.length, "trained model") : "", dep.active_recipe.length ? "the packet list in use" : ""].filter(Boolean);
  return `<div class="small"><b>${esc(pv.label)}</b>: removes ${n(d.images, "image")} (with annotations)${d.videos ? `, ${n(d.videos, "recorded cycle")}` : ""} and its packet lists.
    Packet types, models and other products are kept${pv.keep.shared_images_unshared ? `; ${n(pv.keep.shared_images_unshared, "shared image")} stay with their owner` : ""}.
    ${deps.length ? `<div class="cell-bad mt-s">Also referenced by ${deps.join(", ")} (kept as history).</div>` : ""}</div>`;
}

async function confirmDeletion(title, url, preview, body) {
  if (preview.blocked) { modal({ title, body: raw(alertBox("err", `Cannot delete: ${preview.blocked}`).__raw + body) }); return null; }
  return reasonDialog({ title, danger: true, confirmText: "Delete permanently from the platform", message: raw(body),
    extra: preview.needs_confirmation ? `<label class="check"><input type="checkbox" data-dep> I reviewed the dependent records above (dataset versions / models / production recipe) and still want to delete</label>` : "",
    onOpen: (root) => {
      const yes = root.querySelector("[data-yes]"), ta = root.querySelector("[data-reason]"), dep = root.querySelector("[data-dep]");
      const upd = () => { yes.disabled = !ta.value.trim() || (dep && !dep.checked); };
      ta.addEventListener("input", upd); dep?.addEventListener("change", upd);
    } }).then(async (r) => {
    if (!r) return null;
    return api.del(url, { reason: r.reason, confirm_dependents: !!r.root.querySelector("[data-dep]")?.checked });
  });
}

async function deleteVariant(prod, v) {
  let pv;
  try { pv = await api.get(`/api/products/${prod.id}/variants/${v.id}/delete-preview`); } catch (e) { toastError(e); return; }
  try {
    const r = await confirmDeletion(`Delete variant ${v.name}`, `/api/products/${prod.id}/variants/${v.id}`, pv, deletionHtml(pv));
    if (r) { toast(`Variant ${v.name} deleted.`); SEL.v = null; renderRecipes($("[data-tabbody]")); }
  } catch (e) { toastError(e); }
}

async function deleteProduct(prod) {
  let pp;
  try { pp = await api.get(`/api/products/${prod.id}/delete-preview`); } catch (e) { toastError(e); return; }
  const own = pp.delete.packet_types || [];
  const body = `<div class="stack"><div>Deletes <b>${esc(pp.label)}</b> with its ${pp.variants.length} variant(s) and the data they own. Other products are not touched.</div>${pp.variants.map(deletionHtml).join("")}${own.length ? `<div class="small">Its own packet types (${esc(own.join(", "))}) are deleted too when nothing else uses them.</div>` : ""}</div>`;
  try {
    const r = await confirmDeletion(`Delete product ${prod.name}`, `/api/products/${prod.id}`, pp, body);
    if (r) { toast(`Product ${prod.name} deleted.`); SEL = { p: null, v: null, rev: null }; renderRecipes($("[data-tabbody]")); }
  } catch (e) { toastError(e); }
}

// ==================================================================== class management (rename / delete with usage)
function usageHtml(u) {
  return `<div class="small stack">
    <div>Packet type: ${u.packet_type ? `${esc(u.packet_type.code)} ${esc(u.packet_type.name)}` : "—"}</div>
    <div>Recipe revisions: ${u.recipes.length ? u.recipes.map((r) => `${esc(r.product)} / ${esc(r.variant)} r${r.revision} (${esc(r.status)})`).join(", ") : "none"}</div>
    <div>Annotations: ${u.boxes} box(es) on ${u.annotated_images} image(s) · image labels: ${u.labelled_images}</div>
    <div>Frozen dataset versions: ${u.dataset_versions.length ? u.dataset_versions.map((x) => "v" + x).join(", ") : "none"} · requirement sets: ${u.requirement_sets.length}</div>
    <div>Models: ${u.models.length ? u.models.map((m) => `${esc(m.name)} (${esc(m.status)}${m.deployed ? ", deployed" : ""})`).join(", ") : "none"}</div></div>`;
}

async function renameClass(name, body) {
  const u = await api.post("/api/classes/usage", { name });
  const r = await formDialog({ title: `Rename class ${name}`, size: "wide",
    intro: `${usageHtml(u)}<p class="small muted mt-s">Renaming updates every reference: its packet type, recipe revisions, requirement sets, annotations and image labels (as new revisions — history is kept) and the registered models' output names (their weights are not changed). Frozen dataset versions keep the former name in their snapshot.</p>`,
    fields: [{ name: "new_name", label: "New name", required: true, value: name }, { name: "reason", label: "Reason", required: true, full: true }],
    onSubmit: (x) => api.post("/api/classes/rename", { name, new_name: x.new_name, reason: x.reason }) });
  if (r) { toast(`Renamed ${name} → ${r.renamed.to} (${r.images_relabelled} image(s), ${r.models_mapped} model(s))${r.warnings.length ? " · " + r.warnings.join(" ") : ""}`); renderClasses(body); }
}

async function deleteClass(name, body, all) {
  const u = await api.post("/api/classes/usage", { name });
  const hasData = u.boxes || u.labelled_images;
  if (u.current_recipes.length) {
    modal({ title: `Delete class ${name}`, body: raw(`${usageHtml(u)}${alertBox("err", "It is used by current recipe revisions: create recipe revisions without it first (Products & recipes).").__raw}`) });
    return;
  }
  const r = await formDialog({ title: `Delete class ${name}`, size: "wide",
    intro: `${usageHtml(u)}${alertBox("warn", raw(hasData ? `<b>${u.boxes} box(es) / ${u.labelled_images} label(s)</b> exist. Choose what happens to them — nothing is discarded silently: <b>remap</b> them to another class, or <b>remove</b> them (each image gets a new annotation revision; earlier revisions stay in its history).` : "No annotation uses it.")).__raw}
      <p class="small muted">Its packet type is removed with it (recorded in catalog/deleted.json). Models keep their trained outputs (they may still output this class until retrained); frozen dataset versions keep their snapshot.</p>`,
    fields: [...(hasData ? [{ name: "mode", label: "Existing annotations", type: "select", value: "remap", options: [{ value: "remap", label: "Remap to another class" }, { value: "remove", label: "Remove them" }] },
      { name: "target", label: "Target class (for remap)", type: "select", value: "", options: [{ value: "", label: "—" }].concat(all.filter((c) => c.name !== name).map((c) => ({ value: c.name, label: c.name }))) }] : []),
      { name: "reason", label: "Reason", required: true, full: true }],
    submitText: "Delete class",
    onSubmit: (x) => api.post("/api/classes/delete", { name, reason: x.reason, mode: hasData ? x.mode : null, target: x.target || null }) });
  if (r) { toast(`Deleted class ${name}${r.images_changed ? ` (${r.images_changed} image(s) updated)` : ""}${r.warnings.length ? " · " + r.warnings.join(" ") : ""}`, r.warnings.length ? "warn" : "ok"); renderClasses(body); }
}

async function renderClasses(body) {
  body.innerHTML = `<div style="padding:16px"><div class="row between"><p class="muted small">Packet classes are created with their packet type. Defect classes can be added here and annotated; a model only detects them after training.</p>
    <button class="btn btn-sm btn-primary" id="add-cls">${icon("plus").__raw} Defect / other class</button></div><div id="cls" class="card mt-s">${loadingBox().__raw}</div></div>`;
  $("#add-cls").onclick = async () => {
    const r = await formDialog({ title: "New model class", fields: [{ name: "name", label: "Name", required: true, placeholder: "DEFECT_TORN_BAG" },
      { name: "kind", label: "Kind", type: "select", value: "defect", options: [{ value: "defect", label: "defect" }, { value: "packet", label: "packet" }] },
      { name: "description", label: "Description", full: true }], onSubmit: (v) => api.post("/api/classes", v) });
    if (r) { toast(`Class ${r.name} added`); renderClasses(body); }
  };
  try {
    const cls = await api.get("/api/classes");
    mount("#cls", table([{ label: "Class", render: (c) => raw(`<code>${esc(c.name)}</code>`) }, { label: "Kind", render: (c) => c.kind },
      { label: "Annotated boxes", num: true, render: (c) => c.boxes }, { label: "Description", render: (c) => c.description },
      { label: "", render: (c) => raw(`<button class="btn btn-sm" data-usage="${esc(c.name)}">Where used</button> <button class="btn btn-sm" data-rename="${esc(c.name)}">Rename…</button> <button class="btn btn-sm btn-danger" data-delcls="${esc(c.name)}">Delete…</button>`) }], cls).__raw);
    $$("[data-usage]").forEach((b) => b.onclick = async () => { try { modal({ title: `Where ${b.dataset.usage} is used`, body: raw(usageHtml(await api.post("/api/classes/usage", { name: b.dataset.usage }))) }); } catch (e) { toastError(e); } });
    $$("[data-rename]").forEach((b) => b.onclick = () => renameClass(b.dataset.rename, body).catch(toastError));
    $$("[data-delcls]").forEach((b) => b.onclick = () => deleteClass(b.dataset.delcls, body, cls).catch(toastError));
  } catch (e) { mount("#cls", errorBox(e).__raw); }
}

init().catch((e) => { mount("#tabs-host", errorBox(e).__raw); });

// ==================================================================== technical view: inspection setup card
async function loadSetup(prod, v) {
  let R;
  try { R = await api.get(`/api/inspection/resolve?product_id=${encodeURIComponent(prod.id)}&variant_id=${encodeURIComponent(v.id)}`); }
  catch (e) { mount("#setup", errorBox(e).__raw); return; }
  const a = R.advanced, asg = a?.assignment, c = R.checks || {};
  const chk = (okv, label, bad) => `<li class="${okv ? "lc-ok" : "lc-err"}">${icon(okv ? "check" : "x").__raw}<div><b>${label}</b>${okv ? "" : `<div class="small muted">${bad}</div>`}</div></li>`;
  const use = !a ? "—" : a.engine === "poc2" ? "Proven POC2 pipeline (its own detector, P2/P3 specialist, tracking and cycle rules)"
    : `Platform model ${esc(a.model?.name || "")} v${esc(a.model?.version || "")} (${esc(a.model?.status || "")})`;
  const rules = R.rules || {};
  let PG = null;
  try { PG = await api.get(`/api/products/${encodeURIComponent(prod.id)}/variants/${encodeURIComponent(v.id)}/progress`); } catch { PG = null; }
  mount("#setup", html`<div class="card-h"><h2>Inspection setup</h2><span class="small muted">what operators get when they choose this product</span></div>
    <div class="card-b stack">
      ${PG ? raw(`<div><div class="section-title">Workflow status: <b>${esc(PG.status)}</b> · ${esc(PG.inspection.status)}</div><ul class="list-checks">${PG.steps.map((s) => `<li class="${s.done ? "lc-ok" : "lc-warn"}">${icon(s.done ? "check" : "warn").__raw}<div><b>${esc(s.label)}</b> <span class="small muted">${esc(s.detail)}</span></div></li>`).join("")}</ul>
        <div class="small muted">Classes of this product: ${esc(PG.classes.join(", ") || "none configured yet")}</div></div>`) : ""}
      <div class="grid grid-2">
        <div><div class="section-title">Product details</div><dl class="kv"><dt>Product</dt><dd>${prod.name} <span class="small muted">code ${prod.code}</span></dd>
          <dt>Variant</dt><dd>${v.name} <span class="small muted">code ${v.code}</span></dd></dl>
          <div class="section-title mt-s">Expected packets</div>
          ${R.packets.length ? raw(`<ul class="small">${R.packets.map((p) => `<li><b>${esc(p.slot)}</b> ${esc(p.name)} × ${p.qty}</li>`).join("")}</ul>`) : raw('<div class="small muted">No usable recipe yet.</div>')}</div>
        <div><div class="section-title">Status</div><ul class="list-checks">${raw(chk(c.configuration_valid, "Configuration valid", "the recipe is missing, a draft or replaced") + chk(c.model_compatible, "Compatible model", "no model / engine that can see every expected packet") + chk(c.ready, "Ready for inspection", esc(R.message)))}</ul>
          ${R.problems.length ? raw(alertBox("err", raw(`<ul>${R.problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>`)).__raw) : ""}</div>
      </div>
      <div><div class="section-title">Inspection rules</div>
        ${R.packets.length ? raw(table([{ label: "Packet", render: (p) => raw(`<b>${esc(p.slot)}</b> ${esc(p.name)}`) }, { label: "Rule", render: (p) => (p.optional ? "optional" : "required") },
          { label: "During the inspection", render: (p) => (p.hidden_after_placement ? "placed, then covered (counted once its placement is confirmed)" : "stays visible") }], R.packets).__raw) : ""}
        <div class="small muted mt-s">A required packet must be there. An optional packet may be absent; if it is there, it is still checked. Packets not in the list: <b>${rules.fail_on_unexpected ? "FAIL" : "reported only"}</b>. Placement is changed per packet type (tab “Packet types &amp; appearance”).</div></div>
      <div><div class="section-title">Model assignment</div>
        <div>${raw(use)} · recipe ${a?.revision ? `r${a.revision.revision} (${a.revision.status.replaceAll("_", " ")})` : "—"}</div>
        <div class="small muted">${asg ? `Assigned to this product by ${asg.assigned_by || "?"} ${fmtTime(asg.assigned_at)} — “${asg.reason}”` : R.ready ? "Production default: the deployed model with the ACTIVE recipe." : "Nothing assigned and no production default available."}${R.demonstration ? " · runs as DEMONSTRATION (results marked)" : ""}</div>
        <div class="row mt-s"><button class="btn btn-sm btn-primary" id="assign">Assign…</button>${asg ? raw('<button class="btn btn-sm" id="unassign">Clear assignment</button>') : ""}</div></div>
      <details><summary class="small"><b>Advanced — inspection limits</b></summary><dl class="kv mt-s">
        <dt>Min. detection confidence</dt><dd>${rules.min_confidence ?? "—"}</dd>
        <dt>Auto-finish</dt><dd>${rules.auto_finish_s ? rules.auto_finish_s + " s" : "off (operator presses Finish)"}</dd>
        <dt>Model</dt><dd class="small">${a?.model?.id || "—"} · md5 ${String(a?.model?.md5 || "").slice(0, 12)}</dd>
        ${a && Object.keys(a.class_map || {}).length ? raw(`<dt>Class mapping</dt><dd class="small">${Object.entries(a.class_map).map(([k, e]) => `<code>${esc(k)}</code> → <code>${esc(e || "—")}</code>`).join("<br>")}</dd>`) : ""}</dl>
        <div class="small muted">Limits are part of the recipe revision — change them with “New revision”.</div></details>
    </div>`);
  $("#assign").onclick = () => assignDialog(prod, v, R);
  const un = $("#unassign");
  if (un) un.onclick = async () => {
    const r = await reasonDialog({ title: "Clear the inspection configuration", message: "Operators then get the production default (deployed model + ACTIVE recipe) — or a blocked inspection if there is none.", confirmText: "Clear", danger: true });
    if (!r) return;
    try { await api.put(`/api/products/${prod.id}/variants/${v.id}/inspection-assignment`, { clear: true, reason: r.reason }); toast("Assignment cleared"); loadSetup(prod, v); }
    catch (e) { toastError(e); }
  };
}

async function assignDialog(prod, v, R) {
  let E;
  try { E = await api.get(`/api/inspection/engines?product_id=${encodeURIComponent(prod.id)}&variant_id=${encodeURIComponent(v.id)}`); } catch (e) { toastError(e); return; }
  const poc2 = E.engines[0], plat = E.engines[1];
  const revs = v.revisions.filter((r) => !["draft", "superseded"].includes(r.status));
  if (!revs.length) { toast("No submitted recipe revision — create and submit one first", "err"); return; }
  const approved = (plat.models || []).filter((m) => m.status === "approved");
  const engines = [...(poc2.available ? [{ value: "poc2", label: `Proven POC2 pipeline${poc2.compatible === false ? " — NOT compatible with this recipe" : ""}` }] : []),
    ...(approved.length ? [{ value: "platform", label: "Approved platform model" }] : [])];
  if (!engines.length) { toast("No engine available: POC2 is missing and no platform model is approved", "err"); return; }
  const cur = R.advanced?.assignment;
  const r = await formDialog({ title: `Model assignment — ${prod.name} / ${v.name}`, size: "wide",
    intro: `<p class="small muted">The configuration is checked before it is saved (every recipe packet must map to an output of the engine, the recipe must be submitted, a platform model must be APPROVED). Only this product variant changes — no weights, datasets or other products.</p>`,
    fields: [{ name: "engine", label: "Engine", type: "select", value: cur?.engine || engines[0].value, options: engines },
      { name: "model_id", label: "Platform model (only for the platform engine)", type: "select", value: cur?.model_id || "", options: [{ value: "", label: "—" }, ...approved.map((m) => ({ value: m.id, label: `${m.name} v${m.version}${m.deployed ? " · deployed" : ""}${m.compatible ? "" : " · NOT compatible"}` }))] },
      { name: "revision", label: "Recipe revision", type: "select", value: String(cur?.revision ?? revs[0].revision), options: revs.map((x) => ({ value: String(x.revision), label: `r${x.revision} · ${x.status.replaceAll("_", " ")}` })) },
      { name: "reason", label: "Reason", required: true, full: true }],
    onSubmit: (x) => api.put(`/api/products/${prod.id}/variants/${v.id}/inspection-assignment`, { engine: x.engine, model_id: x.engine === "platform" ? x.model_id : "", revision: x.revision, reason: x.reason }) });
  if (r) { toast(r.ready ? "Assigned — operators can inspect this product" : "Assigned"); loadSetup(prod, v); }
}
