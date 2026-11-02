import { api } from "./api.js";
import { $, alertBox, errorBox, esc, html, mount, raw, setBusy, toast, toastError } from "./ui.js";
import { getContext, guardUnsaved, products } from "./app.js";

let FIELDS = [];
const valueOf = (f) => {
  const el = document.querySelector(`[data-key="${f.key}"]`);
  if (!el) return f.value;
  return f.type === "bool" ? el.checked : f.type === "dir" ? el.value.trim() : el.value === "" ? null : Number(el.value);
};
const changed = () => FIELDS.filter((f) => { const v = valueOf(f); return v !== null && v !== f.value && !(f.type === "dir" && v === "" && !f.value); });
function showDirty() {
  const n = changed().length, st = $("#save-state"), btn = $("#save");
  if (!st) return;
  st.className = `pill ${n ? "pill-warn" : "pill-ok"}`;
  st.textContent = n ? `${n} unsaved change${n > 1 ? "s" : ""}` : "All changes saved";
  btn.disabled = !n; $("#revert").disabled = !n;
  FIELDS.forEach((f) => document.querySelector(`[data-key="${f.key}"]`)?.closest(".set-item")?.classList.toggle("dirty", changed().includes(f)));
}
guardUnsaved(() => changed().length > 0);

async function load() {
  let s, st;
  try { [s, st] = await Promise.all([api.get("/api/settings"), api.get("/api/status")]); }
  catch (e) { mount("#editable", errorBox(e).__raw); return; }
  const input = (f) => {
    const id = `s_${f.key.replace(".", "_")}`;
    if (f.type === "bool") return `<label class="check"><input type="checkbox" id="${id}" data-key="${esc(f.key)}" ${f.value ? "checked" : ""}> ${esc(f.label)}</label>`;
    if (f.type === "choice") return `<label class="field"><span>${esc(f.label)}</span><select id="${id}" data-key="${esc(f.key)}">${f.choices.map((c) => `<option ${c === f.value ? "selected" : ""}>${c}</option>`).join("")}</select></label>`;
    return `<label class="field"><span>${esc(f.label)}${f.min !== undefined ? ` <span class="hint">${f.min}–${f.max}</span>` : ""}</span>
      <input type="${f.type === "dir" ? "text" : "number"}" id="${id}" data-key="${esc(f.key)}" value="${esc(f.value ?? "")}" ${f.type === "float" ? 'step="0.5"' : ""}></label>`;
  };
  FIELDS = s.editable;
  const groups = [...new Set(s.editable.map((f) => f.group || "Other"))];
  mount("#editable", `${s.problems.length ? alertBox("warn", raw(`Ignored invalid saved settings:<br>${s.problems.map(esc).join("<br>")}`)).__raw : ""}
    <p class="small muted">Defaults for the whole station. Product-specific choices are made in the workflow pages (see “This product”).</p>
    ${groups.map((g) => `<fieldset class="set-group"><legend>${esc(g)}</legend><div class="form-grid">${s.editable.filter((f) => (f.group || "Other") === g).map((f) =>
      `<div class="set-item ${f.type === "dir" || f.type === "bool" ? "full" : ""}">${input(f)}${f.help ? `<div class="hint small muted">${esc(f.help)}</div>` : ""}</div>`).join("")}</div></fieldset>`).join("")}
    <div class="row end mt save-bar"><span class="pill" id="save-state" role="status" aria-live="polite"></span><span class="small muted grow">Saved to <code>${esc(s.file)}</code> and applied immediately. Every value is validated; nothing is written if one is invalid.</span>
    <button class="btn" id="revert">Discard changes</button><button class="btn btn-primary" id="save">Save settings</button></div><div id="msg" class="mt-s"></div>`);
  $("#editable").addEventListener("input", showDirty);
  $("#editable").addEventListener("change", showDirty);
  $("#revert").onclick = () => load();
  showDirty();
  $("#save").onclick = async (ev) => {
    const changes = Object.fromEntries(changed().map((f) => [f.key, valueOf(f)]));
    if (!Object.keys(changes).length) { toast("No change", "info"); return; }
    setBusy(ev.target, true);
    try { const r = await api.put("/api/settings", { changes }); toast(`Saved ${Object.keys(r.saved).length} setting(s)`); mount("#msg", ""); await load(); }
    catch (e) { mount("#msg", alertBox("err", e.message).__raw); }
    finally { setBusy(ev.target, false); showDirty(); }
  };
  productSettings();
  mount("#install", html`<dl class="kv"><dt>Workspace</dt><dd><code>${s.workspace}</code></dd><dt>POC2 engine</dt><dd><code>${s.engine_root}</code> — ${st.engine.ok ? "connected" : raw(`<span class="cell-bad">${esc(st.engine.message)}</span>`)}</dd>
    <dt>Training</dt><dd>${st.training_available.message}</dd><dt>Server</dt><dd>127.0.0.1 only (local station) · Flask / Werkzeug threaded</dd>
    <dt>Compute</dt><dd>CPU only · offline · no database (file storage + daily CSV)</dd></dl>
    <p class="small muted mt-s">The workspace location is set by <code>platform_config.yaml</code> (workspace:) or the environment variable POC_PLATFORM_WORKSPACE, read at start-up.</p>`);
  mount("#governed", html`${alertBox("info", "These values decide what counts as validated, approvable or PASS. They are not editable here; change them only in platform_config.yaml under documented change control (never to make a model pass).")}
    <div class="grid grid-2 mt-s">${raw(s.governed.map((g) => `<div class="card"><div class="card-h"><h2>${esc(g.section)}</h2></div><div class="card-b"><p class="small muted">${esc(g.reason)}</p>
      <dl class="kv">${Object.entries(g.values || {}).map(([k, v]) => `<dt>${esc(k)}</dt><dd><code>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</code></dd>`).join("")}</dl></div></div>`).join(""))}</div>`);
}

// what this installation can do, discovered from the task-type registry, the model adapters and the resolved
// requirement profiles (nothing here is product-specific)
async function loadCaps() {
  let c;
  try { c = await api.get("/api/platform/capabilities"); } catch (e) { mount("#caps", errorBox(e).__raw); return; }
  const row = (cells) => `<tr>${cells.map((x) => `<td>${x}</td>`).join("")}</tr>`;
  const tbl = (head, rows) => `<div class="table-wrap"><table class="t"><thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
  const prof = c.requirements.profiles;
  mount("#caps", `<div class="stack">
    <div class="section-title">Inspection task types</div>${tbl(["Task type", "Supported", "Annotation", "Dataset format", "Modes", "Held-out scenarios required", "Deployed model"],
      c.task_types.map((t) => row([`<b>${esc(t.id)}</b><div class="small muted">${esc(t.label)}</div>`, t.supported ? "yes" : `<span class="cell-bad">no — ${esc(t.unsupported_reason)}</span>`,
        esc(t.annotation), esc(t.dataset_format || "—"), esc(t.modes.join(", ") || "—"),
        esc(((c.requirements.task_types[t.id] || {}).evidence || {}).required_scenarios?.join(", ") || "—"), `<code>${esc(c.deployed_by_task[t.id] || "none")}</code>`])))}
    <div class="section-title">Model adapters (how a model family is loaded, run and trained)</div>${tbl(["Adapter", "Task type", "Files", "Trainable", "Status"],
      c.adapters.map((a) => row([`<code>${esc(a.id)}</code><div class="small muted">${esc(a.label)}</div>`, esc(a.task_type), esc(a.suffixes.join(", ")), a.trainable ? "yes" : "no", a.available ? "available" : `<span class="cell-bad">${esc(a.status)}</span>`])))}
    <div class="section-title">Requirement profiles (strictness order: ${esc(c.requirements.profile_rank.join(" < "))})</div>${tbl(["Profile", "Train / val / test instances", "Capture sessions train / held-out", "Detection acceptance", "Min. eval instances", "Recipe evidence (instances / sessions)"],
      Object.entries(prof).map(([n, p]) => row([`<b>${esc(n)}</b>`, `${p.readiness.min_train_instances} / ${p.readiness.min_val_instances} / ${p.readiness.min_test_instances}`,
        `${p.readiness.min_train_sessions} / ${p.readiness.min_eval_sessions}`, `|P − R| ≤ ${(c.requirements.detection_rule || {}).max_difference_pp ?? 10} pts (${esc((c.requirements.detection_rule || {}).profile || "precision_recall_balance_v1")})`, p.acceptance.min_eval_instances,
        `${p.evidence.min_heldout_instances} / ${p.evidence.min_heldout_sessions}`])))}
    <div class="section-title">Classes and their profile</div><div>${Object.entries(c.class_profiles).map(([k, v]) => `<span class="chip">${esc(k)} · ${esc(v)}</span>`).join(" ") || '<span class="muted">no classes yet</span>'}</div>
    <div class="small muted">Identity specialist in use: ${c.specialist ? `${esc(c.specialist.name)} (${esc(c.specialist.adapter || "poc2_p2p3")})` : "none"} · classes it acts on: ${esc(c.specialist_bound_classes.join(", ") || "none")}</div></div>`);
}

load().catch(toastError);
loadCaps();

// the selected product's own settings live in its workflow pages: shown here as links (never duplicated)
async function productSettings() {
  const c = getContext();
  let p = null;
  try { p = (await products()).find((x) => x.id === c.product_id); } catch { /* shown as "no product" */ }
  const v = p?.variants.find((x) => x.id === c.variant_id);
  mount("#product-settings", p ? html`<p class="small muted">Settings that belong to <b>${p.name}${v ? ` — ${v.name}` : ""}</b>, the product selected in the header:</p>
    <ul class="link-list">
      <li><a href="/products">Packets, recipe and verification</a> <span class="small muted">— Products &amp; Recipes</span></li>
      <li><a href="/training">Augmentation target, epochs and advanced training settings</a> <span class="small muted">— Training (Augment &amp; Train)</span></li>
      <li><a href="/models">Approved and deployed model</a> <span class="small muted">— Model Registry</span></li>
      <li><a href="/inspection">Camera, cycle and tracking options</a> <span class="small muted">— Live Inspection</span></li>
    </ul>` : html`<div class="empty small">No product selected. Choose one on any workflow page to see its settings.</div>`);
}
