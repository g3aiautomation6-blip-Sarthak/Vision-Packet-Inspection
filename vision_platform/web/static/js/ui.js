// Shared UI building blocks: DOM helpers, badges, toasts, dialogs, tables, tabs, markdown, task progress.
import { api, waitTask } from "./api.js";

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

export function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/** Tagged template: interpolations are HTML-escaped unless wrapped in raw(). */
export function raw(s) { return { __raw: String(s ?? "") }; }
export function html(strings, ...vals) {
  return strings.reduce((out, s, i) => {
    if (i === 0) return s;
    const v = vals[i - 1];
    const str = Array.isArray(v) ? v.map((x) => (x && x.__raw !== undefined ? x.__raw : esc(x))).join("")
      : v && v.__raw !== undefined ? v.__raw : esc(v);
    return out + str + s;
  }, "");
}
export function mount(target, markup) { (typeof target === "string" ? $(target) : target).innerHTML = markup; }

export function icon(name, cls = "ico") { return raw(`<svg class="${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`); }

const ROLE = {
  active: "ok", approved: "ok", verified: "ok", completed: "ok", done: "ok", VALIDATED: "ok", annotated: "ok", deployed: "pass",
  "in use": "pass", baseline: "", draft: "", superseded: "", negative: "", cancelled: "", running: "info", queued: "info",
  candidate: "info", pending_verification: "warn", unannotated: "warn", interrupted: "warn", BLOCKED: "warn",
  needs_retraining: "err", rejected: "err", failed: "err", FAILED: "err", PASS: "pass", FAIL: "fail", UNCERTAIN: "unc",
  held_out: "info", training: "", train: "info", val: "", test: "warn", ok: "ok", warning: "warn", blocker: "err",
  error: "err", info: "info",
  // evaluation outcomes (rules v2) and gate states
  PASS_WITH_WARNINGS: "warn", INSUFFICIENT_EVIDENCE: "unc", NOT_EVALUATED: "info",
  pass: "ok", fail: "fail", inconclusive: "unc", insufficient: "unc", not_evaluated: "info", not_applicable: "",
};
export function roleOf(status) { return ROLE[status] ?? ""; }
export function badge(status, text) {
  const r = roleOf(status);
  const cls = { ok: "b-ok", warn: "b-warn", err: "b-err", info: "b-info", pass: "b-pass", fail: "b-fail", unc: "b-unc" }[r] || "";
  return raw(`<span class="badge ${cls}">${esc((text ?? status ?? "").toString().replaceAll("_", " "))}</span>`);
}

export function fmtTime(iso) {
  if (!iso) return "—";
  const d = typeof iso === "number" ? new Date(iso * 1000) : new Date(iso);
  if (isNaN(d)) return esc(iso);
  return d.toLocaleString([], { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}
export const fmtNum = (v, d = 3) => (v === null || v === undefined || v === "" ? "—" : typeof v === "number" ? (+v.toFixed(d)).toString() : esc(v));
export const fmtBytes = (b) => (b > 2 ** 30 ? (b / 2 ** 30).toFixed(1) + " GB" : b > 2 ** 20 ? (b / 2 ** 20).toFixed(1) + " MB" : (b / 1024).toFixed(0) + " KB");

// ------------------------------------------------------------------ toasts
export function toast(message, kind = "ok", ms = 4500) {
  const t = document.createElement("div");
  t.className = `toast ${kind}`;
  t.innerHTML = html`${icon(kind === "err" ? "x" : kind === "warn" ? "warn" : kind === "info" ? "info" : "check")}<div>${message}</div>`;
  $("#toasts").appendChild(t);
  setTimeout(() => t.remove(), kind === "err" ? Math.max(ms, 8000) : ms);
}
export function toastError(e, prefix = "") { toast(`${prefix}${e?.message || e}`, "err"); console.error(e); }

// ------------------------------------------------------------------ alerts / checks / states
export function alertBox(kind, content, ico) {
  const i = ico || { ok: "check", warn: "warn", err: "warn", info: "info" }[kind];
  return raw(`<div class="alert alert-${kind}">${icon(i).__raw}<div>${content.__raw !== undefined ? content.__raw : esc(content)}</div></div>`);
}
// Non-blocking information folded into one line (`content` is trusted markup or a raw() value)
export function notes(content, label = "Notes") {
  const body = content?.__raw !== undefined ? content.__raw : content;
  return raw(body ? `<details class="notes"><summary>${esc(label)}</summary>${body}</details>` : "");
}
export function checksList(checks) {
  if (!checks || !checks.length) return raw('<p class="muted small">No checks.</p>');
  const map = { ok: ["lc-ok", "check"], warning: ["lc-warn", "warn"], blocker: ["lc-err", "x"], error: ["lc-err", "x"], info: ["lc-info", "info"] };
  return raw(`<ul class="list-checks">${checks.map((c) => {
    const [cls, ic] = map[c.level] || map.info;
    return `<li class="${cls}">${icon(ic).__raw}<div>${c.check ? `<b>${esc(c.check)}:</b> ` : ""}${esc(c.message)}</div></li>`;
  }).join("")}</ul>`);
}
export const loadingBox = (text = "Loading…") => raw(`<div class="loading"><span class="spinner"></span>${esc(text)}</div>`);
export function emptyBox(title, text = "", action = "") {
  return raw(`<div class="empty"><h3>${esc(title)}</h3><div>${esc(text)}</div>${action}</div>`);
}
export function errorBox(e) { return alertBox("err", `${e?.message || e}`); }
export function progressBar(done, total, indeterminate = false) {
  const pct = total ? Math.min(100, Math.round((100 * done) / total)) : 0;
  return raw(`<div class="progress${indeterminate || !total ? " indeterminate" : ""}"><i style="width:${pct}%"></i></div>`);
}

export function setBusy(btn, busy) {
  if (!btn) return;
  btn.disabled = busy;
  btn.classList.toggle("busy", busy);
}

// ------------------------------------------------------------------ dialogs
export function modal({ title, body, footer = "", size = "", onMount, closable = true }) {
  const root = document.createElement("div");
  root.className = "modal-backdrop";
  root.innerHTML = `<div class="modal ${size}" role="dialog" aria-modal="true" aria-label="${esc(title)}">
    <div class="modal-h"><h2>${esc(title)}</h2>${closable ? `<button class="btn btn-ghost btn-icon btn-sm" data-close aria-label="Close">${icon("x").__raw}</button>` : ""}</div>
    <div class="modal-b">${body.__raw !== undefined ? body.__raw : body}</div>
    ${footer ? `<div class="modal-f">${footer.__raw !== undefined ? footer.__raw : footer}</div>` : ""}</div>`;
  const prevFocus = document.activeElement;
  const close = () => { root.remove(); document.removeEventListener("keydown", onKey); prevFocus?.focus?.(); };
  const onKey = (e) => { if (e.key === "Escape" && closable) close(); };
  document.addEventListener("keydown", onKey);
  root.addEventListener("mousedown", (e) => { if (e.target === root && closable) close(); });
  root.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", close));
  $("#modal-root").appendChild(root);
  const first = root.querySelector("input, select, textarea, .modal-f .btn-primary, .modal-f .btn");
  first?.focus();
  onMount?.(root, close);
  return { root, close };
}

export function confirmDialog({ title, message, confirmText = "Confirm", danger = false }) {
  return new Promise((resolve) => {
    const { root, close } = modal({
      title, body: raw(`<div>${message.__raw !== undefined ? message.__raw : esc(message)}</div>`),
      footer: raw(`<button class="btn" data-no>Cancel</button><button class="btn ${danger ? "btn-danger-solid" : "btn-primary"}" data-yes>${esc(confirmText)}</button>`),
    });
    root.querySelector("[data-yes]").onclick = () => { close(); resolve(true); };
    root.querySelector("[data-no]").onclick = () => { close(); resolve(false); };
    root.querySelector("[data-close]")?.addEventListener("click", () => resolve(false));
  });
}

/** Ask for a mandatory reason (stored in the audit trail). Resolves with text or null. */
export function reasonDialog({ title, message, confirmText = "Confirm", danger = false, extra = "", onOpen = null }) {
  return new Promise((resolve) => {
    const { root, close } = modal({
      title,
      body: raw(`<div class="stack"><div>${message.__raw !== undefined ? message.__raw : esc(message)}</div>${extra}
        <label class="field"><span>Reason <span class="hint">(required — recorded with your Windows user name and time)</span></span>
        <textarea data-reason rows="3"></textarea></label></div>`),
      footer: raw(`<button class="btn" data-no>Cancel</button><button class="btn ${danger ? "btn-danger-solid" : "btn-primary"}" data-yes disabled>${esc(confirmText)}</button>`),
    });
    const ta = root.querySelector("[data-reason]"), yes = root.querySelector("[data-yes]");
    if (onOpen) onOpen(root);
    ta.focus();
    ta.addEventListener("input", () => { yes.disabled = !ta.value.trim(); });
    yes.onclick = () => { const v = ta.value.trim(); close(); resolve({ reason: v, root }); };
    root.querySelector("[data-no]").onclick = () => { close(); resolve(null); };
    root.querySelector("[data-close]")?.addEventListener("click", () => resolve(null));
  });
}

/** Generic form dialog. fields: [{name, label, type, value, options:[{value,label}], hint, required, full}].
 *  onSubmit(values) may throw ApiError -> shown inside the dialog. Resolves with onSubmit's result or null. */
export function formDialog({ title, fields, submitText = "Save", onSubmit, size = "", intro = "" }) {
  return new Promise((resolve) => {
    const body = `${intro}<form class="form-grid" novalidate>${fields.map((f) => {
      const id = `f_${f.name}`;
      const common = `id="${id}" name="${esc(f.name)}" ${f.required ? "required" : ""} ${f.disabled ? "disabled" : ""}`;
      let input;
      if (f.type === "select") input = `<select ${common}>${(f.options || []).map((o) => `<option value="${esc(o.value)}" ${String(o.value) === String(f.value ?? "") ? "selected" : ""}>${esc(o.label)}</option>`).join("")}</select>`;
      else if (f.type === "textarea") input = `<textarea ${common} rows="3">${esc(f.value ?? "")}</textarea>`;
      else if (f.type === "checkbox") return `<label class="check ${f.full ? "full" : ""}"><input type="checkbox" ${common} ${f.value ? "checked" : ""}> ${esc(f.label)}</label>`;
      else if (f.type === "html") return `<div class="${f.full ? "full" : ""}">${f.html}</div>`;
      else input = `<input type="${f.type || "text"}" ${common} value="${esc(f.value ?? "")}" ${f.min !== undefined ? `min="${f.min}"` : ""} ${f.max !== undefined ? `max="${f.max}"` : ""} ${f.step ? `step="${f.step}"` : ""} ${f.placeholder ? `placeholder="${esc(f.placeholder)}"` : ""}>`;
      return `<label class="field ${f.full ? "full" : ""}" for="${id}"><span>${esc(f.label)}${f.required ? " *" : ""}${f.hint ? ` <span class="hint">${esc(f.hint)}</span>` : ""}</span>${input}</label>`;
    }).join("")}</form><div data-err class="mt-s"></div>`;
    const { root, close } = modal({
      title, size, body: raw(body),
      footer: raw(`<button class="btn" data-no>Cancel</button><button class="btn btn-primary" data-yes>${esc(submitText)}</button>`),
    });
    const form = root.querySelector("form"), yes = root.querySelector("[data-yes]"), err = root.querySelector("[data-err]");
    const values = () => {
      const out = {};
      fields.forEach((f) => {
        const el = form.elements[f.name];
        if (!el) return;
        out[f.name] = f.type === "checkbox" ? el.checked : f.type === "number" ? (el.value === "" ? null : Number(el.value)) : el.value;
      });
      return out;
    };
    const submit = async (e) => {
      e?.preventDefault();
      const missing = fields.filter((f) => f.required && !String(values()[f.name] ?? "").trim());
      if (missing.length) { err.innerHTML = alertBox("err", `Required: ${missing.map((f) => f.label).join(", ")}`).__raw; return; }
      setBusy(yes, true);
      try { const r = await onSubmit(values(), root); close(); resolve(r ?? true); }
      catch (ex) { err.innerHTML = alertBox("err", ex.message || String(ex)).__raw; }
      finally { setBusy(yes, false); }
    };
    form.addEventListener("submit", submit);
    yes.onclick = submit;
    root.querySelector("[data-no]").onclick = () => { close(); resolve(null); };
    root.querySelector("[data-close]")?.addEventListener("click", () => resolve(null));
  });
}

/** Run a backend task with a progress dialog. start() must return the task (202 response data). */
export async function runTaskDialog(title, start, { cancellable = true, describe } = {}) {
  let cancelReq = false;
  const { root, close } = modal({
    title, closable: false,
    body: raw(`<div class="stack"><div data-msg class="muted">Starting…</div><div data-bar>${progressBar(0, 0, true).__raw}</div><div data-detail class="small muted"></div></div>`),
    footer: raw(cancellable ? `<button class="btn btn-danger" data-cancel>Cancel</button>` : `<span class="muted small">Running on the backend…</span>`),
  });
  let task;
  const cbtn = root.querySelector("[data-cancel]");
  if (cbtn) cbtn.onclick = async () => {
    cancelReq = true; setBusy(cbtn, true);
    if (task) await api.post(`/api/tasks/${task.id}/cancel`).catch(() => {});
  };
  try {
    task = await start();
    if (cancelReq) await api.post(`/api/tasks/${task.id}/cancel`).catch(() => {});
    const final = await waitTask(task, (t) => {
      task = t;
      root.querySelector("[data-msg]").textContent = `${t.label} — ${t.status}${t.cancel_requested ? " (cancelling…)" : ""}`;
      root.querySelector("[data-bar]").innerHTML = progressBar(t.progress.done, t.progress.total, !t.progress.total).__raw;
      root.querySelector("[data-detail]").textContent = `${t.progress.total ? `${t.progress.done} / ${t.progress.total} · ` : ""}${t.seconds}s${t.message ? " · " + t.message : ""}`;
      if (describe) describe(t, root);
    });
    close();
    return final;
  } catch (e) { close(); throw e; }
}

// ------------------------------------------------------------------ tables / tabs
/** columns: [{key, label, render(row) -> html string|raw, cls, num}] ; onRow(row, tr) click handler */
export function table(columns, rows, { onRow, rowClass, empty = "Nothing to show." } = {}) {
  if (!rows || !rows.length) return raw(`<div class="empty small">${esc(empty)}</div>`);
  const head = columns.map((c) => `<th class="${c.num ? "num" : ""}">${esc(c.label)}</th>`).join("");
  const body = rows.map((r, i) => `<tr data-i="${i}" class="${onRow ? "clickable " : ""}${rowClass ? rowClass(r) || "" : ""}" ${onRow ? 'tabindex="0"' : ""}>${columns.map((c) => {
    const v = c.render ? c.render(r) : r[c.key];
    const s = v && v.__raw !== undefined ? v.__raw : esc(v ?? "");
    const cls = typeof c.cls === "function" ? c.cls(r) : c.cls || "";
    return `<td class="${c.num ? "num " : ""}${cls}">${s}</td>`;
  }).join("")}</tr>`).join("");
  return raw(`<div class="table-wrap"><table class="t"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`);
}
export function bindRows(container, rows, onRow) {
  $$("tbody tr[data-i]", container).forEach((tr) => {
    const go = () => onRow(rows[+tr.dataset.i], tr);
    tr.addEventListener("click", go);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
  });
}

export function tabs(container, items, initial, onChange) {
  container.innerHTML = `<div class="tabs" role="tablist">${items.map((t) => `<button class="tab" role="tab" data-tab="${esc(t.id)}">${esc(t.label)}${t.count !== undefined ? `<span class="count">${esc(t.count)}</span>` : ""}</button>`).join("")}</div><div data-tabbody></div>`;
  const bodyEl = container.querySelector("[data-tabbody]");
  const select = (id) => {
    $$(".tab", container).forEach((b) => b.classList.toggle("active", b.dataset.tab === id));
    onChange(id, bodyEl);
  };
  $$(".tab", container).forEach((b) => b.addEventListener("click", () => select(b.dataset.tab)));
  select(initial || items[0].id);
  return select;
}

// ------------------------------------------------------------------ markdown (safe subset, escaped first)
export function markdown(md) {
  const lines = esc(md).split(/\r?\n/);
  let out = "", inCode = false, inTable = false, inList = false;
  const inline = (s) => s.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>").replace(/(^|\s)\*(.+?)\*/g, "$1<i>$2</i>");
  const closeAll = () => { if (inTable) { out += "</tbody></table>"; inTable = false; } if (inList) { out += "</ul>"; inList = false; } };
  for (const ln of lines) {
    if (ln.startsWith("```")) { closeAll(); out += inCode ? "</pre>" : "<pre>"; inCode = !inCode; continue; }
    if (inCode) { out += ln + "\n"; continue; }
    if (/^\|.*\|$/.test(ln.trim())) {
      const cells = ln.trim().slice(1, -1).split("|").map((c) => c.trim());
      if (cells.every((c) => /^:?-{2,}:?$/.test(c))) continue;
      if (!inTable) { closeAll(); out += `<table><thead><tr>${cells.map((c) => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>`; inTable = true; }
      else out += `<tr>${cells.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`;
      continue;
    }
    if (/^\s*[-*] /.test(ln)) { if (inTable) { out += "</tbody></table>"; inTable = false; } if (!inList) { out += "<ul>"; inList = true; } out += `<li>${inline(ln.replace(/^\s*[-*] /, ""))}</li>`; continue; }
    closeAll();
    const h = ln.match(/^(#{1,3}) (.*)$/);
    if (h) out += `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`;
    else if (ln.trim()) out += `<p>${inline(ln)}</p>`;
  }
  closeAll();
  if (inCode) out += "</pre>";
  return raw(`<div class="md">${out}</div>`);
}

// ------------------------------------------------------------------ misc
export function readHash() {
  const h = location.hash.replace(/^#/, "");
  const out = {};
  // accepts both encodeURIComponent (setHash) and URLSearchParams ("+" = space) encodings; a literal "+" is "%2B"
  const dec = (x) => decodeURIComponent(x.replace(/\+/g, " "));
  h.split("&").filter(Boolean).forEach((kv) => { const i = kv.indexOf("="); out[dec(i < 0 ? kv : kv.slice(0, i))] = i < 0 ? "" : dec(kv.slice(i + 1)); });
  return out;
}
export function setHash(obj) {
  const s = Object.entries(obj).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join("&");
  history.replaceState(null, "", s ? `#${s}` : location.pathname);
}
export function subtitle(text) { const el = $("#page-subtitle"); if (el) el.textContent = text; }
export function actions(markup) { const el = $("#page-actions"); el.innerHTML = markup.__raw !== undefined ? markup.__raw : markup; return el; }

/** Drag-and-drop + file picker. Calls onFiles([{file, path}]) — path keeps folder structure for folder uploads. */
export function dropzone(el, { accept = "", folder = false, multiple = true, onFiles }) {
  const input = document.createElement("input");
  input.type = "file"; input.hidden = true; input.multiple = multiple;
  if (accept) input.accept = accept;
  if (folder) { input.webkitdirectory = true; input.setAttribute("webkitdirectory", ""); }
  el.appendChild(input);
  el.addEventListener("click", (e) => { if (e.target !== input) input.click(); });   // the input's own click bubbles here
  el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { onFiles(Array.from(input.files).map((f) => ({ file: f, path: f.webkitRelativePath || f.name }))); input.value = ""; });
  el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("over"); });
  el.addEventListener("dragleave", () => el.classList.remove("over"));
  el.addEventListener("drop", async (e) => {
    e.preventDefault(); el.classList.remove("over");
    const items = Array.from(e.dataTransfer.items || []);
    const entries = items.map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
    if (entries.length && entries.some((en) => en.isDirectory)) {
      const out = [];
      const walk = (entry, prefix) => new Promise((res) => {
        if (entry.isFile) entry.file((f) => { out.push({ file: f, path: prefix + f.name }); res(); }, () => res());
        else {
          const reader = entry.createReader(), all = [];
          const read = () => reader.readEntries(async (batch) => {
            if (!batch.length) { for (const en of all) await walk(en, prefix + entry.name + "/"); res(); }
            else { all.push(...batch); read(); }
          }, () => res());
          read();
        }
      });
      for (const en of entries) await walk(en, "");
      onFiles(out);
    } else onFiles(Array.from(e.dataTransfer.files).map((f) => ({ file: f, path: f.name })));
  });
}
