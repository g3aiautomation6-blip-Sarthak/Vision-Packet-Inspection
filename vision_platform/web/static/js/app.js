// Shell: backend status, global product/variant context, unsaved-work guard. Loaded on every page.
import { api } from "./api.js";
import { $, esc } from "./ui.js";

const CTX_KEY = "vp.context";

// Dataset versions are numbered per PRODUCT (each product variant: v1, v2, ...); records keep the platform-wide
// number as their key. dsv(n) shows the product number ("v4"), dsv(n, true) with the product ("Kit A v4").
let VERSION_LABELS = {};
export async function loadVersionLabels() {
  try { VERSION_LABELS = await api.get("/api/datasets/version-labels"); } catch { /* shown as platform numbers */ }
  return VERSION_LABELS;
}
await loadVersionLabels();
export function dsv(n, full = false) {
  if (n === null || n === undefined || n === "" || n === "?") return "—";
  const r = VERSION_LABELS[String(n)];
  return r ? (full ? r.label : r.short) : `#${n}`;
}

export function getContext() {
  try { return JSON.parse(localStorage.getItem(CTX_KEY) || "{}"); } catch { return {}; }
}
export function setContext(ctx) {
  try { localStorage.setItem(CTX_KEY, JSON.stringify(ctx)); } catch { /* private mode: context not remembered */ }
}

let productsCache = null;
export async function products(force = false) {
  if (!productsCache || force) productsCache = await api.get("/api/products");
  return productsCache;
}

/** Show the product/variant selectors in the header; onChange({product_id, variant_id}) on every change. */
export async function useContext(onChange, { allowAll = false } = {}) {
  const bar = $("#context-bar"), ps = $("#ctx-product"), vs = $("#ctx-variant");
  bar.hidden = false;
  const list = await products(true);
  const ctx = getContext();
  const fillVariants = () => {
    const p = list.find((x) => x.id === ps.value);
    vs.innerHTML = (allowAll ? '<option value="">All variants</option>' : "") +
      (p ? p.variants.map((v) => `<option value="${esc(v.id)}">${esc(v.name)}</option>`).join("") : "");
    vs.disabled = !p;
  };
  ps.innerHTML = (allowAll ? '<option value="">All products</option>' : "") +
    list.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("");
  if (!list.length && !allowAll) ps.innerHTML = '<option value="">No products</option>';
  if (ctx.product_id && list.some((p) => p.id === ctx.product_id)) ps.value = ctx.product_id;
  fillVariants();
  if (ctx.variant_id && [...vs.options].some((o) => o.value === ctx.variant_id)) vs.value = ctx.variant_id;
  const emit = () => {
    const c = { product_id: ps.value || "", variant_id: vs.value || "" };
    setContext(c);
    setPageStatus(null);                                   // a page sets its own status for THIS product again
    onChange(c, list);
  };
  ps.onchange = () => { fillVariants(); emit(); };
  vs.onchange = emit;
  emit();
  return {
    select(pid, vid) {
      if (pid) ps.value = pid;
      fillVariants();
      if (vid) vs.value = vid;
      emit();
    },
  };
}

/** The page's OWN status in the header (Training: this product's job; Model Check: the shown model's result; Model
 *  Registry: this product's deployment; Live Inspection: product, model, state) - never a global or another
 *  product's status. null hides it (e.g. while a newly selected product loads). */
export function setPageStatus(text, kind = "", title = "") {
  const el = $("#page-status");
  if (!el) return;
  el.hidden = !text;
  el.textContent = text || "";
  el.title = title || "";
  el.className = `pill${kind ? " pill-" + kind : ""}`;
}

// ------------------------------------------------------------------ header height for sticky content below it
{
  const tb = document.querySelector(".topbar");
  const setH = () => document.documentElement.style.setProperty("--topbar-h", `${tb ? tb.offsetHeight : 64}px`);
  setH();
  if (tb && "ResizeObserver" in window) new ResizeObserver(setH).observe(tb);
}

// ------------------------------------------------------------------ status polling
async function pollStatus() {
  const foot = $("#engine-status");
  try {
    const s = await api.get("/api/status");
    foot.innerHTML = `<span class="dot ${s.engine.ok ? "dot-ok" : "dot-err"}"></span><span>${s.engine.ok ? "Backend · POC2 engine connected" : "POC2 engine missing"}</span>`;
    foot.title = `${s.engine.message}\nWorkspace: ${s.workspace}`;
    let rb = $("#restart-banner");
    if ((s.restart_required || []).length) {
      if (!rb) { rb = document.createElement("div"); rb.id = "restart-banner"; rb.className = "alert alert-warn"; rb.setAttribute("role", "alert"); $("#content").prepend(rb); }
      rb.innerHTML = `<b>Restart required:</b> the platform code was updated after this server started (${esc(s.restart_required.slice(0, 4).join(", "))}${s.restart_required.length > 4 ? " …" : ""}). The server still runs the old version — close it and start <code>python run_platform.py</code> again.`;
    } else rb?.remove();
    document.dispatchEvent(new CustomEvent("vp:status", { detail: s }));
  } catch (e) {
    foot.innerHTML = `<span class="dot dot-err"></span><span>Backend offline</span>`;
    foot.title = e.message;
  }
}

// ------------------------------------------------------------------ unsaved-work guard (annotation)
let dirtyCheck = null;
export function guardUnsaved(fn) { dirtyCheck = fn; }
window.addEventListener("beforeunload", (e) => {
  if (dirtyCheck && dirtyCheck()) { e.preventDefault(); e.returnValue = ""; }
});
document.addEventListener("click", (e) => {
  const a = e.target.closest("a[href]");
  if (!a || !dirtyCheck || !dirtyCheck() || a.target === "_blank" || a.getAttribute("href").startsWith("#")) return;
  if (!confirm("You have unsaved changes. Leave this page and discard them?")) e.preventDefault();
});

// A link to the SAME page with another #fragment (e.g. /datasets#tab=readiness while on /datasets) only fires
// hashchange; pages read their deep-link state at start-up, so re-open the page (unless there is unsaved work).
// Pages update the hash themselves with history.replaceState, which does not fire this event.
window.addEventListener("hashchange", () => {
  if (dirtyCheck && dirtyCheck() && !confirm("You have unsaved annotation changes. Discard them?")) return;
  dirtyCheck = null;
  location.reload();
});

pollStatus();
setInterval(pollStatus, 5000);
