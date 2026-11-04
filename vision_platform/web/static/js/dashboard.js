import { api } from "./api.js";
import {
  $, alertBox, badge, bindRows, confirmDialog, emptyBox, errorBox, html, icon, loadingBox, mount, raw,
  runTaskDialog, table, toast, toastError,
} from "./ui.js";

async function load() {
  mount("#kpis", loadingBox("Loading dashboard…").__raw);
  let d, st;
  try { [d, st] = await Promise.all([api.get("/api/dashboard"), api.get("/api/status")]); }
  catch (e) { mount("#kpis", errorBox(e).__raw); return; }
  renderSetup(st, d);
  const live = d.tasks.filter((t) => t.deployed_model).length;
  const c = d.cycles_today || {};
  const annotated = d.dataset.annotated + d.dataset.negative;
  const pct = d.dataset.total ? Math.round((annotated / d.dataset.total) * 100) : 0;
  const kpi = (v, l, s, href, cls = "") => `<a class="card kpi link ${cls}" href="${href}"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s}</div></a>`;
  mount("#kpis", [
    kpi(`${live} / ${d.tasks.length}`, "Products live", "with a deployed model", "/inspection"),
    kpi(`${c.cycles ?? 0}`, "Cycles today", c.mean_duration_s != null ? `${c.mean_duration_s} s average` : "no cycles yet", "/reports#tab=records"),
    kpi(c.pass_rate != null ? `${Math.round(c.pass_rate * 100)}%` : "—", "Pass rate today", `${c.pass ?? 0} pass · ${c.fail ?? 0} fail`, "/reports#tab=records", c.cycles ? (c.pass_rate >= 0.9 ? "kpi-ok" : "kpi-err") : ""),
    kpi(`${pct}%`, "Images annotated", `${annotated} of ${d.dataset.total}`, "/datasets"),
    kpi(st.training_job ? esc2(st.training_job.status) : "idle", "Training", st.training_job ? esc2(st.training_job.name) : "no job running", "/training"),
  ].join(""));

  mount("#tasks", d.tasks.length ? d.tasks.map((t) => {
    const m = t.deployed_model;
    return `<div class="card dash-product">
      <div class="row between"><b class="dash-name">${esc2(t.product)}</b>
        <span class="badge ${m ? "b-ok" : ""}">${m ? "live" : "setup"}</span></div>
      <div class="small muted">${esc2(t.variant)} · ${t.images} images</div>
      <div class="dash-model">${m ? `${esc2(m.name)} <span class="muted">v${m.version}</span>` : `<span class="muted">No model deployed</span>`}</div>
      <div class="row">${m ? `<a class="btn btn-sm btn-primary" href="/inspection">Inspect</a>` : ""}
        <a class="btn btn-sm" href="/products#p=${esc2(t.product_id)}&v=${esc2(t.variant_id)}">Configure</a></div></div>`;
  }).join("") : emptyBox("No products yet", "Create one under Products & Recipes.").__raw);

  const errs = d.attention.filter((a) => a.level === "error");      // real problems only; the rest is on its own page
  mount("#attention", errs.map((a) => alertBox("err", raw(a.link ? `<a href="${esc2(a.link)}">${esc2(a.text)}</a>` : esc2(a.text))).__raw).join(""));

  const deployed = new Set(d.tasks.map((t) => t.deployed_model?.id).filter(Boolean));
  const models = [...d.models].sort((a, b) => deployed.has(b.id) - deployed.has(a.id)).slice(0, 5);
  mount("#models", table([
    { label: "Model", render: (m) => raw(`${esc2(m.name)} <span class="muted small">v${m.version}</span>`) },
    { label: "Status", render: (m) => badge(deployed.has(m.id) ? "deployed" : m.status, deployed.has(m.id) ? "deployed" : m.status) },
  ], models, { onRow: () => {}, empty: "No models registered." }).__raw);
  bindRows($("#models"), models, (m) => { location.href = `/models#${m.id}`; });

  const rc = d.recent_cycles || [];
  mount("#records", rc.length ? table([
    { label: "Time", render: (r) => r.Time },
    { label: "Product", render: (r) => r.Product },
    { label: "Result", render: (r) => badge(r["Cycle Result"]) },
    { label: "Reason", render: (r) => r["Failure Reason"] || "—" },
    { label: "s", num: true, render: (r) => r["Cycle Duration (s)"] },
  ], rc).__raw : emptyBox("No cycles today", "Finished inspection cycles appear here.").__raw);
}

function esc2(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

async function renderSetup(st, d) {
  if (!st.empty) { mount("#setup", ""); return; }
  let info = { dataset_available: false };
  try { info = await api.get("/api/bootstrap/info"); } catch { /* shown below */ }
  mount("#setup", html`<section class="card" style="margin-bottom:16px"><div class="card-b row between">
    <div><h2>Empty workspace</h2><div class="muted small mt-s">Import the POC2 baseline: 12 packet types, 3 products (recipes submitted for
    verification), the POC2 detector as a <b>candidate</b> and the POC2 P2/P3 specialist (unchanged) as the baseline in use.
    Nothing is approved or deployed automatically.</div>
    <label class="check mt-s"><input type="checkbox" id="boot-ds" ${raw(info.dataset_available ? "checked" : "disabled")}>
      Also import the POC2 annotated dataset (1,380 images with their labels) and the production videos</label></div>
    <button class="btn btn-primary" id="boot">${icon("download")} Import POC2 baseline</button></div></section>`);
  $("#boot").onclick = async () => {
    if (!(await confirmDialog({ title: "Import POC2 baseline", message: "Import the POC2 catalog, model (as candidate) and specialist into this workspace?", confirmText: "Import" }))) return;
    try {
      const t = await runTaskDialog("Importing POC2 baseline", () => api.post("/api/bootstrap", { with_dataset: $("#boot-ds").checked }), { cancellable: false });
      toast(`Imported: ${t.result.products} products, model ${t.result.model} (candidate)${t.result.dataset ? `, ${t.result.dataset.imported} images` : ""}.`);
      load();
    } catch (e) { toastError(e, "Import failed: "); }
  };
}

$("#close-utility").onclick = async () => {
  if (!(await confirmDialog({ title: "Close packet utility", message: "Ask the main portal to shut down the packet utility? Any running live inspection stops.", confirmText: "Close utility", danger: true }))) return;
  try {
    await api.post("/api/portal/shutdown");
    toast("Shutdown requested from the main portal.");
  } catch (e) { toastError(e, "Not closed: "); }
};

load();
