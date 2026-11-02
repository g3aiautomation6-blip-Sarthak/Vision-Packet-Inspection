// Cycle-level inspection evaluation (Evaluation page, technical section): labelled cycles (draft -> confirmed),
// frozen cycle sets, runs and reports. Ground truth is entered and confirmed by a person; the page never infers it.
import { api, waitTask } from "./api.js";
import { getContext } from "./app.js";
import { alertBox, badge, esc, fmtTime, html, loadingBox, modal, mount, raw, reasonDialog, setBusy, table, toast, toastError } from "./ui.js";

let C = null;
const pct = (x) => (x == null ? "—" : `${(100 * x).toFixed(1)} %`);

export async function loadCycles(host) {
  const ctx = getContext();
  if (!ctx.product_id) { mount(host, '<div class="small muted">Choose a product above first.</div>'); return; }
  mount(host, loadingBox().__raw);
  let d;
  try { d = await api.get(`/api/cycles/${encodeURIComponent(ctx.product_id)}/${encodeURIComponent(ctx.variant_id)}`); }
  catch (e) { mount(host, alertBox("err", e.message).__raw); return; }
  C = { host, ctx, d };
  const rec = d.recipe;
  mount(host, html`<div class="stack">
    ${d.labels.length ? "" : alertBox("info", raw(`<b>Cycle-level performance: NOT EVALUATED</b> — no labelled inspection cycles for this product yet. Import recorded cycles (Datasets → videos with their true packet list), check / label them here, confirm, freeze a set and run.`))}
    <div class="small">Recipe ${rec ? `r${rec.revision} (${esc(rec.status)}) · packets ${esc(Object.entries(rec.packets).map(([c, q]) => `${c} ×${q}`).join(", "))}${rec.hidden.length ? ` · hidden after placement: ${esc(rec.hidden.join(", "))}` : ""}` : "none"} · ${d.videos.length} recorded video(s), ${d.videos_with_counts} with a labelled packet list · acceptance ${esc(d.profile.profile)}: false PASS ≤ ${d.profile.max_false_pass}, accuracy ≥ ${d.profile.min_cycle_accuracy}, ≥ ${d.profile.min_cycles} cycles</div>
    <div class="row"><button class="btn btn-sm" id="cy-import">Import recorded videos as draft cycles</button>
      <button class="btn btn-sm" id="cy-freeze" ${d.confirmed ? "" : "disabled"}>Freeze confirmed cycles as a set</button></div>
    ${table([{ label: "Cycle", render: (x) => raw(`<b>${esc((x.source || {}).name || x.id)}</b><div class="small muted">r${x.recipe_revision} · ${esc(x.labelled_by || "")}</div>`) },
      { label: "Ground truth", render: (x) => raw(`${badge(x.final_result).__raw} <span class="small">${esc(Object.entries(x.expected).map(([c, e]) => `${c}: ${e.present}${e.placed && e.placed !== "unknown" ? ` (placed ${e.placed})` : ""}`).join(" · "))}</span>`) },
      { label: "Status", render: (x) => raw(`${badge(x.status === "confirmed" ? "ok" : "warning", x.status).__raw}${(x.problems || []).length ? `<div class="small cell-bad">${esc(x.problems.join("; "))}</div>` : ""}`) },
      { label: "", render: (x) => raw(`<button class="btn btn-sm" data-edit="${esc(x.id)}">Review…</button>${x.status === "draft" ? ` <button class="btn btn-sm" data-conf="${esc(x.id)}">Confirm</button>` : ""}`) }],
    d.labels, { empty: "No labelled cycle." })}
    <div class="section-title">Frozen cycle sets</div>
    ${table([{ label: "Set", render: (s) => `${s.id} · r${s.recipe_revision} · ${s.labels.length} cycle(s)` }, { label: "Created", render: (s) => fmtTime(s.created_at) },
      { label: "", render: (s) => raw(`<select data-model="${esc(s.id)}">${d.models.map((m) => `<option value="${esc(m.id)}">${esc(m.name)} v${m.version} · ${esc(m.status)}</option>`).join("")}</select> <button class="btn btn-sm" data-run="${esc(s.id)}" ${d.models.length ? "" : "disabled"}>Run</button>`) }],
    d.sets, { empty: "No frozen set." })}
    <div class="section-title">Cycle evaluations</div>
    ${table([{ label: "When", render: (r) => fmtTime(r.finished_at) }, { label: "Model", render: (r) => r.model }, { label: "Cycles", num: true, render: (r) => r.cycles },
      { label: "Result", render: (r) => raw(`${badge(r.acceptance.status).__raw} <span class="small">${esc(r.acceptance.reason)}</span>`) },
      { label: "", render: (r) => raw(`<button class="btn btn-sm" data-rep="${esc(r.id)}">Open</button>`) }], d.reports, { empty: "No cycle evaluation yet." })}
    <div id="cy-report"></div></div>`);
  const q = (s) => host.querySelector(s);
  q("#cy-import").onclick = (ev) => act(ev.target, async () => { const r = await api.post(`/api/cycles/${ctx.product_id}/${ctx.variant_id}/import-videos`, {}); toast(`${r.created.length} draft cycle(s) — review and confirm each`); });
  q("#cy-freeze").onclick = (ev) => act(ev.target, async () => { const s = await api.post(`/api/cycles/${ctx.product_id}/${ctx.variant_id}/sets`, {}); toast(`Frozen set ${s.id} (${s.labels.length} cycles)`); });
  host.querySelectorAll("[data-conf]").forEach((b) => (b.onclick = () => act(b, () => api.post(`/api/cycles/labels/${b.dataset.conf}/confirm`, {}))));
  host.querySelectorAll("[data-edit]").forEach((b) => (b.onclick = () => editLabel(d.labels.find((x) => x.id === b.dataset.edit), rec)));
  host.querySelectorAll("[data-run]").forEach((b) => (b.onclick = () => act(b, async () => {
    const t = await waitTask(await api.post(`/api/cycles/sets/${b.dataset.run}/evaluate`, { model_id: host.querySelector(`[data-model="${b.dataset.run}"]`).value }));
    toast(`Cycle evaluation: ${t.result.status}`); C.open = t.result.id;
  })));
  host.querySelectorAll("[data-rep]").forEach((b) => (b.onclick = () => openReport(b.dataset.rep)));
  if (C.open) openReport(C.open);
}

async function act(btn, fn) {
  setBusy(btn, true);
  try { await fn(); } catch (e) { toastError(e); } finally { setBusy(btn, false); loadCycles(C.host); }
}

function editLabel(x, rec) {
  const hidden = new Set((rec || {}).hidden || []);
  const { root, close } = modal({ title: `Review cycle ${esc((x.source || {}).name || x.id)}`, size: "wide", body: raw(`<div class="stack">
      <p class="small muted">Label what is physically in the product at the end of the cycle (watch the recording). For packets hidden after placement, say whether you saw it placed. ${esc((x.provenance || {}).final_result || "")}</p>
      <table class="tbl"><thead><tr><th>Packet</th><th class="num">Present</th><th>Placed (hidden packets)</th></tr></thead><tbody>
      ${Object.entries(x.expected).map(([c, e]) => `<tr><td><code>${esc(c)}</code></td><td class="num"><input type="number" min="0" max="20" data-n="${esc(c)}" value="${e.present}" style="width:70px"></td>
        <td>${hidden.has(c) ? `<select data-pl="${esc(c)}">${["unknown", "yes", "no"].map((v) => `<option ${v === (e.placed || "unknown") ? "selected" : ""}>${v}</option>`).join("")}</select>` : '<span class="muted">visible packet</span>'}</td></tr>`).join("")}</tbody></table>
      <label class="field"><span>Final result (your verdict)</span><select data-res><option ${x.final_result === "PASS" ? "selected" : ""}>PASS</option><option ${x.final_result === "FAIL" ? "selected" : ""}>FAIL</option></select></label>
      <label class="field"><span>Notes</span><input data-notes value="${esc(x.notes || "")}"></label><div data-msg></div></div>`),
    footer: raw(`<button class="btn" data-close>Cancel</button><button class="btn btn-primary" data-yes>Save as draft</button>`) });
  root.querySelector("[data-yes]").onclick = async (ev) => {
    const exp = {};
    root.querySelectorAll("[data-n]").forEach((i) => { exp[i.dataset.n] = { present: parseInt(i.value, 10) }; });
    root.querySelectorAll("[data-pl]").forEach((s) => { exp[s.dataset.pl].placed = s.value; });
    setBusy(ev.target, true);
    try {
      const r = await api.put("/api/cycles/labels", { label: { ...x, expected: exp, final_result: root.querySelector("[data-res]").value, notes: root.querySelector("[data-notes]").value }, reason: "reviewed" });
      if ((r.problems || []).length) { root.querySelector("[data-msg]").innerHTML = alertBox("err", raw(r.problems.map(esc).join("<br>"))).__raw; setBusy(ev.target, false); return; }
      close(); toast("Saved as draft — confirm it to use it"); loadCycles(C.host);
    } catch (e) { root.querySelector("[data-msg]").innerHTML = alertBox("err", e.message).__raw; setBusy(ev.target, false); }
  };
}

async function openReport(id) {
  const box = C.host.querySelector("#cy-report");
  let r;
  try { r = await api.get(`/api/cycles/reports/${encodeURIComponent(id)}`); } catch (e) { mount(box, alertBox("err", e.message).__raw); return; }
  const m = r.metrics, o = m.outcomes;
  mount(box, html`<div class="card mt-s"><div class="card-b stack">
    ${alertBox(r.acceptance.status === "PASS" ? "ok" : r.acceptance.status === "FAIL" ? "err" : "warn", raw(`<b>Cycle-level ${esc(r.acceptance.status.replaceAll("_", " "))}</b> — ${esc(r.acceptance.reason)} <span class="small muted">(${esc(r.profile)} · model ${esc(r.manifest.model.id)} · set ${esc(r.cycle_set)})</span>`))}
    <div class="small">${m.cycles} cycle(s) · accuracy ${pct(m.cycle_accuracy)} · false PASS ${o.FALSE_PASS} (${pct(m.false_pass_rate)}) · false FAIL ${o.FALSE_FAIL} (${pct(m.false_fail_rate)}) · UNCERTAIN ${o.UNCERTAIN} · incomplete evidence ${o.INCOMPLETE_EVIDENCE}${m.errors ? ` · ${m.errors} error(s)` : ""}<br>
      missing packets caught ${m.missing_detection.caught}/${m.missing_detection.labelled} · duplicates caught ${m.duplicate_detection.caught}/${m.duplicate_detection.labelled} · hidden placement correct ${m.hidden_placement.correct}/${m.hidden_placement.labelled} · labelled placements with a confirmed lock ${m.events.confirmed_lock_within_tolerance}/${m.events.labelled_placements} <span class="muted">(${esc(m.events.note)})</span></div>
    ${table([{ label: "Cycle", render: (c) => c.cycle }, { label: "Truth → engine", render: (c) => raw(`${badge(c.truth).__raw} → ${c.predicted ? badge(c.predicted).__raw : "—"}`) },
      { label: "Outcome", render: (c) => c.outcome.replaceAll("_", " ") }, { label: "Why", render: (c) => (c.error ? c.error : (c.explanation || []).join("; ") || "—") }], r.cycles)}</div></div>`);
}
