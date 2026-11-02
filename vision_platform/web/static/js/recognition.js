// Recognition diagnostics (Model Check page): the product's LIVE pipeline, stage by stage, per class and presentation
// condition (packet held in the hand vs placed). Read-only: a run only writes its own report.
import { api, waitTask } from "./api.js";
import { dsv, getContext, loadVersionLabels } from "./app.js";
import { $, alertBox, emptyBox, errorBox, esc, fmtTime, html, loadingBox, mount, raw, setBusy, toastError } from "./ui.js";

const OUT = ["ok", "ok - corrected by identity", "1 no detection", "2 low confidence", "3 wrong class", "4 changed by identity", "5 not confirmed"];
const OUT_TEXT = { "ok": "correct", "ok - corrected by identity": "correct (identity step fixed it)", "1 no detection": "not detected",
  "2 low confidence": "below operating confidence", "3 wrong class": "wrong class", "4 changed by identity": "changed by identity step",
  "5 not confirmed": "detected, never confirmed" };
let SEQ = 0, OPENED = false;

async function render() {
  const seq = ++SEQ, c = getContext();
  const box = $("#recognition");
  if (!c.product_id) { mount(box, emptyBox("Choose a product", "The diagnostics run the selected product's live pipeline.").__raw); return; }
  mount(box, loadingBox().__raw);
  let opts, hist;
  try { [opts, hist] = await Promise.all([api.get("/api/training/options"), api.get(`/api/recognition/${encodeURIComponent(c.product_id)}/${encodeURIComponent(c.variant_id)}`), loadVersionLabels()]); }
  catch (e) { if (seq === SEQ) mount(box, errorBox(e).__raw); return; }
  if (seq !== SEQ) return;
  const vers = opts.versions.filter((v) => v.ref?.product_id === c.product_id && v.ref?.variant_id === c.variant_id);
  mount(box, html`<div class="row filters">
      <label class="field"><span>Dataset version</span><select id="rg-ver">${raw(vers.map((v) => `<option value="${v.version}">${esc(dsv(v.version, true))}</option>`).join("") || '<option value="">none</option>')}</select></label>
      <label class="check"><input type="checkbox" id="rg-train"> train</label><label class="check"><input type="checkbox" id="rg-val" checked> validation</label><label class="check"><input type="checkbox" id="rg-test" checked> test</label>
      <button class="btn btn-primary" id="rg-run" style="align-self:flex-end" ${vers.length ? "" : "disabled"}>Run diagnostics</button></div>
    <div class="small muted">The deployed model of this product with its identity step, exactly as Live Inspection runs it. Training images give optimistic numbers (the model has seen them); recorded live sequences are also tracked frame by frame.</div>
    <div class="row mt-s small">${raw(hist.slice(0, 6).map((h) => `<a href="#" data-rep="${esc(h.id)}">${esc(fmtTime(h.created_at))} · ${esc(h.model?.name || "")} v${h.model?.version ?? ""}</a>`).join(" · ") || "no earlier run")}</div>
    <div id="rg-out" class="mt-s"></div>`);
  $("#rg-run").onclick = async (ev) => {
    setBusy(ev.target, true);
    try {
      const splits = ["train", "val", "test"].filter((s) => $(`#rg-${s}`).checked);
      const t = await waitTask(await api.post(`/api/recognition/${encodeURIComponent(c.product_id)}/${encodeURIComponent(c.variant_id)}`, { version: +$("#rg-ver").value, splits }));
      if (seq === SEQ) show(t.result.id);
    } catch (e) { toastError(e); } finally { setBusy(ev.target, false); }
  };
  box.querySelectorAll("[data-rep]").forEach((a) => { a.onclick = (e) => { e.preventDefault(); show(a.dataset.rep); }; });
  if (hist[0]) show(hist[0].id);
}

async function show(rid) {
  const seq = SEQ;
  mount("#rg-out", loadingBox().__raw);
  let r;
  try { r = await api.get(`/api/recognition/report/${encodeURIComponent(rid)}`); } catch (e) { mount("#rg-out", errorBox(e).__raw); return; }
  if (seq !== SEQ) return;
  const cond = Object.keys(r.per_condition).sort();
  const pct = (x) => (x == null ? "—" : `${(100 * x).toFixed(1)} %`);
  const tables = cond.map((k) => {
    const per = r.per_condition[k];
    return `<div class="section-title mt">${k === "hand-held" ? "Held in the hand" : "Placed"} — recall ${pct(r.totals[k].recall)} of ${r.totals[k].gt} packet(s)</div>
      <div class="table-wrap"><table class="tbl"><thead><tr><th>Class</th><th class="num">Packets</th><th class="num">Recall</th>${OUT.slice(2).map((o) => `<th class="num">${esc(OUT_TEXT[o])}</th>`).join("")}<th>Confused with</th></tr></thead><tbody>
      ${Object.keys(per).sort().map((c) => { const x = per[c]; return `<tr><td><code>${esc(c)}</code></td><td class="num">${x.gt}</td><td class="num">${pct(x.recall)}</td>${OUT.slice(2).map((o) => `<td class="num ${x.outcomes[o] ? "cell-bad" : ""}">${x.outcomes[o] || ""}</td>`).join("")}<td class="small">${esc(Object.entries(x.confusion).map(([p, n]) => `${p} ×${n}`).join(", "))}</td></tr>`; }).join("")}</tbody></table></div>`;
  }).join("");
  const hand = cond.includes("hand-held") ? "" : alertBox("warn", "No packet in this data is marked “in hand”: hand-held recognition is NOT measured. Record frames in Live Inspection (Record frames for the dataset → packets held in the hand), label every visible packet in Annotation and tick “in hand” for held ones, then run the diagnostics again.").__raw;
  const ch = r.confidence;
  const conf = `<div class="section-title mt">Confidence of correct vs incorrect decisions</div><div class="table-wrap"><table class="tbl"><thead><tr><th></th>${ch.bins.map((b, i) => `<th class="num">${b.toFixed(2)}–${(ch.bins[i + 1] ?? 1).toFixed(2)}</th>`).join("")}</tr></thead><tbody>
    <tr><td>correct</td>${ch.correct.map((n) => `<td class="num">${n}</td>`).join("")}</tr><tr><td>incorrect</td>${ch.incorrect.map((n) => `<td class="num">${n}</td>`).join("")}</tr></tbody></table></div>`;
  const prec = `<div class="section-title mt">Precision of final decisions</div><div class="table-wrap"><table class="tbl"><thead><tr><th>Predicted</th><th class="num">Correct</th><th class="num">Wrong class</th><th class="num">Match no label</th><th class="num">Precision (labelled)</th></tr></thead><tbody>
    ${Object.keys(r.precision).sort().map((c) => { const p = r.precision[c]; return `<tr><td><code>${esc(c)}</code></td><td class="num">${p.tp}</td><td class="num">${p.wrong}</td><td class="num">${p.unmatched}</td><td class="num">${pct(p.precision_labelled)}</td></tr>`; }).join("")}</tbody></table></div>`;
  const um = r.unmatched_detections || [];
  const unl = um.length ? `<div class="section-title mt">Detections that match no label (${um.length}) — a false positive, or a visible packet nobody labelled</div><div class="small">${um.slice(0, 40).map((u) => `<a href="/annotation#id=${encodeURIComponent(u.image_id)}">${esc(u.class)} ${u.conf} in ${esc(u.image_id)}</a>`).join(" · ")}</div>` : "";
  mount("#rg-out", html`<div class="small"><b>${r.model.name} v${r.model.version}</b> · ${r.pipeline} · identity step: ${(r.identity_step || "none").slice(0, 60)} · operating confidence ${r.operating_conf} · ${r.scope.type === "dataset_version" ? `${dsv(r.scope.version, true)} (${r.scope.splits.join(" + ")})` : `${r.scope.count} image(s)`} · ${r.images} image(s)${r.missing_files?.length ? ` · <b class="cell-bad">${r.missing_files.length} image file(s) missing</b>` : ""} · ${fmtTime(r.created_at)}</div>
    ${raw(hand)}${raw(tables)}${raw(prec)}${raw(conf)}${raw(unl)}`);
}

const panel = document.getElementById("rec-panel");
if (panel) {
  panel.addEventListener("toggle", () => { if (panel.open && !OPENED) { OPENED = true; render(); } });
  // the Model Check page selects its product with #s-prod (shared context): follow it, never show another product
  document.addEventListener("change", (e) => { if (e.target?.id === "s-prod" && panel.open) setTimeout(render, 50); });
}
