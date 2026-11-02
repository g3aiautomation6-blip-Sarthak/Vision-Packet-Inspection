import { api, waitTask } from "./api.js";
import { getContext, useContext, dsv, loadVersionLabels, setPageStatus } from "./app.js";
import {
  $, alertBox, badge, bindRows, confirmDialog, emptyBox, errorBox, esc, fmtTime, formDialog, html, icon, loadingBox, mount, notes,
  modal, progressBar, raw, readHash, reasonDialog, setBusy, setHash, table, toast, toastError,
} from "./ui.js";

let OPT = null, JOBS = [], SEL = null, timer = null, logFollow = true, AUG = null, augTimer = null;

async function init() {
  const h = readHash();
  SEL = h.job || null;
  try { OPT = await api.get("/api/training/options"); } catch (e) { mount("#augment", errorBox(e).__raw); return; }
  mount("#avail", (OPT.available ? "" : html`<div style="margin-bottom:14px">${alertBox("err", `Training unavailable: ${OPT.message}. The rest of the platform keeps working.`)}</div>`) + '<div id="ctx-data" style="margin-bottom:14px"></div>');
  let first = true;
  useContext(async (c, list) => {                       // the selected product: its data, its runs, its jobs only
    const p = list.find((x) => x.id === c.product_id);
    renderAugment(c);
    if (!first) { SEL = null; await loadJobs(); showFirstJob(); }
    first = false;
    if (!p) { mount("#ctx-data", ""); return; }
    try {
      const r = await api.get(`/api/datasets/images?product_id=${encodeURIComponent(c.product_id)}&variant_id=${encodeURIComponent(c.variant_id)}&limit=1`);
      const s = r.stats;
      mount("#ctx-data", raw(`<div class="small muted"><b>${esc(p.name)}</b>: ${s.total} images · ${s.annotated} annotated · ${s.remaining} to annotate. <a href="/datasets">Open data</a></div>`).__raw);
    } catch (e) { mount("#ctx-data", errorBox(e).__raw); }
  });
  $("#refresh").onclick = loadJobs;
  await loadJobs();
  showFirstJob();
}

function showFirstJob() {
  if (!SEL || !JOBS.some((j) => j.id === SEL)) { const run = JOBS.find((j) => ["queued", "running"].includes(j.status)); SEL = run?.id || JOBS[0]?.id || null; }
  if (SEL) showJob(SEL);
  else { clearTimeout(timer); mount("#job", emptyBox("No training job for this product yet", "Use Augment & Train above.").__raw); }
}

// ==================================================================== Augment & Train (selected product)
const STAGE_TEXT = { validate: "Original images", split: "Split recording groups", version: "Freeze dataset version",
  augment: "Augment training images", train: "Train", evaluate: "Evaluate on validation",
  test: "Evaluate on untouched test", qualify: "Qualify for live inspection", deploy: "Approve, deploy + verify" };
const RUN_STATUS = { running: "running", paused: "warning", done: "ok", reused: "ok", qualified: "warning", experimental: "warning", not_qualified: "warning", unchanged: "info", failed: "error", cancelled: "info" };
async function renderAugment(c) {
  clearTimeout(augTimer);
  if (!c?.product_id) { mount("#augment", '<div class="small muted">Choose a product to augment and train.</div>'); return; }
  try { [AUG] = await Promise.all([api.get(`/api/augment/${encodeURIComponent(c.product_id)}/${encodeURIComponent(c.variant_id)}`), loadVersionLabels()]); }
  catch (e) { mount("#augment", errorBox(e).__raw); return; }
  const o = AUG.originals, s = AUG.settings, run = AUG.runs[0];
  const tp = run?.stages?.train?.progress;
  const active = run && run.status === "running";
  setPageStatus(active ? `Training (${AUG.runs.length ? (run.label || "") : ""}): ${run.status === "running" ? (run.stages.train.status === "running" ? `epoch ${tp?.epoch ?? 0}/${run.stages.train.params?.epochs ?? "?"}` : "preparing") : run.status}` : "",
    active ? "info" : "");
  const det = OPT.architectures.find((a) => a.task_type === "detection" && a.available);
  mount("#augment", html`<div class="grid grid-2">
    <div class="stack">
      ${alertBox(o.ok ? "ok" : "err", raw(`<b>${o.annotated}</b> annotated original image(s) of <b>${o.originals}</b> (coverage ${Math.round(o.coverage * 100)} %) · minimum <b>${o.minimum}</b><div class="small">${esc(o.message)}</div>`))}
      <div class="form-grid">
        <label class="field"><span>Target generated variants (per run)</span><input type="number" id="a-target" min="0" max="100000" value="${s.target_variants}"></label>
        <label class="field"><span>Max variants per image</span><input type="number" id="a-mult" min="0" max="50" value="${s.multiplier}"></label>
        <label class="field"><span>Preset</span><select id="a-preset">${raw(AUG.presets.map((x) => `<option ${x === s.preset ? "selected" : ""}>${x}</option>`).join(""))}</select></label>
        <label class="field"><span>Minimum original images</span><input type="number" id="a-min" min="1" value="${s.min_original_images}"></label>
        <label class="field"><span>Split train / val / test %</span><input type="text" id="a-ratios" value="${s.ratios.train}/${s.ratios.val}/${s.ratios.test}"></label>
        <label class="field"><span>Rotation angles (°)</span><input type="text" id="a-angles" value="${esc((s.rotation_angles || []).join(", "))}" placeholder="empty = random within the preset"></label>
        <label class="check"><input type="checkbox" id="a-full" ${s.full_frame ? "checked" : ""}> Full-frame variants</label>
        <label class="check"><input type="checkbox" id="a-crops" ${s.packet_crops ? "checked" : ""}> Packet crops (annotated packets, rotated)</label>
        <label class="field"><span>Packet-crop share of the target %</span><input type="number" id="a-cshare" min="0" max="100" value="${Math.round((s.crop_share ?? 0) * 100)}"></label>
        <label class="field"><span>Crop padding % of packet size</span><input type="number" id="a-cpad" min="0" max="100" value="${Math.round((s.crop_padding ?? 0.25) * 100)}"></label>
        <label class="field"><span>Max crops per packet</span><input type="number" id="a-cper" min="1" max="20" value="${s.crops_per_packet ?? 3}"></label>
      </div>
      <div class="small muted" id="a-est">${(() => { const n = Math.round(o.annotated * s.ratios.train / 100); const per = n ? Math.min(s.multiplier, s.target_variants / n) : 0; const gen = n ? Math.min(s.target_variants, n * s.multiplier) : 0;
        return n ? `Manual augmentation settings: ≈ ${n} training originals after the split → about ${per.toFixed(1)} variants per image, ≈ ${gen} generated, ≈ ${n + gen} effective training images${gen < s.target_variants ? " (the per-image maximum limits the total)" : ""}` : ""; })()}</div>
      <div class="row"><button class="btn btn-sm" id="a-save">Save settings…</button><span class="small muted">${s.updated_by ? `set by ${esc(s.updated_by)} ${esc(fmtTime(s.updated_at))}` : "platform defaults"}</span></div>
      <div class="form-grid">
        <label class="field"><span>Model to train</span><select id="a-base" aria-label="Model to train">${raw((AUG.bases || []).map((b, i) => `<option value="${i}">${esc(b.label)}</option>`).join("")
            + (AUG.unavailable_bases || []).map((b) => `<option disabled title="${esc(b.message)}">${esc(b.label)} — unavailable</option>`).join(""))}</select>
          <span class="hint small muted">The network trained is the one chosen here (YOLOv8n is the current model; fine-tuning keeps the model's own architecture). Only weights compatible with this product's classes are offered.</span>
          ${raw((AUG.unavailable_bases || []).map((b) => `<span class="hint small muted">${esc(b.message)}</span>`).join(""))}</label>
        <label class="field"><span>Time budget (minutes)</span><input type="number" id="a-budget" min="10" max="1440" value="${OPT.plan_budget ?? 180}"></label>
      </div>
      <label class="check"><input type="checkbox" id="a-auto" checked> Choose the training settings automatically for this PC (recommended)</label>
      <div id="a-plan" class="small"></div>
      <div class="form-grid" id="a-manual" hidden>
        <label class="field"><span>Epochs (this run)</span><input type="number" id="a-epochs" min="1" max="500" value="${AUG.default_epochs}"></label>
      </div>
      <div id="a-policy" class="small muted"></div>
      <details id="a-adv"><summary class="small">Advanced training settings (override the automatic plan)</summary><div class="form-grid mt-s">
        <label class="field"><span>Batch</span><input type="number" id="a-batch" min="1" max="64" value="${OPT.defaults.batch}"></label>
        <label class="field"><span>Early-stop patience</span><input type="number" id="a-pat" min="0" max="200" value="${OPT.defaults.patience}"></label>
        <label class="field"><span>Image size</span><select id="a-imgsz">${raw(OPT.imgsz_choices.map((x) => `<option ${x === OPT.defaults.imgsz ? "selected" : ""}>${x}</option>`).join(""))}</select></label>
        <label class="field"><span>CPU threads</span><input type="number" id="a-threads" min="1" max="64" value="${OPT.defaults.threads}"></label>
      </div></details>
      <div class="row"><button class="btn btn-primary" id="a-run" ${raw(o.ok && det && !(run && run.status === "running") ? "" : "disabled")}>${icon("play")} Augment &amp; Train</button>
        <button class="btn" id="a-preview">Preview Augmentations</button>
        ${raw(run && run.status === "running" && run.stages.train.status === "running" ? `<button class="btn" id="a-pause" title="stop now and continue later from the last finished epoch (nothing is retrained)">Pause training</button>` : "")}
        ${raw(run && run.status === "paused" ? `<button class="btn btn-primary" id="a-resume" title="continue from the last finished epoch">Resume training</button>` : "")}
        ${raw(run && run.status === "unchanged" ? `<button class="btn" id="a-force" data-force="1" title="the same data and settings already produced a result - train again anyway (recorded)">Train anyway</button>` : "")}
        ${raw(AUG.evidence && !AUG.evidence.test_evaluable && AUG.evidence.experimental_possible ? `<button class="btn" id="a-exp" title="no honest independent production split exists - train anyway, clearly marked EXPERIMENTAL (never qualified, approved or deployed)" ${run && run.status === "running" ? "disabled" : ""}>Experimental run…</button>` : "")}</div>
      ${raw(AUG.evidence && !AUG.evidence.test_evaluable ? `<div class="small muted">Use <b>Experimental run</b> for this data: its images cannot form an independent test split.</div>` : "")}
      ${notes(trainNotes(run))}
    </div>
    <div id="a-run-view">${run ? raw(runHtml(run)) : raw('<div class="small muted">No Augment &amp; Train run for this product yet.</div>')}</div></div>`);
  $("#a-save").onclick = () => saveAugSettings(c);
  const syncAuto = () => { const a = $("#a-auto").checked; $("#a-manual").hidden = a; $("#a-plan").hidden = !a; };
  $("#a-auto").onchange = syncAuto; syncAuto();
  $("#a-budget").onchange = () => loadPlan(c);
  $("#a-base").onchange = () => loadPlan(c);              // the plan's time estimate depends on the network
  loadPlan(c);
  $("#a-run").onclick = (ev) => startAugRun(c, det, ev);
  if ($("#a-pause")) $("#a-pause").onclick = async () => {
    if (!(await confirmDialog({ title: "Pause training", message: "Training stops now and continues later from the last FINISHED epoch (the current epoch's progress is lost). Nothing is deployed or changed.", confirmText: "Pause" }))) return;
    try { await api.post(`/api/augment/runs/${encodeURIComponent(run.id)}/pause`, { reason: "paused by the operator" }); toast("Training paused"); } catch (e) { toastError(e); }
    renderAugment(getContext());
  };
  if ($("#a-resume")) $("#a-resume").onclick = async () => {
    try { await api.post(`/api/augment/runs/${encodeURIComponent(run.id)}/resume`, {}); toast("Training resumed"); } catch (e) { toastError(e); }
    renderAugment(getContext());
  };
  if ($("#a-force")) $("#a-force").onclick = (ev) => startAugRun(c, det, ev);
  if ($("#a-exp")) $("#a-exp").onclick = async (ev) => {
    if (!(await confirmDialog({ title: "Experimental training", message: "There is no honest independent production split for this product. An EXPERIMENTAL run trains on the existing annotated images (augmentation on training images only). Validation uses whole capture sessions where every class has a second one; otherwise the later frames of each session - the SAME sessions as training, so its scores show training fit, not performance on new sessions. Independent test images of earlier versions stay untouched. The model is marked EXPERIMENTAL / NOT PRODUCTION QUALIFIED: never approved or deployed. Memory safeguards and the measured training plan apply. Start it?", confirmText: "Start experimental run" }))) return;
    ev.target.dataset.experimental = "1"; startAugRun(c, det, ev);
  };
  $("#a-preview").onclick = () => openPreview(c);
  if (run && run.status === "running") augTimer = setTimeout(() => renderAugment(getContext()), 4000);
  const key = `${pvKey(c)}|${run?.id}|${run?.status}|${run?.stages?.augment?.set_id || null}`;
  if (!$("#aug-preview-card").hidden && (pvKey(PV.c) !== pvKey(c) || (LAST_RUN_KEY && LAST_RUN_KEY !== key))) openPreview(c);
  LAST_RUN_KEY = key;                                   // reopened only when the product or its latest run changes
}

const archName = (a) => String(a).replace(/^yolo/, "YOLO");   // yolo11n -> YOLO11n, yolov8n -> YOLOv8n

function trainNotes(run) {
  const e = AUG.evidence, d = run?.stages?.split?.diagnosis;
  const lines = [e && `<b>Production split: ${esc(e.status)}</b>${e.smallest_action ? ` - ${esc(e.smallest_action)}` : ""}`,
    d && `<b>Last run: ${esc(d.status)}</b>${d.smallest_action ? ` - ${esc(d.smallest_action)}` : ""}`,
    "Augmented copies are used for training only; validation and test stay original and untouched. The result is a CANDIDATE."];
  return raw(lines.filter(Boolean).map((x) => `<div class="small mt-s">${x}</div>`).join(""));
}

function runHtml(r) {
  const st = r.stages, a = st.augment, v = st.version, tr = st.train, ev = st.evaluate;
  const badgeOf = (x) => badge(x.status === "done" ? "ok" : x.status === "failed" ? "error" : x.status === "running" ? "running" : "info", x.status).__raw;
  const info = {
    validate: esc(st.validate.message || ""),
    split: esc(st.split.status === "done" ? `${st.split.units} independent group(s) · ${st.split.changed} image(s) changed split${(st.split.feasibility?.messages || []).length ? " · " + st.split.feasibility.messages.join("; ") : ""}` : (st.split.message || "")),
    version: esc(v.version ? `${dsv(v.version)} · originals: train ${v.counts.train} / val ${v.counts.val} / test ${v.counts.test}` : (v.message || "")),
    augment: esc(a.set_id ? `${a.generated} generated of ${a.requested} planned${a.generated_crops != null ? ` (${a.generated_full} full-frame + ${a.generated_crops} packet crops)` : ""}${a.target != null ? ` (target ${a.target}, ${a.per_image ? `${a.per_image.min}–${a.per_image.max} per image` : ""})` : ""} from ${a.train_originals} training originals${a.reached ? "" : " — target NOT fully reached (boxes are never cut off, identical outputs dropped)"} · ${a.duplicates_dropped == null ? "duplicates dropped: not recorded" : `${a.duplicates_dropped} duplicates dropped`}${a.valid != null ? ` · ${a.valid} valid / ${a.warning} warning / ${a.invalid} invalid (invalid never trained)` : ""} · validation ${a.val} / test ${a.test} unchanged` : (a.message || "")),
    train: tr.job_id ? `job <a href="/training#job=${esc(tr.job_id)}">${esc(tr.job_id)}</a>${tr.architecture ? ` · model <b>${esc(archName(tr.architecture))}</b>` : ""}${tr.effective_train != null ? ` · <b>${tr.original_train}</b> original + <b>${tr.augmented_train}</b> generated = <b>${tr.effective_train}</b> training images` : ""}${tr.params ? ` · epochs ${tr.params.epochs} · batch ${tr.params.batch} · patience ${tr.params.patience} · image ${tr.params.imgsz}` : ""}${tr.params && tr.requested_params?.epochs && +tr.requested_params.epochs !== +tr.params.epochs ? ` <b class="cell-bad">(requested ${esc(tr.requested_params.epochs)} epochs)</b>` : ""}${tr.progress?.epoch != null && tr.progress?.epochs ? ` · epoch ${tr.progress.epoch}/${tr.progress.epochs}` : ""}${tr.model_id ? ` · candidate ${esc(tr.model_id)}` : ""}${tr.message ? " · " + esc(tr.message) : ""}` : esc(tr.message || ""),
    evaluate: ev.evaluation_id ? `<a href="/evaluation#id=${esc(ev.evaluation_id)}">Model Check on validation</a> — ${esc((ev.simple || {}).check || "")}` : esc(ev.message || ""),
    test: st.test.evaluation_id ? `<a href="/evaluation#id=${esc(st.test.evaluation_id)}">Model Check on the untouched test split</a>${st.test.deployed_comparison?.evaluation_id ? ` · deployed model compared on the same images` : ""}` : esc(st.test.message || ""),
    qualify: st.qualify.summary ? esc(st.qualify.summary) : esc(st.qualify.message || ""),
    deploy: st.deploy.status === "done" ? `deployed ${esc(st.deploy.model_id || "")} · verified: loads, class map fits the recipe, inference ran${st.deploy.previous_model_id ? ` · previous ${esc(st.deploy.previous_model_id)} kept for rollback` : ""}` : esc(st.deploy.message || ""),
  };
  if (tr.actual) info.train += ` · actual: ${esc(tr.actual.device)}, ${tr.actual.torch_threads} threads, batch ${tr.actual.batch}, ${tr.actual.train_images} training images`;
  const q = r.qualification;
  const qtable = q ? `<div class="section-title mt">Qualification (untouched test split)</div><div class="table-wrap"><table class="tbl"><tbody>${q.checks.map((c) => `<tr><td>${esc(c.check)}</td><td>${badge(c.ok ? "ok" : c.mandatory ? "error" : "info", c.ok ? "pass" : c.mandatory ? "fail" : "info").__raw}</td><td class="small">${esc(c.detail)}</td></tr>`).join("")}</tbody></table></div>` : "";
  const attempts = (r.attempts || []).length ? `<div class="small mt-s"><b>Attempts</b>: ${r.attempts.map((a) => `#${a.attempt} ${esc(a.reason)} (job ${esc(a.job_id)}${a.model_id ? `, ${esc(a.model_id)}` : ""})`).join(" · ")}</div>` : "";
  const xr = r.experimental_report;
  const pct = (x) => (x == null ? "—" : `${(100 * x).toFixed(0)} %`);
  const xrows = (rs) => rs.map((c) => `<tr><td><code>${esc(c.class)}</code></td><td class="num">${c.instances}</td><td class="num">${c.found ?? "—"}</td><td class="num">${c.false ?? "—"}</td><td class="num">${c.missed ?? "—"}</td><td class="num">${pct(c.precision)}</td><td class="num">${pct(c.recall)}</td><td class="num">${pct(c.f1)}</td><td class="num">${c.map50 == null ? "—" : c.map50.toFixed(2)}</td><td class="num">${pct(c.final_precision)} / ${pct(c.final_recall)}</td></tr>`).join("");
  const xhead = '<thead><tr><th>Class</th><th class="num">Instances</th><th class="num">Found</th><th class="num">False</th><th class="num">Missed</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">mAP50</th><th class="num">With identity step P / R</th></tr></thead>';
  const xbox = xr ? `<div class="section-title mt">EXPERIMENTAL / NOT PRODUCTION QUALIFIED — validation: ${esc(xr.validation_kind)}</div>
    <div class="table-wrap"><table class="tbl">${xhead}<tbody>${xrows(xr.validation)}</tbody></table></div>
    ${xr.validation_confusion ? `<details class="small"><summary>Confusion (annotated → detected)</summary><div class="table-wrap"><table class="tbl small"><tbody>${Object.entries(xr.validation_confusion).map(([g, row]) => `<tr><td><code>${esc(g)}</code></td><td>${esc(Object.entries(row).map(([k, n]) => `${k}: ${n}`).join(", "))}</td></tr>`).join("")}</tbody></table></div></details>` : ""}
    ${xr.test ? `<div class="section-title mt">Untouched test split${xr.validation_kind.includes("UNVERIFIED") ? " — independence UNVERIFIED (inferred capture units)" : ""}</div><div class="table-wrap"><table class="tbl">${xhead}<tbody>${xrows(xr.test)}</tbody></table></div>` : ""}
    <ul class="small">${xr.limitations.map((x) => `<li>${esc(x)}</li>`).join("")}<li><b>Needed for production:</b> ${esc(xr.data_needed)}</li>
    ${xr.training?.actual ? `<li>trained on ${esc(xr.training.actual.device)}, batch ${xr.training.actual.batch}, ${xr.training.actual.torch_threads} threads${xr.training.peak_memory_gb ? `, peak memory ${xr.training.peak_memory_gb} GB` : ""}${xr.training.best_epoch ? ` · best checkpoint: epoch ${xr.training.best_epoch.epoch}` : ""}</li>` : ""}</ul>` : "";
  const outcome = r.outcome ? `<div class="small muted">${esc(r.outcome)}</div>` : "";
  const plan = r.plan ? `<details class="mt-s"><summary class="small">Training plan used (${esc(r.plan.params.device)}, ${r.plan.params.epochs} epochs, ${r.plan.augment_target} offline variants, est. ${r.plan.eta_min[0]}–${r.plan.eta_min[1]} min)</summary><ul class="small">${r.plan.reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>` : "";
  const sm = (ev.simple || {}).metrics || [];
  const fmt = (m) => (m.value == null ? "N/A" : m.unit === "%" ? `${(100 * m.value).toFixed(1)} %` : m.unit === "pp" ? `${m.value.toFixed(1)} pts` : m.unit === "ratio" ? m.value.toFixed(3) : String(m.value));
  const pcs = ((ev.simple || {}).pipelines || []).slice(-1)[0]?.classes || [];
  return `<div class="small"><b>${esc(r.label)}</b> · run ${esc(r.id)} · ${badge(RUN_STATUS[r.status] || "info", r.status.replace("_", " ")).__raw}</div>${outcome}
    ${r.experimental ? `<div class="small"><b class="cell-bad">EXPERIMENTAL RUN</b>${r.experimental_mode ? ` · ${esc(r.experimental_mode)}` : ""}</div>` : ""}<div class="table-wrap"><table class="tbl mt-s"><tbody>${Object.keys(STAGE_TEXT).map((k) => `<tr><td>${STAGE_TEXT[k]}</td><td>${badgeOf(st[k] || { status: "pending" })}</td><td class="small">${info[k] || ""}</td></tr>`).join("")}</tbody></table></div>${attempts}${plan}${xbox}${qtable}
    ${sm.length ? `<div class="section-title mt">Validation metrics (untouched originals)</div><table class="tbl"><tbody>${sm.map((m) => `<tr><td>${esc(m.metric)}</td><td class="num">${esc(fmt(m))}</td></tr>`).join("")}</tbody></table>
      <table class="tbl mt-s"><thead><tr><th>Class</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">Difference</th></tr></thead><tbody>${pcs.map((c) => `<tr><td><code>${esc(c.class)}</code></td><td class="num">${c.precision == null ? "N/A" : (100 * c.precision).toFixed(1) + " %"}</td><td class="num">${c.recall == null ? "N/A" : (100 * c.recall).toFixed(1) + " %"}</td><td class="num">${c.difference_pp == null ? "N/A" : c.difference_pp.toFixed(1) + " pts"}</td></tr>`).join("")}</tbody></table>
      <div class="small muted">The independent test split was not used — compare models on it in Model Check.</div>` : ""}`;
}

// the automatic training plan for this PC and the product's deployment policy (nothing starts)
let PLAN_SEQ = 0;
async function loadPlan(c) {
  const seq = ++PLAN_SEQ;
  let pl;
  const arch = AUG?.bases?.[+$("#a-base")?.value]?.spec?.architecture;
  try { pl = await api.get(`/api/augment/${encodeURIComponent(c.product_id)}/${encodeURIComponent(c.variant_id)}/plan?budget_min=${+$("#a-budget").value || 180}${arch ? `&architecture=${encodeURIComponent(arch)}` : ""}`); }
  catch (e) { if (seq === PLAN_SEQ) mount("#a-plan", errorBox(e).__raw); return; }
  if (seq !== PLAN_SEQ || !$("#a-plan")) return;
  const pp = pl.params, q = pl.qualification;
  mount("#a-plan", html`<div class="alert alert-info"><div><b>Plan for this PC:</b> ${pp.device.toUpperCase()} · ${pp.epochs} epochs (early stop after ${pp.patience}) · batch ${pp.batch} · ${pp.threads} threads · image ${pp.imgsz} px · ${pl.augment_target} offline variants · estimated <b>${pl.eta_min[0]}–${pl.eta_min[1]} min</b>
    <details><summary class="small">Why these settings</summary><ul class="small">${raw(pl.reasons.map((x) => `<li>${esc(x)}</li>`).join(""))}</ul><div class="small muted">${pl.note}</div></details></div></div>`);
  mount("#a-policy", html`After training: validation + untouched test evaluation → qualification with each class's own thresholds → ${q.auto_deploy && q.auto_approve ? raw("<b>a QUALIFIED model is approved, deployed and verified automatically</b>") : q.auto_approve ? "a qualified model is approved; deploy it by hand" : "approve and deploy by hand"} · at most ${q.max_attempts} attempt(s) (a retry only when training was still improving) · <a href="#" id="a-policy-edit">change for this product…</a>`);
  $("#a-policy-edit").onclick = (e) => { e.preventDefault(); editPolicy(c, q); };
}

async function editPolicy(c, q) {
  const v = await formDialog({ title: "Deployment policy of this product", submitText: "Save",
    fields: [{ name: "auto_approve", label: "Approve a QUALIFIED model automatically", type: "checkbox", value: q.auto_approve, full: true },
      { name: "auto_deploy", label: "Deploy + verify a QUALIFIED model automatically (the previous model is kept for rollback)", type: "checkbox", value: q.auto_deploy, full: true },
      { name: "max_attempts", label: "Attempts per run (1 = no retry)", type: "number", value: q.max_attempts, min: 1, max: 5 },
      { name: "reason", label: "Reason (recorded)", type: "text", value: "", full: true }],
    onSubmit: async (x) => x });
  if (!v) return;
  try { await api.put(`/api/qualification/${encodeURIComponent(c.product_id)}/${encodeURIComponent(c.variant_id)}`, { reason: v.reason, policy: { auto_approve: v.auto_approve, auto_deploy: v.auto_deploy, max_attempts: v.max_attempts } }); toast("Policy saved"); loadPlan(c); }
  catch (e) { toastError(e); }
}

async function saveAugSettings(c) {
  const [tr, va, te] = $("#a-ratios").value.split("/").map((x) => +x.trim());
  const r = await reasonDialog({ title: "Augmentation settings", message: "Settings of this product only — recorded with your name and the reason.", confirmText: "Save" });
  if (!r) return;
  try {
    await api.put(`/api/augment/${encodeURIComponent(c.product_id)}/${encodeURIComponent(c.variant_id)}/settings`, { reason: r.reason,
      settings: { target_variants: +$("#a-target").value, multiplier: +$("#a-mult").value, preset: $("#a-preset").value, min_original_images: +$("#a-min").value, ratios: { train: tr, val: va, test: te },
        full_frame: $("#a-full").checked, packet_crops: $("#a-crops").checked, crop_share: +$("#a-cshare").value / 100, crop_padding: +$("#a-cpad").value / 100,
        crops_per_packet: +$("#a-cper").value, rotation_angles: $("#a-angles").value.split(/[,;\s]+/).filter((x) => x.trim() !== "").map(Number) } });
    toast("Settings saved"); renderAugment(c);
  } catch (e) { toastError(e); }
}

async function startAugRun(c, det, ev) {
  setBusy(ev.target, true);
  try {
    const base = AUG.bases[+$("#a-base").value]?.spec;
    const auto = $("#a-auto").checked, adv = $("#a-adv")?.open;
    // automatic: the plan for this PC decides; advanced values are sent only when the operator opened and set them
    await api.post(`/api/augment/${encodeURIComponent(c.product_id)}/${encodeURIComponent(c.variant_id)}/run`, { base, auto,
      force: !!ev.target.dataset.force, experimental: !!ev.target.dataset.experimental, budget_min: +$("#a-budget").value || null,
      epochs: auto ? null : +$("#a-epochs").value,
      ...(adv || !auto ? { batch: +$("#a-batch").value, patience: +$("#a-pat").value, imgsz: +$("#a-imgsz").value, threads: +$("#a-threads").value } : {}) });
    toast("Augment & Train started"); setTimeout(() => renderAugment(c), 1500); loadJobs();
  } catch (e) { toastError(e); setBusy(ev.target, false); }
}


// ==================================================================== augmentation preview (read-only)
// Always the CURRENT dataset version of the SELECTED product variant and the latest run of exactly that version
// (server: /api/augment/<pid>/<vid>/preview). Every answer is checked against PV.seq: a product switch while loading
// drops the old answer, so another product's (or an older) set is never shown silently.
let PV = { set: null, page: 1, status: "", cls: "", source: "", kind: "", seq: 0, c: null, older: false, runKey: "" };
let LAST_RUN_KEY = "";
const pvKey = (c) => `${c?.product_id}|${c?.variant_id}`;
const enc = encodeURIComponent;

async function openPreview(c) {
  const seq = ++PV.seq;
  PV = { set: null, page: 1, status: "", cls: "", source: "", kind: "", seq, c, older: false, runKey: "" };
  $("#aug-preview-card").hidden = false;
  $("#aug-preview-close").onclick = () => { $("#aug-preview-card").hidden = true; PV.seq++; };
  mount("#aug-preview", loadingBox("Loading this product's latest augmentation…").__raw);
  let t;
  try { t = await api.get(`/api/augment/${enc(c.product_id)}/${enc(c.variant_id)}/preview`); }
  catch (e) { if (seq === PV.seq) mount("#aug-preview", errorBox(e).__raw); return; }
  if (seq !== PV.seq || pvKey(getContext()) !== pvKey(c)) return;              // another product meanwhile
  PV.set = t.set?.id || null;
  PV.runKey = `${t.run?.id}|${t.run?.status}|${PV.set}`;
  const prod = document.querySelector("#ctx-product option:checked")?.textContent || c.product_id;
  const vari = document.querySelector("#ctx-variant option:checked")?.textContent || c.variant_id;
  const runTxt = t.run ? `run <code>${esc(t.run.id)}</code> · ${esc(fmtTime(t.run.created_at))} · ${badge(t.run.status === "done" ? "ok" : t.run.status === "failed" ? "error" : "running", t.run.status).__raw}`
    + (t.run.augment?.status ? ` · augmentation ${esc(t.run.augment.status)}${t.run.augment.generated != null ? ` (${t.run.augment.generated} generated of ${t.run.augment.requested} requested)` : ""}` : "")
    : "no Augment &amp; Train run for this dataset version";
  mount("#aug-preview", html`<div class="small" id="pv-head"><b>${prod}</b> — ${vari} · dataset ${t.dataset_version != null ? dsv(t.dataset_version, true) : "none"} · ${raw(runTxt)}${raw(PV.set ? ` · set <code>${esc(PV.set)}</code>` : "")}</div>
    <div class="row mt-s">
      ${raw(t.older_sets.length ? `<label class="field"><span>Older sets (other dataset versions / runs)</span><select id="pv-older"><option value="">— current dataset only —</option>${t.older_sets.map((x) => `<option value="${esc(x.id)}">${esc(dsv(x.dataset_version, true))} · ${esc(x.id)} · ${x.generated} generated · ${esc(fmtTime(x.created_at))}</option>`).join("")}</select></label>` : "")}
      <button class="btn btn-sm" id="pv-sample" style="align-self:flex-end">Try the current settings (not saved)…</button></div>
    <div id="pv-body" class="mt-s"></div>`);
  $("#pv-sample").onclick = () => loadSample();
  if ($("#pv-older")) $("#pv-older").onchange = (e) => { PV = { ...PV, set: e.target.value || t.set?.id || null, older: !!e.target.value, page: 1, status: "", cls: "", source: "", kind: "" }; PV.set ? loadPreview() : emptyPreview(t); };
  if (!PV.set) return emptyPreview(t);
  loadPreview();
}

function emptyPreview(t) {
  mount("#pv-body", emptyBox(t.run && t.run.status === "running" ? "Augmentation is being generated" : "No augmentation for the current dataset",
    `${t.reason || ""}${t.run && t.run.status === "running" ? " — this view refreshes when the run has saved its set." : " Older sets are listed above and are only shown when you choose one."}`).__raw);
}

async function loadPreview() {
  if (!PV.set) return;
  const seq = PV.seq, sid = PV.set;
  const q = new URLSearchParams({ page: PV.page, per_page: 24, ...(PV.status ? { status: PV.status } : {}), ...(PV.cls ? { class: PV.cls } : {}), ...(PV.source ? { source: PV.source } : {}), ...(PV.kind ? { kind: PV.kind } : {}) });
  let d;
  try { d = await api.get(`/api/augment/sets/${enc(sid)}/items?${q}`); } catch (e) { if (seq === PV.seq) mount("#pv-body", errorBox(e).__raw); return; }
  if (seq !== PV.seq || sid !== PV.set) return;
  const s = d.set, v = d.summary;
  if (`${s.product_id}|${s.variant_id}` !== pvKey(PV.c)) { mount("#pv-body", alertBox("err", "This set belongs to another product - not shown.").__raw); return; }
  const rej = s.rejected ? Object.values(s.rejected.full || {}).reduce((a, b) => a + b, 0) + Object.values(s.rejected.crop || {}).reduce((a, b) => a + b, 0) : null;
  mount("#pv-body", html`${raw(PV.older ? alertBox("warn", `Showing an OLDER set (dataset ${esc(dsv(s.dataset_version, true))}), not the current dataset version.`).__raw : "")}
    <div class="small"><b>${s.train_originals}</b> training originals (dataset ${dsv(s.dataset_version, true)})${s.train_packets != null ? ` · ${s.train_packets} annotated training packets` : ""} · requested <b>${s.requested}</b>${s.requested_crops != null ? ` (${s.requested_full} full-frame + ${s.requested_crops} packet crops)` : ""} · generated <b>${s.generated}</b>${s.generated_crops != null ? ` (${s.generated_full} full-frame + ${s.generated_crops} packet crops)` : ""} ·
      ${s.duplicates_dropped == null ? "duplicates: not recorded" : `${s.duplicates_dropped} duplicates dropped`}${rej != null ? ` · ${rej} rejected attempts (never saved)` : ""} ·
      ${badge("ok", `${v.valid} valid`)} ${badge("warning", `${v.warning} warning`)} ${badge("error", `${v.invalid} invalid`)} <span class="muted">(invalid pairs are never used for training)</span></div>
    <div class="row filters mt-s">
      <label class="field"><span>Type</span><select id="pv-kind"><option value="">all</option><option value="full" ${PV.kind === "full" ? "selected" : ""}>full frame</option><option value="crop" ${PV.kind === "crop" ? "selected" : ""}>packet crop</option></select></label>
      <label class="field"><span>Status</span><select id="pv-status"><option value="">all</option>${raw(["valid", "warning", "invalid"].map((x) => `<option ${x === PV.status ? "selected" : ""}>${x}</option>`).join(""))}</select></label>
      <label class="field"><span>Class</span><select id="pv-cls"><option value="">all</option>${raw(d.classes.map((x) => `<option ${x === PV.cls ? "selected" : ""}>${esc(x)}</option>`).join(""))}</select></label>
      <label class="field"><span>Source image</span><select id="pv-src"><option value="">all (${d.sources.length})</option>${raw(d.sources.slice(0, 2000).map((x) => `<option ${x === PV.source ? "selected" : ""}>${esc(x)}</option>`).join(""))}</select></label>
      <button class="btn btn-sm" id="pv-recheck" style="align-self:flex-end">Re-check files</button>
      <span class="small muted" style="align-self:flex-end">${d.total} match · page ${d.page} of ${d.pages}</span></div>
    <div class="pv-grid mt-s" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px">${raw(d.items.map((it) => `<figure class="pv-item" data-file="${esc(it.file)}" style="margin:0;cursor:pointer" title="${esc(it.reasons.join("; ") || "valid")}">
        <img src="/api/augment/sets/${enc(sid)}/image/${enc(it.file)}?w=360" loading="lazy" alt="${esc(it.file)}" style="width:100%;border-radius:6px">
        <figcaption class="small">${badge(it.status === "valid" ? "ok" : it.status === "warning" ? "warning" : "error", it.status).__raw} ${it.kind === "crop" ? `crop of <code>${esc(it.packet || "?")}</code>` : "full frame"}${it.angle != null ? ` · ${it.angle > 0 ? "+" : ""}${esc(it.angle)}°` : ""}${it.reasons.length ? `<div class="muted">${esc(it.reasons[0])}</div>` : ""}</figcaption></figure>`).join("") || '<div class="small muted">No output matches.</div>')}</div>
    <div class="row mt-s"><button class="btn btn-sm" id="pv-prev" ${raw(d.page > 1 ? "" : "disabled")}>Previous</button><button class="btn btn-sm" id="pv-next" ${raw(d.page < d.pages ? "" : "disabled")}>Next</button></div>`);
  $("#pv-kind").onchange = (e) => { PV.kind = e.target.value; PV.page = 1; loadPreview(); };
  $("#pv-status").onchange = (e) => { PV.status = e.target.value; PV.page = 1; loadPreview(); };
  $("#pv-cls").onchange = (e) => { PV.cls = e.target.value; PV.page = 1; loadPreview(); };
  $("#pv-src").onchange = (e) => { PV.source = e.target.value; PV.page = 1; loadPreview(); };
  $("#pv-prev").onclick = () => { PV.page -= 1; loadPreview(); };
  $("#pv-next").onclick = () => { PV.page += 1; loadPreview(); };
  $("#pv-recheck").onclick = async (ev) => { setBusy(ev.target, true); try { await api.post(`/api/augment/sets/${enc(sid)}/recheck`, {}); toast("Re-checked"); loadPreview(); } catch (e2) { toastError(e2); setBusy(ev.target, false); } };
  document.querySelectorAll("#pv-body .pv-item").forEach((f) => { f.onclick = () => inspectVariant(f.dataset.file); });
}

async function inspectVariant(file) {
  let it;
  const sid = PV.set;
  try { it = await api.get(`/api/augment/sets/${enc(sid)}/items/${enc(file)}`); } catch (e) { toastError(e); return; }
  const src = `/api/augment/sets/${enc(sid)}/image/${enc(file)}`;
  const st = it.validation || { status: "invalid", reasons: ["not validated"] };
  const pb = it.parent_box;
  modal({ title: `${it.kind === "crop" ? "Packet crop" : "Full-frame variant"} ${file}`, size: "wide", body: raw(`<div class="grid grid-2">
      <figure style="margin:0"><figcaption class="small"><b>Original</b> ${esc(it.lineage.source_name || it.lineage.source_image_id)} — annotation of dataset ${dsv(it.lineage.dataset_version, true)}${pb ? ` · <span style="color:#e67e00">cropped packet: ${esc(pb.class_name)} (box ${pb.index + 1})</span>` : ""} · <a href="${src}?which=source" target="_blank" rel="noopener">full resolution</a></figcaption><img src="${src}?which=source&w=900" style="width:100%"></figure>
      <figure style="margin:0"><figcaption class="small"><b>Augmented</b> — boxes from <code>${esc(it.label_file)}</code> (the file training uses) · <a href="${src}" target="_blank" rel="noopener">full resolution</a></figcaption><img src="${src}?w=900" style="width:100%"></figure></div>
    <div class="mt-s">${alertBox(st.status === "valid" ? "ok" : st.status === "warning" ? "warn" : "err", raw(`<b>${esc(st.status.toUpperCase())}</b>${st.reasons.length ? ": " + st.reasons.map(esc).join("; ") : ""}`)).__raw}</div>
    <div class="table-wrap"><table class="tbl mt-s"><thead><tr><th>Class id</th><th>Class</th><th>Box (pixels x1, y1, x2, y2)</th><th>Normalised (cx, cy, w, h)</th></tr></thead><tbody>${it.boxes.map((b) => `<tr><td class="num">${b.class_id}</td><td><code>${esc(b.class_name ?? "?")}</code></td><td class="small">${b.pixels.join(", ")}</td><td class="small">${b.normalized.join(", ")}</td></tr>`).join("") || '<tr><td colspan="4" class="muted small">no box (negative image)</td></tr>'}</tbody></table></div>
    <dl class="kv mt-s small"><dt>Transformation</dt><dd>${esc(Object.entries(it.ops).map(([k, x]) => `${k} ${Array.isArray(x) ? x.join("/") : x}`).join(" · "))}</dd>
      <dt>Seed</dt><dd>${esc(JSON.stringify(it.seed))}</dd><dt>Output</dt><dd><code>${esc(it.path)}</code> · ${it.width}×${it.height} · sha1 <code>${esc(it.sha1.slice(0, 12))}</code></dd>
      <dt>Lineage</dt><dd>source <code>${esc(it.lineage.source_image_id)}</code> (sha1 ${esc(it.lineage.source_sha1.slice(0, 12))}) · ${esc(it.lineage.product_id)}/${esc(it.lineage.variant_id)} · dataset ${dsv(it.lineage.dataset_version, true)} · ${esc(it.lineage.split)} split${pb ? ` · parent box ${esc(pb.pixels.join(", "))}` : ""}</dd></dl>`) });
}

async function loadSample() {
  const seq = PV.seq;
  mount("#pv-body", loadingBox("Trying the current settings (not saved)…").__raw);
  let d;
  try { d = await api.get(`/api/augment/${encodeURIComponent(PV.c.product_id)}/${encodeURIComponent(PV.c.variant_id)}/sample?n=4&k=3`); } catch (e) { mount("#pv-body", errorBox(e).__raw); return; }
  if (seq !== PV.seq) return;
  mount("#pv-body", html`${alertBox("warn", "SETTINGS TRY-OUT — generated now and NOT saved; these are not the augmentation outputs of any run.")}<div class="small muted">${d.note} · preset ${esc(d.settings.preset)} · target ${d.settings.target_variants} per run, max ×${d.settings.multiplier} per image</div>
    ${raw(d.sources.map((s) => `<div class="mt-s"><div class="small"><b>${esc(s.source_name || s.source_image_id)}</b> · ${s.boxes} box(es)</div>
      <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:8px">
        <figure style="margin:0"><img src="${s.original}" style="width:100%"><figcaption class="small">original</figcaption></figure>
        ${s.variants.map((v) => `<figure style="margin:0"><img src="${v.image}" style="width:100%"><figcaption class="small">${badge(v.status === "valid" ? "ok" : "warning", v.status).__raw} ${esc(v.reasons.join("; "))}</figcaption></figure>`).join("")}</div></div>`).join("") || '<div class="small muted">No annotated training images in the current split.</div>')}`);
}

async function loadJobs() {
  const c = getContext(), want = `${c.product_id}|${c.variant_id}`;
  let all;
  try { all = await api.get("/api/training/jobs"); } catch (e) { mount("#jobs", errorBox(e).__raw); return; }
  if (want !== `${getContext().product_id}|${getContext().variant_id}`) return;      // a newer product was selected
  JOBS = all.filter((j) => `${j.dataset_scope?.product_id}|${j.dataset_scope?.variant_id}` === want);
  mount("#jobs", table([
    { label: "Job", render: (j) => j.name }, { label: "Status", render: (j) => badge(j.status) },
    { label: "Dataset", render: (j) => `${dsv(j.dataset_version)}` },
    { label: "Progress", render: (j) => `${j.progress.epoch || 0}/${j.params.epochs} ${j.progress.phase ? "(" + j.progress.phase + ")" : ""}` },
    { label: "Started", render: (j) => fmtTime(j.created_at) }, { label: "Result", render: (j) => j.result_model_id || j.error || "—" },
  ], JOBS, { onRow: () => {}, rowClass: (j) => (j.id === SEL ? "selected" : ""), empty: "No training jobs yet." }).__raw);
  bindRows($("#jobs"), JOBS, (j) => showJob(j.id));
}

async function showJob(id) {
  SEL = id; setHash({ job: id });
  clearTimeout(timer);
  let j, metrics = [];
  try { [j, metrics] = await Promise.all([api.get(`/api/training/jobs/${id}`), api.get(`/api/training/jobs/${id}/metrics`)]); }
  catch (e) { mount("#job", errorBox(e).__raw); return; }
  const p = j.progress || {}, m = p.metrics || {};
  const running = ["queued", "running"].includes(j.status);
  const mtxt = Object.entries(m).filter(([k]) => k.startsWith("metrics/")).map(([k, v]) => `${k.split("/")[1]} ${v}`).join(" · ");
  const prevLog = $("#job-log");
  if (prevLog) logFollow = prevLog.scrollTop + prevLog.clientHeight >= prevLog.scrollHeight - 8;
  mount("#job", html`<div class="card-h"><h2>${j.name} ${badge(j.status)}</h2>
      ${running ? raw(`<button class="btn btn-sm btn-danger" id="cancel">${icon("stop").__raw} Cancel</button>`) : ""}
      ${j.status === "interrupted" ? raw(`<button class="btn btn-sm btn-primary" id="resume">${icon("play").__raw} Resume from last checkpoint</button>`) : ""}
      ${j.result_model_id ? raw(`<a class="btn btn-sm btn-primary" href="/evaluation#model=${esc(j.result_model_id)}&scope=dataset_version&version=${j.dataset_version}">${icon("chart").__raw} Evaluate candidate</a><a class="btn btn-sm" href="/models#${esc(j.result_model_id)}">Registry</a>`) : ""}</div>
    <div class="card-b stack">
      <div>${progressBar(p.epoch || 0, j.params.epochs, running && !p.epoch)}</div>
      <dl class="kv"><dt>Progress</dt><dd>epoch ${p.epoch || 0} / ${j.params.epochs} · phase ${p.phase || "—"} · ${p.elapsed_s ?? 0} s elapsed${p.epoch_s ? ` · ${Math.round(p.epoch_s)} s per epoch` : ""}${running && p.eta_s != null ? ` · about ${Math.round(p.eta_s / 60)} min left at most (early stopping after ${p.patience ?? j.params.patience} epochs without improvement can end it sooner)` : ""}${p.best_epoch ? ` · best epoch so far ${p.best_epoch}` : ""}</dd>
        <dt>Device used</dt><dd>${j.actual ? `${esc(j.actual.device)} · ${j.actual.torch_threads} threads · PyTorch ${esc(j.actual.torch)} · ${j.actual.train_images} training images` : (running ? "starting…" : "not recorded (job from before this was measured)")}</dd>
        <dt>Validation</dt><dd>${mtxt || "no validation metrics yet"}</dd>
        <dt>Dataset</dt><dd>${dsv(j.dataset_version)} · ${j.exported?.train ?? "?"} train / ${j.exported?.val ?? "?"} val images</dd>
        <dt>Start weights</dt><dd>${j.base.model_id || j.base.weights}</dd>
        ${j.architecture ? raw(`<dt>Detector model</dt><dd>${esc(archName(j.architecture))}</dd>`) : ""}
        <dt>Settings</dt><dd>imgsz ${j.params.imgsz} · batch ${j.params.batch} · patience ${j.params.patience} · ${j.params.threads} CPU threads</dd>
        <dt>Output</dt><dd><code>${j.output_dir}</code></dd>
        <dt>Started</dt><dd>${fmtTime(j.started_at || j.created_at)} by ${j.created_by}${j.finished_at ? raw(` · finished ${esc(fmtTime(j.finished_at))}`) : ""}</dd>
        ${j.error ? raw(`<dt>Error</dt><dd class="cell-bad">${esc(j.error)}</dd>`) : ""}
        ${j.result_model ? raw(`<dt>Candidate</dt><dd><b>${esc(j.result_model.name)} v${j.result_model.version}</b> · ${badge(j.result_model.status).__raw} — not deployed; evaluate it, then approve or reject</dd>`) : ""}</dl>
      ${metrics.length ? raw(`<div class="grid grid-2">${chart(metrics, ["train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss"], "Loss per epoch")}${chart(metrics, ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"], "Validation metrics per epoch")}</div>`) : ""}
      <div><div class="section-title">Training log</div><pre class="log" id="job-log">${j.log || "(no output yet)"}</pre></div></div>`);
  const log = $("#job-log");
  if (logFollow) log.scrollTop = log.scrollHeight;
  $("#cancel")?.addEventListener("click", async (ev) => {
    if (!(await confirmDialog({ title: "Cancel training", message: "Stop this training job? It stops between batches; no model is registered.", confirmText: "Cancel job", danger: true }))) return;
    setBusy(ev.target, true);
    try { const t = await api.post(`/api/training/jobs/${id}/cancel`); await waitTask(t); toast("Training cancelled — no model registered"); }
    catch (e) { toastError(e); }
    loadJobs(); showJob(id);
  });
  $("#resume")?.addEventListener("click", async (ev) => {
    setBusy(ev.target, true);
    try { await api.post(`/api/training/jobs/${id}/resume`); toast("Resumed from the last checkpoint"); } catch (e) { toastError(e); }
    loadJobs(); showJob(id);
  });
  if (running) timer = setTimeout(() => { loadJobs(); showJob(id); }, 2500);
  else loadJobs();
}

/** Small dependency-free SVG line chart of real per-epoch values from results.csv. */
function chart(rows, keys, title) {
  const W = 420, H = 170, P = 30;
  const series = keys.filter((k) => rows.some((r) => typeof r[k] === "number"));
  if (!series.length) return "";
  const vals = series.flatMap((k) => rows.map((r) => r[k]).filter((v) => typeof v === "number"));
  const lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1;
  const x = (i) => P + (i * (W - P - 10)) / Math.max(1, rows.length - 1), y = (v) => H - P + 8 - ((v - lo) / span) * (H - P - 10);
  const colors = ["#2563eb", "#dc2626", "#16a34a", "#d97706"];
  const lines = series.map((k, si) => `<polyline fill="none" stroke="${colors[si]}" stroke-width="2" points="${rows.map((r, i) => typeof r[k] === "number" ? `${x(i).toFixed(1)},${y(r[k]).toFixed(1)}` : "").filter(Boolean).join(" ")}"/>`).join("");
  return `<div class="card"><div class="card-b"><div class="section-title">${esc(title)}</div>
    <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(title)}"><line x1="${P}" y1="${H - P + 8}" x2="${W - 10}" y2="${H - P + 8}" stroke="#cbd5e1"/>
    <text x="2" y="14" font-size="10" fill="#64748b">${hi.toFixed(3)}</text><text x="2" y="${H - P + 8}" font-size="10" fill="#64748b">${lo.toFixed(3)}</text>
    <text x="${W - 60}" y="${H - 4}" font-size="10" fill="#64748b">epoch ${rows.length}</text>${lines}</svg>
    <div class="legend">${series.map((k, si) => `<span><i style="background:${colors[si]}"></i>${esc(k)}</span>`).join("")}</div></div></div>`;
}

init();
