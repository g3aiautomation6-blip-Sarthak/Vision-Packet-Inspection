// Identity verification of look-alike packets (Products & Recipes -> a product variant).
// YOLO stays the detector; a product-specific classifier can verify the identity of selected packets.
// Every state shown here comes from /api/verification/... - the page never assumes a classifier is active.
import { dsv } from "./app.js";
import { api, waitTask } from "./api.js";
import { alertBox, badge, esc, fmtTime, html, icon, loadingBox, modal, mount, raw, reasonDialog, setBusy, table, toast, toastError, notes } from "./ui.js";

let PV = null;
const IMGSZ = [160, 224, 288];             // classifier input sizes offered (the API accepts 64-448)
const pct = (x) => (x === null || x === undefined ? "—" : `${(100 * x).toFixed(1)} %`);
const VERDICT = { improved: ["ok", "Improved — fewer identity errors, no packet worse"], "no change": ["warn", "No improvement"],
  regression: ["err", "Regression — a packet got worse"] };

export async function loadVerification(host, prod, v) {
  const url = `/api/verification/${encodeURIComponent(prod.id)}/${encodeURIComponent(v.id)}`;
  mount(host, loadingBox("Loading identity verification…").__raw);
  let s;
  try { s = await api.get(url); } catch (e) { mount(host, alertBox("err", e.message).__raw); return; }
  PV = { prod, v, url, s, host };
  const code = (c) => (s.classes.find((x) => x.class_name === c) || {}).code || c;
  const on = s.mode !== "YOLO only";
  const act = s.active;
  const lastDs = s.crop_datasets[s.crop_datasets.length - 1];
  const group = act ? act.groups[0].classes : lastDs ? lastDs.classes : [];
  mount(host, html`<div class="card-h"><h2>Identity verification</h2>
      <span class="badge ${on ? "b-ok" : "b-info"}">${on ? `YOLO + MobileNet verification (v${act.version})` : "YOLO only"}</span>
      ${on ? raw(`<button class="btn btn-sm" id="vf-disable">Disable…</button>`) : ""}</div>
    <div class="card-b stack">
      ${s.error ? alertBox("err", raw(`<b>Blocked:</b> ${esc(s.error)}`)) : ""}
      <label class="check small" title="When the deployed detector is not the one this verification was calibrated for: required = deployment / inspection is blocked until it is re-calibrated; not required = inspection runs detector-only (YOLO) meanwhile, with a warning"><input type="checkbox" id="vf-required" ${s.required ? "checked" : ""}> Required for inspection (block a detector it was not calibrated for, instead of running detector-only)</label>
      <p class="small muted">YOLO finds the packets. For packets that look alike, a classifier trained only on this product can check
        which packet it is. It never adds or removes a packet; when it cannot decide, the result is UNCERTAIN (never a silent PASS).</p>
      ${on ? raw(`<div class="small">Verifying: <b>${act.groups.map((g) => g.classes.map(code).join(" / ")).join("; ")}</b> · classifier ${esc((s.classifiers.find((c) => c.id === act.classifier_id) || {}).name || act.classifier_id)} · when unsure: ${act.uncertain_policy === "uncertain" ? "result UNCERTAIN" : "keep YOLO's packet"}</div>`) : ""}
      <div><div class="section-title">1 · Look-alike packets to verify</div>
        <div class="row" id="vf-classes">${raw(s.classes.map((c) => `<label class="check"><input type="checkbox" value="${esc(c.class_name)}" ${group.includes(c.class_name) ? "checked" : ""}> ${esc(c.code)} <span class="muted">${esc(c.name || "")}</span></label>`).join(" "))}</div>
        <button class="btn btn-sm mt-s" id="vf-build">${icon("plus")} Build classifier dataset</button></div>
      <div><div class="section-title">2 · Classifier dataset</div><div id="vf-ds">${raw(dsHtml(lastDs, code))}</div></div>
      <div><div class="section-title">3 · Train a classifier</div>
        <div class="row"><button class="btn btn-sm btn-primary" id="vf-train" ${lastDs ? "" : "disabled"}>${icon("play")} Train classifier</button>
          <span class="small muted">runs in the background on CPU; the result is a candidate, never active by itself</span></div>
        <details class="mt-s"><summary class="small">Advanced training settings</summary><div class="form-grid mt-s" style="grid-template-columns:repeat(5,minmax(0,1fr))">
          <label class="field"><span>Network</span><select id="vf-arch"><option value="mnv3l">MobileNetV3-Large</option><option value="mnv3s">MobileNetV3-Small (faster)</option></select></label>
          <label class="field"><span>Epochs (max)</span><input id="vf-epochs" type="number" min="1" max="300" value="${s.defaults.epochs}"></label>
          <label class="field"><span>Batch</span><input id="vf-batch" type="number" min="1" max="256" value="${s.defaults.batch}"></label>
          <label class="field"><span>Input size</span><select id="vf-imgsz">${raw(IMGSZ.map((n) => `<option value="${n}" ${n === s.defaults.imgsz ? "selected" : ""}>${n} px</option>`).join(""))}</select></label>
          <label class="field"><span>Augmentation</span><select id="vf-aug"><option value="basic">basic</option><option value="video" ${s.defaults.augment === "video" ? "selected" : ""}>video (rotation, webcam quality)</option></select></label>
        </div></details>
        ${s.jobs.length ? table([{ label: "Training", render: (j) => j.name }, { label: "Started", render: (j) => fmtTime(j.created_at) },
          { label: "Status", render: (j) => badge(j.status) },
          { label: "Progress", render: (j) => (j.progress && j.progress.epoch ? `epoch ${j.progress.epoch}/${j.progress.epochs}${j.progress.metrics && j.progress.metrics.val_acc != null ? ` · validation accuracy ${pct(j.progress.metrics.val_acc)}` : ""}` : j.error ? raw(`<span class="cell-bad">${esc(j.error)}</span>`) : "—") }],
        s.jobs.slice(-5).reverse()) : ""}</div>
      <div><div class="section-title">4 · Classifiers of this product</div>
        ${table([{ label: "Classifier", render: (c) => raw(`<b>${esc(c.name)}</b><div class="small muted">${esc(fmtTime(c.created_at))} · packets ${c.classes.map((x) => esc(code(x))).join(" / ")}</div>`) },
          { label: "Status", render: (c) => badge(c.status === "approved" ? "approved" : c.status === "rejected" ? "rejected" : "candidate", c.status) },
          { label: "Validation accuracy", num: true, render: (c) => pct(c.val.acc) },
          { label: "Details", render: (c) => raw(clfDetails(c, code)) },
          { label: "", render: (c) => (c.status === "rejected" ? "" : raw(`<button class="btn btn-sm" data-cal="${esc(c.id)}">Calibrate &amp; compare…</button>`)) }],
        s.classifiers, { empty: "No classifier trained for this product yet." })}</div>
      <div><div class="section-title">5 · Results: YOLO only vs YOLO + classifier</div>
        ${table([{ label: "Compared", render: (r) => fmtTime(r.finished_at) }, { label: "Data", render: (r) => (r.splits || []).join("+") === "test" ? "independent test set" : (r.splits || []).join("+") },
          { label: "Result", render: (r) => { const [k, t] = VERDICT[r.verdict] || ["info", r.verdict]; return raw(`<span class="badge ${k === "ok" ? "b-ok" : k === "warn" ? "b-warn" : "b-err"}">${esc(t)}</span>`); } },
          { label: "", render: (r) => raw(`<button class="btn btn-sm" data-cmp="${esc(r.id)}">Open</button>`) }],
        s.comparisons, { empty: "No comparison yet — calibrate & compare a classifier." })}
        <div id="vf-cmp"></div></div>
      <details><summary class="small">Configuration versions</summary>${table([{ label: "Version", render: (x) => `v${x.version}${x.version === s.active_version ? " (active)" : ""}` },
        { label: "Verification", render: (x) => (x.enabled ? "on" : "off") }, { label: "When", render: (x) => fmtTime(x.created_at) },
        { label: "By", render: (x) => x.created_by }, { label: "Reason", render: (x) => x.reason },
        { label: "", render: (x) => (x.version !== s.active_version && x.enabled ? raw(`<button class="btn btn-sm" data-rb="${x.version}">Re-activate…</button>`) : "") }],
      [...s.versions].reverse(), { empty: "Never configured — this product uses YOLO only." })}</details>
    </div>`);
  const sel = () => [...host.querySelectorAll("#vf-classes input:checked")].map((x) => x.value);
  host.querySelector("#vf-build").onclick = (ev) => run(ev.target, async () => {
    const t = await api.post(`${url}/crop-datasets`, { classes: sel() });
    await waitTask(t);
    toast("Classifier dataset built");
  });
  const tr = host.querySelector("#vf-train");
  if (tr) tr.onclick = () => trainDialog(lastDs);
  host.querySelectorAll("[data-cal]").forEach((b) => (b.onclick = () => calibrateDialog(b.dataset.cal, lastDs)));
  host.querySelectorAll("[data-cmp]").forEach((b) => (b.onclick = () => openComparison(b.dataset.cmp)));
  host.querySelectorAll("[data-rb]").forEach((b) => (b.onclick = async () => {
    const r = await reasonDialog({ title: `Re-activate configuration v${b.dataset.rb}`, message: "The configuration is checked again against today's classifier and product records.", confirmText: "Re-activate" });
    if (r) run(b, () => api.post(`${url}/rollback`, { version: +b.dataset.rb, reason: r.reason }));
  }));
  const reqBox = host.querySelector("#vf-required");
  reqBox.onchange = async () => {
    const want = reqBox.checked;
    const r = await reasonDialog({ title: want ? "Make identity verification required" : "Allow detector-only inspection",
      message: want ? "A detector this verification was not calibrated for can then not be deployed or used for inspection until the verification is re-calibrated."
        : "With a detector this verification was not calibrated for, inspection then runs detector-only (YOLO) with a warning, until it is re-calibrated.",
      confirmText: "Save" });
    if (!r) { reqBox.checked = !want; return; }
    run(reqBox, () => api.post(`${url}/required`, { required: want, reason: r.reason }));
  };
  const dis = host.querySelector("#vf-disable");
  if (dis) dis.onclick = async () => {
    const r = await reasonDialog({ title: "Disable identity verification", message: "Inspection of this product goes back to YOLO only.", confirmText: "Disable", danger: true });
    if (r) run(dis, () => api.post(`${url}/disable`, { reason: r.reason }));
  };
  if (s.jobs.some((j) => j.status === "running" || j.status === "queued")) setTimeout(() => { if (PV && PV.host === host && document.body.contains(host)) loadVerification(host, prod, v); }, 5000);
}

function clfDetails(c, code) {
  const cls = (c.class_map || []).map((x) => x.class_name);
  const per = (c.val && c.val.per_class) || {};
  const cm = (c.val && c.val.confusion) || [];
  return `<details><summary class="small">training · classes · validation</summary><div class="small stack mt-s">
    <div>Dataset ${esc(dsv(c.dataset_version))} · ${c.train_crops ?? "?"} training / ${c.val_crops ?? "?"} validation crops · input ${esc(c.preprocessing?.imgsz ?? "?")} px, margin ${Math.round(100 * (c.preprocessing?.crop_pad ?? 0))} % · best epoch ${c.best_epoch ?? "?"} of ${c.epochs_trained ?? "?"}${c.train_seconds ? ` · ${c.train_seconds} s on CPU` : ""} · ${c.loadable ? "model file loads ✓" : `<span class="cell-bad">model file does not load: ${esc(c.load_error || "")}</span>`}</div>
    <div>Class mapping (classifier output → packet): ${cls.map((x, i) => `${i} → <b>${esc(code(x))}</b>`).join(", ")}</div>
    <table class="tbl"><thead><tr><th>Packet</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">Crops</th></tr></thead><tbody>
      ${cls.map((x) => `<tr><td>${esc(code(x))}</td><td class="num">${pct(per[x]?.precision)}</td><td class="num">${pct(per[x]?.recall)}</td><td class="num">${per[x]?.n ?? "—"}</td></tr>`).join("")}</tbody></table>
    ${cm.length ? `<table class="tbl"><thead><tr><th>true → predicted</th>${cls.map((x) => `<th class="num">${esc(code(x))}</th>`).join("")}</tr></thead><tbody>
      ${cm.map((row, i) => `<tr><td>${esc(code(cls[i]))}</td>${row.map((v) => `<td class="num">${v}</td>`).join("")}</tr>`).join("")}</tbody></table>` : ""}
    <div class="muted">Validation crops only — the test crops are used in the comparison.</div></div></details>`;
}

function dsHtml(ds, code) {
  if (!ds) return '<div class="small muted">No classifier dataset yet: select the look-alike packets and build it from the product\'s annotated dataset.</div>';
  const sp = ["train", "val", "test"];
  const ind = ds.independence;
  return `<div class="small">From dataset ${dsv(ds.source.dataset_version)} · built ${esc(fmtTime(ds.created_at))} · crop margin ${Math.round(ds.crop.pad * 100)} % around each box</div>
    <table class="tbl mt-s"><thead><tr><th>Packet</th>${sp.map((s) => `<th class="num">${s === "val" ? "validation" : s}</th>`).join("")}</tr></thead><tbody>
    ${ds.classes.map((c) => `<tr><td><b>${esc(code(c))}</b></td>${sp.map((s) => `<td class="num">${ds.counts[s][c]}</td>`).join("")}</tr>`).join("")}</tbody></table>
    ${ds.excluded ? `<div class="small mt-s">${ds.excluded} box(es) excluded (too small, blank or outside the image) — listed in the review.</div>` : ""}
    ${ind.verified ? `<div class="small mt-s">${icon("check").__raw} ${esc(ind.note)}</div>` : notes(`<div class="small">${esc(ind.note)}. Test results may be optimistic.</div>`, "Note: independence not verified").__raw}
    <button class="btn btn-sm mt-s" data-review="${esc(ds.id)}">Review crops…</button>`;
}

async function run(btn, fn) {
  setBusy(btn, true);
  try { await fn(); } catch (e) { toastError(e); } finally { setBusy(btn, false); loadVerification(PV.host, PV.prod, PV.v); }
}

document.addEventListener("click", async (ev) => {
  const b = ev.target.closest("[data-review]");
  if (!b) return;
  const d = await api.get(`/api/verification/crop-datasets/${encodeURIComponent(b.dataset.review)}?limit=120`);
  const img = (x, ex) => `<a href="/annotation#id=${encodeURIComponent(x.image_id)}" title="open the image in Annotation to correct its label"><img loading="lazy" style="width:72px;height:72px;object-fit:contain;background:#ddd;border-radius:4px" src="/api/verification/crop-datasets/${encodeURIComponent(d.id)}/crops/${x.i}.jpg${ex ? "?excluded=1" : ""}"></a>`;
  modal({ title: "Review classifier crops", body: raw(`<p class="small muted">Crops are taken from the annotated boxes (labels are never changed here). Click a crop to open its image in Annotation and correct the box or label; then build the dataset again.</p>
    ${d.classes.map((c) => `<div class="section-title">${esc(c)}</div><div class="row" style="flex-wrap:wrap;gap:4px">${d.crops.filter((x) => x.class_name === c).slice(0, 40).map((x) => img(x)).join("")}</div>`).join("")}
    ${d.excluded.length ? `<div class="section-title mt">Excluded</div>${d.excluded.map((x) => `<div class="small">${img(x, true)} ${esc(x.class_name)} · ${esc(x.reason)}</div>`).join("")}` : ""}`), size: "wide" });
});

async function trainDialog(ds) {
  const g = (id) => document.getElementById(id).value;
  // read the settings as entered; an empty / invalid field is reported, never replaced by another value
  const num = (id, label, lo, hi) => {
    const v = Number(g(id));
    if (!Number.isInteger(v) || v < lo || v > hi) throw new Error(`${label} must be a whole number between ${lo} and ${hi} (got "${g(id)}")`);
    return v;
  };
  let params;
  try {
    params = { arch: g("vf-arch"), augment: g("vf-aug"), epochs: num("vf-epochs", "Epochs", 1, 300), batch: num("vf-batch", "Batch", 1, 256),
      imgsz: num("vf-imgsz", "Input size", 64, 448) };
  } catch (e) { toastError(e); return; }
  let pf;
  try { pf = await api.post("/api/verification/train-preflight", { crop_dataset_id: ds.id, params }); } catch (e) { toastError(e); return; }
  const { root, close } = modal({ title: "Train classifier", body: raw(`<ul class="list-checks">${pf.checks.map((c) => `<li class="${c.ok ? "lc-ok" : "lc-err"}">${icon(c.ok ? "check" : "warn").__raw}<div><b>${esc(c.check)}</b> <span class="small muted">${esc(c.message)}</span></div></li>`).join("")}</ul>
      <p class="small muted">Training uses the training and validation crops only. Test crops are kept for the comparison.</p>`),
    footer: raw(`<button class="btn" data-close>Cancel</button><button class="btn btn-primary" data-yes ${pf.ready ? "" : "disabled"}>Start training</button>`) });
  root.querySelector("[data-yes]").onclick = async (e) => {
    setBusy(e.target, true);
    try { await api.post("/api/verification/train", { crop_dataset_id: ds.id, params }); close(); toast("Training started"); loadVerification(PV.host, PV.prod, PV.v); }
    catch (err) { toastError(err); setBusy(e.target, false); }
  };
}

async function calibrateDialog(clfId, ds) {
  const s = PV.s;
  if (!ds) { toastError("build the classifier dataset first"); return; }
  const { root, close } = modal({ title: "Calibrate & compare", body: raw(`<div class="stack">
      <label class="field"><span>Detector (YOLO model of this product)</span><select data-m>${s.detection_models.map((m) => `<option value="${esc(m.id)}">${esc(m.name)} v${m.version} · ${esc(m.status)}</option>`).join("")}</select></label>
      <label class="field"><span>When the classifier cannot decide</span><select data-pol><option value="uncertain">mark the result UNCERTAIN (recommended)</option><option value="keep_detector">keep YOLO's packet</option></select></label>
      <p class="small muted">1. The thresholds are calibrated on the validation images. 2. YOLO only and YOLO + classifier are then compared on the independent test images.</p>
      <div data-out></div></div>`), footer: raw(`<button class="btn" data-close>Close</button><button class="btn btn-primary" data-yes ${s.detection_models.length ? "" : "disabled"}>Run</button>`) });
  root.querySelector("[data-yes]").onclick = async (e) => {
    setBusy(e.target, true);
    const out = root.querySelector("[data-out]");
    try {
      out.innerHTML = loadingBox("Calibrating on validation images…").__raw;
      let t = await waitTask(await api.post(`${PV.url}/calibrate`, { crop_dataset_id: ds.id, classifier_id: clfId, detection_model_id: root.querySelector("[data-m]").value }));
      const cal = t.result;
      out.innerHTML = loadingBox(`Calibrated on ${cal.samples} validation detections${cal.sufficient ? "" : " (too few — result uncertain)"}. Comparing on test images…`).__raw;
      t = await waitTask(await api.post(`${PV.url}/compare`, { calibration_id: cal.id, uncertain_policy: root.querySelector("[data-pol]").value }));
      close();
      await loadVerification(PV.host, PV.prod, PV.v);
      openComparison(t.result.id, cal.id, root.querySelector("[data-pol]").value);
    } catch (err) { out.innerHTML = alertBox("err", err.message).__raw; setBusy(e.target, false); }
  };
}

async function openComparison(eid, calId, policy) {
  const host = PV.host.querySelector("#vf-cmp");
  mount(host, loadingBox("Loading comparison…").__raw);
  let r;
  try { r = await api.get(`/api/verification/comparisons/${encodeURIComponent(eid)}`); } catch (e) { mount(host, alertBox("err", e.message).__raw); return; }
  const s = PV.s, c = r.comparison, v = r.verification, d = v.decisions, cm = v.classifier_crop_metrics;
  const code = (x) => (s.classes.find((k) => k.class_name === x) || {}).code || x;
  const [k, txt] = VERDICT[c.verdict] || ["info", c.verdict];
  const clf = s.classifiers.find((x) => x.id === v.classifier.id) || v.classifier;
  const cal = calId || (s.calibrations.filter((x) => x.classifier_id === v.classifier.id).slice(-1)[0] || {}).id;
  const testOnly = (r.scope.splits || []).join() === "test";
  const lat = (x) => (x ? `${x.median} ms (95 %: ${x.p95} ms)` : "—");
  mount(host, html`<div class="card mt-s"><div class="card-b stack">
    ${alertBox(k === "ok" ? "ok" : k === "warn" ? "warn" : "err", raw(`<b>${esc(txt)}</b> — ${esc(c.explanation)}<div class="small muted">${r.images} ${testOnly ? "independent test" : esc((r.scope.splits || []).join("+"))} images · same images and same YOLO run for both pipelines</div>`))}
    ${table([{ label: "Packet", render: (x) => raw(`<b>${esc(code(x.class))}</b>`) },
      { label: "YOLO only P / R", render: (x) => `${pct(x.yolo.precision)} / ${pct(x.yolo.recall)}` },
      { label: "With classifier P / R", render: (x) => `${pct(x.fused.precision)} / ${pct(x.fused.recall)}` },
      { label: "Balance rule", render: (x) => raw(`${badge(x.yolo_balance === "pass" ? "PASS" : x.yolo_balance === "fail" ? "FAIL" : "NOT_EVALUATED").__raw} → ${badge(x.fused_balance === "pass" ? "PASS" : x.fused_balance === "fail" ? "FAIL" : "NOT_EVALUATED").__raw}`) },
      { label: "False det. change", num: true, render: (x) => (x.fp_change > 0 ? `+${x.fp_change}` : x.fp_change) },
      { label: "Missed change", num: true, render: (x) => (x.fn_change > 0 ? `+${x.fn_change}` : x.fn_change) }], c.classes)}
    <div class="small"><b>Mix-ups</b> ${c.pair_errors.map((p) => `${esc(code(p.truth))} seen as ${esc(code(p.predicted))}: ${p.yolo} → ${p.fused}`).join(" · ")}
      · remaining mix-ups flagged UNCERTAIN: ${c.identity_errors.fused_flagged_uncertain ?? "—"}, silent: ${c.identity_errors.fused_silent ?? "—"}</div>
    <div class="small"><b>Checked by the classifier:</b> ${d.routed} of ${d.detections} detections · confirmed ${d.VERIFIED} · corrected ${d.CORRECTED} · kept YOLO (classifier disagreed) ${d.KEPT} · UNCERTAIN ${d.UNCERTAIN}</div>
    <div class="small"><b>Classifier alone on the true packet crops:</b> accuracy ${pct(cm.accuracy)} on ${cm.crops} crops (${Object.entries(cm.per_class).map(([x, m]) => `${esc(code(x))} ${pct(m.recall)}`).join(", ")}) — a crop measure, not the inspection result</div>
    <div class="small"><b>Time per image (CPU):</b> YOLO ${lat(v.latency_ms.yolo)} · verification ${lat(v.latency_ms.verification)} · total ${lat(v.latency_ms.end_to_end)}</div>
    ${v.independence && !v.independence.verified ? notes(`<div class="small">${esc(v.independence.note)}.</div>`, "Note: limitation") : ""}
    <div class="row">
      ${clf.status === "candidate" ? raw(`<button class="btn btn-sm" id="vf-approve" ${c.verdict === "improved" && testOnly ? "" : "disabled title=\"needs an improvement on the independent test set\""}>Approve classifier…</button>`) : ""}
      ${clf.status === "approved" && cal ? raw(`<button class="btn btn-sm btn-primary" id="vf-activate">Use for inspection…</button>`) : ""}
    </div></div></div>`);
  const ap = host.querySelector("#vf-approve");
  if (ap) ap.onclick = async () => {
    const x = await reasonDialog({ title: "Approve classifier", message: "Approval is recorded with your name. The classifier is used for inspection only after you activate it.", confirmText: "Approve" });
    if (x) run(ap, () => api.post(`/api/verification/classifiers/${encodeURIComponent(v.classifier.id)}/approve`, { evaluation_id: r.id, reason: x.reason }));
  };
  const at = host.querySelector("#vf-activate");
  if (at) at.onclick = async () => {
    const x = await reasonDialog({ title: "Use identity verification for inspection", message: "The platform checks the classifier, the product and the calibration again before activating.", confirmText: "Activate" });
    if (x) run(at, async () => {
      const st = await api.post(`${PV.url}/activate`, { calibration_id: cal, uncertain_policy: policy || v.uncertain_policy || "uncertain", reason: x.reason });
      toast(st.mode === "YOLO only" ? "Not activated" : `Active: ${st.mode} (v${st.active_version})`);
    });
  };
}
