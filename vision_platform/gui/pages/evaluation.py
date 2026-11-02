"""Model evaluation and the decisions that follow from it (approve model, verify recipe, accept appearance)."""
from html import escape as esc

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QProgressBar, QSplitter, QStackedWidget,
                               QTabWidget, QVBoxLayout, QWidget)

from ...services.catalog import APP_PENDING, APP_RETRAIN, APP_VERIFIED, DRAFT
from ...services.inference import draw_comparison, read_image
from ..theme import STATUS_ROLE
from ..widgets import (Banner, BasePage, Card, ImageView, ProductVariantSelector, ReasonDialog, button, checks_list,
                       confirm, error, fill_checks, fill_table, info, make_table, run_task, selected_data)

SCOPES = [("dataset_version", "Dataset version (val + test) - required for model approval"),
          ("recipe", "Recipe revision - complete product recipe (verifies the revision)"),
          ("appearance", "Packet appearance revision - existing model vs new appearance")]


class FailureDialog(QDialog):
    def __init__(self, parent, ctx, failure):
        super().__init__(parent)
        self.setWindowTitle(f"Failed scenario - {failure['name']}")
        self.resize(1100, 760)
        lay = QVBoxLayout(self)
        lab = QLabel("<br>".join(failure["issues"]) + f"<br><span style='color:#64748b'>green = ground truth, coloured "
                     f"= model prediction · ground truth {failure['gt_counts']} · predicted {failure['pred_counts']}</span>")
        lab.setWordWrap(True)
        lay.addWidget(lab)
        view = ImageView()
        lay.addWidget(view, 1)
        try:
            ds = ctx.p.datasets
            ann = ds.get_annotation(failure["image_id"])
            img = read_image(ds.image_path(failure["image_id"]))
            view.set_bgr(draw_comparison(img, ann["boxes"] if ann else [], failure["predictions"],
                                         ctx.p.cfg["acceptance"]["conf"]))
        except Exception as e:
            view.set_placeholder(f"cannot show image: {e}")
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(button("Open in annotation", lambda: (ctx.navigate.emit("annotation", {
            "image_id": failure["image_id"], "image_ids": [failure["image_id"]]}), self.accept())))
        row.addWidget(button("Close", self.accept))
        lay.addLayout(row)


class EvaluationPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Model Evaluation", "Test a model against annotated images it was not trained on, with "
                         "the configured acceptance criteria")
        top = Card("Run an evaluation")
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Model"))
        self.model = QComboBox()
        self.model.setMinimumWidth(320)
        r1.addWidget(self.model)
        r1.addWidget(QLabel("Scope"))
        self.scope = QComboBox()
        for k, t in SCOPES:
            self.scope.addItem(t, k)
        r1.addWidget(self.scope, 1)
        top.lay.addLayout(r1)
        self.scope_stack = QStackedWidget()
        # dataset version
        w0 = QWidget()
        l0 = QHBoxLayout(w0)
        l0.setContentsMargins(0, 0, 0, 0)
        l0.addWidget(QLabel("Dataset version"))
        self.version = QComboBox()
        l0.addWidget(self.version)
        l0.addStretch(1)
        self.scope_stack.addWidget(w0)
        # recipe
        w1 = QWidget()
        l1 = QHBoxLayout(w1)
        l1.setContentsMargins(0, 0, 0, 0)
        self.selector = ProductVariantSelector(ctx)
        self.selector.changed.connect(lambda *_: self._fill_revisions())
        l1.addWidget(self.selector)
        l1.addWidget(QLabel("Revision"))
        self.revision = QComboBox()
        l1.addWidget(self.revision)
        l1.addStretch(1)
        self.scope_stack.addWidget(w1)
        # appearance
        w2 = QWidget()
        l2 = QHBoxLayout(w2)
        l2.setContentsMargins(0, 0, 0, 0)
        l2.addWidget(QLabel("Packet type"))
        self.packet = QComboBox()
        self.packet.currentIndexChanged.connect(lambda *_: self._fill_appearances())
        l2.addWidget(self.packet)
        l2.addWidget(QLabel("Appearance"))
        self.app = QComboBox()
        l2.addWidget(self.app)
        l2.addStretch(1)
        self.scope_stack.addWidget(w2)
        self.scope.currentIndexChanged.connect(self.scope_stack.setCurrentIndex)
        top.add(self.scope_stack)
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("P2/P3 specialist"))
        self.spec = QComboBox()
        self.spec.setMinimumWidth(260)
        r2.addWidget(self.spec)
        self.with_videos = QCheckBox("include recorded cycles (live engine)")
        self.with_videos.setChecked(True)
        r2.addWidget(self.with_videos)
        self.run_btn = button("Run evaluation", self.run, "primary")
        self.cancel_btn = button("Cancel", self.cancel)
        self.cancel_btn.setEnabled(False)
        self.prog = QProgressBar()
        r2.addWidget(self.run_btn)
        r2.addWidget(self.cancel_btn)
        r2.addWidget(self.prog, 1)
        top.lay.addLayout(r2)
        a = ctx.p.cfg["acceptance"]
        crit = QLabel("Acceptance is judged on the FULL deployed pipeline (YOLO + P2/P3 MobileNet ONNX specialist + "
                      "fusion); detector-only figures are diagnostics. "
                      f"Detection: per class |precision % - recall %| <= "
                      f"{a.get('max_precision_recall_difference_pp', 10)} points ({a.get('detection_rule', 'precision_recall_balance_v1')}) "
                      f"(IoU ≥ {a['iou']}, conf ≥ {a['conf']}), ≥ {a['min_eval_instances_per_class']} ground-truth boxes "
                      f"per class, recipe verdict accuracy ≥ {a['min_verdict_accuracy']}, false PASS ≤ "
                      f"{a['max_false_pass']}. Held-out only: trained images, their recordings and near-duplicates are excluded. "
                      "Recipes also need held-out EVIDENCE (classes, complete / missing / duplicate cases) - "
                      "otherwise BLOCKED. (platform_config.yaml)")
        crit.setWordWrap(True)
        crit.setObjectName("muted")
        top.add(crit)
        self.root.addWidget(top)

        split = QSplitter()
        hist = Card("Evaluation history")
        self.history = make_table(["Finished", "Model", "Scope", "Result"], 2)
        self.history.itemSelectionChanged.connect(self._history_selected)
        hist.add(self.history, 1)
        split.addWidget(hist)
        res = QWidget()
        rl = QVBoxLayout(res)
        rl.setContentsMargins(0, 0, 0, 0)
        self.result_banner = Banner()
        rl.addWidget(self.result_banner)
        acts = QHBoxLayout()
        self.b_models = button("Approve / reject in Models", self.go_models)
        self.b_verify = button("Verify recipe revision with this", self.verify_recipe, "primary")
        self.b_accept = button("Accept appearance with deployed model…", self.accept_appearance, "primary")
        self.b_retrain = button("Mark appearance: needs retraining…", self.retrain_appearance, "danger")
        self.b_p2p3 = button("Save P2/P3 comparison report", self.save_p2p3)
        for b in (self.b_models, self.b_verify, self.b_accept, self.b_retrain, self.b_p2p3):
            acts.addWidget(b)
            b.hide()
        acts.addStretch(1)
        rl.addLayout(acts)
        self.tabs = QTabWidget()
        self.summary = QLabel("Run or select an evaluation.")
        self.summary.setWordWrap(True)
        self.summary.setAlignment(Qt.AlignTop)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        sw = QWidget()
        sl = QVBoxLayout(sw)
        sl.addWidget(self.summary)
        sl.addStretch(1)
        self.tabs.addTab(sw, "Summary")
        self.per_class = make_table(["Class", "GT boxes", "Pipeline P", "Pipeline R", "Detector-only P",
                                     "Detector-only R", "TP", "FP", "FN", "Model has class"], 0)
        self.tabs.addTab(self.per_class, "Per class")
        self.p2p3 = QLabel("")
        self.p2p3.setWordWrap(True)
        self.p2p3.setAlignment(Qt.AlignTop)
        self.p2p3.setTextInteractionFlags(Qt.TextSelectableByMouse)
        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.addWidget(self.p2p3)
        pl.addStretch(1)
        self.tabs.addTab(pw, "P2/P3")
        self.videos = make_table(["Video", "Role", "Truth", "Pipeline", "Reasons", "AI frames", "ms/frame"], 4)
        self.tabs.addTab(self.videos, "Recorded cycles")
        self.evidence_t = make_table(["Evidence", "Risk", "Have", "Need", "OK"], 0)
        self.tabs.addTab(self.evidence_t, "Evidence")
        self.failures = make_table(["Image", "Split", "GT verdict", "Predicted", "Issues"], 4)
        self.failures.doubleClicked.connect(lambda _: self._open_failure())
        self.tabs.addTab(self.failures, "Failed scenarios")
        self.quality = checks_list([])
        self.tabs.addTab(self.quality, "Data quality")
        self.rules = make_table(["Rule scenario", "Expected", "Got", "OK"], 0)
        self.tabs.addTab(self.rules, "Rule checks")
        rl.addWidget(self.tabs, 1)
        split.addWidget(res)
        split.setSizes([380, 900])
        self.root.addWidget(split, 1)
        self.report = None
        self.task = None

    # ================================================================ refresh
    def refresh(self):
        p = self.ctx.p
        cur = self.model.currentData()
        dep = p.models.registry()["deployed_model_id"]
        self.model.clear()
        for m in p.models.list_models():
            self.model.addItem(f"{m['name']} v{m['version']} · {m['status']}{' · DEPLOYED' if m['id'] == dep else ''}",
                               m["id"])
        if cur:
            self.model.setCurrentIndex(max(0, self.model.findData(cur)))
        cv = self.version.currentData()
        self.version.clear()
        for v in reversed(p.datasets.list_versions()):
            self.version.addItem(f"v{v['version']} ({len(v['images'])} images, val {v['split_counts']['val']}, "
                                 f"test {v['split_counts']['test']})", v["version"])
        if cv:
            self.version.setCurrentIndex(max(0, self.version.findData(cv)))
        self.selector.reload()
        self._fill_revisions()
        cp = self.packet.currentData()
        self.packet.blockSignals(True)
        self.packet.clear()
        for pt in p.catalog.list_packet_types():
            self.packet.addItem(f"{pt['code']} {pt['name']}", pt["id"])
        self.packet.setCurrentIndex(max(0, self.packet.findData(cp)))
        self.packet.blockSignals(False)
        self._fill_appearances()
        cs = self.spec.currentData()
        self.spec.clear()
        dsp = p.specialists.deployed()
        self.spec.addItem(f"in use: {dsp['name']}" if dsp else "in use: none (YOLO-only)", "deployed")
        for x in p.specialists.list():
            if not dsp or x["id"] != dsp["id"]:
                self.spec.addItem(f"{x['name']} · {x['status']}", x["id"])
        self.spec.addItem("none - detector only (diagnostic)", None)
        if cs is not None:
            self.spec.setCurrentIndex(max(0, self.spec.findData(cs)))
        self._fill_history()
        self.run_btn.setEnabled(self.model.count() > 0 and self.task is None)

    def _fill_revisions(self):
        pid, vid = self.selector.value()
        cur = self.revision.currentData()
        self.revision.clear()
        if pid and vid:
            for r in reversed(self.ctx.p.catalog.list_revisions(pid, vid)):
                self.revision.addItem(f"r{r['revision']} · {r['status']}", r["revision"])
                if r["status"] == DRAFT:
                    self.revision.model().item(self.revision.count() - 1).setEnabled(False)
        if cur:
            self.revision.setCurrentIndex(max(0, self.revision.findData(cur)))

    def _fill_appearances(self):
        self.app.clear()
        ptid = self.packet.currentData()
        if ptid:
            for a in reversed(self.ctx.p.catalog.get_packet_type(ptid)["appearance_revisions"]):
                n = len(self.ctx.p.datasets.list_images(appearance=(ptid, a["rev"])))
                self.app.addItem(f"r{a['rev']} · {a['status']} · {n} image(s) · {a['description']}", a["rev"])

    def _fill_history(self, select_id=None):
        evs = self.ctx.p.evaluation.list_evaluations()
        rows = [[e["finished_at"].replace("T", " "), f"v{e['model_version']}", e["scope"]["label"],
                 e["acceptance"].get("status") or ("VALIDATED" if e["acceptance"]["passed"] else "FAILED")] for e in evs]
        fill_table(self.history, rows, [e["id"] for e in evs],
                   roles={3: lambda v, i: "ok" if v == "VALIDATED" else "warning" if v == "BLOCKED" else "error"})
        if select_id:
            for i, e in enumerate(evs):
                if e["id"] == select_id:
                    self.history.selectRow(i)

    def open_with(self, scope=None, model_id=None, version=None, product_id=None, variant_id=None, revision=None,
                  packet_type_id=None, rev=None, evaluation_id=None, **_):
        self.refresh()
        if evaluation_id:
            self._fill_history(evaluation_id)
            return
        if model_id:
            self.model.setCurrentIndex(max(0, self.model.findData(model_id)))
        else:
            dep = self.ctx.p.models.registry()["deployed_model_id"]
            if dep and scope in ("recipe", "appearance"):
                self.model.setCurrentIndex(max(0, self.model.findData(dep)))
        if scope:
            self.scope.setCurrentIndex([k for k, _ in SCOPES].index(scope))
        if version is not None:
            self.version.setCurrentIndex(max(0, self.version.findData(version)))
        if product_id:
            self.selector.select(product_id, variant_id)
            self._fill_revisions()
            if revision is not None:
                self.revision.setCurrentIndex(max(0, self.revision.findData(revision)))
        if packet_type_id:
            self.packet.setCurrentIndex(max(0, self.packet.findData(packet_type_id)))
            if rev is not None:
                self.app.setCurrentIndex(max(0, self.app.findData(rev)))

    # ================================================================ run
    def _scope(self):
        k = self.scope.currentData()
        if k == "dataset_version":
            v = self.version.currentData()
            return {"type": k, "version": v} if v is not None else None
        if k == "recipe":
            pid, vid = self.selector.value()
            r = self.revision.currentData()
            return {"type": k, "product_id": pid, "variant_id": vid, "revision": r} if pid and vid and r else None
        ptid, rev = self.packet.currentData(), self.app.currentData()
        return {"type": k, "packet_type_id": ptid, "rev": rev} if ptid and rev else None

    def run(self):
        mid = self.model.currentData()
        sc = self._scope()
        if not mid or not sc:
            return info(self, "Incomplete", "Select a model and a complete scope.")
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.prog.setValue(0)
        self.result_banner.show_msg("Evaluating on CPU …", "info")

        def progress(i, n):
            self.prog.setMaximum(n)
            self.prog.setValue(i)

        def done(rep):
            self.task = None
            self.run_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.ctx.changed.emit("evaluations")
            self._fill_history(rep["id"])
            self.show_report(rep)

        def fail(m):
            self.task = None
            self.run_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.result_banner.show_msg("Evaluation failed: " + m, "error")
        self.task = run_task(self.ctx.p.evaluation.run, mid, sc, on_done=done, on_error=fail, on_progress=progress,
                             specialist_id=self.spec.currentData(), include_videos=self.with_videos.isChecked())

    def cancel(self):
        if self.task is not None:
            self.task.cancelled = True

    def _history_selected(self):
        eid = selected_data(self.history)
        if eid:
            self.show_report(self.ctx.p.evaluation.get(eid))

    # ================================================================ report
    def show_report(self, rep):
        self.report = rep
        acc, s = rep["acceptance"], rep["summary"]
        status = acc.get("status") or ("VALIDATED" if acc["passed"] else "FAILED")
        self.result_banner.show_msg(f"{status} — " + rep["scope"]["label"] + f" · model v{rep['model_version']} · "
                                    + rep.get("pipeline", "YOLO only"),
                                    "ok" if status == "VALIDATED" else "warning" if status == "BLOCKED" else "error")
        v = s["verdicts"]
        self.summary.setText(
            f"<b>{esc(acc['summary'])}</b><br><br>"
            + ("<b>Missing evidence (BLOCKED):</b><ul>" + "".join(f"<li>{esc(f)}</li>" for f in acc.get("missing_evidence", []))
               + "</ul>" if acc.get("missing_evidence") else "")
            + ("<b>Failed criteria:</b><ul>" + "".join(f"<li>{esc(f)}</li>" for f in acc["failures"]) + "</ul>"
               if acc["failures"] else "All acceptance criteria met.<br>")
            + (f"<i>Detector-only (diagnostic) would fail on: {esc(', '.join(rep['detector_acceptance']['failures'])) or 'nothing'}"
               f"</i><br>" if rep.get("detector_acceptance") else "")
            + f"<br>Held-out images: {s['images']} · held-out recorded cycles: {s.get('videos_held_out', 0)} "
            f"(+{s.get('videos_training', 0)} training cycles, not evidence) · per-image count agreement: "
            f"{s['count_agreement']}<br>"
            f"Recipe verdicts ({s.get('verdict_cases', s.get('verdict_images', 0))} cases): correct PASS {v['TP_PASS']}, "
            f"correct FAIL {v['TN_FAIL']}, <b>false PASS {v['FALSE_PASS']}</b>, false FAIL {v['FALSE_FAIL']}, "
            f"UNCERTAIN {v.get('UNCERTAIN', 0)} · accuracy {s['verdict_accuracy']}<br>"
            + (f"Held-out scenario cases: complete {s['cases']['pass']}, missing {s['cases']['missing']}, duplicate "
               f"{s['cases']['duplicate']}<br>" if "cases" in s else
               f"Ground-truth FAIL cases: {s.get('gt_fail_cases')}<br>")
            + f"Pipeline: {rep.get('pipeline', 'YOLO only')} · specialist md5 {rep.get('specialist_md5') or '-'}<br>"
            f"Excluded: {rep['excluded']}<br>"
            + "".join(f"<br><i>Note: {esc(n)}</i>" for n in rep["notes"])
            + f"<br><br><span style='color:#64748b'>{rep['id']} · {rep['finished_at']} · {s['seconds']} s · by "
              f"{rep['started_by']} · model md5 {rep['model_md5']}</span>")
        pc, pd = rep["per_class"], rep.get("per_class_detector", {})
        crit = rep["params"]["criteria"]
        low_p = low_r = lambda val, i: None          # no fixed precision / recall minimum (balance rule decides)
        fill_table(self.per_class, [[c, x["gt"], x["precision"], x["recall"], pd.get(c, {}).get("precision", ""),
                                     pd.get(c, {}).get("recall", ""), x["tp"], x["fp"], x["fn"],
                                     "yes" if x["supported"] else "NO"] for c, x in sorted(pc.items())],
                   roles={2: low_p, 3: low_r, 4: low_p, 5: low_r, 9: lambda val, i: "error" if val == "NO" else None})
        self._show_p2p3(rep)
        vs = rep.get("videos", [])
        fill_table(self.videos, [[v["name"], v["role"], v.get("truth", "-"), v.get("predicted") or v.get("error", "-"),
                                  "; ".join(v.get("reasons") or []), v.get("ai_frames", ""), v.get("mean_ai_ms", "")]
                                 for v in vs],
                   roles={1: lambda val, i: "info" if val == "held_out" else "neutral",
                          3: lambda val, i: "ok" if val == vs[i].get("truth") else "error"})
        evi = (rep.get("evidence") or {}).get("items", [])
        fill_table(self.evidence_t, [[x["item"], x["risk"], x["have"], x["need"], "OK" if x["ok"] else "MISSING"]
                                     for x in evi], roles={4: lambda val, i: "ok" if val == "OK" else "error"})
        fs = rep["failures"]
        fill_table(self.failures, [[f["name"], f["split"], f["gt_verdict"] or "-", f["pred_verdict"] or "-",
                                    "; ".join(f["issues"])] for f in fs], list(range(len(fs))),
                   roles={3: lambda val, i: "error" if fs[i]["gt_verdict"] and val != fs[i]["gt_verdict"] else None})
        self.tabs.setTabText(self.tabs.indexOf(self.failures), f"Failed scenarios ({len(fs)})")
        fill_checks(self.quality, rep["data_quality"] or [{"level": "ok", "message": "no data-quality issues found"}])
        fill_table(self.rules, [[c["case"], c["expect"], c["got"], "yes" if c["ok"] else "NO"]
                                for c in rep["rule_checks"]], roles={3: lambda val, i: "ok" if val == "yes" else "error"})
        self._actions()

    def _show_p2p3(self, rep):
        pp = rep.get("p2p3")
        if not pp or not pp.get("boxes"):
            self.p2p3.setText("No P2/P3 ground truth in this evaluation.")
            return

        def mat(title, m, cols):
            h = f"<b>{title}</b><table border='1' cellspacing='0' cellpadding='4'><tr><th>GT \\ out</th>"
            h += "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
            for g in ("P2", "P3"):
                h += f"<tr><th>{g}</th>" + "".join(
                    f"<td align='right' style='{'background:#dcfce7' if c == g else ('background:#fee2e2' if m[g][c] else '')}'>"
                    f"{m[g][c]}</td>" for c in cols) + "</tr>"
            return h + "</table><br>"
        org = "".join(f"<li>{esc(k)}: <b>{n}</b></li>" for k, n in pp["error_origins"].items()) or "<li>none</li>"
        self.p2p3.setText(
            f"<b>{pp['boxes']}</b> ground-truth P2/P3 boxes · pipeline: {rep.get('pipeline')} · specialist "
            f"{rep.get('specialist_status', '')} · {pp['specialist_calls']} specialist crops, "
            f"{pp['specialist_ms_per_image']} ms/image<br><br>"
            + mat("1. YOLO detector", pp["yolo"], ["P2", "P3", "other", "missed"])
            + mat("2. MobileNet ONNX specialist alone (on the ground-truth box)", pp["specialist_on_gt_box"],
                  ["P2", "P3", "crop_failed"])
            + mat("3. Final pipeline (what the station decides)", pp["final"], ["P2", "P3", "other", "missed"])
            + f"<b>Origin of the remaining final errors</b><ul>{org}</ul>")

    def save_p2p3(self):
        from ...reports import p2p3_report
        if not self.report:
            return
        try:
            r = p2p3_report(self.ctx.p, self.report["id"])
        except Exception as e:
            return error(self, "Report failed", e)
        info(self, "P2/P3 report saved", f"{r['path']}\n\n{r['conclusion']}")

    def _actions(self):
        rep = self.report
        t = rep["scope"]["type"] if rep else None
        passed = bool(rep and rep["acceptance"]["passed"])
        dep = self.ctx.p.models.registry()["deployed_model_id"]
        self.b_models.setVisible(t == "dataset_version")
        self.b_verify.setVisible(t == "recipe" and passed)
        self.b_accept.setVisible(t == "appearance" and passed and rep["model_id"] == dep)
        self.b_retrain.setVisible(t == "appearance" and not passed)
        self.b_p2p3.setVisible(bool(rep and (rep.get("p2p3") or {}).get("boxes")))

    def _open_failure(self):
        i = selected_data(self.failures)
        if i is not None and self.report:
            FailureDialog(self, self.ctx, self.report["failures"][i]).exec()

    def go_models(self):
        self.ctx.navigate.emit("models", {"model_id": self.report["model_id"]})

    def verify_recipe(self):
        sc = self.report["scope"]
        if confirm(self, "Verify recipe", f"Mark {sc['label']} as VERIFIED with this passing evaluation?"):
            try:
                self.ctx.p.catalog.verify(sc["product_id"], sc["variant_id"], sc["revision"], self.report)
            except Exception as e:
                return error(self, "Cannot verify", e)
            self.ctx.changed.emit("catalog")
            info(self, "Verified", "Revision verified. Release it in Product Management to make it ACTIVE.")

    def _appearance_decision(self, status, title, prompt, danger=False):
        sc = self.report["scope"]
        reason = ReasonDialog.ask(self, title, prompt, title, danger)
        if not reason:
            return
        try:
            self.ctx.p.catalog.set_appearance_status(sc["packet_type_id"], int(sc["rev"]), status, reason,
                                                     self.report["id"], self.report["model_id"])
        except Exception as e:
            return error(self, "Cannot update appearance", e)
        self.ctx.changed.emit("catalog")

    def accept_appearance(self):
        self._appearance_decision(APP_VERIFIED, "Accept appearance", "The deployed model met the acceptance criteria "
                                  "on the new appearance - no retraining needed. Reason:")

    def retrain_appearance(self):
        self._appearance_decision(APP_RETRAIN, "Needs retraining", "The deployed model did not meet the acceptance "
                                  "criteria on the new appearance. Mark it as needing retraining? Reason:", True)
