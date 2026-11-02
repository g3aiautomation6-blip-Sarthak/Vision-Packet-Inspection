"""Model registry: candidates, approval / rejection with reasons, deployment and rollback."""
import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QInputDialog, QLabel, QPlainTextEdit, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from ...engine import live_detector_mode
from ..theme import STATUS_ROLE
from ..widgets import (Badge, Banner, BasePage, Card, ReasonDialog, button, confirm, error, fill_table, info, make_table,
                       run_task, selected_data)


class ModelsPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Models", "Candidates are kept separate from the deployed model. Only an approved model "
                         "can be deployed; the deployed model stays until an approved replacement is deployed.")
        self.header.add(button("Import model file…", self.import_model))
        dep = Card("Deployed (production) model")
        row = QHBoxLayout()
        self.dep_lbl = QLabel("-")
        self.dep_lbl.setWordWrap(True)
        row.addWidget(self.dep_lbl, 1)
        self.dep_badge = Badge()
        row.addWidget(self.dep_badge)
        dep.lay.addLayout(row)
        self.dep_warn = Banner()
        dep.add(self.dep_warn)
        self.root.addWidget(dep)

        split = QSplitter()
        lc = Card("Model versions")
        self.table = make_table(["Version", "Name", "Status", "Origin", "Dataset", "Classes", "Last evaluation",
                                 "Created"], 1)
        self.table.itemSelectionChanged.connect(self._show)
        lc.add(self.table, 1)
        b = QHBoxLayout()
        b.addWidget(button("Evaluate…", self.evaluate))
        b.addWidget(button("Approve…", self.approve, "primary"))
        b.addWidget(button("Reject…", self.reject, "danger"))
        b.addWidget(button("Deploy…", self.deploy, "primary"))
        b.addWidget(button("Roll back to this…", self.rollback))
        b.addStretch(1)
        lc.lay.addLayout(b)
        split.addWidget(lc)
        self.tabs = QTabWidget()
        ov = QWidget()
        ol = QVBoxLayout(ov)
        self.detail = QLabel("Select a model")
        self.detail.setWordWrap(True)
        ol.addWidget(self.detail)
        self.metrics = QPlainTextEdit()
        self.metrics.setReadOnly(True)
        ol.addWidget(self.metrics, 1)
        self.tabs.addTab(ov, "Overview")
        self.evals = make_table(["Finished", "Scope", "Result"], 1)
        self.evals.doubleClicked.connect(lambda _: self._open_eval())
        self.tabs.addTab(self.evals, "Evaluations")
        self.decisions = make_table(["When", "Action", "By", "Reason"], 3)
        self.tabs.addTab(self.decisions, "Decisions")
        self.history = make_table(["When", "Action", "Model", "Previous", "By", "Reason"], 5)
        self.tabs.addTab(self.history, "Deployment history")
        sp = QWidget()
        spl = QVBoxLayout(sp)
        sh = QLabel("The P2/P3 specialist (MobileNetV3-Large ONNX, POC2) re-checks YOLO's P2/P3 detections and is fused "
                    "with YOLO. The POC2 model is kept unchanged as BASELINE (always recoverable). A new specialist is a "
                    "CANDIDATE until a full-pipeline evaluation run with it passes and it is approved.")
        sh.setWordWrap(True)
        sh.setObjectName("muted")
        spl.addWidget(sh)
        self.specs = make_table(["Name", "Status", "In use", "MD5", "Created", "Last decision"], 0)
        spl.addWidget(self.specs, 1)
        sb = QHBoxLayout()
        for text, slot, kind in (("Register ONNX…", self.spec_register, None), ("Approve…", self.spec_approve, "primary"),
                                 ("Reject…", self.spec_reject, "danger"), ("Use this one…", self.spec_deploy, "primary")):
            sb.addWidget(button(text, slot, kind))
        sb.addStretch(1)
        spl.addLayout(sb)
        self.tabs.addTab(sp, "P2/P3 specialist")
        split.addWidget(self.tabs)
        split.setSizes([760, 560])
        self.root.addWidget(split, 1)

    def refresh(self):
        p = self.ctx.p
        reg = p.models.registry()
        dep = p.models.deployed_model()
        if dep:
            last = next((h for h in reversed(reg["history"]) if h["model_id"] == dep["id"]), {})
            self.dep_lbl.setText(f"<b>{dep['name']} v{dep['version']}</b> · {len(dep['classes'])} classes · md5 "
                                 f"{dep['md5'][:12]} · {last.get('action', 'deploy')} {last.get('at', '').replace('T', ' ')}"
                                 f" by {last.get('by', '?')}: {last.get('reason', '')}")
            self.dep_badge.set("deployed", "pass")
            missing = p.models.missing_classes(dep, p.active_recipe_classes())
            spec = p.specialists.deployed()
            self.dep_warn.show_msg(("ACTIVE recipes need classes this model lacks: " + ", ".join(missing)) if missing
                                   else f"Compatible with all active recipes. Live engine: {live_detector_mode(p.cfg, dep)}. "
                                   f"P2/P3 specialist in use: " + (f"{spec['name']} (md5 {spec['md5'][:10]})" if spec
                                                                   else "NONE - P2/P3 results UNCERTAIN"),
                                   "error" if missing else "ok" if spec else "warning")
        else:
            self.dep_lbl.setText("<b>No model deployed.</b> Inspection is unavailable until a model is evaluated, "
                                 "approved and deployed.")
            self.dep_badge.set("none", "error")
            self.dep_warn.hide()
        cur = selected_data(self.table)
        ms = p.models.list_models()
        rows = []
        for m in ms:
            ev = m["evaluations"][-1] if m["evaluations"] else None
            o = m["origin"]
            rows.append([f"v{m['version']}", m["name"], "deployed" if m["id"] == reg["deployed_model_id"] else m["status"],
                         o.get("type"), f"v{o['dataset_version']}" if o.get("dataset_version") is not None else "-",
                         len(m["classes"]),
                         "-" if ev is None else f"{'PASSED' if ev['passed'] else 'FAILED'} · {ev['scope']}",
                         m["created_at"].replace("T", " ")])
        fill_table(self.table, rows, [m["id"] for m in ms],
                   roles={2: lambda s, i: STATUS_ROLE.get(s),
                          6: lambda s, i: "ok" if s.startswith("PASSED") else "error" if s.startswith("FAILED") else None})
        sel = next((i for i, m in enumerate(ms) if m["id"] == cur), 0 if ms else None)
        if sel is not None:
            self.table.selectRow(sel)
        fill_table(self.history, [[h["at"].replace("T", " "), h["action"], h["model_id"], h["previous_model_id"] or "-",
                                   h["by"], h["reason"]] for h in reversed(reg["history"])])
        specs = p.specialists.list()
        fill_table(self.specs, [[x["name"], x["status"], "IN USE" if x["id"] == reg["specialist_id"] else "",
                                 x["md5"][:12], x["created_at"].replace("T", " "),
                                 (lambda d: f"{d['action']} by {d['by']}: {d['reason']}")(x["decisions"][-1])
                                 if x["decisions"] else ""] for x in specs], [x["id"] for x in specs],
                   roles={1: lambda v, i: STATUS_ROLE.get(v), 2: lambda v, i: "pass" if v else None})

    def open_with(self, model_id=None, **_):
        self.refresh()
        for i in range(self.table.rowCount()):
            if self.table.item(i, 0).data(Qt.UserRole) == model_id:
                self.table.selectRow(i)

    def _model(self):
        mid = selected_data(self.table)
        return self.ctx.p.models.get_model(mid) if mid else None

    def _show(self):
        m = self._model()
        if m is None:
            self.detail.setText("Select a model")
            return
        o = m["origin"]
        self.detail.setText(
            f"<b>{m['name']}</b> v{m['version']} · <b>{m['status'].upper()}</b> · {m['id']}<br>"
            f"Origin: {o.get('type')}" + (f" · training job {o.get('training_job_id')} · dataset v{o.get('dataset_version')}"
                                          if o.get("type") == "trained" else f" · {o.get('source_path', '')}")
            + f"<br>{o.get('note', '')}<br>Classes ({len(m['classes'])}): {', '.join(m['classes'])}<br>"
            f"Weights md5 {m['md5']} · created {m['created_at'].replace('T', ' ')} by {m['created_by']}")
        self.metrics.setPlainText("Training metrics (recorded by the training run; not an acceptance test):\n"
                                  + json.dumps(m["training_metrics"], indent=1))
        fill_table(self.evals, [[e["at"].replace("T", " "), e["scope"], "PASSED" if e["passed"] else "FAILED"]
                                for e in reversed(m["evaluations"])], [e["id"] for e in reversed(m["evaluations"])],
                   roles={2: lambda s, i: "ok" if s == "PASSED" else "error"})
        fill_table(self.decisions, [[d["at"].replace("T", " "), d["action"], d["by"], d["reason"]]
                                    for d in reversed(m["decisions"])])

    def _open_eval(self):
        eid = selected_data(self.evals)
        if eid:
            self.ctx.navigate.emit("evaluation", {"evaluation_id": eid})

    # ================================================================ actions
    def evaluate(self):
        m = self._model()
        if m:
            vs = self.ctx.p.datasets.list_versions()
            self.ctx.navigate.emit("evaluation", {"scope": "dataset_version", "model_id": m["id"],
                                                  "version": vs[-1]["version"] if vs else None})

    def approve(self):
        m = self._model()
        if m is None:
            return
        if m["status"] != "candidate":
            return info(self, "Cannot approve", f"Model is {m['status']}; only candidates can be approved.")
        # immediate (the user's click): Model Check results are informational, approval never deploys
        try:
            self.ctx.p.models.approve(m["id"], "approved in Model Registry")
        except Exception as e:
            return error(self, "Cannot approve", e)
        self.ctx.changed.emit("models")

    def reject(self):
        m = self._model()
        if m is None:
            return
        reason = ReasonDialog.ask(self, "Reject model", f"Reject {m['name']} v{m['version']}? It stays recorded but "
                                  "can never be deployed.", "Reject", True)
        if not reason:
            return
        try:
            self.ctx.p.models.reject(m["id"], reason)
        except Exception as e:
            return error(self, "Cannot reject", e)
        self.ctx.changed.emit("models")

    def _deploy(self, rollback):
        m = self._model()
        if m is None:
            return
        p = self.ctx.p
        if m["status"] != "approved":
            return info(self, "Not approved", f"Model is {m['status']}; only approved models can be deployed.")
        missing = p.models.missing_classes(m, p.active_recipe_classes())
        if missing:
            return error(self, "Incompatible", "Active recipes use classes this model cannot detect: "
                         + ", ".join(missing))
        dep = p.models.deployed_model()
        msg = (f"{'Roll back' if rollback else 'Deploy'} {m['name']} v{m['version']} to production?\n"
               f"Currently deployed: {dep['name'] + ' v' + str(dep['version']) if dep else 'none'}.\n"
               f"Live engine: {live_detector_mode(p.cfg, m)}.")
        if not confirm(self, "Rollback" if rollback else "Deploy", msg):
            return
        reason = ReasonDialog.ask(self, "Rollback" if rollback else "Deploy", "Reason for this deployment change:",
                                  "Roll back" if rollback else "Deploy")
        if not reason:
            return
        if p.inspection.live is not None:
            p.inspection.close_live()
        try:
            p.deploy_model(m["id"], reason, rollback=rollback)
        except Exception as e:
            return error(self, "Cannot deploy", e)
        self.ctx.changed.emit("models")

    def deploy(self):
        self._deploy(False)

    def rollback(self):
        m = self._model()
        if m is None:
            return
        targets = [t["model"]["id"] for t in self.ctx.p.models.rollback_targets()]
        if m["id"] not in targets:
            return info(self, "Not a rollback target", "Rollback is possible only to an approved model that was "
                        "deployed before and is not deployed now.")
        self._deploy(True)

    # ================================================================ specialist
    def _spec(self):
        sid = selected_data(self.specs)
        if not sid:
            info(self, "Select a specialist", "Select a specialist version in the table.")
        return sid

    def spec_register(self):
        from ...pipeline_adapter import SpecialistHandle
        path, _ = QFileDialog.getOpenFileName(self, "P2/P3 specialist (2-output ONNX: P2, P3)", "", "ONNX (*.onnx)")
        if not path:
            return
        name, ok = QInputDialog.getText(self, "Register specialist", "Name:")
        if not ok:
            return

        def validate(pth):
            h = SpecialistHandle(self.ctx.p.cfg, pth)
            return h.available, h.status
        try:
            self.ctx.p.specialists.register(path, name or "candidate specialist", {"type": "imported",
                                                                                    "source_path": path},
                                            validate=validate)
        except Exception as e:
            return error(self, "Cannot register", e)
        self.ctx.changed.emit("models")

    def spec_approve(self):
        sid = self._spec()
        if not sid:
            return
        evs = [e for e in self.ctx.p.evaluation.list_evaluations() if e.get("specialist_id") == sid
               and e["acceptance"]["passed"]]
        if not evs:
            return info(self, "No passing evaluation", "Run a full-pipeline evaluation with this specialist selected "
                        "(Evaluation page → P2/P3 specialist). It can only be approved when that evaluation passes.")
        reason = ReasonDialog.ask(self, "Approve specialist", "Approve this specialist? It is not used until you "
                                  "select 'Use this one'.", "Approve")
        if reason:
            try:
                self.ctx.p.specialists.approve(sid, reason, evs[0])
            except Exception as e:
                return error(self, "Cannot approve", e)
            self.ctx.changed.emit("models")

    def spec_reject(self):
        sid = self._spec()
        reason = sid and ReasonDialog.ask(self, "Reject specialist", "Reject this specialist?", "Reject", True)
        if reason:
            try:
                self.ctx.p.specialists.reject(sid, reason)
            except Exception as e:
                return error(self, "Cannot reject", e)
            self.ctx.changed.emit("models")

    def spec_deploy(self):
        sid = self._spec()
        if not sid:
            return
        reason = ReasonDialog.ask(self, "Use specialist", "Use this specialist for inspection (a previous one stays "
                                  "recoverable)?", "Use")
        if reason:
            if self.ctx.p.inspection.live is not None:
                self.ctx.p.inspection.close_live()
            try:
                self.ctx.p.specialists.deploy(sid, reason, rollback=any(
                    h["specialist_id"] == sid for h in self.ctx.p.models.registry()["specialist_history"]))
            except Exception as e:
                return error(self, "Cannot use specialist", e)
            self.ctx.changed.emit("models")

    def import_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import YOLO model", "", "PyTorch weights (*.pt)")
        if not path:
            return
        name, ok = QInputDialog.getText(self, "Import model", "Name:")
        if not ok:
            return

        def done(m):
            self.ctx.changed.emit("models")
            info(self, "Imported", f"{m['name']} v{m['version']} registered as CANDIDATE with {len(m['classes'])} "
                 "classes. Evaluate and approve it before deployment.")
        run_task(self.ctx.p.models.register, path, name or None, {"type": "imported", "source_path": path},
                 on_done=done, on_error=lambda e: error(self, "Cannot import", e))
