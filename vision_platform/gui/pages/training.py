"""Model training: start / monitor / cancel CPU training jobs. The result is always a CANDIDATE model."""
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QProgressBar,
                               QSpinBox, QSplitter, QVBoxLayout, QWidget)

from ..theme import STATUS_ROLE
from ..widgets import Banner, BasePage, Card, button, confirm, error, fill_table, info, make_table, selected_data


class TrainingPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Model Training", "CPU training in a separate low-priority process. A finished job "
                         "registers a CANDIDATE model - it is never deployed automatically.")
        self.avail = Banner()
        self.root.addWidget(self.avail)
        split = QSplitter()
        form_card = Card("New training job")
        f = QFormLayout()
        self.version = QComboBox()
        self.base = QComboBox()
        t = ctx.p.cfg["training"]
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 500)
        self.epochs.setValue(int(t["epochs"]))
        self.imgsz = QComboBox()
        for s in (320, 416, 512, 640, 800, 960):
            self.imgsz.addItem(str(s), s)
        self.imgsz.setCurrentIndex(max(0, self.imgsz.findData(int(t["imgsz"]))))
        self.batch = QSpinBox()
        self.batch.setRange(1, 64)
        self.batch.setValue(int(t["batch"]))
        self.patience = QSpinBox()
        self.patience.setRange(0, 200)
        self.patience.setValue(int(t["patience"]))
        self.threads = QSpinBox()
        self.threads.setRange(1, 64)
        self.threads.setValue(ctx.p.training.default_threads())
        self.name = QLineEdit()
        self.name.setPlaceholderText("candidate name (optional)")
        f.addRow("Dataset version", self.version)
        f.addRow("Start from", self.base)
        f.addRow("Epochs", self.epochs)
        f.addRow("Image size", self.imgsz)
        f.addRow("Batch", self.batch)
        f.addRow("Early-stop patience", self.patience)
        f.addRow("CPU threads", self.threads)
        f.addRow("Name", self.name)
        form_card.lay.addLayout(f)
        self.ver_info = QLabel("")
        self.ver_info.setWordWrap(True)
        self.ver_info.setObjectName("muted")
        form_card.add(self.ver_info)
        self.start_btn = button("Start training", self.start, "primary")
        form_card.add(self.start_btn)
        note = QLabel("Only dataset versions that passed the readiness checks can be trained. Training is refused "
                      "while live inspection runs; the remaining CPU cores stay free for inspection.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        form_card.add(note)
        form_card.lay.addStretch(1)
        self.version.currentIndexChanged.connect(self._version_info)
        split.addWidget(form_card)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        jc = Card("Training jobs")
        self.jobs = make_table(["Job", "Status", "Dataset", "Start from", "Progress", "Created", "Result"], 0)
        self.jobs.itemSelectionChanged.connect(self._show_job)
        jc.add(self.jobs, 1)
        rl.addWidget(jc, 2)
        dc = Card("Selected job")
        self.progress = QProgressBar()
        dc.add(self.progress)
        self.job_info = QLabel("")
        self.job_info.setWordWrap(True)
        dc.add(self.job_info)
        row = QHBoxLayout()
        self.cancel_btn = button("Cancel job", self.cancel, "danger")
        self.eval_btn = button("Evaluate candidate", self.evaluate, "primary")
        row.addWidget(self.cancel_btn)
        row.addWidget(self.eval_btn)
        row.addStretch(1)
        dc.lay.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas", 9))
        self.log.setLineWrapMode(QPlainTextEdit.NoWrap)
        dc.add(self.log, 1)
        rl.addWidget(dc, 3)
        split.addWidget(right)
        split.setSizes([380, 900])
        self.root.addWidget(split, 1)
        self._running = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(2000)

    def refresh(self):
        p = self.ctx.p
        ok, msg = p.training.availability()
        self.avail.show_msg(msg if ok else msg + " - the training UI is disabled", "info" if ok else "error")
        self.start_btn.setEnabled(ok)
        cur = self.version.currentData()
        self.version.blockSignals(True)
        self.version.clear()
        for v in reversed(p.datasets.list_versions()):
            self.version.addItem(f"v{v['version']} · {len(v['images'])} images · "
                                 + ("ready" if v["trainable"] else "NOT ready"), v["version"])
            if not v["trainable"]:
                self.version.model().item(self.version.count() - 1).setEnabled(False)
        i = self.version.findData(cur)
        if i < 0:
            i = next((k for k in range(self.version.count()) if self.version.model().item(k).isEnabled()), 0)
        self.version.setCurrentIndex(i)
        self.version.blockSignals(False)
        self.base.clear()
        for label, spec in p.training.base_options():
            self.base.addItem(label, spec)
        self._version_info()
        self._fill_jobs()

    def open_with(self, dataset_version=None, **_):
        if dataset_version is not None:
            self.refresh()
            i = self.version.findData(dataset_version)
            if i >= 0:
                self.version.setCurrentIndex(i)

    def _version_info(self):
        n = self.version.currentData()
        if n is None:
            self.ver_info.setText("No dataset version yet - create one in Datasets → Readiness.")
            self.start_btn.setEnabled(False)
            return
        v = self.ctx.p.datasets.get_version(n)
        self.ver_info.setText(f"v{v['version']}: {v['split_counts']} · classes: {', '.join(v['classes'])}"
                              + ("" if v["trainable"] else "  — NOT trainable (readiness failed)"))
        self.start_btn.setEnabled(self.ctx.p.training.availability()[0] and v["trainable"]
                                  and self.base.count() > 0)

    def _fill_jobs(self):
        cur = selected_data(self.jobs)
        jobs = self.ctx.p.training.list_jobs()
        rows = []
        for j in jobs:
            pr = self.ctx.p.training.progress(j["id"])
            rows.append([j["name"], j["status"], f"v{j['dataset_version']}",
                         j["base"].get("model_id") or j["base"]["weights"].replace("\\", "/").split("/")[-1],
                         f"{pr.get('epoch', 0)}/{j['params']['epochs']} ({pr.get('phase', '-')})",
                         j["created_at"].replace("T", " "), j.get("result_model_id") or j.get("error") or ""])
        fill_table(self.jobs, rows, [j["id"] for j in jobs], roles={1: lambda s, i: STATUS_ROLE.get(s)})
        sel = next((i for i, j in enumerate(jobs) if j["id"] == cur), 0 if jobs else None)
        if sel is not None:
            self.jobs.selectRow(sel)
        else:
            self._show_job()

    def _show_job(self):
        jid = selected_data(self.jobs)
        if jid is None:
            self.progress.setValue(0)
            self.job_info.setText("No training job selected.")
            self.log.setPlainText("")
            self.cancel_btn.setEnabled(False)
            self.eval_btn.setEnabled(False)
            return
        t = self.ctx.p.training
        j = t.get_job(jid)
        pr = t.progress(jid)
        self.progress.setMaximum(max(1, j["params"]["epochs"]))
        self.progress.setValue(int(pr.get("epoch", 0)))
        m = pr.get("metrics") or {}
        mtxt = " · ".join(f"{k.split('/')[-1]} {v}" for k, v in m.items() if k.startswith("metrics/"))
        self.job_info.setText(f"<b>{j['status'].upper()}</b> · phase {pr.get('phase', '-')} · epoch {pr.get('epoch', 0)}/"
                              f"{j['params']['epochs']} · {pr.get('elapsed_s', 0)} s · {j['params']['threads']} CPU threads"
                              f"<br>{mtxt or 'no validation metrics yet'}"
                              + (f"<br><span style='color:#b91c1c'>Error: {j['error']}</span>" if j.get("error") else "")
                              + (f"<br>Registered candidate <b>{j['result_model_id']}</b> (not deployed)"
                                 if j.get("result_model_id") else ""))
        sb = self.log.verticalScrollBar()
        at_end = sb.value() >= sb.maximum() - 4
        self.log.setPlainText(t.read_log(jid))
        if at_end:
            sb.setValue(sb.maximum())
        self.cancel_btn.setEnabled(j["status"] in ("queued", "running"))
        self.eval_btn.setEnabled(bool(j.get("result_model_id")))

    def _poll(self):
        """Every 2 s: follow running jobs; when one ends, tell the other pages (new candidate model)."""
        running = self.ctx.p.training.running_job() is not None
        if running or self._running:
            if self.isVisible():
                self._fill_jobs()
            if self._running and not running:
                self.ctx.changed.emit("models")
        self._running = running

    def start(self):
        n = self.version.currentData()
        base = self.base.currentData()
        if n is None or base is None:
            return
        try:
            self.ctx.p.training.start(n, base, self.epochs.value(), self.imgsz.currentData(), self.batch.value(),
                                      self.patience.value(), self.threads.value(), self.name.text().strip() or None)
        except Exception as e:
            return error(self, "Cannot start training", e)
        self._fill_jobs()
        self.ctx.changed.emit("jobs")

    def cancel(self):
        jid = selected_data(self.jobs)
        if jid and confirm(self, "Cancel training", "Stop this training job? No model will be registered.", True):
            try:
                self.ctx.p.training.cancel(jid)
            except Exception as e:
                return error(self, "Cannot cancel", e)
            self._fill_jobs()
            self.ctx.changed.emit("jobs")

    def evaluate(self):
        jid = selected_data(self.jobs)
        j = self.ctx.p.training.get_job(jid) if jid else None
        if not j or not j.get("result_model_id"):
            return info(self, "No candidate", "This job did not produce a model.")
        self.ctx.navigate.emit("evaluation", {"scope": "dataset_version", "version": j["dataset_version"],
                                              "model_id": j["result_model_id"]})
