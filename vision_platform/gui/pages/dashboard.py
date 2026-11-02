"""Dashboard: inspection tasks (one per product variant), lifecycle attention list, platform KPIs."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QProgressDialog, QSplitter, QStackedWidget, QVBoxLayout)

from ...bootstrap import poc2_dataset_dir
from ..theme import STATUS_COLORS
from ..widgets import (BasePage, Card, EmptyState, Kpi, button, error, fill_table, info, make_table, run_task,
                       selected_data)

LEVEL_ROLE = {"ok": "ok", "info": "info", "warning": "warning", "error": "error"}


class BootstrapDialog(QDialog):
    def __init__(self, parent, has_dataset):
        super().__init__(parent)
        self.setWindowTitle("Import POC2 baseline")
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        t = QLabel(
            "<b>This imports the existing POC2 configuration into the platform workspace:</b><ul>"
            "<li>12 packet types (the frozen detector classes)</li>"
            "<li>3 products (3.6 / 5.4 / 10 kW), variant <i>Standard</i>, recipe r1 submitted for verification</li>"
            "<li>the POC2 YOLOv8n V2 detector as a <b>CANDIDATE</b> model - it is <b>not</b> approved or deployed; "
            "evaluate and approve it in the Models workflow first</li></ul>")
        t.setWordWrap(True)
        lay.addWidget(t)
        self.ds = QCheckBox("Also import the POC2 annotated dataset (yolo_dataset_v2, 1,380 images with their "
                            "existing labels, ~250 MB copied)")
        self.ds.setChecked(has_dataset)
        self.ds.setEnabled(has_dataset)
        lay.addWidget(self.ds)
        if not has_dataset:
            lay.addWidget(QLabel("POC2 dataset not found next to the engine - only catalog and model are imported."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Import")
        bb.button(QDialogButtonBox.Ok).setObjectName("primary")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class DashboardPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Dashboard", "Inspection tasks, model status and the work needed before production use")
        self.boot_btn = self.header.add(button("Import POC2 baseline…", self.bootstrap))
        self.header.add(button("Backup…", self.backup))
        self.header.add(button("Add product", lambda: ctx.navigate.emit("products", {"action": "add_product"}),
                               "primary"))
        grid = QGridLayout()
        grid.setSpacing(10)
        self.k_products = Kpi("products / variants")
        self.k_prod = Kpi("variants in production")
        self.k_model = Kpi("deployed model")
        self.k_data = Kpi("dataset images annotated")
        self.k_cand = Kpi("candidate models awaiting decision")
        self.k_train = Kpi("training")
        for i, k in enumerate((self.k_products, self.k_prod, self.k_model, self.k_data, self.k_cand, self.k_train)):
            grid.addWidget(k, 0, i)
        self.root.addLayout(grid)

        self.stack = QStackedWidget()
        self.empty = EmptyState("No products yet",
                                "Import the POC2 baseline (3 products, 12 packet types, the existing detector) or "
                                "add a product.", "Import POC2 baseline…", self.bootstrap)
        self.stack.addWidget(self.empty)
        body = QSplitter(Qt.Vertical)
        tasks = Card("Inspection tasks")
        self.table = make_table(["Product", "Variant", "Active recipe", "Latest revision", "Model support",
                                 "Next step", "Images"], stretch_col=5)
        self.table.doubleClicked.connect(lambda _: self.open_task())
        tasks.add(self.table, 1)
        row = QHBoxLayout()
        row.addWidget(button("Open inspection", self.open_task, "primary"))
        row.addWidget(button("Manage product", self.manage))
        row.addWidget(button("Dataset", self.dataset))
        row.addWidget(button("Evaluate recipe", self.evaluate))
        row.addStretch(1)
        tasks.lay.addLayout(row)
        body.addWidget(tasks)
        att = Card("Needs attention")
        self.attention = QListWidget()
        self.attention.itemDoubleClicked.connect(self.open_attention)
        att.add(self.attention, 1)
        body.addWidget(att)
        body.setSizes([420, 220])
        self.stack.addWidget(body)
        self.root.addWidget(self.stack, 1)

    def refresh(self):
        p = self.ctx.p
        prods = p.catalog.list_products()
        self.boot_btn.setVisible(not prods)
        self.stack.setCurrentIndex(0 if not prods else 1)
        tasks = p.workflow.tasks()
        self.k_products.set(f"{len(prods)} / {len(tasks)}")
        self.k_prod.set(sum(1 for t in tasks if t["active"]))
        dep = p.models.deployed_model()
        self.k_model.set(f"v{dep['version']}" if dep else "none", dep["name"] if dep else "no approved model deployed")
        st = p.datasets.stats()
        self.k_data.set(f"{st['done']} / {st['total']}", f"dataset images annotated ({st['remaining']} remaining)")
        self.k_cand.set(sum(1 for m in p.models.list_models() if m["status"] == "candidate"))
        job = p.training.running_job()
        self.k_train.set("running" if job else "idle", job["name"] if job else "no training job running")
        rows, data = [], []
        for t in tasks:
            act, lat = t["active"], t["latest"]
            rows.append([t["product"]["name"], t["variant"]["name"], f"r{act['revision']}" if act else "-",
                         f"r{lat['revision']} {lat['status'].replace('_', ' ')}" if lat else "-",
                         ("yes" if t["model_supports_active"] else "NO") if act else "-", t["next_step"], t["images"]])
            data.append((t["product"]["id"], t["variant"]["id"]))
        fill_table(self.table, rows, data, roles={5: lambda v, r: LEVEL_ROLE.get(tasks[r]["level"]),
                                                  4: lambda v, r: "error" if v == "NO" else None})
        self.attention.clear()
        try:
            health = p.health()
        except Exception as e:
            health = [{"level": "error", "file": "workspace", "message": f"health check failed: {e}"}]
        att = [{"level": "error" if h["level"] == "error" else "warning",
                "text": f"STORAGE: {h['file']}: {h['message']}"} for h in health]
        for a in att + p.workflow.attention():
            it = QListWidgetItem(("✖ " if a["level"] == "error" else "⚠ " if a["level"] == "warning" else "ℹ ")
                                 + a["text"])
            fg, bg = STATUS_COLORS[LEVEL_ROLE.get(a["level"], "info")]
            it.setForeground(QColor(fg))
            it.setBackground(QColor(bg))
            it.setData(Qt.UserRole, a)
            self.attention.addItem(it)
        if not self.attention.count():
            self.attention.addItem("Nothing needs attention.")

    def _sel(self):
        d = selected_data(self.table)
        if not d:
            info(self, "Select a task", "Select a product variant in the task list first.")
        return d

    def open_task(self):
        d = self._sel()
        if d:
            self.ctx.navigate.emit("inspection", {"product_id": d[0], "variant_id": d[1]})

    def manage(self):
        d = self._sel()
        if d:
            self.ctx.navigate.emit("products", {"product_id": d[0], "variant_id": d[1]})

    def dataset(self):
        d = self._sel()
        if d:
            self.ctx.navigate.emit("datasets", {"product_id": d[0], "variant_id": d[1]})

    def evaluate(self):
        d = self._sel()
        if d:
            self.ctx.navigate.emit("evaluation", {"product_id": d[0], "variant_id": d[1], "scope": "recipe"})

    def open_attention(self, it):
        a = it.data(Qt.UserRole)
        if not a:
            return
        if a.get("model_id"):
            self.ctx.navigate.emit("models", {"model_id": a["model_id"]})
        elif a.get("packet_type_id"):
            self.ctx.navigate.emit("products", {"packet_type_id": a["packet_type_id"]})
        elif a.get("product_id"):
            self.ctx.navigate.emit("products", {"product_id": a["product_id"], "variant_id": a["variant_id"]})

    def backup(self):
        from PySide6.QtWidgets import QFileDialog
        from ...backup import create_backup
        d = QFileDialog.getExistingDirectory(self, "Backup destination folder (e.g. an external drive)")
        if not d:
            return
        prog = QProgressDialog("Creating and verifying backup …", None, 0, 0, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.show()

        def done(r):
            prog.close()
            info(self, "Backup created", f"{r['path']}\n{r['files']} files, {r['bytes'] / 2 ** 20:.0f} MB, checksums "
                 "verified.\n\nRestore: python -m vision_platform.backup restore <zip> <new folder> (see README).")

        def fail(m):
            prog.close()
            error(self, "Backup failed", m)

        def progress(i, n):
            prog.setMaximum(n)
            prog.setValue(i)
        run_task(create_backup, self.ctx.p.ws.root, d, on_done=done, on_error=fail, on_progress=progress)

    def bootstrap(self):
        from ...bootstrap import bootstrap
        ds = poc2_dataset_dir(self.ctx.p)
        dlg = BootstrapDialog(self, ds is not None)
        if dlg.exec() != QDialog.Accepted:
            return
        prog = QProgressDialog("Importing POC2 baseline …", None, 0, 0, self)
        prog.setWindowTitle("Import")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.show()

        def progress(i, n):
            prog.setMaximum(n)
            prog.setValue(i)
            prog.setLabelText(f"Importing dataset images {i} / {n} …")

        def done(res):
            prog.close()
            self.ctx.changed.emit("all")
            d = res.get("dataset")
            info(self, "POC2 baseline imported",
                 f"{res['products']} products, {res['packet_types']} packet types, model {res['model']} (CANDIDATE)."
                 + (f"\nDataset: {d['imported']} images ({d['annotated']} annotated, {d['negative']} negative, "
                    f"{d['errors']} errors)." if d else "")
                 + "\n\nNext: Datasets → create a dataset version → Evaluation → Models (approve / deploy).")

        def fail(msg):
            prog.close()
            error(self, "Import failed", msg)
        run_task(bootstrap, self.ctx.p, with_dataset=dlg.ds.isChecked(), on_done=done, on_error=fail,
                 on_progress=progress)
