"""Dataset management: image grid with filters, annotation progress, import / capture, readiness and versions."""
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListView, QListWidget, QListWidgetItem, QProgressDialog, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget)

from ...services.datasets import SPLITS
from ..dialogs import CaptureDialog, ImportTagsDialog, MarkdownDialog, VideoImportDialog
from ..theme import STATUS_COLORS, STATUS_ROLE
from ..widgets import (Banner, BasePage, Card, Kpi, ProductVariantSelector, button, checks_list, confirm, error,
                       fill_checks, fill_table, info, make_table, run_task, selected_data)


class DatasetsPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Datasets", "Images, annotation progress, dataset readiness and frozen dataset versions")
        self.header.add(button("Import images…", self.import_images, "primary"))
        self.header.add(button("Import YOLO dataset…", self.import_yolo))
        self.header.add(button("Capture…", self.capture))

        filt = QHBoxLayout()
        self.selector = ProductVariantSelector(ctx, allow_all=True)
        self.selector.changed.connect(lambda *_: self._fill_grid())
        filt.addWidget(self.selector)
        self.f_packet = QComboBox()
        self.f_status = QComboBox()
        for s in ("", "unannotated", "annotated", "negative"):
            self.f_status.addItem(s or "All statuses", s)
        self.f_split = QComboBox()
        for s in ("",) + SPLITS:
            self.f_split.addItem(s or "All splits", s)
        self.f_text = QLineEdit()
        self.f_text.setPlaceholderText("file name contains …")
        for w, lab in ((self.f_packet, "Packet"), (self.f_status, "Status"), (self.f_split, "Split")):
            filt.addWidget(QLabel(lab))
            filt.addWidget(w)
            w.currentIndexChanged.connect(lambda *_: self._fill_grid())
        filt.addWidget(self.f_text)
        self.f_text.returnPressed.connect(self._fill_grid)
        filt.addStretch(1)
        self.root.addLayout(filt)

        kp = QGridLayout()
        self.k_total, self.k_done, self.k_rem, self.k_inv, self.k_boxes = (
            Kpi("images (filter)"), Kpi("annotated / negative"), Kpi("remaining to annotate"),
            Kpi("invalid annotations"), Kpi("boxes"))
        for i, k in enumerate((self.k_total, self.k_done, self.k_rem, self.k_inv, self.k_boxes)):
            kp.addWidget(k, 0, i)
        self.root.addLayout(kp)

        split = QSplitter()
        gridcard = Card("Images")
        self.grid = QListWidget()
        self.grid.setViewMode(QListView.IconMode)
        self.grid.setIconSize(QSize(150, 112))
        self.grid.setGridSize(QSize(172, 152))
        self.grid.setResizeMode(QListView.Adjust)
        self.grid.setMovement(QListView.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.grid.itemSelectionChanged.connect(self._show_selected)
        self.grid.itemDoubleClicked.connect(lambda _: self.annotate())
        gridcard.add(self.grid, 1)
        self.grid_msg = QLabel("")
        self.grid_msg.setObjectName("muted")
        gridcard.add(self.grid_msg)
        split.addWidget(gridcard)

        side = QTabWidget()
        side.setMinimumWidth(420)
        # selection
        sel = QWidget()
        sl = QVBoxLayout(sel)
        self.sel_info = QLabel("Select an image")
        self.sel_info.setWordWrap(True)
        self.sel_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        sl.addWidget(self.sel_info)
        self.sel_issues = QListWidget()
        self.sel_issues.setMaximumHeight(120)
        sl.addWidget(self.sel_issues)
        r = QHBoxLayout()
        r.addWidget(button("Annotate", self.annotate, "primary"))
        r.addWidget(button("Edit tags…", self.edit_tags))
        r.addWidget(button("Set split…", self.set_split))
        r.addWidget(button("Delete", self.delete, "danger"))
        sl.addLayout(r)
        sl.addStretch(1)
        side.addTab(sel, "Selection")
        # readiness
        rd = QWidget()
        rl = QVBoxLayout(rd)
        self.cls_lbl = QLabel("")
        self.cls_lbl.setWordWrap(True)
        self.cls_lbl.setObjectName("muted")
        rl.addWidget(self.cls_lbl)
        rr = QHBoxLayout()
        rr.addWidget(button("Check readiness", self.check_readiness, "primary"))
        self.ver_btn = button("Create dataset version…", self.create_version)
        rr.addWidget(self.ver_btn)
        rr.addWidget(button("Evidence report…", self.evidence_report))
        rr.addStretch(1)
        rl.addLayout(rr)
        self.ready_banner = Banner()
        rl.addWidget(self.ready_banner)
        self.checks = checks_list([])
        self.checks.itemDoubleClicked.connect(self._check_clicked)
        rl.addWidget(self.checks, 2)
        self.cov = make_table(["Class", "Train", "Val", "Test", "Images"], stretch_col=0)
        rl.addWidget(self.cov, 2)
        side.addTab(rd, "Readiness")
        # versions
        vv = QWidget()
        vl = QVBoxLayout(vv)
        self.versions = make_table(["Version", "Created", "Images", "Train/Val/Test", "Classes", "Trainable", "Note"], 6)
        vl.addWidget(self.versions, 1)
        vr = QHBoxLayout()
        vr.addWidget(button("Train with this version", self.train_version, "primary"))
        vr.addWidget(button("Evaluate a model on it", self.eval_version))
        vr.addStretch(1)
        vl.addLayout(vr)
        side.addTab(vv, "Versions")
        # recorded cycles (evaluation videos)
        vc = QWidget()
        vcl = QVBoxLayout(vc)
        self.vids = make_table(["Video", "Variant", "True packet list", "Frames", "Group"], 2)
        vcl.addWidget(self.vids, 1)
        hint = QLabel("Each video = ONE complete packing cycle with its TRUE packet list. They are run through the "
                      "live engine during evaluation; videos whose frames were trained on count as training data, not "
                      "evidence.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        vcl.addWidget(hint)
        vrr = QHBoxLayout()
        vrr.addWidget(button("Import recorded cycle…", self.import_video, "primary"))
        vrr.addStretch(1)
        vcl.addLayout(vrr)
        side.addTab(vc, "Recorded cycles")
        self.side = side
        split.addWidget(side)
        split.setSizes([860, 460])
        self.root.addWidget(split, 1)
        self._thumb_task = None
        self._items = []
        self.readiness = None

    # ================================================================ refresh
    def refresh(self):
        self.selector.reload()
        cur = self.f_packet.currentData()
        self.f_packet.blockSignals(True)
        self.f_packet.clear()
        self.f_packet.addItem("All packets", "")
        for pt in self.ctx.p.catalog.list_packet_types():
            self.f_packet.addItem(f"{pt['code']} {pt['name']}", pt["id"])
        self.f_packet.setCurrentIndex(max(0, self.f_packet.findData(cur)))
        self.f_packet.blockSignals(False)
        self._fill_grid()
        self._fill_versions()
        self._fill_videos()
        self.cls_lbl.setText("Target classes (deployed model order + recipe classes it lacks): "
                             + ", ".join(self.ctx.p.workflow.training_classes()) or "none")

    def _filtered(self):
        pid, vid = self.selector.value()
        imgs = self.ctx.p.datasets.list_images(product_id=pid or None, variant_id=vid or None,
                                               packet_type_id=self.f_packet.currentData() or None,
                                               status=self.f_status.currentData() or None,
                                               split=self.f_split.currentData() or None)
        t = self.f_text.text().strip().lower()
        return [m for m in imgs if t in m["original_name"].lower()] if t else imgs

    def _fill_grid(self):
        if self._thumb_task is not None:
            self._thumb_task.cancelled = True
        ds = self.ctx.p.datasets
        imgs = self._filtered()
        st = ds.stats(imgs)
        self.k_total.set(st["total"])
        self.k_done.set(f"{st['annotated']} / {st['negative']}")
        self.k_rem.set(st["remaining"])
        self.k_inv.set(st["invalid"])
        self.k_boxes.set(st["boxes"])
        self.grid.clear()
        self._items = []
        placeholder = QPixmap(150, 112)
        placeholder.fill(QColor("#cbd5e1"))
        ph = QIcon(placeholder)
        for m in imgs:
            s = ds.status_of(m["id"])
            it = QListWidgetItem(ph, f"{m['original_name'][:22]}\n{s} · {m['split']}")
            it.setData(Qt.UserRole, m["id"])
            fg, bg = STATUS_COLORS[STATUS_ROLE.get(s, "neutral")]
            it.setBackground(QColor(bg))
            it.setToolTip(m["original_name"])
            self.grid.addItem(it)
            self._items.append(it)
        self.grid_msg.setText(f"{len(imgs)} image(s). Double-click to annotate. Image count alone does not make a "
                              "dataset ready - see the Readiness tab." if imgs else
                              "No images match. Import images, a YOLO dataset, or capture from a camera.")
        ids = [m["id"] for m in imgs]
        items = list(self._items)

        def make_thumbs(progress=None, cancel=None):
            for i, image_id in enumerate(ids):
                if cancel and cancel():
                    return
                try:
                    ds.thumbnail(image_id)
                except Exception:
                    pass
                progress(i + 1, len(ids))

        def on_thumb(i, _n):
            it = items[i - 1]
            try:
                if it.listWidget() is self.grid:
                    p = ds.root / "thumbs" / f"{ids[i - 1]}.jpg"
                    if p.exists():
                        it.setIcon(QIcon(str(p)))
            except RuntimeError:
                pass                                       # item deleted by a newer refresh
        self._thumb_task = run_task(make_thumbs, on_progress=on_thumb) if ids else None
        self._show_selected()

    def _fill_videos(self):
        names = {(p["id"], v["id"]): f"{p['name']} / {v['name']}" for p, v in self.ctx.p.catalog.variants()}
        vs = self.ctx.p.datasets.list_videos()
        fill_table(self.vids, [[v["original_name"], names.get((v.get("product_id"), v.get("variant_id")), "-"),
                                ", ".join(f"{k} x{q}" for k, q in v["true_counts"].items()),
                                f"{v['frames']} @ {v['fps']}", v.get("group")] for v in vs], [v["id"] for v in vs])

    def import_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Recorded packing cycle", "", "Video (*.mp4 *.avi *.mov *.mkv)")
        if not path:
            return
        d = VideoImportDialog(self, self.ctx, path)
        if d.exec() != QDialog.Accepted:
            return
        v = d.values()
        try:
            self.ctx.p.datasets.import_video(path, v["product_id"], v["variant_id"], v["true_counts"], v["group"],
                                             notes=v["notes"])
        except Exception as e:
            return error(self, "Cannot import video", e)
        self.ctx.changed.emit("dataset")

    def evidence_report(self):
        from ...reports import evidence_report
        self.ready_banner.show_msg("Building the evidence report (hashing images on first use) …", "info")

        def done(r):
            self.ready_banner.show_msg("Evidence report saved: " + r["path"], "info")
            MarkdownDialog(self, "Evidence report", Path(r["path"]).read_text(encoding="utf-8"), r["path"]).exec()
        run_task(evidence_report, self.ctx.p, on_done=done, on_error=lambda m: error(self, "Evidence report failed", m))

    def _fill_versions(self):
        vs = self.ctx.p.datasets.list_versions()
        rows = [[f"v{v['version']}", v["created_at"].replace("T", " "), len(v["images"]),
                 "/".join(str(v["split_counts"].get(s, 0)) for s in SPLITS), len(v["classes"]),
                 "yes" if v["trainable"] else "NO (readiness failed)", v["note"]] for v in reversed(vs)]
        fill_table(self.versions, rows, [v["version"] for v in reversed(vs)],
                   roles={5: lambda t, i: "ok" if t == "yes" else "error"})

    # ================================================================ selection
    def _selected_ids(self):
        return [it.data(Qt.UserRole) for it in self.grid.selectedItems()]

    def _show_selected(self):
        ids = self._selected_ids()
        self.sel_issues.clear()
        if not ids:
            self.sel_info.setText("Select one or more images.")
            return
        ds, cat = self.ctx.p.datasets, self.ctx.p.catalog
        if len(ids) > 1:
            self.sel_info.setText(f"{len(ids)} images selected (tags and split can be edited together).")
            return
        m = ds.get_meta(ids[0])
        a = ds.get_annotation(ids[0])
        prod = ""
        if m.get("product_id"):
            try:
                p, v = cat.get_variant(m["product_id"], m["variant_id"])
                prod = f"{p['name']} / {v['name']}"
            except Exception:
                prod = f"{m['product_id']} / {m.get('variant_id')}"
        pts = []
        for ptid in m.get("packet_type_ids") or []:
            try:
                pt = cat.get_packet_type(ptid)
                pts.append(f"{pt['code']} (r{(m.get('appearance') or {}).get(ptid, '?')})")
            except Exception:
                pts.append(ptid)
        self.sel_info.setText(
            f"<b>{m['original_name']}</b><br>{m['width']}×{m['height']} · split <b>{m['split']}</b> · source "
            f"{m['source']} · imported {m['imported_at'].replace('T', ' ')}<br>Product: {prod or '-'}<br>"
            f"Packets shown: {', '.join(pts) or '-'}<br>Annotation: "
            + (f"<b>{a['status']}</b> r{a['revision']} · {len(a['boxes'])} box(es) · {a['updated_at'].replace('T', ' ')}"
               f" by {a['updated_by']}" if a else "<b>not annotated</b>"))
        issues = (ds.annotation_issues(m, a) + ds.completeness_issues(m, a)) if a else []
        fill_checks(self.sel_issues, [{"level": "blocker", "message": i} for i in issues]
                    or [{"level": "ok" if a else "warning",
                         "message": "annotation valid and complete" if a else "needs annotation"}])

    def annotate(self):
        ids = self._selected_ids()
        order = [it.data(Qt.UserRole) for it in self._items]
        self.ctx.navigate.emit("annotation", {"image_id": ids[0] if ids else None, "image_ids": order})

    def edit_tags(self):
        ids = self._selected_ids()
        if not ids:
            return
        m = self.ctx.p.datasets.get_meta(ids[0])
        d = ImportTagsDialog(self, self.ctx, f"Edit tags of {len(ids)} image(s)", preset=m)
        d.split.setEnabled(False)
        if d.exec() != QDialog.Accepted:
            return
        tags, _ = d.values()
        try:
            self.ctx.p.datasets.update_tags(ids, **tags)
        except Exception as e:
            return error(self, "Cannot update tags", e)
        self.ctx.changed.emit("dataset")

    def set_split(self):
        from PySide6.QtWidgets import QInputDialog
        ids = self._selected_ids()
        if not ids:
            return
        s, ok = QInputDialog.getItem(self, "Set split", f"Split for {len(ids)} image(s):", list(SPLITS), 0, False)
        if ok:
            try:
                self.ctx.p.datasets.update_tags(ids, split=s)
            except Exception as e:
                return error(self, "Cannot change split", e)
            self.ctx.changed.emit("dataset")

    def delete(self):
        ids = self._selected_ids()
        if not ids:
            return
        if confirm(self, "Delete images", f"Delete {len(ids)} image(s) and their annotations from the dataset? "
                   "Images that belong to a dataset version cannot be deleted.", True):
            try:
                self.ctx.p.datasets.delete_images(ids)
            except Exception as e:
                return error(self, "Cannot delete", e)
            self.ctx.changed.emit("dataset")

    # ================================================================ import / capture
    def _progress_dialog(self, title):
        prog = QProgressDialog(title, "Cancel", 0, 0, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.show()
        return prog

    def _run_import(self, fn, *args, title="Importing …", **kw):
        prog = self._progress_dialog(title)

        def done(res):
            prog.close()
            self.ctx.changed.emit("dataset")
            n = len(res["imported"])
            msg = f"{n} image(s) imported, {len(res['duplicates'])} duplicate(s) skipped"
            if "annotated" in res:
                msg += f"\n{res['annotated']} with labels, {res['negative']} negative, {res['unannotated']} unannotated"
            if res["errors"]:
                msg += f"\n{len(res['errors'])} error(s):\n" + "\n".join(res["errors"][:10])
            if res.get("cancelled"):
                msg += "\n(cancelled)"
            (error if res["errors"] and not n else info)(self, "Import", msg)

        def fail(m):
            prog.close()
            error(self, "Import failed", m)

        def progress(i, n):
            prog.setMaximum(n)
            prog.setValue(i)
        task = run_task(fn, *args, on_done=done, on_error=fail, on_progress=progress, **kw)
        prog.canceled.connect(lambda: setattr(task, "cancelled", True))

    def import_images(self, preset=None):
        files, _ = QFileDialog.getOpenFileNames(self, "Import images", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if not files:
            return
        pid, vid = self.selector.value()
        d = ImportTagsDialog(self, self.ctx, n_files=len(files),
                             preset=preset or {"product_id": pid or None, "variant_id": vid or None})
        if d.exec() != QDialog.Accepted:
            return
        tags, split = d.values()
        self._run_import(self.ctx.p.datasets.import_images, files, tags, split)

    def import_yolo(self):
        folder = QFileDialog.getExistingDirectory(self, "YOLO dataset folder (with data.yaml)")
        if not folder:
            return
        pid, vid = self.selector.value()
        reg = confirm(self, "Unknown classes", "Register classes from data.yaml that the platform does not know yet?\n"
                      "(No = refuse the import if unknown classes are found.)")
        tags = {"product_id": pid or None, "variant_id": vid or None} if pid and vid else {}
        variant_of = {}
        for p, v in self.ctx.p.catalog.variants():
            variant_of.setdefault(p["code"], (p["id"], v["id"]))
        self._run_import(self.ctx.p.datasets.import_yolo_dataset, folder, tags, register_unknown_classes=reg,
                         product_by_manifest=variant_of, title="Importing YOLO dataset (labels are converted, "
                         "not generated) …")

    def capture(self):
        d = CaptureDialog(self, int(self.ctx.p.cfg["camera"]["default_index"]))
        d.exec()
        frames = d.frames()
        if not frames:
            return
        pid, vid = self.selector.value()
        t = ImportTagsDialog(self, self.ctx, f"Tags for {len(frames)} captured frame(s)",
                             preset={"product_id": pid or None, "variant_id": vid or None})
        if t.exec() != QDialog.Accepted:
            return
        tags, split = t.values()
        ds = self.ctx.p.datasets

        def add_all(progress=None, cancel=None):
            res = {"imported": [], "duplicates": [], "errors": []}
            for i, f in enumerate(frames):
                try:
                    res["imported"].append(ds.add_frame(f, tags, split))
                except Exception as e:
                    res["errors"].append(str(e))
                progress(i + 1, len(frames))
            return res
        self._run_import(add_all, title="Saving captured frames …")

    # ================================================================ readiness / versions
    def check_readiness(self):
        p = self.ctx.p
        classes = p.workflow.training_classes()
        variants, apps = p.workflow.readiness_context()
        self.ready_banner.show_msg("Checking …", "info")

        def done(rep):
            self.readiness = rep
            fill_checks(self.checks, rep["checks"])
            pcs = rep["per_class"]
            fill_table(self.cov, [[c, v["train"], v["val"], v["test"], v["images"]] for c, v in pcs.items()],
                       roles={1: lambda n, i: "error" if n < p.cfg["readiness"]["min_train_instances_per_class"] else None,
                              2: lambda n, i: "error" if n < p.cfg["readiness"]["min_val_instances_per_class"] else None})
            self.ready_banner.show_msg(
                f"READY for training: {rep['usable_images']} usable images, {len(rep['classes'])} classes" if rep["passed"]
                else "NOT READY - resolve the blockers (✖). Double-click a check to filter its images.",
                "ok" if rep["passed"] else "error")
        run_task(p.datasets.readiness, classes, variants, apps, on_done=done,
                 on_error=lambda m: self.ready_banner.show_msg(m, "error"))

    def _check_clicked(self, item):
        c = item.data(Qt.UserRole)
        if c and c.get("images"):
            ids = set(c["images"])
            for it in self._items:
                it.setHidden(it.data(Qt.UserRole) not in ids)
            self.grid_msg.setText(f"Showing {len(ids)} image(s) of check '{c['check']}' (change a filter to reset).")

    def create_version(self):
        from PySide6.QtWidgets import QInputDialog
        p = self.ctx.p
        classes = p.workflow.training_classes()
        if not classes:
            return info(self, "No classes", "Define packet types / recipes first.")
        note, ok = QInputDialog.getText(self, "Create dataset version",
                                        f"Freeze all valid, complete annotations for {len(classes)} classes.\nNote:")
        if not ok:
            return
        variants, apps = p.workflow.readiness_context()

        def done(v):
            self.ctx.changed.emit("dataset")
            info(self, "Dataset version", f"Version v{v['version']} created with {len(v['images'])} images. "
                 + ("It passed the readiness checks and can be trained." if v["trainable"] else
                    "It did NOT pass the readiness checks: it can be evaluated on but not trained."))
        run_task(p.datasets.create_version, classes, note, variants, apps, on_done=done,
                 on_error=lambda m: error(self, "Cannot create version", m))

    def train_version(self):
        v = selected_data(self.versions)
        if v is None:
            return info(self, "Select a version", "Select a dataset version.")
        self.ctx.navigate.emit("training", {"dataset_version": v})

    def eval_version(self):
        v = selected_data(self.versions)
        if v is None:
            return info(self, "Select a version", "Select a dataset version.")
        self.ctx.navigate.emit("evaluation", {"scope": "dataset_version", "version": v})

    # ================================================================ navigation
    def open_with(self, product_id=None, variant_id=None, import_preset=None, **_):
        if product_id:
            self.selector.select(product_id, variant_id)
        if import_preset:
            self.import_images(preset=import_preset)
