"""Reusable forms. Dialogs only collect input; the calling page passes it to a service and shows its errors."""
import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPlainTextEdit, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..services.catalog import AUTO_FINISH_CHOICES, CHANGE_TYPES, CLASS_KINDS, DEFAULT_RULES
from .widgets import Banner, ImageView, button


class FormDialog(QDialog):
    def __init__(self, parent, title, width=460):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(width)
        self.lay = QVBoxLayout(self)
        self.form = QFormLayout()
        self.form.setLabelAlignment(Qt.AlignRight)
        self.lay.addLayout(self.form)
        self.msg = Banner()
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.button(QDialogButtonBox.Ok).setObjectName("primary")
        self.bb.accepted.connect(self._accept)
        self.bb.rejected.connect(self.reject)

    def finish_layout(self):
        self.lay.addWidget(self.msg)
        self.lay.addWidget(self.bb)

    def validate(self):
        return None                                        # -> error text or None

    def _accept(self):
        err = self.validate()
        if err:
            self.msg.show_msg(err, "error")
            return
        self.accept()


class ProductDialog(FormDialog):
    def __init__(self, parent, product=None):
        super().__init__(parent, "Edit product" if product else "New product")
        self.name = QLineEdit(product["name"] if product else "")
        self.code = QLineEdit(product["code"] if product else "")
        self.code.setPlaceholderText("short code, e.g. INV-12KW (optional)")
        self.desc = QPlainTextEdit(product.get("description", "") if product else "")
        self.desc.setFixedHeight(70)
        self.form.addRow("Name *", self.name)
        self.form.addRow("Code", self.code)
        if product:
            self.code.setEnabled(False)
            self.code.setToolTip("the code is the product's permanent id")
        self.form.addRow("Description", self.desc)
        self.variant = None
        if not product:
            self.variant = QLineEdit("Standard")
            self.form.addRow("First variant *", self.variant)
        self.finish_layout()

    def validate(self):
        if not self.name.text().strip():
            return "Name is required"
        if self.variant is not None and not self.variant.text().strip():
            return "A product needs at least one variant"

    def values(self):
        return {"name": self.name.text().strip(), "code": self.code.text().strip(),
                "description": self.desc.toPlainText().strip(),
                **({"variant_name": self.variant.text().strip()} if self.variant is not None else {})}


class VariantDialog(FormDialog):
    def __init__(self, parent, variant=None):
        super().__init__(parent, "Edit variant" if variant else "New variant")
        self.name = QLineEdit(variant["name"] if variant else "")
        self.code = QLineEdit(variant["code"] if variant else "")
        self.desc = QPlainTextEdit(variant.get("description", "") if variant else "")
        self.desc.setFixedHeight(60)
        self.form.addRow("Name *", self.name)
        self.form.addRow("Code", self.code)
        if variant:
            self.code.setEnabled(False)
        self.form.addRow("Description", self.desc)
        self.finish_layout()

    def validate(self):
        if not self.name.text().strip():
            return "Name is required"

    def values(self):
        return {"name": self.name.text().strip(), "code": self.code.text().strip(),
                "description": self.desc.toPlainText().strip()}


class PacketTypeDialog(FormDialog):
    def __init__(self, parent, packet_type=None):
        super().__init__(parent, "Edit packet type" if packet_type else "New packet type", 520)
        pt = packet_type or {}
        self.code = QLineEdit(pt.get("code", ""))
        self.code.setPlaceholderText("operator label, e.g. P9")
        self.name = QLineEdit(pt.get("name", ""))
        self.cls = QLineEdit(pt.get("class_name", ""))
        self.cls.setPlaceholderText("model class, e.g. P9_12KW (one word)")
        self.desc = QLineEdit(pt.get("description", ""))
        self.form.addRow("Code *", self.code)
        self.form.addRow("Name *", self.name)
        self.form.addRow("Model class *", self.cls)
        self.form.addRow("Description", self.desc)
        self.colour = QLineEdit()
        self.shape = QLineEdit()
        self.packaging = QLineEdit()
        if packet_type:
            self.cls.setEnabled(False)
            self.cls.setToolTip("fixed: annotations and models refer to this class")
        else:
            self.form.addRow("Colour", self.colour)
            self.form.addRow("Shape", self.shape)
            self.form.addRow("Packaging", self.packaging)
            hint = QLabel("A new model class is registered automatically. The deployed model will not detect it "
                          "until a candidate is trained, evaluated and approved.")
            hint.setWordWrap(True)
            hint.setObjectName("muted")
            self.lay.addWidget(hint)
        self.finish_layout()

    def validate(self):
        if not self.code.text().strip() or not self.name.text().strip():
            return "Code and name are required"
        c = self.cls.text().strip()
        if not c or " " in c:
            return "Model class must be one word (letters, digits, underscore)"

    def values(self):
        return {"code": self.code.text().strip(), "name": self.name.text().strip(),
                "class_name": self.cls.text().strip(), "description": self.desc.text().strip(),
                "colour": self.colour.text().strip(), "shape": self.shape.text().strip(),
                "packaging": self.packaging.text().strip()}


class AppearanceDialog(FormDialog):
    def __init__(self, parent, packet_type):
        super().__init__(parent, f"Appearance change - {packet_type['code']} {packet_type['name']}", 520)
        self.desc = QPlainTextEdit()
        self.desc.setPlaceholderText("What changed? e.g. bag colour changed from clear to blue")
        self.desc.setFixedHeight(70)
        self.colour = QLineEdit()
        self.shape = QLineEdit()
        self.packaging = QLineEdit()
        self.form.addRow("Change *", self.desc)
        self.form.addRow("New colour", self.colour)
        self.form.addRow("New shape", self.shape)
        self.form.addRow("New packaging", self.packaging)
        hint = QLabel("The new appearance revision starts as PENDING VERIFICATION. Collect images of it, then evaluate "
                      "the deployed model on them; retrain only if it fails the acceptance criteria.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        self.lay.addWidget(hint)
        self.finish_layout()

    def validate(self):
        if not self.desc.toPlainText().strip():
            return "Describe the appearance change"

    def values(self):
        return {"description": self.desc.toPlainText().strip(), "colour": self.colour.text().strip(),
                "shape": self.shape.text().strip(), "packaging": self.packaging.text().strip()}


class ClassDialog(FormDialog):
    def __init__(self, parent):
        super().__init__(parent, "New model class")
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. DEFECT_TORN_BAG")
        self.kind = QComboBox()
        self.kind.addItems(CLASS_KINDS)
        self.kind.setCurrentText("defect")
        self.desc = QLineEdit()
        self.form.addRow("Name *", self.name)
        self.form.addRow("Kind", self.kind)
        self.form.addRow("Description", self.desc)
        hint = QLabel("Packet classes are normally created with their packet type (Product Management). "
                      "Use this for defect classes.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        self.lay.addWidget(hint)
        self.finish_layout()

    def validate(self):
        n = self.name.text().strip()
        if not n or " " in n:
            return "Class name must be one word"

    def values(self):
        return {"name": self.name.text().strip(), "kind": self.kind.currentText(), "description": self.desc.text().strip()}


class RecipeEditorDialog(FormDialog):
    """Packet list (packet type, slot label, expected quantity) + inspection rules + change type / note."""

    def __init__(self, parent, packet_types, revision=None, title="Recipe revision", change_type=None):
        super().__init__(parent, title, 760)
        self.packet_types = packet_types
        r = revision or {}
        self.change = QComboBox()
        for k, v in CHANGE_TYPES.items():
            self.change.addItem(v, k)
        self.change.setCurrentIndex(max(0, self.change.findData(change_type or r.get("change_type") or "other")))
        self.note = QLineEdit(r.get("note", ""))
        self.note.setPlaceholderText("why this revision exists (traceability)")
        self.form.addRow("Change type", self.change)
        self.form.addRow("Note", self.note)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Packet type", "Slot label", "Expected qty"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(240)
        self.lay.addWidget(QLabel("Expected packets"))
        self.lay.addWidget(self.table)
        row = QHBoxLayout()
        row.addWidget(button("+ Add packet", self.add_row))
        row.addWidget(button("Remove selected", self.remove_row, "danger"))
        row.addStretch(1)
        self.lay.addLayout(row)
        rules = {**DEFAULT_RULES, **(r.get("rules") or {})}
        rf = QFormLayout()
        self.min_conf = QDoubleSpinBox()
        self.min_conf.setRange(0.05, 0.99)
        self.min_conf.setSingleStep(0.05)
        self.min_conf.setValue(float(rules["min_confidence"]))
        self.fail_unexp = QCheckBox("FAIL when a packet that is not in the recipe is detected")
        self.fail_unexp.setChecked(bool(rules["fail_on_unexpected"]))
        self.auto_finish = QComboBox()
        for s in AUTO_FINISH_CHOICES:
            self.auto_finish.addItem("off (operator presses FINISH)" if s == 0 else f"{s} s", s)
        self.auto_finish.setCurrentIndex(max(0, self.auto_finish.findData(int(rules["auto_finish_s"]))))
        rf.addRow("Min. detection confidence", self.min_conf)
        rf.addRow("Unexpected packets", self.fail_unexp)
        rf.addRow("Live auto-finish", self.auto_finish)
        self.lay.addWidget(QLabel("Inspection rules"))
        self.lay.addLayout(rf)
        for p in r.get("packets", []):
            self.add_row(p)
        if not r.get("packets"):
            self.add_row()
        self.finish_layout()

    def add_row(self, data=None):
        data = data if isinstance(data, dict) else {}
        i = self.table.rowCount()
        self.table.insertRow(i)
        combo = QComboBox()
        for pt in self.packet_types:
            combo.addItem(f"{pt['code']}  {pt['name']}  [{pt['class_name']}]", pt["id"])
        if data.get("packet_type_id"):
            combo.setCurrentIndex(max(0, combo.findData(data["packet_type_id"])))
        slot = QLineEdit(data.get("slot", ""))
        slot.setPlaceholderText("default: packet code")
        qty = QSpinBox()
        qty.setRange(1, 99)
        qty.setValue(int(data.get("expected_qty", 1)))
        self.table.setCellWidget(i, 0, combo)
        self.table.setCellWidget(i, 1, slot)
        self.table.setCellWidget(i, 2, qty)

    def remove_row(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def packets(self):
        out = []
        for i in range(self.table.rowCount()):
            out.append({"packet_type_id": self.table.cellWidget(i, 0).currentData(),
                        "slot": self.table.cellWidget(i, 1).text().strip() or None,
                        "expected_qty": self.table.cellWidget(i, 2).value()})
        return out

    def validate(self):
        if not self.packet_types:
            return "Create packet types first"
        if not self.packets():
            return "Add at least one packet"
        ids = [p["packet_type_id"] for p in self.packets()]
        if len(ids) != len(set(ids)):
            return "A packet type is listed twice - use the expected quantity instead"

    def values(self):
        return {"packets": self.packets(), "change_type": self.change.currentData(), "note": self.note.text().strip(),
                "rules": {"min_confidence": round(self.min_conf.value(), 3), "fail_on_unexpected": self.fail_unexp.isChecked(),
                          "auto_finish_s": self.auto_finish.currentData()}}


class ImportTagsDialog(FormDialog):
    """Tags for imported / captured images: product variant, packet types shown, appearance revision, split."""

    def __init__(self, parent, ctx, title="Import images", n_files=None, preset=None):
        super().__init__(parent, title, 560)
        self.ctx = ctx
        preset = preset or {}
        if n_files is not None:
            self.lay.insertWidget(0, QLabel(f"{n_files} file(s) selected"))
        self.product = QComboBox()
        self.product.addItem("(none)", "")
        for p in ctx.p.catalog.list_products():
            self.product.addItem(p["name"], p["id"])
        self.variant = QComboBox()
        self.product.currentIndexChanged.connect(self._variants)
        self.form.addRow("Product", self.product)
        self.form.addRow("Variant", self.variant)
        self.packets = QListWidget()
        self.packets.setFixedHeight(170)
        for pt in ctx.p.catalog.list_packet_types():
            cur = next(a for a in pt["appearance_revisions"] if a["rev"] == pt["current_appearance"])
            it = QListWidgetItem(f"{pt['code']}  {pt['name']}   (appearance r{cur['rev']}: {cur['status']})")
            it.setData(Qt.UserRole, pt["id"])
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if pt["id"] in (preset.get("packet_type_ids") or []) else Qt.Unchecked)
            self.packets.addItem(it)
        self.form.addRow("Packets shown", self.packets)
        self.appearance = QCheckBox("Tag checked packets with their CURRENT appearance revision (use for images of a "
                                    "new appearance)")
        self.appearance.setChecked(bool(preset.get("current_appearance")))
        self.form.addRow("", self.appearance)
        self.split = QComboBox()
        for s, t in (("auto", "auto (deterministic 70/15/15 by image hash)"), ("train", "train"), ("val", "val"),
                     ("test", "test")):
            self.split.addItem(t, s)
        self.form.addRow("Split", self.split)
        hint = QLabel("'Packets shown' drives the label-completeness check: every checked packet must get a box. "
                      "Frames of one video belong in one split - choose it explicitly for video frames.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        self.lay.addWidget(hint)
        if preset.get("product_id"):
            self.product.setCurrentIndex(max(0, self.product.findData(preset["product_id"])))
        self._variants()
        if preset.get("variant_id"):
            self.variant.setCurrentIndex(max(0, self.variant.findData(preset["variant_id"])))
        self.finish_layout()

    def _variants(self, *_):
        self.variant.clear()
        pid = self.product.currentData()
        if not pid:
            self.variant.addItem("(none)", "")
            return
        for v in self.ctx.p.catalog.get_product(pid)["variants"]:
            self.variant.addItem(v["name"], v["id"])

    def values(self):
        ptids = [self.packets.item(i).data(Qt.UserRole) for i in range(self.packets.count())
                 if self.packets.item(i).checkState() == Qt.Checked]
        tags = {"product_id": self.product.currentData() or None, "variant_id": self.variant.currentData() or None,
                "packet_type_ids": ptids}
        if self.appearance.isChecked():
            tags["appearance"] = {p: self.ctx.p.catalog.get_packet_type(p)["current_appearance"] for p in ptids}
        return tags, self.split.currentData()


class CaptureDialog(QDialog):
    """Camera preview; CAPTURE adds the current frame to the list returned by frames()."""

    def __init__(self, parent, camera_index=0):
        super().__init__(parent)
        self.setWindowTitle("Capture images from camera")
        self.resize(900, 640)
        lay = QVBoxLayout(self)
        self.view = ImageView("Opening camera ...")
        lay.addWidget(self.view, 1)
        self.msg = Banner()
        lay.addWidget(self.msg)
        row = QHBoxLayout()
        self.idx = QSpinBox()
        self.idx.setRange(0, 9)
        self.idx.setValue(camera_index)
        row.addWidget(QLabel("Camera"))
        row.addWidget(self.idx)
        row.addWidget(button("Open", self.open_camera))
        row.addStretch(1)
        self.count = QLabel("0 captured")
        row.addWidget(self.count)
        self.cap_btn = button("CAPTURE", self.capture, "primary")
        self.cap_btn.setEnabled(False)
        row.addWidget(self.cap_btn)
        row.addWidget(button("Done", self.accept))
        lay.addLayout(row)
        self._frames, self._last, self.cap = [], None, None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        QTimer.singleShot(50, self.open_camera)

    def open_camera(self):
        import cv2
        self.close_camera()
        i = self.idx.value()
        self.cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(i)
        ok = self.cap.isOpened() and self.cap.read()[0]
        if not ok:
            self.close_camera()
            self.view.set_placeholder("Camera unavailable")
            self.msg.show_msg(f"Camera {i} could not be opened or delivers no frames. Connect a camera or import "
                              "image files instead.", "error")
            self.cap_btn.setEnabled(False)
            return
        self.msg.hide()
        self.cap_btn.setEnabled(True)
        self.timer.start(40)

    def _tick(self):
        if self.cap is None:
            return
        ok, f = self.cap.read()
        if ok:
            self._last = f
            self.view.set_bgr(f)

    def capture(self):
        if self._last is not None:
            self._frames.append(self._last.copy())
            self.count.setText(f"{len(self._frames)} captured")

    def frames(self):
        return list(self._frames)

    def close_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def done(self, r):
        self.close_camera()
        super().done(r)


class VideoImportDialog(FormDialog):
    """A recorded packing cycle + its TRUE packet list (what was really placed, incl. deliberate faults)."""

    def __init__(self, parent, ctx, path):
        super().__init__(parent, "Import recorded cycle", 620)
        self.ctx = ctx
        self.lay.insertWidget(0, QLabel(f"File: {path}"))
        self.product = QComboBox()
        for p in ctx.p.catalog.list_products():
            for v in p["variants"]:
                self.product.addItem(f"{p['name']} / {v['name']}", (p["id"], v["id"]))
        self.product.currentIndexChanged.connect(self._fill)
        self.form.addRow("Product variant *", self.product)
        self.group = QLineEdit()
        self.group.setPlaceholderText("recording session / video name (leakage control)")
        self.form.addRow("Recording group", self.group)
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("e.g. fault test: P3 placed twice; lighting; operator")
        self.form.addRow("Notes", self.notes)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Class", "Really placed (qty)"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.lay.addWidget(QLabel("True packet list of this recorded cycle (defaults = the recipe; change it for "
                                  "missing / duplicate fault tests):"))
        self.lay.addWidget(self.table)
        self._fill()
        self.finish_layout()

    def _fill(self, *_):
        sel = self.product.currentData()
        self.table.setRowCount(0)
        if not sel:
            return
        cat = self.ctx.p.catalog
        r = cat.active_revision(*sel) or cat.latest_revision(*sel)
        exp = cat.expected_counts(r) if r else {}
        for c in cat.class_names():
            i = self.table.rowCount()
            self.table.insertRow(i)
            it = QTableWidgetItem(c)
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(i, 0, it)
            sp = QSpinBox()
            sp.setRange(0, 99)
            sp.setValue(int(exp.get(c, 0)))
            self.table.setCellWidget(i, 1, sp)

    def validate(self):
        if not self.product.currentData():
            return "Create a product first"
        if not self.values()["true_counts"]:
            return "The recorded cycle must contain at least one packet"

    def values(self):
        counts = {self.table.item(i, 0).text(): self.table.cellWidget(i, 1).value()
                  for i in range(self.table.rowCount()) if self.table.cellWidget(i, 1).value() > 0}
        pid, vid = self.product.currentData() or (None, None)
        return {"product_id": pid, "variant_id": vid, "true_counts": counts,
                "group": self.group.text().strip() or None, "notes": self.notes.text().strip()}


class MarkdownDialog(QDialog):
    def __init__(self, parent, title, markdown, path=None):
        from PySide6.QtWidgets import QTextEdit
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 720)
        lay = QVBoxLayout(self)
        if path:
            lay.addWidget(QLabel(f"Saved: {path}"))
        t = QTextEdit()
        t.setReadOnly(True)
        t.setMarkdown(markdown)
        lay.addWidget(t, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
