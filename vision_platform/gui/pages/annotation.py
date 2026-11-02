"""Bounding-box annotation (the existing model task is detection).

Canvas: drag on empty image area = new box of the current class; click a box = select, drag = move, drag a corner =
resize; Delete = remove; choosing a class while boxes are selected re-labels them. Wheel = zoom, double-click = fit.
Saving creates a new annotation revision (the previous one is kept in history). Nothing is saved without Save;
leaving an image with unsaved edits asks first. No boxes are ever proposed or generated automatically.
"""
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QDialog, QGraphicsItem, QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem,
                               QGraphicsView, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QSplitter, QVBoxLayout, QWidget)

from ...services.datasets import AnnotationConflict
from ...services.inference import class_color_bgr
from ..dialogs import ClassDialog
from ..widgets import Banner, BasePage, Card, button, error, fill_table, info, make_table


def class_qcolor(name):
    b, g, r = class_color_bgr(name)
    return QColor(r, g, b)


class BoxItem(QGraphicsRectItem):
    HANDLE = 10.0

    def __init__(self, rect, class_name, canvas):
        super().__init__(rect)
        self.canvas = canvas
        self.setFlags(QGraphicsItem.ItemIsSelectable | QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemSendsGeometryChanges)
        self.label = QGraphicsSimpleTextItem(self)
        self._resize = None
        self.set_class(class_name)

    def set_class(self, name):
        self.class_name = name
        c = class_qcolor(name)
        self.setPen(QPen(c, 0))
        self.setBrush(QBrush(QColor(c.red(), c.green(), c.blue(), 40)))
        self.label.setText(name)
        self.label.setBrush(QBrush(c))
        self._place_label()

    def _place_label(self):
        r = self.rect()
        self.label.setPos(r.left() + 2, r.top() - self.label.boundingRect().height() * self.label.scale() - 1)

    def paint(self, painter, option, widget=None):
        pen = QPen(self.pen())
        pen.setCosmetic(True)
        pen.setWidth(3 if self.isSelected() else 2)
        if self.isSelected():
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(self.brush())
        painter.drawRect(self.rect())

    def scene_rect(self):
        return self.mapRectToScene(self.rect()).normalized()

    def _corner_at(self, pos):
        r = self.rect()
        tol = self.HANDLE / max(1e-6, self.canvas.transform().m11())
        for name, pt in (("tl", r.topLeft()), ("tr", r.topRight()), ("bl", r.bottomLeft()), ("br", r.bottomRight())):
            if abs(pos.x() - pt.x()) <= tol and abs(pos.y() - pt.y()) <= tol:
                return name
        return None

    def mousePressEvent(self, e):
        self._resize = self._corner_at(e.pos()) if e.button() == Qt.LeftButton else None
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._resize:
            r = QRectF(self.rect())
            p = e.pos()
            if "l" in self._resize:
                r.setLeft(p.x())
            if "r" in self._resize:
                r.setRight(p.x())
            if "t" in self._resize:
                r.setTop(p.y())
            if "b" in self._resize:
                r.setBottom(p.y())
            self.prepareGeometryChange()
            self.setRect(r.normalized())
            self._place_label()
            self.canvas.changed.emit()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        self._resize = None
        super().mouseReleaseEvent(e)
        self.canvas.changed.emit()


class AnnotationCanvas(QGraphicsView):
    changed = Signal()
    selection = Signal()

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setStyleSheet("QGraphicsView { background: #1b2430; border: 1px solid #0f172a; }")
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.pix = self.scene().addPixmap(QPixmap())
        self.pix.setZValue(-1)
        self.current_class = None
        self._draw_start, self._draw_item = None, None
        self.img_w = self.img_h = 0
        self.scene().selectionChanged.connect(self.selection.emit)

    def load(self, pixmap, boxes):
        for it in self.boxes():
            self.scene().removeItem(it)
        self.pix.setPixmap(pixmap)
        self.img_w, self.img_h = pixmap.width(), pixmap.height()
        self.scene().setSceneRect(QRectF(0, 0, self.img_w, self.img_h))
        for b in boxes:
            self._add(QRectF(QPointF(b["x1"], b["y1"]), QPointF(b["x2"], b["y2"])), b["class_name"])
        self.fit()

    def _add(self, rect, cls):
        it = BoxItem(rect, cls, self)
        it.label.setScale(max(1.0, self.img_w / 900))
        it._place_label()
        self.scene().addItem(it)
        return it

    def boxes(self):
        return [i for i in self.scene().items() if isinstance(i, BoxItem)]

    def box_dicts(self):
        out = []
        for it in sorted(self.boxes(), key=lambda i: (i.scene_rect().top(), i.scene_rect().left())):
            r = it.scene_rect()
            x1, y1 = max(0.0, r.left()), max(0.0, r.top())
            x2, y2 = min(float(self.img_w), r.right()), min(float(self.img_h), r.bottom())
            out.append({"class_name": it.class_name, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        return out

    def fit(self):
        if self.img_w:
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.scale(f, f)

    def mouseDoubleClickEvent(self, e):
        if not isinstance(self.itemAt(e.position().toPoint()), BoxItem):
            self.fit()
        else:
            super().mouseDoubleClickEvent(e)

    def mousePressEvent(self, e):
        item = self.itemAt(e.position().toPoint())
        if e.button() == Qt.LeftButton and not isinstance(item, (BoxItem, QGraphicsSimpleTextItem)) and self.img_w:
            if not self.current_class:
                self.parent().window().statusBar().showMessage("Select a class before drawing a box", 4000)
                return
            self.scene().clearSelection()
            p = self.mapToScene(e.position().toPoint())
            p = QPointF(min(max(p.x(), 0), self.img_w), min(max(p.y(), 0), self.img_h))
            self._draw_start = p
            self._draw_item = self._add(QRectF(p, p), self.current_class)
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._draw_item is not None:
            p = self.mapToScene(e.position().toPoint())
            p = QPointF(min(max(p.x(), 0), self.img_w), min(max(p.y(), 0), self.img_h))
            self._draw_item.setRect(QRectF(self._draw_start, p).normalized())
            self._draw_item._place_label()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._draw_item is not None:
            r = self._draw_item.rect()
            if r.width() < 4 or r.height() < 4:           # a click, not a box
                self.scene().removeItem(self._draw_item)
            else:
                self._draw_item.setSelected(True)
                self.changed.emit()
            self._draw_item = self._draw_start = None
            return
        super().mouseReleaseEvent(e)

    def delete_selected(self):
        sel = [i for i in self.scene().selectedItems() if isinstance(i, BoxItem)]
        for it in sel:
            self.scene().removeItem(it)
        if sel:
            self.changed.emit()

    def relabel_selected(self, cls):
        sel = [i for i in self.scene().selectedItems() if isinstance(i, BoxItem)]
        for it in sel:
            it.set_class(cls)
        if sel:
            self.changed.emit()
        return len(sel)


class AnnotationPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Annotation", "Draw bounding boxes for every packet / defect class visible in the image. "
                         "Saving creates a new annotation revision; earlier revisions are kept.")
        self.ids, self.cur, self.loaded, self.dirty = [], None, None, False
        split = QSplitter()
        left = Card("Images")
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._row_changed)
        left.add(self.list, 1)
        self.list_info = QLabel("")
        self.list_info.setObjectName("muted")
        left.add(self.list_info)
        split.addWidget(left)

        mid = QWidget()
        ml = QVBoxLayout(mid)
        ml.setContentsMargins(0, 0, 0, 0)
        self.canvas = AnnotationCanvas()
        self.canvas.changed.connect(self._changed)
        self.canvas.selection.connect(self._sync_box_table)
        ml.addWidget(self.canvas, 1)
        self.state = Banner()
        ml.addWidget(self.state)
        nav = QHBoxLayout()
        nav.addWidget(button("◀ Previous", self.prev))
        nav.addWidget(button("Next ▶", self.next))
        nav.addStretch(1)
        self.save_btn = button("Save  (Ctrl+S)", self.save, "primary")
        nav.addWidget(self.save_btn)
        nav.addWidget(button("Save && next", lambda: self.save() and self.next()))
        nav.addWidget(button("Mark negative (no objects)", self.save_negative))
        nav.addWidget(button("Revert", self.revert, "danger"))
        ml.addLayout(nav)
        split.addWidget(mid)

        right = QWidget()
        right.setMinimumWidth(300)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        cc = Card("Classes")
        self.classes = QListWidget()
        self.classes.currentItemChanged.connect(self._class_changed)
        cc.add(self.classes, 1)
        hint = QLabel("★ = expected by this image's recipe. Keys 1-9 select a class; selecting a class while boxes are "
                      "selected re-labels them.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        cc.add(hint)
        cc.add(button("+ Defect / other class…", self.add_class))
        rl.addWidget(cc, 2)
        bc = Card("Boxes")
        self.box_table = make_table(["Class", "x1", "y1", "x2", "y2"], stretch_col=0)
        bc.add(self.box_table, 1)
        bc.add(button("Delete selected box  (Del)", self.canvas.delete_selected, "danger"))
        rl.addWidget(bc, 2)
        ic = Card("Annotation")
        self.ann_info = QLabel("")
        self.ann_info.setWordWrap(True)
        ic.add(self.ann_info)
        self.issues = Banner()
        ic.add(self.issues)
        rl.addWidget(ic, 1)
        split.addWidget(right)
        split.setSizes([240, 900, 320])
        self.root.addWidget(split, 1)

        QShortcut(QKeySequence.Save, self, self.save)
        QShortcut(QKeySequence.Delete, self, self.canvas.delete_selected)
        QShortcut(QKeySequence(Qt.Key_PageDown), self, self.next)
        QShortcut(QKeySequence(Qt.Key_PageUp), self, self.prev)
        for i in range(9):
            QShortcut(QKeySequence(str(i + 1)), self, lambda i=i: self._pick_class(i))

    # ================================================================ data
    def refresh(self):
        if not self.ids:
            imgs = self.ctx.p.datasets.list_images()
            un = [m["id"] for m in imgs if self.ctx.p.datasets.status_of(m["id"]) == "unannotated"]
            self.ids = un + [m["id"] for m in imgs if m["id"] not in set(un)]
        self._fill_list()
        self._fill_classes()
        if self.cur is None and self.ids:
            self.list.setCurrentRow(0)
        elif not self.ids:
            self.state.show_msg("No images in the dataset - import images in Datasets first.", "info")

    def open_with(self, image_id=None, image_ids=None, **_):
        if not self._confirm_leave():
            return
        self.dirty = False
        if image_ids:
            self.ids = list(image_ids)
        self.cur = None
        self._fill_list()
        self._fill_classes()
        if image_id and image_id in self.ids:
            self.list.setCurrentRow(self.ids.index(image_id))
        elif self.ids:
            self.list.setCurrentRow(0)

    def _fill_list(self):
        ds = self.ctx.p.datasets
        self.list.blockSignals(True)
        self.list.clear()
        keep = []
        for image_id in self.ids:
            try:
                m = ds.get_meta(image_id)
            except Exception:
                continue
            keep.append(image_id)
            st = ds.status_of(image_id)
            it = QListWidgetItem({"annotated": "✔ ", "negative": "∅ ", "unannotated": "○ "}[st] + m["original_name"])
            it.setForeground(QColor({"annotated": "#15803d", "negative": "#475569", "unannotated": "#b45309"}[st]))
            self.list.addItem(it)
        self.ids = keep
        if self.cur in self.ids:
            self.list.setCurrentRow(self.ids.index(self.cur))
        self.list.blockSignals(False)
        done = sum(1 for i in self.ids if ds.status_of(i) != "unannotated")
        self.list_info.setText(f"{done} / {len(self.ids)} done in this list")

    def _fill_classes(self):
        cur = self.canvas.current_class
        expected = set()
        if self.cur:
            m = self.ctx.p.datasets.get_meta(self.cur)
            if m.get("product_id") and m.get("variant_id"):
                try:
                    cat = self.ctx.p.catalog
                    r = cat.active_revision(m["product_id"], m["variant_id"]) or cat.latest_revision(m["product_id"],
                                                                                                    m["variant_id"])
                    expected = set(cat.expected_counts(r)) if r else set()
                except Exception:
                    pass
        self.classes.blockSignals(True)
        self.classes.clear()
        classes = sorted(self.ctx.p.catalog.list_classes(), key=lambda c: (c["name"] not in expected, c["name"]))
        for i, c in enumerate(classes):
            pre = f"{i + 1}  " if i < 9 else "    "
            it = QListWidgetItem(f"{pre}{'★ ' if c['name'] in expected else ''}{c['name']}"
                                 + ("  (defect)" if c["kind"] == "defect" else ""))
            it.setData(Qt.UserRole, c["name"])
            it.setForeground(class_qcolor(c["name"]))
            self.classes.addItem(it)
            if c["name"] == cur:
                self.classes.setCurrentItem(it)
        self.classes.blockSignals(False)
        if self.classes.currentItem() is None and self.classes.count():
            self.classes.setCurrentRow(0)
            self.canvas.current_class = self.classes.item(0).data(Qt.UserRole)

    def _pick_class(self, i):
        if i < self.classes.count():
            self.classes.setCurrentRow(i)

    def _class_changed(self, cur, _prev):
        if cur is None:
            return
        self.canvas.current_class = cur.data(Qt.UserRole)
        self.canvas.relabel_selected(self.canvas.current_class)

    def add_class(self):
        d = ClassDialog(self)
        if d.exec() != QDialog.Accepted:
            return
        try:
            self.ctx.p.catalog.add_class(**d.values())
        except Exception as e:
            return error(self, "Cannot add class", e)
        self.ctx.changed.emit("catalog")
        self._fill_classes()

    # ================================================================ image switching
    def _confirm_leave(self):
        if not self.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved annotation", "Save the changes to this image first?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Save:
            return self.save()
        return True

    def _row_changed(self, row):
        if row < 0 or row >= len(self.ids):
            return
        if self.ids[row] == self.cur:
            return
        if not self._confirm_leave():
            self.list.blockSignals(True)
            self.list.setCurrentRow(self.ids.index(self.cur))
            self.list.blockSignals(False)
            return
        self._load(self.ids[row])

    def _load(self, image_id):
        ds = self.ctx.p.datasets
        self.cur = image_id
        m = ds.get_meta(image_id)
        pm = QPixmap(str(ds.image_path(image_id)))
        if pm.isNull():
            self.state.show_msg(f"Cannot read image file {m['file']}", "error")
            return
        self.loaded = ds.get_annotation(image_id)
        self.canvas.load(pm, self.loaded["boxes"] if self.loaded else [])
        self.dirty = False
        self._fill_classes()
        self._update_info()

    def _changed(self):
        self.dirty = True
        self._update_info()

    def _sync_box_table(self):
        self._update_info(table_only=True)

    def _update_info(self, table_only=False):
        if self.cur is None:
            return
        boxes = self.canvas.box_dicts()
        fill_table(self.box_table, [[b["class_name"], round(b["x1"]), round(b["y1"]), round(b["x2"]), round(b["y2"])]
                                    for b in boxes])
        if table_only:
            return
        ds = self.ctx.p.datasets
        m = ds.get_meta(self.cur)
        a = self.loaded
        hist = ds.annotation_history(self.cur)
        self.ann_info.setText(
            f"<b>{m['original_name']}</b> · {m['width']}×{m['height']} · split {m['split']}<br>"
            + (f"Saved: <b>{a['status']}</b> r{a['revision']} ({len(a['boxes'])} boxes) · {a['updated_at'].replace('T', ' ')}"
               f" by {a['updated_by']} · source {a['source']} · {len(hist)} earlier revision(s)"
               if a else "Saved: <b>not annotated</b>"))
        cand = {"status": "annotated" if boxes else "negative", "boxes": boxes}
        errs = ds.annotation_issues(m, cand) if boxes else []
        warn = ds.completeness_issues(m, cand) if boxes else []
        if errs:
            self.issues.show_msg("Validation errors: " + "; ".join(errs), "error")
        elif warn:
            self.issues.show_msg("Incomplete: " + "; ".join(warn) + " (blocks dataset readiness)", "warning")
        else:
            self.issues.show_msg("Valid" if boxes else "No boxes - save as negative only if the image truly shows no "
                                 "packets", "ok" if boxes else "info")
        self.state.show_msg("Unsaved changes" if self.dirty else ("Saved" if a else "Not annotated yet"),
                            "warning" if self.dirty else ("ok" if a else "info"))

    # ================================================================ save / revert
    def _save(self, negative):
        if self.cur is None:
            return False
        boxes = [] if negative else self.canvas.box_dicts()
        if not negative and not boxes:
            info(self, "No boxes", "Draw boxes, or use 'Mark negative' if the image shows none of the classes.")
            return False
        try:
            self.loaded = self.ctx.p.datasets.save_annotation(
                self.cur, boxes, negative, expected_revision=self.loaded["revision"] if self.loaded else None)
        except AnnotationConflict as e:
            error(self, "Conflict", f"{e}\nThe image is reloaded.")
            self._load(self.cur)
            return False
        except Exception as e:
            error(self, "Cannot save", e)
            return False
        if negative:
            self.canvas.load(self.canvas.pix.pixmap(), [])
        self.dirty = False
        self._fill_list()
        self._update_info()
        self.ctx.changed.emit("dataset")
        return True

    def save(self):
        return self._save(False)

    def save_negative(self):
        if self.canvas.boxes() and QMessageBox.question(self, "Mark negative", "Remove all boxes and mark the image as "
                                                         "showing no packets?") != QMessageBox.Yes:
            return
        self._save(True)

    def revert(self):
        if self.cur and self.dirty and QMessageBox.question(self, "Revert", "Discard unsaved changes?") == QMessageBox.Yes:
            self._load(self.cur)

    def next(self):
        r = self.list.currentRow()
        if r + 1 < len(self.ids):
            self.list.setCurrentRow(r + 1)

    def prev(self):
        r = self.list.currentRow()
        if r > 0:
            self.list.setCurrentRow(r - 1)

    def has_unsaved(self):
        return self.dirty
