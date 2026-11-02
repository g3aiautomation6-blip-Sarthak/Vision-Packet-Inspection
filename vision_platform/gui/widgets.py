"""Reusable GUI building blocks: page header, badges, cards, empty states, selectors, image view, background tasks."""
import inspect
import traceback

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFrame, QGraphicsPixmapItem,
                               QGraphicsScene, QGraphicsView, QHBoxLayout, QHeaderView, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .theme import STATUS_COLORS, STATUS_ROLE


# ==================================================================== background tasks
class _TaskSignals(QObject):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(int, int)


class _Task(QRunnable):
    def __init__(self, fn, args, kwargs, with_progress):
        super().__init__()
        self.fn, self.args, self.kwargs, self.with_progress = fn, args, kwargs, with_progress
        self.signals = _TaskSignals()
        self.cancelled = False

    def _emit(self, sig, *args):
        """Emit unless the application is shutting down (signal object already deleted)."""
        try:
            sig.emit(*args)
        except RuntimeError:
            self.cancelled = True

    def run(self):
        kw = dict(self.kwargs)
        if self.with_progress:
            kw["progress"] = lambda i, n: self._emit(self.signals.progress, int(i), int(n))
            if "cancel" in inspect.signature(self.fn).parameters:
                kw["cancel"] = lambda: self.cancelled
        try:
            res = self.fn(*self.args, **kw)
        except Exception as e:
            if not self.cancelled:
                traceback.print_exc()
            self._emit(self.signals.failed, str(e) or repr(e))
            return
        self._emit(self.signals.done, res)


_running = set()


def cancel_all_tasks(wait_ms=3000):
    """Ask every running background task to stop and wait for the pool (application shutdown)."""
    for t in list(_running):
        t.cancelled = True
    QThreadPool.globalInstance().waitForDone(wait_ms)


def run_task(fn, *args, on_done=None, on_error=None, on_progress=None, **kwargs):
    """Run fn on the thread pool; callbacks run on the GUI thread. Returns the task (task.cancelled = True to ask
    a cancel-aware function to stop)."""
    t = _Task(fn, args, kwargs, with_progress=on_progress is not None)
    _running.add(t)

    def finish(_=None):
        _running.discard(t)
    t.signals.done.connect(lambda r: (finish(), on_done and on_done(r)))
    t.signals.failed.connect(lambda m: (finish(), on_error and on_error(m)))
    if on_progress:
        t.signals.progress.connect(on_progress)
    t.setAutoDelete(False)
    QThreadPool.globalInstance().start(t)
    return t


# ==================================================================== messages
def error(parent, title, message):
    QMessageBox.critical(parent, title, str(message))


def info(parent, title, message):
    QMessageBox.information(parent, title, str(message))


def confirm(parent, title, message, danger=False):
    box = QMessageBox(QMessageBox.Warning if danger else QMessageBox.Question, title, message,
                      QMessageBox.Yes | QMessageBox.Cancel, parent)
    box.setDefaultButton(QMessageBox.Cancel)
    return box.exec() == QMessageBox.Yes


class ReasonDialog(QDialog):
    """Asks for a mandatory reason (approval, rejection, deployment, appearance decisions)."""

    def __init__(self, parent, title, prompt, ok_text="Confirm", danger=False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        lab = QLabel(prompt)
        lab.setWordWrap(True)
        lay.addWidget(lab)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("Reason (required, stored in the audit trail)")
        self.text.setFixedHeight(90)
        lay.addWidget(self.text)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.ok.setText(ok_text)
        self.ok.setObjectName("danger" if danger else "primary")
        self.ok.setEnabled(False)
        self.text.textChanged.connect(lambda: self.ok.setEnabled(bool(self.text.toPlainText().strip())))
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    @staticmethod
    def ask(parent, title, prompt, ok_text="Confirm", danger=False):
        d = ReasonDialog(parent, title, prompt, ok_text, danger)
        return d.text.toPlainText().strip() if d.exec() == QDialog.Accepted else None


# ==================================================================== layout pieces
class Badge(QLabel):
    def __init__(self, text="", role=None):
        super().__init__()
        self.set(text, role)

    def set(self, text, role=None):
        role = role or STATUS_ROLE.get(str(text), "neutral")
        fg, bg = STATUS_COLORS.get(role, STATUS_COLORS["neutral"])
        self.setText(str(text).replace("_", " ").upper() if text else "")
        self.setStyleSheet(f"QLabel {{ color: {fg}; background: {bg}; border-radius: 9px; padding: 2px 9px; "
                           f"font-size: 8.5pt; font-weight: 600; }}")
        self.setVisible(bool(text))


class PageHeader(QWidget):
    def __init__(self, title, subtitle=""):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 6)
        col = QVBoxLayout()
        self.title = QLabel(title)
        self.title.setObjectName("pageTitle")
        self.subtitle = QLabel(subtitle)
        self.subtitle.setObjectName("pageSubtitle")
        self.subtitle.setWordWrap(True)
        col.addWidget(self.title)
        col.addWidget(self.subtitle)
        lay.addLayout(col, 1)
        self.right = QHBoxLayout()
        self.right.setSpacing(8)
        lay.addLayout(self.right)

    def add(self, w):
        self.right.addWidget(w)
        return w


class Card(QFrame):
    def __init__(self, title=None, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(14, 12, 14, 12)
        self.lay.setSpacing(8)
        if title:
            self.head = QHBoxLayout()
            t = QLabel(title)
            t.setObjectName("cardTitle")
            self.head.addWidget(t)
            self.head.addStretch(1)
            self.lay.addLayout(self.head)

    def add(self, w, stretch=0):
        self.lay.addWidget(w, stretch)
        return w


class Kpi(Card):
    def __init__(self, label):
        super().__init__()
        self.value = QLabel("-")
        self.value.setObjectName("kpiValue")
        self.label = QLabel(label)
        self.label.setObjectName("kpiLabel")
        self.label.setWordWrap(True)
        self.add(self.value)
        self.add(self.label)

    def set(self, value, label=None):
        self.value.setText(str(value))
        if label is not None:
            self.label.setText(label)


class EmptyState(QWidget):
    def __init__(self, title, text="", button=None, on_click=None):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.addStretch(1)
        t = QLabel(title)
        t.setAlignment(Qt.AlignCenter)
        t.setStyleSheet("font-size: 13pt; font-weight: 600; color: #334155;")
        self.text = QLabel(text)
        self.text.setAlignment(Qt.AlignCenter)
        self.text.setWordWrap(True)
        self.text.setObjectName("muted")
        lay.addWidget(t)
        lay.addWidget(self.text)
        if button:
            b = QPushButton(button)
            b.setObjectName("primary")
            b.clicked.connect(on_click)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(b)
            row.addStretch(1)
            lay.addLayout(row)
        lay.addStretch(1)


class Banner(QLabel):
    """One-line state message: ok / warning / error / info."""

    def __init__(self):
        super().__init__()
        self.setWordWrap(True)
        self.hide()

    def show_msg(self, text, role="info"):
        if not text:
            self.hide()
            return
        fg, bg = STATUS_COLORS.get(role, STATUS_COLORS["info"])
        self.setStyleSheet(f"QLabel {{ color: {fg}; background: {bg}; border-radius: 4px; padding: 8px 10px; }}")
        self.setText(text)
        self.show()


def make_table(headers, stretch_col=None, select_rows=True):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows if select_rows else QAbstractItemView.SelectItems)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    t.setAlternatingRowColors(False)
    h = t.horizontalHeader()
    h.setSectionResizeMode(QHeaderView.ResizeToContents)
    if stretch_col is not None:
        h.setSectionResizeMode(stretch_col, QHeaderView.Stretch)
    else:
        h.setStretchLastSection(True)
    return t


def fill_table(table, rows, data=None, roles=None):
    """rows: list of lists of cell values. data: per-row payload stored in column 0 (Qt.UserRole).
    roles: {column index: callable(value, row index) -> status role or None} colours that cell like a badge."""
    table.setRowCount(0)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            it = QTableWidgetItem("" if v is None else str(v))
            if roles and c in roles:
                role = roles[c](v, r)
                if role:
                    fg, bg = STATUS_COLORS.get(role, STATUS_COLORS["neutral"])
                    it.setForeground(QColor(fg))
                    it.setBackground(QColor(bg))
            if c == 0 and data is not None:
                it.setData(Qt.UserRole, data[r])
            table.setItem(r, c, it)


def selected_data(table):
    rows = table.selectionModel().selectedRows() if table.selectionModel() else []
    if not rows:
        return None
    it = table.item(rows[0].row(), 0)
    return it.data(Qt.UserRole) if it else None


def checks_list(checks):
    """QListWidget of readiness / quality checks with level icons."""
    w = QListWidget()
    fill_checks(w, checks)
    return w


def fill_checks(w, checks):
    w.clear()
    icon = {"ok": "✔", "warning": "⚠", "blocker": "✖", "error": "✖", "info": "ℹ"}
    role = {"ok": "ok", "warning": "warning", "blocker": "error", "error": "error", "info": "info"}
    for c in checks:
        lvl = c.get("level", "info")
        txt = f"{icon.get(lvl, '•')}  {c.get('check', '').upper() + ': ' if c.get('check') else ''}{c['message']}"
        it = QListWidgetItem(txt)
        fg, bg = STATUS_COLORS[role.get(lvl, "info")]
        it.setForeground(QColor(fg))
        it.setBackground(QColor(bg))
        it.setData(Qt.UserRole, c)
        w.addItem(it)


# ==================================================================== images
def bgr_to_qimage(img):
    img = np.ascontiguousarray(img[:, :, ::-1])
    h, w = img.shape[:2]
    return QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class ImageView(QGraphicsView):
    """Fit-to-view image display with wheel zoom; shows a placeholder text when empty."""

    def __init__(self, placeholder="No image"):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setStyleSheet("QGraphicsView { background: #1b2430; border: 1px solid #0f172a; border-radius: 4px; }")
        self.pix = QGraphicsPixmapItem()
        self.scene().addItem(self.pix)
        self.placeholder = self.scene().addText(placeholder)
        self.placeholder.setDefaultTextColor(QColor("#94a3b8"))
        self._fit = True

    def set_bgr(self, img):
        self.set_pixmap(QPixmap.fromImage(bgr_to_qimage(img)))

    def set_pixmap(self, pm):
        self.placeholder.setVisible(pm is None or pm.isNull())
        self.pix.setPixmap(pm if pm is not None else QPixmap())
        self.scene().setSceneRect(self.pix.boundingRect() if pm is not None and not pm.isNull()
                                  else self.placeholder.boundingRect())
        if self._fit:
            self.fit()

    def set_placeholder(self, text):
        self.placeholder.setPlainText(text)
        self.set_pixmap(None)

    def fit(self):
        r = self.scene().sceneRect()
        if r.width() > 0:
            self.fitInView(r, Qt.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._fit:
            self.fit()

    def wheelEvent(self, e):
        self._fit = False
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.scale(f, f)

    def mouseDoubleClickEvent(self, e):
        self._fit = True
        self.fit()


# ==================================================================== selectors
class ProductVariantSelector(QWidget):
    """Product + variant combo boxes. Emits changed(product_id, variant_id)."""
    changed = Signal(str, str)

    def __init__(self, ctx, allow_all=False):
        super().__init__()
        self.ctx, self.allow_all = ctx, allow_all
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel("Product"))
        self.product = QComboBox()
        self.product.setMinimumWidth(180)
        lay.addWidget(self.product)
        lay.addWidget(QLabel("Variant"))
        self.variant = QComboBox()
        self.variant.setMinimumWidth(130)
        lay.addWidget(self.variant)
        self.product.currentIndexChanged.connect(self._fill_variants)
        self.variant.currentIndexChanged.connect(lambda _: self.changed.emit(*self.value()))
        self._busy = False
        self.reload()

    def reload(self):
        cur = self.value()
        self._busy = True
        self.product.blockSignals(True)
        self.product.clear()
        if self.allow_all:
            self.product.addItem("All products", "")
        for p in self.ctx.p.catalog.list_products():
            self.product.addItem(p["name"], p["id"])
        self.product.blockSignals(False)
        i = self.product.findData(cur[0]) if cur[0] else -1
        self.product.setCurrentIndex(max(0, i))
        self._fill_variants()
        if cur[1]:
            j = self.variant.findData(cur[1])
            if j >= 0:
                self.variant.setCurrentIndex(j)
        self._busy = False

    def _fill_variants(self, *_):
        pid = self.product.currentData()
        self.variant.blockSignals(True)
        self.variant.clear()
        if self.allow_all:
            self.variant.addItem("All variants", "")
        if pid:
            try:
                for v in self.ctx.p.catalog.get_product(pid)["variants"]:
                    self.variant.addItem(v["name"], v["id"])
            except Exception:
                pass
        self.variant.blockSignals(False)
        self.variant.setEnabled(bool(pid))
        self.changed.emit(*self.value())

    def value(self):
        return (self.product.currentData() or "", self.variant.currentData() or "") if hasattr(self, "variant") else ("", "")

    def select(self, pid, vid=None):
        i = self.product.findData(pid)
        if i >= 0:
            self.product.setCurrentIndex(i)
        if vid:
            j = self.variant.findData(vid)
            if j >= 0:
                self.variant.setCurrentIndex(j)


def hline():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setStyleSheet("color: #dbe2ea;")
    return f


def button(text, slot=None, kind=None, tip=None):
    b = QPushButton(text)
    if kind:
        b.setObjectName(kind)
    if slot:
        b.clicked.connect(slot)
    if tip:
        b.setToolTip(tip)
    return b


class BasePage(QWidget):
    """Pages refresh when shown and when the context says their data changed (lazily, if hidden)."""

    def __init__(self, ctx, title, subtitle=""):
        super().__init__()
        self.ctx = ctx
        self.setObjectName("content")
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(22, 18, 22, 14)
        self.root.setSpacing(10)
        self.header = PageHeader(title, subtitle)
        self.root.addWidget(self.header)
        self._dirty = True
        ctx.changed.connect(self._on_changed)

    def _on_changed(self, what):
        if self.isVisible():
            self.refresh()
        else:
            self._dirty = True

    def showEvent(self, e):
        super().showEvent(e)
        if self._dirty:
            self._dirty = False
            self.refresh()

    def refresh(self):
        pass

    def open_with(self, **kwargs):
        """Navigation entry point with arguments (e.g. product/variant)."""
        pass
