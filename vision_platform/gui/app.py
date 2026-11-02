"""Application shell: sidebar navigation, page stack, status bar, safe shutdown."""
import sys

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QButtonGroup, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
                               QStackedWidget, QVBoxLayout, QWidget)

from .. import __version__
from ..core import Platform
from .pages.annotation import AnnotationPage
from .pages.dashboard import DashboardPage
from .pages.datasets import DatasetsPage
from .pages.evaluation import EvaluationPage
from .pages.inspection import InspectionPage
from .pages.models import ModelsPage
from .pages.products import ProductsPage
from .pages.training import TrainingPage
from .theme import QSS
from .widgets import cancel_all_tasks

NAV = [  # (section, key, label, page class)
    ("OPERATE", "dashboard", "Dashboard", DashboardPage),
    ("OPERATE", "inspection", "Inspection", InspectionPage),
    ("CONFIGURE", "products", "Product Management", ProductsPage),
    ("DATA", "datasets", "Datasets", DatasetsPage),
    ("DATA", "annotation", "Annotation", AnnotationPage),
    ("MODELS", "training", "Training", TrainingPage),
    ("MODELS", "evaluation", "Evaluation", EvaluationPage),
    ("MODELS", "models", "Models && Approval", ModelsPage),
]


class Context(QObject):
    """Shared by all pages: the Platform services + change / navigation signals."""
    changed = Signal(str)                  # "catalog" | "dataset" | "models" | "jobs" | "evaluations" | "all"
    navigate = Signal(str, dict)

    def __init__(self, platform):
        super().__init__()
        self.p = platform


class MainWindow(QMainWindow):
    def __init__(self, platform=None):
        super().__init__()
        self.ctx = Context(platform or Platform())
        self.setWindowTitle(f"Industrial Vision Platform – POC {__version__}")
        self.resize(1500, 920)
        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(220)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 10)
        sl.setSpacing(0)
        b = QLabel("Vision Platform")
        b.setObjectName("brand")
        s = QLabel("Packet inspection · POC phase 1")
        s.setObjectName("brandSub")
        sl.addWidget(b)
        sl.addWidget(s)
        self.stack = QStackedWidget()
        self.pages, self.buttons = {}, {}
        group = QButtonGroup(self)
        section = None
        for sec, key, label, cls in NAV:
            if sec != section:
                h = QLabel(sec)
                h.setObjectName("navSection")
                sl.addWidget(h)
                section = sec
            btn = QPushButton(label)
            btn.setObjectName("nav")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, k=key: self.go(k))
            group.addButton(btn)
            sl.addWidget(btn)
            self.buttons[key] = btn
            page = cls(self.ctx)
            self.pages[key] = page
            self.stack.addWidget(page)
        sl.addStretch(1)
        ok, msg = self.ctx.p.engine_status()
        eng = QLabel(("● POC2 engine connected" if ok else "● POC2 engine missing") + "\n● CPU only · offline")
        eng.setStyleSheet(f"color: {'#7ee2a8' if ok else '#f59e9e'}; padding: 8px 18px; font-size: 8.5pt;")
        eng.setToolTip(msg)
        sl.addWidget(eng)
        lay.addWidget(side)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.status_model = QLabel()
        self.status_job = QLabel()
        self.status_ws = QLabel(f"Workspace: {self.ctx.p.ws.root}")
        for w in (self.status_model, self.status_job):
            self.statusBar().addWidget(w)
        self.statusBar().addPermanentWidget(self.status_ws)
        self.ctx.navigate.connect(self.go)
        self.ctx.changed.connect(lambda _: self._status())
        self._status()
        t = QTimer(self)
        t.timeout.connect(self._status)
        t.start(5000)
        self.go("dashboard")

    def go(self, key, args=None):
        if self.stack.currentWidget() is self.pages["annotation"] and key != "annotation":
            if not self.pages["annotation"]._confirm_leave():
                self.buttons["annotation"].setChecked(True)
                return
            self.pages["annotation"].dirty = False
        self.buttons[key].setChecked(True)
        self.stack.setCurrentWidget(self.pages[key])
        if args:
            self.pages[key].open_with(**args)

    def _status(self):
        p = self.ctx.p
        try:
            dep = p.models.deployed_model()
            self.status_model.setText(f"Deployed model: {dep['name']} v{dep['version']}" if dep
                                      else "Deployed model: none")
            job = p.training.running_job()
            self.status_job.setText(f"   Training: {job['name']} (running, low priority)" if job else "   Training: idle")
        except Exception as e:
            self.status_model.setText(f"status error: {e}")

    def closeEvent(self, e):
        if self.pages["annotation"].has_unsaved() and not self.pages["annotation"]._confirm_leave():
            e.ignore()
            return
        job = self.ctx.p.training.running_job()
        if job and QMessageBox.question(
                self, "Training running", "A training job is running. Closing the application cancels it "
                "(no model is registered).\nClose anyway?") != QMessageBox.Yes:
            e.ignore()
            return
        if job:
            try:
                self.ctx.p.training.cancel(job["id"], wait_s=5)
            except Exception:
                pass
        self.ctx.p.inspection.close_live()
        cancel_all_tasks()
        e.accept()


def main(argv=None):
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Industrial Vision Platform")
    app.setStyle("Fusion")
    app.setStyleSheet(QSS)
    app.setAttribute(Qt.AA_DontShowIconsInMenus, True)
    w = MainWindow()
    w.show()
    return app.exec()
