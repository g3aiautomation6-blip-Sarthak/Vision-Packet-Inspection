"""Industrial engineering look: dark navigation rail, light work area, status colours with fixed meaning."""

STATUS_COLORS = {          # (foreground, background)
    "ok": ("#14532d", "#dcfce7"),
    "pass": ("#ffffff", "#15803d"),
    "fail": ("#ffffff", "#b91c1c"),
    "warning": ("#78350f", "#fef3c7"),
    "error": ("#7f1d1d", "#fee2e2"),
    "info": ("#1e3a8a", "#dbeafe"),
    "neutral": ("#334155", "#e2e8f0"),
}

# lifecycle statuses -> colour role
STATUS_ROLE = {
    "active": "ok", "approved": "ok", "verified": "ok", "completed": "ok", "baseline": "neutral", "deployed": "pass",
    "draft": "neutral", "pending_verification": "warning", "candidate": "info", "running": "info", "queued": "info",
    "needs_retraining": "error", "rejected": "error", "failed": "error", "superseded": "neutral",
    "cancelled": "neutral", "interrupted": "warning", "annotated": "ok", "negative": "neutral",
    "unannotated": "warning", "PASS": "pass", "FAIL": "fail", "UNCERTAIN": "warning", "VALIDATED": "ok",
    "BLOCKED": "warning", "FAILED": "error",
    "PASS_WITH_WARNINGS": "warning", "INSUFFICIENT_EVIDENCE": "warning", "NOT_EVALUATED": "warning",
}

QSS = """
* { font-family: "Segoe UI", "Arial", sans-serif; font-size: 10pt; }
QMainWindow, QWidget#content { background: #f1f4f8; }
QWidget#sidebar { background: #16202c; }
QLabel#brand { color: #ffffff; font-size: 13pt; font-weight: 600; padding: 18px 16px 2px 16px; }
QLabel#brandSub { color: #8aa0b8; font-size: 8.5pt; padding: 0 16px 14px 16px; }
QPushButton#nav { color: #c8d3df; background: transparent; border: none; text-align: left;
                  padding: 10px 18px; font-size: 10.5pt; border-left: 3px solid transparent; }
QPushButton#nav:hover { background: #1f2d3d; color: #ffffff; }
QPushButton#nav:checked { background: #22344a; color: #ffffff; border-left: 3px solid #3b82f6; font-weight: 600; }
QLabel#navSection { color: #61778f; font-size: 8pt; font-weight: 600; padding: 14px 18px 4px 18px; }
QLabel#pageTitle { font-size: 17pt; font-weight: 600; color: #0f172a; }
QLabel#pageSubtitle { color: #526173; }
QFrame#card { background: #ffffff; border: 1px solid #dbe2ea; border-radius: 6px; }
QLabel#cardTitle { font-weight: 600; color: #0f172a; font-size: 10.5pt; }
QLabel#kpiValue { font-size: 20pt; font-weight: 600; color: #0f172a; }
QLabel#kpiLabel { color: #526173; font-size: 9pt; }
QLabel#muted { color: #64748b; }
QLabel#verdict { font-size: 30pt; font-weight: 700; border-radius: 6px; padding: 10px; }
QPushButton { background: #ffffff; border: 1px solid #b8c4d2; border-radius: 4px; padding: 6px 14px; color: #0f172a; }
QPushButton:hover { background: #eef3f9; border-color: #8ea2b8; }
QPushButton:disabled { color: #9aa8b8; background: #f4f6f9; border-color: #dbe2ea; }
QPushButton#primary { background: #1d4ed8; color: #ffffff; border: 1px solid #1d4ed8; font-weight: 600; }
QPushButton#primary:hover { background: #1e40af; }
QPushButton#primary:disabled { background: #93a7d8; border-color: #93a7d8; color: #eef2fb; }
QPushButton#danger { background: #ffffff; color: #b91c1c; border: 1px solid #e5a3a3; }
QPushButton#danger:hover { background: #fef2f2; }
QTableWidget, QTreeWidget, QListWidget, QPlainTextEdit, QTextEdit {
    background: #ffffff; border: 1px solid #dbe2ea; border-radius: 4px; gridline-color: #edf1f5;
    selection-background-color: #dbeafe; selection-color: #0f172a; }
QHeaderView::section { background: #f6f8fb; border: none; border-bottom: 1px solid #dbe2ea; padding: 5px 6px;
                       font-weight: 600; color: #334155; }
QTabWidget::pane { border: 1px solid #dbe2ea; background: #ffffff; border-radius: 4px; }
QTabBar::tab { padding: 7px 16px; background: #e8edf3; border: 1px solid #dbe2ea; border-bottom: none;
               margin-right: 2px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
QTabBar::tab:selected { background: #ffffff; font-weight: 600; }
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox { background: #ffffff; border: 1px solid #b8c4d2; border-radius: 4px;
                                                 padding: 4px 6px; min-height: 20px; }
QProgressBar { border: 1px solid #b8c4d2; border-radius: 4px; background: #ffffff; text-align: center; height: 18px; }
QProgressBar::chunk { background: #2563eb; border-radius: 3px; }
QStatusBar { background: #e6ebf1; color: #334155; }
QGroupBox { font-weight: 600; border: 1px solid #dbe2ea; border-radius: 6px; margin-top: 12px; background: #ffffff; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
"""
