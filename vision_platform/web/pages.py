"""Page routes: server-rendered shells; every value on a page is loaded from /api by the page's script."""
from flask import Blueprint, render_template

bp = Blueprint("pages", __name__)

PAGES = [  # (endpoint path, template, title, icon, nav section)
    ("/", "dashboard", "Dashboard", "grid", "Operate"),
    ("/inspection", "inspection", "Live Inspection", "scan", "Operate"),
    ("/products", "products", "Products & Recipes", "box", "Configure"),
    ("/datasets", "datasets", "Datasets", "images", "Data"),
    ("/annotation", "annotation", "Annotation", "pen", "Data"),
    ("/training", "training", "Training", "cpu", "Models"),
    ("/evaluation", "evaluation", "Model Check", "chart", "Models"),
    ("/models", "models", "Model Registry", "layers", "Models"),
    ("/reports", "reports", "Logs & Reports", "file", "System"),
    ("/settings", "settings", "Settings", "gear", "System"),
]


def _make(path, name, title):
    def view():
        return render_template(f"{name}.html", page=name, title=title, nav=PAGES)
    view.__name__ = f"page_{name}"
    bp.add_url_rule(path, view_func=view)


for _path, _name, _title, _icon, _sec in PAGES:
    _make(_path, _name, _title)
