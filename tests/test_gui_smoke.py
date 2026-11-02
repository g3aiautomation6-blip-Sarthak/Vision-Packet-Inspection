"""GUI smoke test (offscreen): every page builds and refreshes on a small workspace; the annotation canvas saves a
drawn box as a new revision; product pages show the catalog.   python -m pytest tests/test_gui_smoke.py -q"""
import os
import time

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRectF

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def pump(app, s=0.3):
    end = time.time() + s
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def test_all_pages_and_annotation_save(app, platform, tmp_path):
    from vision_platform.gui.app import NAV, MainWindow
    cat = platform.catalog
    prod = cat.add_product("Inverter X", code="INVX")
    pid, vid = prod["id"], prod["variants"][0]["id"]
    a = cat.add_packet_type("P1", "Cable kit", "PK_A", product_id=pid)
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"], "expected_qty": 2}])
    f = tmp_path / "img.png"
    cv2.imwrite(str(f), np.random.randint(0, 255, (200, 300, 3), np.uint8))
    iid = platform.datasets.import_images([f], {"product_id": pid, "variant_id": vid,
                                                "packet_type_ids": [a["id"]]}, "train")["imported"][0]
    w = MainWindow(platform)
    w.show()
    for _, key, _, _ in NAV:
        w.go(key)
        pump(app)
        assert w.stack.currentWidget() is w.pages[key]
    # dashboard lists the task; products tree shows the product + variant
    assert w.pages["dashboard"].table.rowCount() == 1
    assert w.pages["products"].tree.topLevelItemCount() == 1
    # inspection shows the unavailable state (no active recipe, no model)
    w.go("inspection", {"product_id": pid, "variant_id": vid})
    pump(app)
    assert not w.pages["inspection"].inspect_btn.isEnabled()
    assert "unavailable" in w.pages["inspection"].banner.text().lower()
    # annotation: draw a box programmatically, save -> revision 1
    w.go("annotation", {"image_id": iid, "image_ids": [iid]})
    pump(app)
    page = w.pages["annotation"]
    assert page.cur == iid and not page.canvas.boxes()
    page.canvas._add(QRectF(QPointF(20, 20), QPointF(120, 110)), "PK_A")
    page._changed()
    assert page.dirty
    assert page.save()
    ann = platform.datasets.get_annotation(iid)
    assert ann["revision"] == 1 and ann["boxes"][0]["class_name"] == "PK_A" and not page.dirty
    # training page: no dataset version -> start disabled; evaluation page lists nothing to run
    w.go("training")
    pump(app)
    assert not w.pages["training"].start_btn.isEnabled()
    from vision_platform.gui.widgets import cancel_all_tasks
    cancel_all_tasks()
    w.close()
