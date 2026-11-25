"""Inspection engine v2 - data log: frame + packet boxes kept at the decision, one SVG per cycle, PASS / FAIL export.

Run:  python -m pytest tests/test_inspection_engine_datalog.py -q
"""
import io
import time
import zipfile

import numpy as np

from test_inspection_engine import cfg, packet, run

from vision_platform.inspection_engine import datalog
from vision_platform.inspection_engine.engine import InspectionEngine

A, B = "A_any", "B_any"


def make(tmp_path):
    return InspectionEngine(cfg(), "any_product", "standard",
                            {"revision": 1, "required": {A: 1, B: 1}, "fail_on_unexpected": True, "min_confidence": 0.5},
                            tmp_path / "store", auto_complete_s=1.5)


def _wait(p):
    for _ in range(100):
        if p.exists():
            return True
        time.sleep(0.02)
    return False


def test_decision_keeps_frame_and_boxes(tmp_path):
    e = make(tmp_path)
    e.last_frame = np.full((720, 1280, 3), 90, np.uint8)
    e.start(0.0)
    c = run(e, [packet(A, 0.5, 1.5, x=500), packet(B, 2.0, 3.0, x=900)], 12)["cycle"]
    assert c["result"] == "PASS"
    st = e.cycle.state
    snap = st["snapshot"]
    assert snap["frame_wh"] == [1920, 1080] and {b["status"] for b in snap["boxes"]} == {"counted"}
    assert {b["identity"] for b in snap["boxes"]} == {A, B}
    assert _wait(tmp_path / "store" / snap["image"])
    svg = datalog.cycle_svg(e.store.get_cycle(st["cycle_id"]), tmp_path / "store", "Any product")
    assert svg.startswith("<svg") and "data:image/jpeg;base64," in svg and "PASS" in svg and "A OK" in svg


def test_fail_svg_shows_reason_and_red_box(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    run(e, [packet(A, 0.5, 1.5, x=500), packet(A, 2.0, 3.0, x=1300)], 6)
    c = e.finish(6.5)["cycle"]
    assert c["result"] == "FAIL"
    svg = datalog.cycle_svg(e.store.get_cycle(c["cycle_id"]), tmp_path / "store")
    assert "Failure reason" in svg and "missing B" in svg and "No frame recorded" in svg
    assert "#dc2626" in svg                                    # the duplicate A box


def test_api_list_svg_and_zip_export(platform):
    from vision_platform.inspection_engine.config import engine_config
    from vision_platform.web import create_app
    root = platform.ws.root / engine_config(platform.cfg)["storage"]["dir"]
    e = InspectionEngine(cfg(), "p", "v", {"revision": 1, "required": {A: 1, B: 1}, "fail_on_unexpected": True,
                                           "min_confidence": 0.5}, root, auto_complete_s=1.5)
    e.start(0.0)
    run(e, [packet(A, 0.5, 1.5, x=500), packet(B, 2.0, 3.0, x=900)], 12)                  # PASS
    e.next_cycle(13.0) if e.cycle.can_start_next()[0] else (e.confirm_box_cleared(13.0, view_available=False),
                                                               e.next_cycle(13.1))
    run(e, [packet(A, 14.0, 15.0, x=500)], 18)
    e.finish(18.5)                                                                          # FAIL
    c = create_app(platform, testing=True).test_client()
    r = c.get("/api/engine/datalog").get_json()["data"]
    assert (r["total_pass"], r["total_fail"]) == (1, 1)
    cid = r["fail"][0]["cycle_id"]
    s = c.get(f"/api/engine/datalog/{cid}.svg")
    assert s.status_code == 200 and s.mimetype == "image/svg+xml" and b"FAIL" in s.data
    z = zipfile.ZipFile(io.BytesIO(c.get("/api/engine/datalog/export").data))
    names = z.namelist()
    assert "index.csv" in names and sum(n.startswith("PASS/") for n in names) == 1
    assert any(n.startswith("FAIL/") and cid in n for n in names)
    only = zipfile.ZipFile(io.BytesIO(c.get("/api/engine/datalog/export?result=FAIL").data)).namelist()
    assert not any(n.startswith("PASS/") for n in only)


def test_image_is_the_best_still_view_not_the_closing_frame(tmp_path):
    """All packets lying in view (bright frame) - then the box is taken away (dark frame) before the operator finishes:
    the data log keeps the view with every packet, not the empty scene of the closing moment."""
    import cv2
    e = make(tmp_path)
    e.auto_complete_s = None
    e.start(0.0)
    e.last_frame = np.full((720, 1280, 3), 200, np.uint8)
    run(e, [packet(A, 0.5, 1.5, x=500), packet(B, 2.0, 3.0, x=900)], 8)
    e.last_frame = np.full((720, 1280, 3), 10, np.uint8)            # box gone: nothing in view
    run(e, [], 14, t0=8.1)
    c = e.finish(14.5)["cycle"]
    snap = e.store.get_cycle(c["cycle_id"])["snapshot"]
    assert snap["view"] == "best still view"
    p = tmp_path / "store" / snap["image"]
    assert _wait(p)
    assert cv2.imread(str(p)).mean() > 150                          # the bright frame with the packets
    assert {b["identity"] for b in snap["boxes"] if b["status"] == "counted"} == {A, B}
