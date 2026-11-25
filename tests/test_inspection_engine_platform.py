"""Inspection engine v2 inside the platform: live-session adapter, engine selection per variant, API + exports.

A stand-in model (predict() contract of services/inference.py) replaces the detector - no weights needed.
Run:  python -m pytest tests/test_inspection_engine_platform.py -q
"""
import io
import time
import types

import numpy as np
import pytest

from test_web_api import j, post, web  # noqa: F401 (fixture)

P = [f"P{i}_3.6kw" for i in range(1, 7)]


class FakeModel:
    def __init__(self, names=P):
        self.names, self.cfg, self.calls = list(names), {"imgsz": 640}, 0
        self.script = []

    def predict(self, frame, conf, iou=0.5, agnostic=True):
        self.calls += 1
        return self.script.pop(0) if self.script else []


def fake_service(tmp_path, model, variants=None):
    svc = types.SimpleNamespace()
    svc.cfg = {"inspection_engine": {"variants": variants or {}}}
    svc.ws = types.SimpleNamespace(root=tmp_path / "ws", audit=lambda *a, **k: None)
    svc.models = types.SimpleNamespace(get=lambda mid: model)       # InspectionService's name for the model cache
    svc.config_fingerprint = lambda st: "fp"
    return svc


def st_for(rules=None):
    return {"product": {"id": "3_6kw", "name": "3.6kw"}, "variant": {"id": "standard", "name": "packets"},
            "revision": {"revision": 4, "rules": rules or {"min_confidence": 0.5, "fail_on_unexpected": True},
                         "packets": [{"class_name": c, "slot": str(i + 1)} for i, c in enumerate(P)]},
            "model": {"id": "model_new", "name": "new 6-class", "version": 1, "md5": "x", "status": "approved"},
            "expected": {c: 1 for c in P}, "selection": {}, "engine": "platform"}


def test_live_session_v2_contract(tmp_path):
    from vision_platform.inspection_engine.live_session import LiveSessionV2
    m = FakeModel()
    s = LiveSessionV2(fake_service(tmp_path, m), st_for())
    try:
        assert s.loader.health["ready"] and not s.blockers
        snap = s.snapshot()
        for k in ("platform", "blockers", "detector_mode", "last_error", "stats", "tracking", "specialist",
                  "candidate_test", "tracks", "settings", "review", "previous_cycle", "totals", "engine_v2"):
            assert k in snap                                    # keys LiveHub.state() reads
        s.start_inspection()
        frame = np.zeros((720, 1280, 3), np.uint8)
        m.script = [[{"box": [500, 300, 640, 440], "class_name": "P1_3.6kw", "conf": 0.9}]] * 40
        for _ in range(40):                                     # worker processes the newest frame
            s.submit(frame)
            time.sleep(0.03)
        assert m.calls > 0
        e = s.snapshot()["engine_v2"]
        assert e["cycle"]["status"] == "CYCLE_IN_PROGRESS" and e["indicators"]["P1_3.6kw"]["state"] in ("DETECTED", "CONFIRMED")
        assert s.annotate(frame.copy()).shape == frame.shape
    finally:
        s.close()


def test_model_without_recipe_classes_is_not_ready(tmp_path):
    from vision_platform.inspection_engine.live_session import LiveSessionV2
    s = LiveSessionV2(fake_service(tmp_path, FakeModel(names=["a", "b"])), st_for())
    try:
        assert not s.loader.health["ready"] and "do not contain" in s.blockers[0]
    finally:
        s.close()


def test_open_live_selects_engine_per_variant(platform, monkeypatch, tmp_path):
    from vision_platform.inspection_engine.live_session import LiveSessionV2
    from vision_platform.services.inspection import LiveSession
    st = {**st_for(), "live_ready": True, "live_blockers": []}
    monkeypatch.setattr(platform.inspection, "task_status", lambda pid, vid, sel=None: st)
    monkeypatch.setattr(platform.model_cache, "get", lambda mid: FakeModel())
    built = {}
    monkeypatch.setattr(LiveSession, "__init__", lambda self, svc, s: built.setdefault("legacy", True) and None)
    platform.inspection.cfg = {**platform.inspection.cfg, "inspection_engine": {"variants": {}}}
    platform.inspection.open_live("3_6kw", "standard")
    assert built.get("legacy") and not isinstance(platform.inspection.live, LiveSessionV2)   # default = legacy
    platform.inspection.live = None
    platform.inspection.cfg = {**platform.inspection.cfg, "inspection_engine": {"variants": {"3_6kw/standard": "v2"}}}
    platform.inspection.open_live("3_6kw", "standard")
    assert isinstance(platform.inspection.live, LiveSessionV2)
    platform.inspection.live.close()
    platform.inspection.live = None


def test_engine_api_controls_history_and_export(web, tmp_path):  # noqa: F811
    from vision_platform.inspection_engine.live_session import LiveSessionV2
    app, c, p = web
    assert c.get("/api/engine/state").status_code == 409       # no v2 session open
    m = FakeModel()
    svc = fake_service(p.ws.root.parent, m)
    svc.ws = p.ws
    s = LiveSessionV2(svc, st_for())
    p.inspection.live = s
    try:
        r = j(post(c, "/api/live/start"))
        assert r["ok"] and r["data"]["engine_v2"]["cycle"]["status"] == "CYCLE_IN_PROGRESS"
        assert post(c, "/api/live/next").status_code == 409       # refused while in progress (engine rule)
        assert post(c, "/api/engine/confirm-box-cleared").status_code == 409
        assert post(c, "/api/engine/reset", {}).status_code == 400  # reason required
        r = j(post(c, "/api/live/finish"))
        cyc = r["data"]["engine_v2"]["cycle"]
        assert cyc["result"] == "FAIL" and "missing P1" in cyc["reason"]
        r = j(post(c, "/api/engine/reset", {"reason": "test recovery"}))
        assert r["data"]["cycle"]["status"] == "CYCLE_IN_PROGRESS"
        h = j(c.get("/api/engine/history"))["data"]
        assert h["summary"]["cycles"] == 1 and h["rows"][0]["Cycle Result"] == "FAIL"
        assert j(c.get(f"/api/engine/cycles/{h['rows'][0]['Cycle ID']}"))["data"]["result"] == "FAIL"
        csv = c.get("/api/history/export?format=csv")
        assert csv.status_code == 200 and "attachment" in csv.headers["Content-Disposition"]
        assert csv.data.decode("utf-8-sig").startswith("Date,Time,Cycle ID")
        x = c.get("/api/history/export?format=xlsx")
        from openpyxl import load_workbook
        assert load_workbook(io.BytesIO(x.data))["Inspection Log"].max_row == 2
        state = j(c.get("/api/live/state"))["data"]
        assert state["inspection_engine"] == "inspection_engine_v2" and state["engine_v2"]["running"]
    finally:
        s.close()
        p.inspection.live = None
