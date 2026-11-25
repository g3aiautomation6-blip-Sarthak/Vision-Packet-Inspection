"""Inspection engine v2 - operator cycle time limit: all required packets within N s of the start, else FAIL.

Run:  python -m pytest tests/test_inspection_engine_cycle_time.py -q
"""
import pytest

from test_inspection_engine import cfg, packet, run

from vision_platform.inspection_engine import cycle_time
from vision_platform.inspection_engine.engine import InspectionEngine

A, B = "A_any", "B_any"


def make(tmp_path, limit):
    e = InspectionEngine(cfg(), "any_product", "standard",
                         {"revision": 1, "required": {A: 1, B: 1}, "fail_on_unexpected": True, "min_confidence": 0.5},
                         tmp_path / "store", auto_complete_s=1.5)
    e.cycle_time_s = limit
    return e


def test_all_packets_within_the_limit_pass(tmp_path):
    e = make(tmp_path, 10)
    e.start(0.0)
    c = run(e, [packet(A, 0.5, 1.5, x=500), packet(B, 2.0, 3.0, x=900)], 12)["cycle"]
    assert c["result"] == "PASS" and c["time_limit_s"] == 10


def test_missing_packet_at_the_limit_fails_with_reason(tmp_path):
    e = make(tmp_path, 5)
    e.start(0.0)
    c = run(e, [packet(A, 0.5, 1.5, x=500)], 8)["cycle"]
    assert c["status"] == "CYCLE_COMPLETED" and c["result"] == "FAIL"
    assert "cycle time exceeded" in c["reason"] and "missing B" in c["reason"]


def test_last_packet_counted_after_the_limit_fails():
    from vision_platform.inspection_engine.validation import ValidationEngine
    cyc = {"counts": {A: 1, B: 1}, "duplicates": [], "unexpected": [], "unknown_events": [], "closed": True,
           "closed_by": "auto", "time_limit_s": 5, "last_count_s": 6.2}
    v = ValidationEngine.evaluate(cyc, {"required": {A: 1, B: 1}})
    assert v["result"] == "FAIL" and "last packet at 6.2 s (limit 5 s)" in v["reason"]
    assert ValidationEngine.evaluate({**cyc, "last_count_s": 4.0}, {"required": {A: 1, B: 1}})["result"] == "PASS"


def test_no_limit_never_closes_on_time(tmp_path):
    e = make(tmp_path, 0)
    e.start(0.0)
    assert run(e, [packet(A, 0.5, 1.5, x=500)], 30)["cycle"]["status"] == "CYCLE_IN_PROGRESS"


def test_setting_is_stored_and_validated(tmp_path):
    assert cycle_time.get(tmp_path, "p/v") == 0
    assert cycle_time.set(tmp_path, "p/v", 45, "op", "now") == 45
    assert cycle_time.get(tmp_path, "p/v") == 45
    for bad in (-1, 0.5, 99999, "x"):
        with pytest.raises(ValueError):
            cycle_time.set(tmp_path, "p/v", bad, "op", "now")


def test_api_get_and_set(platform):
    from vision_platform.web import create_app
    c = create_app(platform, testing=True).test_client()
    q, H = "product_id=p&variant_id=v", {"X-VP-Request": "1"}
    assert c.get(f"/api/inspection/cycle-time?{q}").get_json()["data"]["seconds"] == 0
    r = c.post("/api/inspection/cycle-time", json={"product_id": "p", "variant_id": "v", "seconds": 42}, headers=H)
    assert r.status_code == 200 and r.get_json()["data"]["seconds"] == 42
    assert c.get(f"/api/inspection/cycle-time?{q}").get_json()["data"]["seconds"] == 42
    assert c.post("/api/inspection/cycle-time", json={"product_id": "p", "variant_id": "v", "seconds": -5}, headers=H).status_code == 400
