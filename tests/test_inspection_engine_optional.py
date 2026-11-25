"""Inspection engine v2 - optional recipe packets (a row not marked required), for any product: absent is no failure,
present is still fully checked.

Run:  python -m pytest tests/test_inspection_engine_optional.py -q
"""
from test_inspection_engine import cfg, closed, packet, run

from vision_platform.inspection_engine.engine import InspectionEngine

A, B, C = "A_any", "B_any", "C_any"


def make(tmp_path, over=None, auto_complete_s=1.5):
    return InspectionEngine(cfg(**(over or {})), "any_product", "standard",
                            {"revision": 1, "required": {A: 1, B: 1, C: 1}, "optional": {C: 1},
                             "fail_on_unexpected": True, "min_confidence": 0.5},
                            tmp_path / "store", auto_complete_s=auto_complete_s)


AB = [packet(A, 0.5, 1.5, x=500), packet(B, 2.0, 3.0, x=900)]


def test_absent_optional_packet_passes_on_its_own(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    c = run(e, AB, 20)["cycle"]
    assert c["result"] == "PASS" and c["missing"] == {}
    assert "optional C not added" in c["reason"]
    assert (c["confirmed"], c["required_total"]) == (2, 2)
    i = e.snapshot()["indicators"]
    assert i[C]["optional"] and i[C]["state"] == "NOT_RECEIVED" and not i[A]["optional"]


def test_cycle_waits_longer_while_the_optional_packet_is_not_there(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    assert run(e, AB, 7.0)["cycle"]["status"] == "CYCLE_IN_PROGRESS"      # more than auto_complete_s after the last count


def test_optional_packet_placed_last_is_counted_and_closes_quickly(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    c = run(e, AB + [packet(C, 5.0, 6.0, x=1300)], 12)["cycle"]
    assert c["result"] == "PASS" and c["counts"][C] == 1 and "not added" not in c["reason"]


def test_missing_required_packet_still_fails(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    s = run(e, [AB[0], packet(C, 2.0, 3.0, x=1300)], 20)
    assert s["cycle"]["status"] == "CYCLE_IN_PROGRESS"                    # never auto-closes with a required packet missing
    c = e.finish(20.5)["cycle"]
    assert c["result"] == "FAIL" and c["missing"] == {B: 1}


def test_second_optional_packet_is_a_duplicate(tmp_path):
    e = make(tmp_path, auto_complete_s=None)
    e.start(0.0)
    run(e, AB + [packet(C, 3.0, 4.0, x=1300), packet(C, 4.5, 5.5, x=1600, y=200)], 12)
    c = closed(e, 12.5)["cycle"]
    assert c["result"] == "FAIL" and C in c["duplicates"]


def test_wrong_optional_part_still_fails(tmp_path):
    """Present but failing its size check: optional only excuses absence."""
    e = make(tmp_path, auto_complete_s=None)
    e.start(0.0)
    run(e, AB + [packet(C, 3.0, 4.0, x=1300)], 8)
    e.cycle.state["sizes"] = {C: {"ok": False, "length": 0.6, "max": 0.5, "label": "stand"}}
    e._sizes = lambda: e.cycle.state["sizes"]
    c = e.finish(8.5)["cycle"]
    assert c["result"] == "FAIL" and "wrong stand" in c["reason"]


def test_no_optional_rows_behaves_as_before(tmp_path):
    e = InspectionEngine(cfg(), "any_product", "standard", {"revision": 1, "required": {A: 1}, "fail_on_unexpected": True,
                                                            "min_confidence": 0.5}, tmp_path / "store", auto_complete_s=1.5)
    e.start(0.0)
    assert run(e, [AB[0]], 6.0)["cycle"]["result"] == "PASS"              # closes after auto_complete_s, no extra wait
