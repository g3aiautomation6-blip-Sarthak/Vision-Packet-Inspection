"""Inspection engine v2 - continuous production: after a result, the placement area seen clear starts the next cycle by
itself (no "Box removed" / "Next cycle" clicks).

Run:  python -m pytest tests/test_inspection_engine_auto_next.py -q
"""
from test_inspection_engine import cfg, packet, run

from vision_platform.inspection_engine.engine import InspectionEngine

A, B = "A_any", "B_any"


def make(tmp_path, auto=True):
    return InspectionEngine(cfg(box={"clear_s": 2.0, "require_operator_confirmation": not auto, "auto_next_cycle": auto}),
                            "any_product", "standard",
                            {"revision": 1, "required": {A: 1, B: 1}, "fail_on_unexpected": True, "min_confidence": 0.5},
                            tmp_path / "store", auto_complete_s=1.5)


def test_box_removed_starts_the_next_cycle_automatically(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    # packed, decided (PASS), the box stays in view until t=10, then it is taken away
    s = run(e, [packet(A, 0.5, 1.5, x=500, t_hide=10), packet(B, 2.0, 3.0, x=900, t_hide=10)], 9.9)
    first = s["cycle"]["cycle_id"]
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["status"] == "CYCLE_COMPLETED"
    s = run(e, [], 11.5, t0=10.0)
    assert s["cycle"]["cycle_id"] == first                         # clear for less than clear_s: still the old cycle
    s = run(e, [], 13.0, t0=11.6)
    assert s["cycle"]["cycle_id"] != first and s["cycle"]["status"] == "CYCLE_IN_PROGRESS"
    assert e.store.get_cycle(first)["box_cleared_by"] == "camera"
    # the next box is inspected without any click
    s = run(e, [packet(A, 14.0, 15.0, x=500), packet(B, 15.5, 16.5, x=900)], 22, t0=13.1)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["cycle_id"] != first


def test_manual_mode_still_waits_for_the_operator(tmp_path):
    e = make(tmp_path, auto=False)
    e.start(0.0)
    run(e, [packet(A, 0.5, 1.5, x=500, t_hide=10), packet(B, 2.0, 3.0, x=900, t_hide=10)], 9.9)
    s = run(e, [], 16, t0=10.0)
    assert s["cycle"]["status"] == "CYCLE_COMPLETED" and s["box_state"] == "BOX_EMPTY"


def test_stopped_inspection_does_not_start_cycles(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    run(e, [packet(A, 0.5, 1.5, x=500, t_hide=10), packet(B, 2.0, 3.0, x=900, t_hide=10)], 9.9)
    first = e.snapshot()["cycle"]["cycle_id"]
    e.stop(9.95)
    s = run(e, [], 16, t0=10.0)
    assert s["cycle"]["cycle_id"] == first
