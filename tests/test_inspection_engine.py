"""Inspection engine v2 - synthetic detector fixtures (10 fps): packets move in the hand, are placed (stay still with
detector-like jitter), may be hidden, occluded or duplicated. Covers the cycle / transfer / validation contract.

Run:  python -m pytest tests/test_inspection_engine.py -q
"""
import io
import json
import math

import pytest

from vision_platform.inspection_engine.config import engine_config
from vision_platform.inspection_engine.contracts import Det
from vision_platform.inspection_engine.engine import InspectionEngine
from vision_platform.inspection_engine.store import CycleStore, ReportService

P = [f"P{i}_3.6kw" for i in range(1, 7)]
REQ = {c: 1 for c in P}
FPS = 10


LOOKALIKE = {"no_identity_in_hand": ["P2_3.6kw", "P3_3.6kw"], "lookalike_classes": ["P2_3.6kw", "P3_3.6kw"]}


def cfg(**over):
    return engine_config({}, {"recognition": LOOKALIKE, "release": {"automatic_pass": True},
                              "placement": {"stable_s": 0.8, "unresolved_after_s": 4.0, "reassociate_s": 3.0},
                              "tracking": {"occlusion_s": 1.5}, "box": {"clear_s": 2.0}, **over})


def make(tmp_path, required=REQ, **kw):
    e = InspectionEngine(cfg(**kw.pop("over", {})), "3_6kw", "standard",
                         {"revision": 4, "required": dict(required), "fail_on_unexpected": True, "min_confidence": 0.5},
                         tmp_path / "store", **kw)
    return e


def packet(cls, t_in, t_place, t_hide=None, x=900, y=500, size=150, conf=0.9, flip=None, jitter=1.0):
    """Moving in the hand from the left from t_in, still at (x, y) from t_place (small jitter), gone after t_hide."""
    def at(t):
        if t < t_in or (t_hide is not None and t >= t_hide):
            return None
        if t < t_place:
            k = (t - t_in) / max(t_place - t_in, 1e-6)
            cx, cy = 100 + k * (x - 100), 900 - k * (900 - y)
        else:
            cx, cy = x + jitter * math.sin(t * 7), y + jitter * math.cos(t * 5)
        c = cls if flip is None else flip(t)
        return Det((cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2), c, conf)
    return at


def waving(cls, t_in, t_out, y=500, conf=0.9, size=150):
    """Held in a moving hand (never still): sweeps 300 px left / right, gone at t_out."""
    def at(t):
        if t < t_in or t >= t_out:
            return None
        cx = 900 + 300 * math.sin((t - t_in) * 3.0)
        return Det((cx - size / 2, y - size / 2, cx + size / 2, y + size / 2), cls, conf)
    return at


def closed(e, t):
    """Close the cycle if it is still running (auto-completion may already have closed it)."""
    return e.finish(t) if e.snapshot()["cycle"]["status"] == "CYCLE_IN_PROGRESS" else e.snapshot()


def run(e, packets, t_end, t0=0.0):
    t = t0
    while t <= t_end + 1e-9:
        e.process_detections([d for d in (p(t) for p in packets) if d is not None], t, (1920, 1080))
        t = round(t + 1 / FPS, 4)
    return e.snapshot()


def six(order, gap=2.5, hide=True):
    """Six packets placed one after another (each hidden 1.5 s after placement, like packing under the foam)."""
    out = []
    for i, c in enumerate(order):
        t_in = 1 + i * gap
        out.append(packet(c, t_in, t_in + 1.0, t_in + 2.6 if hide else None, x=300 + 220 * i))
    return out


# ------------------------------------------------------------------ 1, 2, 19: any order -> PASS
@pytest.mark.parametrize("order", [P, ["P3_3.6kw", "P1_3.6kw", "P6_3.6kw", "P2_3.6kw", "P5_3.6kw", "P4_3.6kw"]])
def test_all_six_in_any_order_pass(tmp_path, order):
    e = make(tmp_path)
    e.start(0.0)
    s = run(e, six(order), 25)
    assert s["cycle"]["status"] == "CYCLE_COMPLETED" and s["cycle"]["result"] == "PASS", s["cycle"]
    assert s["cycle"]["counts"] == REQ


# ------------------------------------------------------------------ 9, 20: duplicate + missing
def test_duplicate_p2_and_missing_p3_fail(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    run(e, six(["P1_3.6kw", "P2_3.6kw", "P2_3.6kw", "P4_3.6kw", "P5_3.6kw", "P6_3.6kw"]), 20)
    s = closed(e, 20.5)
    assert s["cycle"]["result"] == "FAIL"
    assert "duplicate P2" in s["cycle"]["reason"] and "missing P3" in s["cycle"]["reason"]


# ------------------------------------------------------------------ 8: missing
def test_missing_p3_fail(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    run(e, six(["P1_3.6kw", "P2_3.6kw", "P4_3.6kw", "P5_3.6kw", "P6_3.6kw"]), 20)
    assert e.snapshot()["cycle"]["status"] == "CYCLE_IN_PROGRESS"          # never auto-PASS with a packet missing
    s = e.finish(20.5)
    assert s["cycle"]["result"] == "FAIL" and s["cycle"]["missing"] == {"P3_3.6kw": 1}


# ------------------------------------------------------------------ 5, 6, 15: one packet over many frames = one count
def test_one_packet_many_frames_counted_once(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1})
    e.start(0.0)
    s = run(e, [packet("P1_3.6kw", 0.5, 1.5)], 30)                        # visible and still for 28 s
    assert s["cycle"]["counts"] == {"P1_3.6kw": 1} and s["cycle"]["result"] == "PASS"
    assert sum(1 for ev in e.store.events() if ev["type"] == "packet.transfer_confirmed") == 1


# ------------------------------------------------------------------ 7: two physical packets of one identity
def test_two_separate_packets_same_identity_is_duplicate(tmp_path):
    e = make(tmp_path, required={"P5_3.6kw": 1})
    e.start(0.0)
    run(e, [packet("P5_3.6kw", 0.5, 1.5, x=400), packet("P5_3.6kw", 2.0, 3.0, x=1300)], 8)
    s = closed(e, 8.5)
    assert s["cycle"]["result"] == "FAIL" and s["cycle"]["duplicates"] == ["P5_3.6kw"]


# ------------------------------------------------------------------ 10: wrong identity
def test_unexpected_identity_fails(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1})
    e.start(0.0)
    run(e, [packet("P1_3.6kw", 0.5, 1.5, 4), packet("P9_3.6kw", 1.0, 2.0, x=1400)], 9)
    s = closed(e, 9.5)
    assert s["cycle"]["result"] == "FAIL" and "wrong / unexpected packet P9" in s["cycle"]["reason"]


# ------------------------------------------------------------------ 11, 13: in the hand only, leaves the view
def test_in_hand_never_placed_is_not_counted(tmp_path):
    e = make(tmp_path, required={"P4_3.6kw": 1})
    e.start(0.0)
    moving = waving("P4_3.6kw", 0.5, 3.0)                                   # held in a moving hand, then gone
    s = run(e, [moving], 8)
    assert s["cycle"]["counts"] == {}
    types = [ev["type"] for ev in e.store.events()]
    assert "packet.identity_confirmed" in types                            # P4 may be RECOGNISED in the hand ...
    assert "packet.transfer_confirmed" not in types and "packet.rejected" in types   # ... but is not transferred


# ------------------------------------------------------------------ 3: P2/P3 only above the inverter
def test_p2_p3_identity_never_from_the_hand(tmp_path):
    e = make(tmp_path, required={"P3_3.6kw": 1})
    e.start(0.0)
    run(e, [waving("P3_3.6kw", 0.5, 3.0)], 3.0)
    ids = [ev for ev in e.store.events() if ev["type"] == "packet.identity_confirmed"]
    assert not ids                                                          # no P3 identity while moving / held
    s = run(e, [packet("P3_3.6kw", 4.0, 5.0)], 10, t0=3.1)
    assert s["cycle"]["result"] == "PASS"                                   # identity once placed + still


# ------------------------------------------------------------------ 4: P2/P3 UNKNOWN (conflicting evidence)
def test_conflicting_p2_p3_becomes_unknown_and_fails(tmp_path):
    e = make(tmp_path, required={"P2_3.6kw": 1})
    e.start(0.0)
    flip = lambda t: "P2_3.6kw" if int(t * FPS) % 2 else "P3_3.6kw"        # noqa: E731
    run(e, [packet("P2_3.6kw", 0.5, 1.5, flip=flip)], 9)
    s = e.snapshot()
    assert s["cycle"]["status"] == "CYCLE_IN_PROGRESS" and s["cycle"]["unknown"]
    assert s["indicators"]["P2_3.6kw"]["state"] in ("UNKNOWN", "DETECTED")
    s = e.finish(9.5)
    assert s["cycle"]["result"] == "FAIL" and "unresolved" in s["cycle"]["reason"]


def test_low_confidence_never_counts(tmp_path):
    e = make(tmp_path, required={"P6_3.6kw": 1})
    e.start(0.0)
    s = run(e, [packet("P6_3.6kw", 0.5, 1.5, conf=0.3)], 8)
    assert s["cycle"]["counts"] == {}


# ------------------------------------------------------------------ 12: occlusion
def test_short_occlusion_keeps_one_count(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1})
    e.start(0.0)
    a = packet("P1_3.6kw", 0.5, 1.5, t_hide=4.0)
    b = packet("P1_3.6kw", 5.0, 5.0)                                        # same place, back after 1.0 s
    s = run(e, [a, b], 12)
    assert s["cycle"]["counts"] == {"P1_3.6kw": 1} and not s["cycle"]["duplicates"]


def test_long_occlusion_same_place_is_same_physical_packet(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1, "P4_3.6kw": 1}, auto_complete_s=None)
    e.start(0.0)
    a = packet("P1_3.6kw", 0.5, 1.5, t_hide=4.0)
    b = packet("P1_3.6kw", 6.5, 6.5)                                        # hidden 2.5 s (> occlusion_s) -> new track
    s = run(e, [a, b], 12)
    assert s["cycle"]["counts"] == {"P1_3.6kw": 1} and not s["cycle"]["duplicates"]


# ------------------------------------------------------------------ 14: unstable above the inverter
def test_unstable_packet_is_not_counted(tmp_path):
    e = make(tmp_path, required={"P5_3.6kw": 1})
    e.start(0.0)
    s = run(e, [packet("P5_3.6kw", 0.5, 1.5, jitter=60)], 8)               # wobbling 60 px - never still
    assert s["cycle"]["counts"] == {}


def test_placement_region_is_context_only(tmp_path):
    e = make(tmp_path, required={"P5_3.6kw": 1}, over={"placement": {"region": [0.0, 0.0, 0.3, 0.3]}})
    e.start(0.0)
    s = run(e, [packet("P5_3.6kw", 0.5, 1.5, x=1500, y=800)], 8)           # still, but outside the box area
    assert s["cycle"]["counts"] == {}


# ------------------------------------------------------------------ 16, 17, 18: box clearing + next cycle
def test_box_clear_operator_confirmation_and_next_cycle(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1})
    e.start(0.0)
    s = run(e, [packet("P1_3.6kw", 0.5, 1.5)], 8)                          # stays visible after PASS
    assert s["cycle"]["result"] == "PASS" and s["box_state"] == "BOX_PRESENT"
    with pytest.raises(ValueError, match="still visible"):
        e.next_cycle(8.5)                                                  # 17: previous box not removed
    first = s["cycle"]["cycle_id"]
    run(e, [], 11, t0=8.6)                                                 # nothing visible for > clear_s
    assert e.snapshot()["box_state"] == "BOX_EMPTY"
    with pytest.raises(ValueError, match="confirm"):
        e.next_cycle(11.1)
    assert e.confirm_box_cleared(11.2)["box_state"] == "READY_FOR_NEXT_CYCLE"
    s = e.next_cycle(11.3)                                                 # 18
    assert s["cycle"]["cycle_id"] != first and s["cycle"]["counts"] == {} and s["cycle"]["status"] == "CYCLE_IN_PROGRESS"
    assert e.store.get_cycle(first)["result"] == "PASS"                    # history kept


def test_next_cycle_refused_while_in_progress(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    with pytest.raises(ValueError, match="in progress"):
        e.next_cycle(1.0)


def test_reset_needs_reason_and_keeps_history(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    run(e, six(P[:2]), 7)
    with pytest.raises(ValueError):
        e.reset(7.1, "supervisor", "")
    old = e.snapshot()["cycle"]["cycle_id"]
    e.reset(7.2, "supervisor", "jammed box")
    assert e.store.get_cycle(old)["result"] == "FAIL" and "reset by supervisor" in e.store.get_cycle(old)["validation"]["reason"]


# ------------------------------------------------------------------ 21: restart recovery
def test_restart_recovers_incomplete_cycle(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    run(e, six(P[:3]), 9)
    cid = e.snapshot()["cycle"]["cycle_id"]
    e2 = make(tmp_path)                                                    # backend restarted, same store
    s = e2.snapshot()
    assert s["cycle"]["cycle_id"] == cid and s["cycle"]["recovered"] and s["cycle"]["counts"] == {c: 1 for c in P[:3]}
    s = e2.finish(1.0)
    assert s["cycle"]["result"] == "FAIL" and "recovered after a restart" in s["cycle"]["reason"]


# ------------------------------------------------------------------ 22, 23: duplicate delivery + persistence
def test_event_delivery_idempotent_and_persisted(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1})
    got = []
    e.listeners.append(got.append)
    e.start(0.0)
    run(e, [packet("P1_3.6kw", 0.5, 1.5)], 8)
    ev = next(x for x in e.store.events() if x["type"] == "packet.transfer_confirmed")
    assert e.store.append_event(ev) is False                               # re-delivered event ignored
    assert CycleStore(tmp_path / "store").append_event(ev) is False        # also after a restart (same day)
    assert len({x["event_id"] for x in got}) == len(got)                   # listeners never get one event twice
    cyc = e.store.cycles()
    assert len(cyc) == 1 and cyc[0]["result"] == "PASS" and any(x["type"] == "packet.transfer_confirmed" for x in cyc[0]["events"])


# ------------------------------------------------------------------ 24: CSV / Excel export
def test_reports_csv_and_xlsx(tmp_path):
    e = make(tmp_path)
    e.start(0.0)
    run(e, six(P), 25)
    e2 = make(tmp_path / "b")
    e2.start(0.0)
    run(e2, six(P[:5]), 20)
    e2.finish(20.5)
    for eng in (e, e2):
        rep = ReportService(eng.store)
        rows = rep.rows()
        assert rows and set(["Date", "Time", "Cycle ID", "P1", "P6", "Duplicate Packets", "Missing Packets",
                             "Unknown Events", "Cycle Result", "Failure Reason", "Cycle Duration (s)"]) <= set(rows[0])
        csv_text = rep.csv_bytes(rows).decode("utf-8-sig")
        assert csv_text.splitlines()[0].startswith("Date,Time,Cycle ID")
        from openpyxl import load_workbook
        wb = load_workbook(io.BytesIO(rep.xlsx_bytes(rows)))
        assert wb["Cycles"].max_row == len(rows) + 1 and "Summary" in wb.sheetnames
    r2 = ReportService(e2.store).rows()[0]
    assert r2["Cycle Result"] == "FAIL" and r2["Missing Packets"] == "P6 x1" and r2["P6"] == 0
