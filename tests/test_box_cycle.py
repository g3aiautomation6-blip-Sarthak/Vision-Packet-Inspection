"""Box-level cycle inspection (services/cycle_state.py + live_engine + cycle_log): every required packet verified
exactly once, ambiguous identity never guessed, a box region the packet must be placed in, the box confirmed empty
before a cycle counts, a timeout that finalizes an unfinished cycle NG, reason codes, and the cycle-results CSV
written exactly once (restarts, retries, refreshes).

Drives the REAL POC2 pipeline (ByteTrack, temporal identity, cycle) with a scripted detector - SIMULATED
detections; the replay on a recorded video is tools/replay_cycles.py (reported separately).
Run:  python -m pytest tests/test_box_cycle.py -q
"""
import csv
import threading
import time

import numpy as np
import pytest

from test_cycle_inspection import engine_ok  # noqa: F401  (fixture)
from test_detection_review import FRAME, ScriptedNMS, build, run
from vision_platform.services import cycle_state as CS
from vision_platform.services.cycle_log import COLUMNS, CycleResultLog
from vision_platform.services.rules import FAIL, PASS, UNCERTAIN

SIX = [f"P{k}_kw" for k in range(1, 7)]
EXP6 = {c: 1 for c in SIX}
# 640 x 480 frame; the box region = the right half; packets are shown on the left, then placed on the right
ZONE = {"box_zone": [0.5, 0.0, 1.0, 1.0], "empty_frames": 3}


def at(x, y, w=60):
    return [x, y, x + w, y + w]


def d(cls, box, conf=0.9):
    return {"class_name": cls, "conf": conf, "box": list(box)}


def cyc(p, expected, frames, cycle=None, names=None, fail_on_unexpected=False):
    from vision_platform.services.live_engine import recipe_verdict
    rules = {"fail_on_unexpected": fail_on_unexpected, **({"cycle": cycle} if cycle else {})}
    pipe, m, rules = build(p, expected, rules=rules, names=names or sorted(set(expected) | set(SIX)))
    t = 0.0
    for n, fn in frames:
        t = run(pipe, m, n, fn, t0=t)
    mid = recipe_verdict(pipe, expected, rules, {}, p.cfg["live"])
    pipe.finish_inspection(t=t)
    return mid, recipe_verdict(pipe, expected, rules, {}, p.cfg["live"]), pipe, m, rules


SPOTS = {c: at(40 + 95 * k, 60) for k, c in enumerate(SIX)}        # six packets side by side (no box region)


# 1 / 6. correct identities, each counted once however many frames
def test_all_six_verified_once_is_ok(engine_ok):
    _, v, _, _, _ = cyc(engine_ok, EXP6, [(40, lambda k: [d(c, SPOTS[c]) for c in SIX])])
    assert v["result"] == PASS and v["result_code"] == "OK" and v["reason_codes"] == []
    assert v["detected"] == EXP6 and all(x["status"] == CS.VERIFIED for x in v["packet_states"].values())


# 3. missing, 4. duplicate physical packets, 5. unexpected packet
def test_missing_duplicate_and_unexpected_have_reason_codes(engine_ok):
    _, v, _, _, _ = cyc(engine_ok, EXP6, [(12, lambda k: [d(c, SPOTS[c]) for c in SIX if c != "P3_kw"])])
    assert v["result_code"] == "NG" and "MISSING_P3_kw" in v["reason_codes"]
    _, v, _, _, _ = cyc(engine_ok, {"P2_kw": 1}, [(12, lambda k: [d("P2_kw", at(40, 60)), d("P2_kw", at(400, 300))])])
    assert v["result"] == FAIL and v["reason_codes"] == ["DUPLICATE_P2_kw"]
    _, v, _, _, _ = cyc(engine_ok, {"P1_kw": 1}, [(12, lambda k: [d("P1_kw", at(40, 60)), d("P6_kw", at(400, 300))])],
                        fail_on_unexpected=True)
    assert v["result_code"] == "NG" and "UNKNOWN_PACKET" in v["reason_codes"]


# 2 / 12. P2 / P3 confused on ONE physical packet: never guessed
def test_identity_flipping_between_look_alikes_is_ambiguous_and_ng(engine_ok):
    flip = lambda k: [d("P1_kw", at(40, 60)), d("P2_kw" if k % 2 else "P3_kw", at(300, 200), 0.8)]   # noqa: E731
    _, v, _, _, _ = cyc(engine_ok, {"P1_kw": 1, "P2_kw": 1, "P3_kw": 1}, [(16, flip)])
    assert v["result"] != PASS and v["result_code"] == "NG"
    assert any(c.startswith("AMBIGUOUS_") or c.startswith("MISSING_") for c in v["reason_codes"]), v["reason_codes"]
    amb = [x for x in v["placements"] if x["ambiguous"]]
    assert amb and amb[0]["votes"].get("P2_kw") and amb[0]["votes"].get("P3_kw")
    # the SAME evidence but consistent: verified, no ambiguity
    _, ok, _, _, _ = cyc(engine_ok, {"P1_kw": 1, "P2_kw": 1}, [(16, lambda k: [d("P1_kw", at(40, 60)),
                                                                              d("P2_kw", at(300, 200), 0.8)])])
    assert ok["result"] == PASS and not any(x["ambiguous"] for x in ok["placements"])


# 11. stronger, continuous evidence corrects the identity of the SAME track (no second packet)
def test_identity_corrected_by_strong_continuous_evidence_counts_once(engine_ok):
    frames = [(8, lambda k: [d("P1_kw", at(40, 60)), d("P3_kw", at(300, 200), 0.9)]),
              (20, lambda k: [d("P1_kw", at(40, 60)), d("P2_kw", at(300, 200), 0.95)])]
    _, v, pipe, _, _ = cyc(engine_ok, {"P1_kw": 1, "P2_kw": 1}, frames)
    assert v["result"] == PASS and v["detected"] == {"P1_kw": 1, "P2_kw": 1}
    from vision_platform.services.detection_review import change_list
    assert any(c["previous"] == "P3_kw" and c["corrected"] == "P2_kw" for c in change_list(pipe, pipe.platform_cycle))


# 7. a packet disappears INTO the box region -> placed; disappears elsewhere -> not placed
def test_placement_needs_the_box_region(engine_ok):
    into = [(3, lambda k: []), (8, lambda k: [d("P1_kw", at(60, 200))]),               # shown on the left (hand)
            (28, lambda k: [d("P1_kw", at(60 + 15 * k, 200))]), (10, lambda k: [])]    # moved right, gone in the box
    _, v, _, _, _ = cyc(engine_ok, {"P1_kw": 1}, into, cycle=ZONE)
    assert v["result"] == PASS and v["detected"] == {"P1_kw": 1}
    away = [(3, lambda k: []), (12, lambda k: [d("P1_kw", at(60, 200))]), (10, lambda k: [])]   # never near the box
    _, v, _, _, _ = cyc(engine_ok, {"P1_kw": 1}, away, cycle=ZONE)
    assert v["result_code"] == "NG" and "MISSING_P1_kw" in v["reason_codes"]
    assert "OUTSIDE the box region" in v["packet_states"]["P1_kw"]["reason"]


# 9. the box is not empty when the cycle starts
def test_box_not_empty_at_start_is_ng_and_old_packets_never_count(engine_ok):
    full = [(15, lambda k: [d("P1_kw", at(450, 200))])]                                 # in the box from frame 1
    _, v, _, _, _ = cyc(engine_ok, {"P1_kw": 1}, full, cycle=ZONE)
    assert v["result_code"] == "NG" and "BOX_NOT_CLEARED" in v["reason_codes"] and v["detected"] == {}
    assert v["placements"][0]["preexisting"]


# 8. two successive boxes: nothing of the first leaks into the second
def test_two_successive_cycles_do_not_leak(engine_ok):
    from vision_platform.services.live_engine import recipe_verdict
    pipe, m, rules = build(engine_ok, {"P1_kw": 1}, names=SIX)
    t = run(pipe, m, 12, lambda k: [d("P1_kw", at(40, 60))])
    pipe.finish_inspection(t=t)
    assert recipe_verdict(pipe, {"P1_kw": 1}, rules, {}, engine_ok.cfg["live"])["result"] == PASS
    pipe.next_cycle(t)
    t = run(pipe, m, 12, lambda k: [], t0=t + 0.1)                                     # second box: nothing placed
    pipe.finish_inspection(t=t)
    v2 = recipe_verdict(pipe, {"P1_kw": 1}, rules, {}, engine_ok.cfg["live"])
    assert v2["result"] == FAIL and v2["missing"] == {"P1_kw": 1} and v2["detected"] == {}


# 10. an unfinished cycle is finalized NG by the timeout (never left in progress)
def test_timeout_finalizes_an_incomplete_cycle_ng(engine_ok):
    pipe, m, rules = build(engine_ok, {"P1_kw": 1, "P2_kw": 1}, rules={"cycle": {"timeout_s": 5}}, names=SIX)
    run(pipe, m, 80, lambda k: [d("P1_kw", at(40, 60))])                               # 8 s, P2 never comes
    assert pipe.cycle.state != "COLLECTING"                                            # the engine finished it
    from vision_platform.services.live_engine import recipe_verdict
    v = recipe_verdict(pipe, {"P1_kw": 1, "P2_kw": 1}, rules, {}, engine_ok.cfg["live"])
    assert v["result_code"] == "NG" and "TIMEOUT" in v["reason_codes"] and "MISSING_P2_kw" in v["reason_codes"]


def test_cycle_rules_are_validated():
    from vision_platform.services.catalog import CatalogError, validate_cycle_rules
    assert validate_cycle_rules({"box_zone": [0.5, 0, 1, 1]})["box_zone"] == [0.5, 0.0, 1.0, 1.0]
    for bad in ({"box_zone": [0.6, 0, 0.5, 1]}, {"box_zone": [0, 0, 2, 1]}, {"timeout_s": 2},
                {"empty_frames": 0}, {"ambiguous_share": 0.9}):
        with pytest.raises(CatalogError):
            validate_cycle_rules(bad)


# 13. CSV: exactly once per cycle, across retries, refreshes and restarts; torn rows; foreign headers
def test_cycle_csv_is_written_exactly_once_and_survives_restarts(tmp_path):
    log = CycleResultLog(tmp_path)
    v = {"result": "FAIL", "result_code": "NG", "reason_codes": ["MISSING_P3"], "expected": {"P3": 1},
         "missing": {"P3": 1}, "reasons": ["MISSING: P3 x1"], "packet_states": {}}
    st = {"product": {"name": "Kw"}, "variant": {"name": "Standard"}, "revision": {"revision": 1},
          "model": {"id": "model_v017", "md5": "x", "experimental": {"reason": "same sessions"}}}
    row = CycleResultLog.row("20261029-PL-0001", v, st, {"wall_start": 1.8e9, "wall_finish": 1.8e9 + 12,
                                                         "duration_s": 12.0}, "camera", "s1")
    assert log.append(row, day="2026-10-29")[1] is True
    for _ in range(3):                                                  # retries / a second listener call
        assert log.append(row, day="2026-10-29")[1] is False
    log2 = CycleResultLog(tmp_path)                                     # application restart
    assert log2.append(row, day="2026-10-29")[1] is False
    path = log.path("2026-10-29")
    with open(path, "ab") as fh:                                       # a crash cut the next row
        fh.write(b"20261029-PL-0002,2026")
    row3 = CycleResultLog.row("20261029-PL-0003", {**v, "result": "PASS", "result_code": "OK", "reason_codes": [],
                                                   "missing": {}}, st, {}, "camera", "s2")
    assert CycleResultLog(tmp_path).append(row3, day="2026-10-29")[1] is True
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == COLUMNS
    ids = [r["Cycle ID"] for r in rows if r["Result"] in ("OK", "NG")]
    assert ids == ["20261029-PL-0001", "20261029-PL-0003"]                # once each; the torn row is skipped
    assert rows[0]["Model Lifecycle"] == "EXPERIMENTAL" and rows[0]["Reason Codes"] == "MISSING_P3"
    assert log2.totals(day="2026-10-29") == {"OK": 1, "NG": 1, "day": "2026-10-29"}
    old = tmp_path / "2026-10-30" / "cycle_results.csv"                # a file with another header
    old.parent.mkdir()
    old.write_bytes(b"Cycle,Result\r\nx,OK\r\n")
    CycleResultLog(tmp_path).append(row3, day="2026-10-30")
    assert old.read_bytes() == b"Cycle,Result\r\nx,OK\r\n"              # never appended into / shifted
    assert (tmp_path / "2026-10-30" / "cycle_results_v2.csv").exists()


def test_live_session_writes_each_finalized_cycle_once_and_keeps_the_previous_result(engine_ok, tmp_path):
    """The listener path the live session uses: one row per finished cycle, the previous result stays visible."""
    log = CycleResultLog(tmp_path)
    pipe, m, rules = build(engine_ok, {"P1_kw": 1}, names=SIX)
    from vision_platform.services.live_engine import recipe_verdict
    rows = []

    def on_result(rec):
        v = recipe_verdict(pipe, {"P1_kw": 1}, rules, {}, engine_ok.cfg["live"])
        row = CycleResultLog.row(f"C{rec['cycle_number']:04d}", v, {"model": {"id": "m"}}, rec, "test", "s")
        rows.append(log.append(row)[1])
    pipe.result_listeners.append(on_result)
    t = run(pipe, m, 12, lambda k: [d("P1_kw", at(40, 60))])
    pipe.finish_inspection(t=t)
    pipe.finish_inspection(t=t + 1)                                     # a repeated FINISH (UI double click)
    pipe.next_cycle(t + 2)
    t = run(pipe, m, 5, lambda k: [], t0=t + 2.1)
    pipe.finish_inspection(t=t)
    assert rows == [True, True]                                          # two cycles, two rows, no duplicate
    res = [r["Result"] for r in log.read()][::-1]
    assert res == ["OK", "NG"]


# 14. a slow detector never blocks the caller: the AI worker takes the NEWEST frame only (bounded)
def test_slow_inference_never_blocks_frame_submission(engine_ok):
    from packet_vision.live import LiveInspector

    class Slow(ScriptedNMS):
        def predict(self, frame, conf=None, iou=None, agnostic=None):
            time.sleep(0.15)
            return ScriptedNMS.predict(self, frame, conf, iou, agnostic)
    pipe, m, rules = build(engine_ok, {"P1_kw": 1}, names=SIX)
    pipe.detector.m = Slow(m.names) if hasattr(pipe.detector, "m") else pipe.detector.m
    pipe.detector.m.next = [d("P1_kw", at(40, 60))]
    insp = LiveInspector(pipe)
    try:
        worst, t0 = 0.0, time.perf_counter()
        for _ in range(60):                                            # 2 s of 30 fps camera frames
            a = time.perf_counter()
            insp.submit(FRAME.copy())
            worst = max(worst, time.perf_counter() - a)
            time.sleep(1 / 30)
        elapsed = time.perf_counter() - t0
        processed = insp.stats().get("frames_processed", insp.stats().get("frames", 0))
    finally:
        insp.stop()
    assert worst < 0.05, f"submit blocked {worst * 1000:.0f} ms"
    assert elapsed < 3.0 and 0 < processed < 60                          # frames were dropped, never queued up
