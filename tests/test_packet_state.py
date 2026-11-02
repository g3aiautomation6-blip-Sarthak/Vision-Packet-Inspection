"""One authoritative, cycle-scoped packet state for the expected-packet panel, the detection table and the verdict.

Regression for "Packet 5 confirmed but still 'Seen...' and the cycle FAILs" (3.6 kW): a hidden-after-placement packet
(P6) leaves the view, ByteTrack keeps its lost track (track_buffer counts AI FRAMES - seconds at a slow live AI rate)
and RE-ACQUIRES it with the next packet placed at the same place (P5). The engine re-identifies the track as P5, but
the cycle state pinned the track to the hidden placement ("a confirmed hidden placement keeps its identity"), so P5
was never counted -> MISSING P5 -> FAIL, while the panel mixed the engine's packet state (P5 locked -> "Seen...").
Reproduced on the real recording 3.6kw_03 at <= 7.5 AI fps. Fix: after a re-acquisition (gap > lost_after_s or a
non-continuous match) the hidden placement is split off into its own record and the new identity is a new record;
the panel reads the verdict's own per-packet state.

Drives the REAL POC2 pipeline (ByteTrack, identity, cycle) with a scripted detector - SIMULATED detections.
Run:  python -m pytest tests/test_packet_state.py -q
"""
from pathlib import Path

import numpy as np
import pytest

from test_cycle_inspection import engine_ok  # noqa: F401  (fixture)
from test_detection_review import build, run, step
from vision_platform.services.detection_review import change_list, track_rows
from vision_platform.services.rules import FAIL, PASS, UNCERTAIN

ROOT = Path(__file__).resolve().parent.parent
A, HID, P5 = "PK_A", "PK_HID", "PK_C"                     # generic names; PK_C plays "packet 5"
HIDDEN = {HID: {"mode": "hidden_after_placement", "min_conf": 0.6, "min_frames": 2}}
EXP = {A: 1, HID: 1, P5: 1}
SPOT = [300, 300, 400, 420]                               # where the hidden packet goes in, and P5 is placed later


def d(cls, conf=0.9, box=None):
    return {"class_name": cls, "conf": conf, "box": list(box or {A: [40, 40, 110, 110]}[cls])}


def mid(p, pipe, rules):
    from vision_platform.services.live_engine import recipe_verdict
    return recipe_verdict(pipe, EXP, rules, {}, p.cfg["live"])


def final(p, pipe, rules):
    pipe.finish_inspection()
    return mid(p, pipe, rules)


def hidden_then_reacquired(p, gap_frames=15, p5_frames=10, p5_conf=0.9):
    pipe, m, rules = build(p, EXP, placement=HIDDEN)
    t = run(pipe, m, 4, lambda k: [d(A), d(HID, 0.9, SPOT)])                    # P6-like packet placed (confirmed)
    hid_track = next(o.id for o in pipe.tracker.objects.values() if o.locked_cls is not None and
                     pipe.platform_cycle.tracks[o.id]["cls"] == HID)
    t = run(pipe, m, gap_frames, lambda k: [d(A)], t0=t)                         # it went inside: out of view
    t = run(pipe, m, p5_frames, lambda k: [d(A), d(P5, p5_conf, SPOT)], t0=t)   # P5 placed at the same place
    return pipe, m, rules, hid_track, t


def test_reacquired_track_counts_the_hidden_packet_and_packet5(engine_ok):
    pipe, m, rules, hid_track, t = hidden_then_reacquired(engine_ok)
    tracks = {o.id for o in pipe.tracker.objects.values()}
    assert hid_track in tracks                                                   # ByteTrack re-used the track ...
    assert pipe.platform_cycle.tracks[hid_track]["cls"] == P5                    # ... and it now carries P5
    v = mid(engine_ok, pipe, rules)
    assert v["packet_states"][P5]["state"] == "OK" and v["packet_states"][HID]["state"] == "OK"
    v = final(engine_ok, pipe, rules)
    assert v["result"] == PASS and v["detected"] == {A: 1, HID: 1, P5: 1}, v
    rows = {r["class"]: r for r in track_rows(pipe, pipe.platform_cycle)}
    assert rows[HID]["counted"] and rows[HID]["engine_track"] == hid_track and not rows[HID]["visible"]
    assert rows[P5]["counted"] and rows[P5]["new_packet_on_reacquired_track"] and not rows[P5]["auto_corrected"]
    assert not [c for c in change_list(pipe, pipe.platform_cycle) if c["previous"] == HID]   # not a "correction"


def test_still_visible_hidden_packet_misidentified_adds_no_packet(engine_ok):
    pipe, m, rules = build(engine_ok, EXP, placement=HIDDEN)
    t = run(pipe, m, 4, lambda k: [d(A), d(HID, 0.9, SPOT)])
    run(pipe, m, 10, lambda k: [d(A), d(P5, 0.9, SPOT)], t0=t)                   # SAME place, continuously in view
    v = final(engine_ok, pipe, rules)
    assert v["result"] != PASS and v["detected"].get(P5, 0) == 0                 # never a second packet from one
    assert v["detected"][HID] == 1


def test_seen_becomes_ok_only_by_the_confirmation_rules(engine_ok):
    pipe, m, rules = build(engine_ok, EXP, placement=HIDDEN)
    t = run(pipe, m, 4, lambda k: [d(A), d(HID, 0.9, SPOT)])
    t = run(pipe, m, 2, lambda k: [d(A), d(P5, 0.4, [500, 40, 570, 110])], t0=t)  # weak: below the fast lock
    v = mid(engine_ok, pipe, rules)
    assert v["packet_states"][P5]["state"] in ("CONFIRMING", "UNCERTAIN") and v["packet_states"][P5]["count"] == 0
    assert v["result"] != PASS
    run(pipe, m, 6, lambda k: [d(A), d(P5, 0.9, [500, 40, 570, 110])], t0=t)     # clear evidence -> confirmed
    v = mid(engine_ok, pipe, rules)
    assert v["packet_states"][P5]["state"] == "OK" and v["packet_states"][P5]["count"] == 1
    assert final(engine_ok, pipe, rules)["result"] == PASS


def test_ambiguous_packet5_never_passes(engine_ok):
    pipe, m, rules = build(engine_ok, EXP, placement=HIDDEN)
    t = run(pipe, m, 4, lambda k: [d(A), d(HID, 0.9, SPOT)])
    run(pipe, m, 3, lambda k: [d(A), d(P5, 0.35, [500, 40, 570, 110])], t0=t)
    v = final(engine_ok, pipe, rules)
    assert v["result"] in (UNCERTAIN, FAIL) and v["packet_states"][P5]["state"] != "OK"


def test_repeated_detections_of_one_packet_count_once(engine_ok):
    pipe, m, rules = build(engine_ok, EXP, placement=HIDDEN)
    t = run(pipe, m, 4, lambda k: [d(A), d(HID, 0.9, SPOT)])
    run(pipe, m, 12, lambda k: [d(A), d(P5, 0.9, [500, 40, 570, 110]), d(P5, 0.8, [503, 43, 572, 112])], t0=t)
    v = final(engine_ok, pipe, rules)
    assert v["detected"][P5] == 1 and v["packet_states"][P5]["state"] == "OK" and v["result"] == PASS


def test_next_cycle_resets_packet_state(engine_ok):
    pipe, m, rules, hid_track, t = hidden_then_reacquired(engine_ok)
    assert final(engine_ok, pipe, rules)["result"] == PASS
    pipe.next_cycle(t + 0.1)
    run(pipe, m, 3, lambda k: [d(A)], t0=t + 0.2)
    v = mid(engine_ok, pipe, rules)
    assert v["packet_states"][HID]["state"] == "WAITING" and v["packet_states"][P5]["state"] == "WAITING"
    assert v["packet_states"][A]["state"] == "OK" and not pipe.platform_cycle.splits


def test_engine_class_mapping_maps_packet_states():
    from vision_platform.engines import map_verdict
    v = {"result": PASS, "detected": {"P5_SHARED": 1}, "packet_states": {"P5_SHARED": {"state": "OK", "count": 1}}}
    out = map_verdict(v, {"P5_SHARED": "P5_ANY_PRODUCT"})            # engine name -> this product's recipe name
    assert out["packet_states"] == {"P5_ANY_PRODUCT": {"state": "OK", "count": 1}}
    assert out["detected"] == {"P5_ANY_PRODUCT": 1}


def test_panel_uses_the_verdicts_packet_state_only():
    js = (ROOT / "vision_platform/web/static/js/inspection.js").read_text(encoding="utf-8")
    body = js[js.index("function renderPacketStates"):js.index("// ==================================================================== advanced")]
    assert "expectedPacketRow(p, v, done)" in body and "LIVE.verdict" in body and "LIVE.cycle.packets" not in body
    row = js[js.index("export function expectedPacketRow"):js.index("function renderPacketStates")]
    assert "v.detected" in row and "packet_states" in row                          # counts from the verdict itself


# a PASS can never coexist with a required packet that is not confirmed in the per-packet state
@pytest.mark.parametrize("scenario", ["reacquired", "plain", "duplicates"])
def test_pass_implies_every_required_packet_ok(engine_ok, scenario):
    if scenario == "reacquired":
        pipe, m, rules, _, t = hidden_then_reacquired(engine_ok)
    else:
        pipe, m, rules = build(engine_ok, EXP, placement=HIDDEN)
        t = run(pipe, m, 4, lambda k: [d(A), d(HID, 0.9, SPOT)])
        extra = [d(P5, 0.8, [503, 43, 572, 112])] if scenario == "duplicates" else []
        run(pipe, m, 10, lambda k: [d(A), d(P5, 0.9, [500, 40, 570, 110])] + extra, t0=t)
    v = final(engine_ok, pipe, rules)
    assert v["result"] == PASS
    for c, q in EXP.items():
        assert v["packet_states"][c]["state"] == "OK" and v["packet_states"][c]["count"] == q == v["detected"][c]
