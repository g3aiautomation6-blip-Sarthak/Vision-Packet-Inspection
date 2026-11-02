"""Look-alike specialist routing, release gate, camera disconnect / reconnect (inspection engine v2).

A scripted specialist stands in for the CNN (its real accuracy is measured by tools/p2p3_specialist/train.py).
Run:  python -m pytest tests/test_inspection_engine_specialist.py -q
"""
import time

import cv2
import numpy as np
import pytest

from test_inspection_engine import LOOKALIKE, P, cfg, closed, packet, run, waving
from vision_platform.inspection_engine.config import engine_config
from vision_platform.inspection_engine.engine import InspectionEngine


class FakeSpecialist:
    """Returns a fixed status for every call (P2 / P3 / OTHER_UNKNOWN / UNKNOWN / ABSTAIN) and counts calls."""

    def __init__(self, status):
        self.status, self.calls = status, 0

    def classify(self, crop, yolo_class=None):
        self.calls += 1
        ident = {"P2": "P2_3.6kw", "P3": "P3_3.6kw"}.get(self.status)
        return {"status": self.status, "identity": ident, "top_prob": 0.99 if ident else 0.6, "margin": 0.9,
                "reason": f"scripted {self.status}", "quality": {"blur_ok": self.status != "ABSTAIN"}}


def engine(tmp_path, status, required, mode="authoritative", release=True):
    c = cfg()
    c["recognition"] = {**LOOKALIKE, "lookalike_classifier": {"mode": mode, "checkpoint": "x"}, "geometry": "advisory"}
    c["release"] = {"automatic_pass": release}
    sp = FakeSpecialist(status)
    e = InspectionEngine(c, "3_6kw", "standard", {"revision": 4, "required": required, "fail_on_unexpected": True,
                                                  "min_confidence": 0.5}, tmp_path / "store", classifier=sp)
    return e, sp


def crop_for(_box):
    return np.full((80, 80, 3), 128, np.uint8)


def run_c(e, packets, t_end, t0=0.0):
    t = t0
    while t <= t_end + 1e-9:
        e.process_detections([d for d in (p(t) for p in packets) if d is not None], t, (1920, 1080), crop_for)
        t = round(t + 0.1, 4)
    return e.snapshot()


def test_specialist_agrees_with_detector_confirms(tmp_path):
    e, sp = engine(tmp_path, "P2", {"P2_3.6kw": 1})
    e.start(0.0)
    s = run_c(e, [packet("P2_3.6kw", 0.5, 1.5)], 8)
    assert s["cycle"]["result"] == "PASS" and sp.calls > 0


@pytest.mark.parametrize("status", ["P3", "OTHER_UNKNOWN", "UNKNOWN", "ABSTAIN"])
def test_specialist_disagreement_or_abstention_never_confirms(tmp_path, status):
    """conflict (detector P2 vs specialist P3), P1/P4/P5/P6 proposed as P2 (OTHER), low confidence, blurred crop."""
    e, sp = engine(tmp_path, status, {"P2_3.6kw": 1})
    e.start(0.0)
    s = run_c(e, [packet("P2_3.6kw", 0.5, 1.5)], 9)
    assert s["cycle"]["counts"] == {} and s["cycle"]["unknown"], s["cycle"]
    if status == "P3":
        assert any(t["conflict_votes"] for t in s["tracks"])
    s = closed(e, 9.5)
    assert s["cycle"]["result"] == "FAIL" and "unresolved" in s["cycle"]["reason"]


def test_specialist_never_called_in_the_hand(tmp_path):
    e, sp = engine(tmp_path, "P3", {"P3_3.6kw": 1})
    e.start(0.0)
    run_c(e, [waving("P3_3.6kw", 0.5, 3.0)], 3.0)
    assert sp.calls == 0


def test_specialist_does_not_touch_other_classes(tmp_path):
    e, sp = engine(tmp_path, "OTHER_UNKNOWN", {"P4_3.6kw": 1})
    e.start(0.0)
    s = run_c(e, [packet("P4_3.6kw", 0.5, 1.5)], 8)
    assert sp.calls == 0 and s["cycle"]["result"] == "PASS"


def test_advisory_specialist_is_logged_only(tmp_path):
    e, sp = engine(tmp_path, "P3", {"P2_3.6kw": 1}, mode="advisory")
    e.start(0.0)
    s = run_c(e, [packet("P2_3.6kw", 0.5, 1.5)], 8)
    assert sp.calls > 0 and s["cycle"]["result"] == "PASS"         # advisory: the detector's vote stands


def test_full_cycle_with_specialist_any_order(tmp_path):
    class PerClass(FakeSpecialist):
        def classify(self, crop, yolo_class=None):
            self.calls += 1
            return {"status": yolo_class.split("_")[0], "identity": yolo_class, "reason": "agrees", "top_prob": 0.99}
    c = cfg()
    c["recognition"] = {**LOOKALIKE, "lookalike_classifier": {"mode": "authoritative", "checkpoint": "x"}}
    e = InspectionEngine(c, "3_6kw", "standard", {"revision": 4, "required": {x: 1 for x in P}, "fail_on_unexpected": True,
                                                  "min_confidence": 0.5}, tmp_path / "store", classifier=PerClass("P2"))
    e.start(0.0)
    order = ["P6_3.6kw", "P3_3.6kw", "P1_3.6kw", "P2_3.6kw", "P5_3.6kw", "P4_3.6kw"]
    pk = [packet(c_, 1 + i * 2.5, 2 + i * 2.5, 3.6 + i * 2.5, x=300 + 220 * i) for i, c_ in enumerate(order)]
    s = run_c(e, pk, 25)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {x: 1 for x in P}


def test_release_gate_trial_pass(tmp_path):
    e, sp = engine(tmp_path, "P2", {"P2_3.6kw": 1}, release=False)
    e.start(0.0)
    s = run_c(e, [packet("P2_3.6kw", 0.5, 1.5)], 8)
    assert s["cycle"]["result"] == "TRIAL_PASS" and "TRIAL" in s["cycle"]["reason"]
    assert any(ev["type"] == "cycle.trial_pass" for ev in e.store.events())
    assert not any(ev["type"] == "cycle.pass" for ev in e.store.events())


def test_box_clearance_recorded_on_cycle(tmp_path):
    e, sp = engine(tmp_path, "P2", {"P2_3.6kw": 1})
    e.start(0.0)
    s = run_c(e, [packet("P2_3.6kw", 0.5, 1.5, t_hide=8.0)], 8)
    cid = s["cycle"]["cycle_id"]
    run_c(e, [], 11, t0=8.1)
    e.confirm_box_cleared(11.2)
    assert e.store.get_cycle(cid)["box_cleared_at"]


def test_camera_disconnect_and_reconnect_keep_the_cycle(tmp_path):
    """The source ends (camera unplugged / video end) -> the cycle stays IN PROGRESS, nothing is closed or counted;
    a new source continues the SAME cycle."""
    import types
    from test_inspection_engine_platform import FakeModel, fake_service, st_for
    from vision_platform.inspection_engine.live_session import LiveSessionV2
    vid = tmp_path / "cam.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 240))
    for i in range(20):
        w.write(np.full((240, 320, 3), i * 5, np.uint8))
    w.release()
    m = FakeModel()
    s = LiveSessionV2(fake_service(tmp_path, m), st_for())
    ended = []
    s.on_source_end = ended.append
    try:
        s.start_inspection()
        cid = s.snapshot()["engine_v2"]["cycle"]["cycle_id"]
        s.start_source(video_path=str(vid))
        for _ in range(100):
            if ended:
                break
            time.sleep(0.05)
        assert ended and "end of video" in ended[0]                          # disconnect reported, not hidden
        st = s.snapshot()["engine_v2"]
        assert st["cycle"]["cycle_id"] == cid and st["cycle"]["status"] == "CYCLE_IN_PROGRESS"
        s.start_source(video_path=str(vid))                                  # reconnect
        time.sleep(0.5)
        assert s.snapshot()["engine_v2"]["cycle"]["cycle_id"] == cid and s.frames_read > 20
    finally:
        s.close()


def test_engine_uses_the_specialists_own_padded_crop(tmp_path):
    """process_frame hands the classifier its training-time crop (classifier.crop), not the raw detector box."""
    class Padded(FakeSpecialist):
        def crop(self, frame, box):
            self.cropped = True
            return frame[:80, :80]

    class Det:
        def detect(self, frame):
            return []
    e, sp = engine(tmp_path, "P2", {"P2_3.6kw": 1})
    sp.__class__ = Padded
    e.detector = Det()
    seen = []
    e.process_detections = lambda dets, t, wh, crop_for: seen.append(crop_for((10, 10, 20, 20)))
    e.process_frame(np.zeros((100, 100, 3), np.uint8), 0.0)
    assert getattr(sp, "cropped", False) and seen[0].shape[:2] == (80, 80)


@pytest.mark.parametrize("status,result", [("P3", "corrected"), ("P2", "agree"), ("UNKNOWN", "detector"),
                                           ("ABSTAIN", "detector"), ("OTHER_UNKNOWN", "no_vote")])
def test_correct_mode_autocorrects_only_confident_lookalikes(tmp_path, status, result):
    """correct mode: a confident specialist P3 fixes a detector P2 (counted as P3); unsure -> detector stands;
    OTHER_UNKNOWN is never forced into a look-alike."""
    e, sp = engine(tmp_path, status, {"P2_3.6kw": 1, "P3_3.6kw": 1}, mode="correct")
    e.start(0.0)
    s = run_c(e, [packet("P2_3.6kw", 0.5, 1.5)], 9)
    counts = s["cycle"]["counts"]
    expect = {"corrected": {"P3_3.6kw": 1}, "agree": {"P2_3.6kw": 1}, "detector": {"P2_3.6kw": 1}, "no_vote": {}}
    assert counts == expect[result], s["cycle"]
    if result == "corrected":
        assert any(t.get("corrected_votes") for t in s["tracks"])


def test_correct_mode_never_called_for_other_classes_or_in_hand(tmp_path):
    e, sp = engine(tmp_path, "P3", {"P4_3.6kw": 1}, mode="correct")
    e.start(0.0)
    s = run_c(e, [packet("P4_3.6kw", 0.5, 1.5)], 8)
    assert sp.calls == 0 and s["cycle"]["result"] == "PASS"
    e, sp = engine(tmp_path / "b", "P3", {"P2_3.6kw": 1}, mode="correct")
    e.start(0.0)
    run_c(e, [waving("P2_3.6kw", 0.5, 3.0)], 3.0)
    assert sp.calls == 0


def test_box_removed_without_camera_view_allows_next_cycle(tmp_path):
    """Test video ended with packets in its last frame: the camera cannot see the area any more, so the operator's
    'Box removed' alone makes the next cycle possible (recorded); with a view it still needs a clear area."""
    e, sp = engine(tmp_path, "P2", {"P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P2_3.6kw", 0.5, 1.5)], 8)
    e.confirm_box_cleared(8.1)
    assert not e.cycle.can_start_next()[0]                      # view available + packet visible -> refused
    s = e.confirm_box_cleared(8.2, view_available=False)
    assert e.cycle.can_start_next()[0] and e.cycle.state["box_cleared_note"]
    e.next_cycle(8.3)


def test_cycle_recorder_writes_fixed_rate_video(tmp_path):
    """Frames of a running cycle are recorded at a fixed rate (wall-clock timing kept); no cycle -> file closed."""
    import json as _json
    from vision_platform.inspection_engine.recording import CycleRecorder
    r = CycleRecorder(tmp_path / "rec", fps=10)
    f = np.full((120, 160, 3), 100, np.uint8)
    for i in range(10):                                   # 10 frames over 2.0 s (5 fps arrival)
        r.add(f, "c1", t=i * 0.2)
    r.add(f, None, t=2.0)
    r.close()
    vids = list((tmp_path / "rec").rglob("c1.mp4"))
    meta = _json.loads(vids[0].with_suffix(".json").read_text())
    assert vids and 18 <= meta["frames"] <= 20 and meta["fps"] == 10    # 1.8-2.0 s at 10 fps


def test_session_finish_returns_the_verdict_fields_the_page_reads(tmp_path):
    from test_inspection_engine_platform import FakeModel, fake_service, st_for
    from vision_platform.inspection_engine.live_session import LiveSessionV2
    s = LiveSessionV2(fake_service(tmp_path, FakeModel()), st_for())
    try:
        s.start_inspection()
        r = s.finish()
        assert r["result"] == "FAIL" and r["reasons"] and r["missing"] and r["cycle"]["result"] == "FAIL"
    finally:
        s.close()
