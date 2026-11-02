"""Packet-level verification of a live cycle (services/cycle_state.py): every required packet individually VERIFIED,
counted only after a confirmed placement, kept after it disappears, never duplicated by repeated frames, identity
gated by the product's identity verifier (reject / uncertain policy), PASS never from a total count.

Drives the REAL POC2 pipeline (ByteTrack, temporal identity, cycle) with a scripted detector - SIMULATED detections -
and a scripted identity classifier attached through the real ProductVerifierHandle.engine_hook (its probabilities
depend on where the packet is, i.e. on the physical object, not on the detector's label).
Run:  python -m pytest tests/test_packet_level_verification.py -q
"""
import threading

import numpy as np
import pytest

from test_cycle_inspection import engine_ok  # noqa: F401  (fixture)
from test_detection_review import build, run
from vision_platform.services import cycle_state as CS
from vision_platform.services import verification as VS
from vision_platform.services.rules import FAIL, PASS, UNCERTAIN
from vision_platform.specialists import CallTimes

P2, P3, P1, HID = "PK_TWO", "PK_THREE", "PK_ONE", "PK_HID"
REJ = "not_a_packet"
LEFT, RIGHT, FAR = [40, 40, 110, 110], [200, 40, 270, 110], [400, 300, 470, 370]
HIDDEN = {HID: {"mode": "hidden_after_placement", "min_conf": 0.6, "min_frames": 2}}
F = {"w_det": 1.0, "w_spec": 2.0, "min_identity_conf": 0.6, "min_classifier_conf": 0.6}


def d(cls, box, conf=0.9):
    return {"class_name": cls, "conf": conf, "box": list(box)}


class ByPlace:
    """Classifier probabilities by the crop's place: {x1 of the box: {label: p}} (labels in output order)."""
    def __init__(self, labels, table):
        self.labels, self.table = labels, table

    def classify_crops(self, img, boxes):
        out = []
        for b in boxes:
            k = min(self.table, key=lambda x: abs(x - b[0]))
            out.append(np.array([self.table[k].get(c, 0.0) for c in self.labels], np.float32))
        return out


def verifier(group, table, reject_policy="uncertain"):
    labels = list(group) + [REJ]
    h = object.__new__(VS.ProductVerifierHandle)
    h.groups, h.group_of = [list(group)], {c: 0 for c in group}
    h.routing, h.fusion, h.uncertain_policy = {"strategy": "group"}, dict(F), "uncertain"
    h.reject_label, h.reject_policy, h.status = REJ, reject_policy, "scripted verifier"
    h.lock, h.predictor, h.labels, h.timer, h.record = threading.Lock(), ByPlace(labels, table), labels, CallTimes(), {}
    return h


def cycle(p, expected, frames, placement=None, ver=None, names=None):
    """frames: [(n, fn(k) -> detections)]; returns (mid-cycle verdict before FINISH, final verdict, pipe)."""
    from vision_platform.pipeline_adapter import existence_gate
    from vision_platform.services.live_engine import recipe_verdict
    pipe, m, rules = build(p, expected, placement=placement, names=names or sorted(set(expected) | {P1, P2, P3}))
    if ver is not None:
        ver.engine_hook(pipe, None, existence_gate(p.cfg))
    t = 0.0
    for n, fn in frames:
        t = run(pipe, m, n, fn, t0=t)
    mid = recipe_verdict(pipe, expected, rules, {}, p.cfg["live"])
    pipe.finish_inspection()
    return mid, recipe_verdict(pipe, expected, rules, {}, p.cfg["live"]), pipe


def st(v, c):
    return v["packet_states"][c]["status"]


# ==================================================================== cycle PASS / FAIL, per packet
def test_pass_needs_every_packet_verified_and_every_detection_is_logged(engine_ok):
    mid, v, pipe = cycle(engine_ok, {P1: 1, P2: 1}, [(10, lambda k: [d(P1, LEFT), d(P2, RIGHT)])])
    assert v["result"] == PASS and st(v, P1) == st(v, P2) == CS.VERIFIED
    assert v["packet_states"][P1]["confidence"] > 0.5 and "placement confirmed" in v["packet_states"][P1]["reason"]
    log = pipe.platform_cycle.detections
    assert log and {"t", "track", "class", "conf", "box", "verification"} <= set(log[0])
    assert {x["class"] for x in log} == {P1, P2} and all(x["track"] is not None for x in log)
    assert v["detection_log"]["logged"] == len(log)


def test_missing_packet_is_not_seen_while_running_and_missing_after_finish(engine_ok):
    mid, v, _ = cycle(engine_ok, {P1: 1, P2: 1}, [(10, lambda k: [d(P1, LEFT)])])
    assert st(mid, P2) == CS.NOT_SEEN and mid["result"] != PASS
    assert v["result"] == FAIL and st(v, P2) == CS.MISSING and st(v, P1) == CS.VERIFIED
    assert v["missing"] == {P2: 1}


def test_repeated_frames_and_reacquisition_of_one_packet_never_duplicate(engine_ok):
    # the same physical P1 for 40 frames, out of view, then back (a new track): one placement event
    mid, v, _ = cycle(engine_ok, {P1: 1}, [(40, lambda k: [d(P1, LEFT)]), (20, lambda k: []),
                                          (15, lambda k: [d(P1, LEFT)])])
    assert v["result"] == PASS and v["detected"] == {P1: 1} and st(v, P1) == CS.VERIFIED
    # two P1 seen together = two physical packets -> DUPLICATE
    _, v2, _ = cycle(engine_ok, {P1: 1}, [(12, lambda k: [d(P1, LEFT), d(P1, FAR)])])
    assert v2["result"] == FAIL and st(v2, P1) == CS.DUPLICATE and v2["duplicates"] == {P1: 1}


def test_packet_hidden_after_verified_placement_stays_counted(engine_ok):
    mid, v, _ = cycle(engine_ok, {P1: 1, HID: 1}, [(6, lambda k: [d(P1, LEFT), d(HID, FAR)]),
                                                   (25, lambda k: [d(P1, LEFT)])],      # HID went inside the box
                      placement=HIDDEN, names=sorted({P1, P2, P3, HID}))
    assert v["result"] == PASS and st(v, HID) == CS.VERIFIED and v["detected"][HID] == 1
    # seen once only (placement never confirmed): never PASS, never a definite MISSING either
    _, v2, _ = cycle(engine_ok, {P1: 1, HID: 1}, [(1, lambda k: [d(P1, LEFT), d(HID, FAR)]),
                                                  (12, lambda k: [d(P1, LEFT)])],
                     placement=HIDDEN, names=sorted({P1, P2, P3, HID}))
    assert v2["result"] != PASS and st(v2, HID) != CS.VERIFIED


# ==================================================================== identity verification
def test_p2_p3_confusion_corrected_by_the_verifier(engine_ok):
    # physical P2 on the left, physical P3 on the right - the detector calls BOTH P2
    frames = [(12, lambda k: [d(P2, LEFT, 0.7), d(P2, RIGHT, 0.7)])]
    _, det_only, _ = cycle(engine_ok, {P2: 1, P3: 1}, frames)
    assert det_only["result"] == FAIL and st(det_only, P2) == CS.DUPLICATE and st(det_only, P3) == CS.MISSING
    ver = verifier([P2, P3], {40: {P2: 0.95, P3: 0.03}, 200: {P2: 0.03, P3: 0.95}})
    _, v, pipe = cycle(engine_ok, {P2: 1, P3: 1}, frames, ver=ver)
    assert v["result"] == PASS and st(v, P2) == st(v, P3) == CS.VERIFIED
    outcomes = {x["verification"] for x in pipe.platform_cycle.detections}
    assert {"VERIFIED", "CORRECTED"} <= outcomes
    assert "identity verified" in v["packet_states"][P3]["reason"]


def test_correct_packets_are_not_rejected_by_a_confident_verifier(engine_ok):
    ver = verifier([P1, P2], {40: {P1: 0.9, P2: 0.05}, 200: {P1: 0.05, P2: 0.9}})
    _, v, pipe = cycle(engine_ok, {P1: 1, P2: 1}, [(10, lambda k: [d(P1, LEFT), d(P2, RIGHT)])], ver=ver)
    assert v["result"] == PASS
    assert not [x for x in pipe.platform_cycle.detections if x["verification"] in ("REJECTED", "UNCERTAIN")]


@pytest.mark.parametrize("policy, result", [("uncertain", UNCERTAIN), ("suppress", FAIL)])
def test_rejected_background_never_becomes_the_missing_packet(engine_ok, policy, result):
    # the real P2 is absent; something on the right looks like P2 to the detector, the verifier says "not a packet"
    frames = [(12, lambda k: [d(P1, LEFT), d(P2, RIGHT, 0.8)])]
    _, det_only, _ = cycle(engine_ok, {P1: 1, P2: 1}, frames)
    assert det_only["result"] == PASS                                   # detector alone: a FALSE PASS
    ver = verifier([P1, P2], {40: {P1: 0.95, P2: 0.02, REJ: 0.03}, 200: {P1: 0.02, P2: 0.08, REJ: 0.9}}, policy)
    _, v, pipe = cycle(engine_ok, {P1: 1, P2: 1}, frames, ver=ver)
    assert v["result"] == result and st(v, P2) != CS.VERIFIED and st(v, P1) == CS.VERIFIED
    assert any(x["verification"] == "REJECTED" for x in pipe.platform_cycle.detections)
    if policy == "uncertain":
        assert st(v, P2) == UNCERTAIN and "REJECTED" in v["packet_states"][P2]["reason"]


def test_rejected_background_next_to_a_real_packet_adds_nothing(engine_ok):
    frames = [(12, lambda k: [d(P1, LEFT), d(P1, FAR, 0.8)])]          # real P1 + a P1-looking background object
    _, det_only, _ = cycle(engine_ok, {P1: 1}, frames)
    assert det_only["result"] == FAIL and st(det_only, P1) == CS.DUPLICATE
    ver = verifier([P1, P2], {40: {P1: 0.95, P2: 0.02, REJ: 0.03}, 400: {P1: 0.05, P2: 0.05, REJ: 0.9}})
    _, v, _ = cycle(engine_ok, {P1: 1}, frames, ver=ver)
    assert v["result"] == PASS and v["detected"] == {P1: 1}


def test_uncertain_identity_is_never_forced_into_a_packet_class(engine_ok):
    ver = verifier([P1, P2], {40: {P1: 0.95, P2: 0.03}, 200: {P1: 0.5, P2: 0.45}})      # right: ambiguous
    _, v, pipe = cycle(engine_ok, {P1: 1, P2: 1}, [(12, lambda k: [d(P1, LEFT), d(P2, RIGHT, 0.6)])], ver=ver)
    assert v["result"] == UNCERTAIN and st(v, P2) == UNCERTAIN and st(v, P1) == CS.VERIFIED
    assert "identity not verified" in v["packet_states"][P2]["reason"]
    assert v["detected"].get(P2, 0) == 0                                # not counted as P2


# ==================================================================== the packet-level PASS guard
def test_pass_guard_requires_individual_verification(monkeypatch):
    """Even if the count rule said PASS, a required packet without its own verified record cannot PASS."""
    monkeypatch.setattr(CS, "evaluate_counts", lambda *a, **k: {"result": PASS, "reasons": [], "missing": {},
                                                                 "duplicates": {}, "unexpected": {}, "uncertain": {},
                                                                 "unverifiable": {}, "blocked": [], "detected": {}})
    v = CS.cycle_verdict({}, lambda a, b: 0, {"A": 1}, {}, 5, 0.0, False, final=True)
    assert v["result"] == UNCERTAIN and "NOT INDIVIDUALLY VERIFIED: A" in v["reasons"]


def test_identity_gate():
    assert CS.identity_gate({}) == (True, None)                                           # detector only
    assert CS.identity_gate({"identity": {"VERIFIED": 2, "UNCERTAIN": 3}}) == (True, None)
    assert CS.identity_gate({"identity": {"UNCERTAIN": 4}}) == (False, "UNCERTAIN")
    assert CS.identity_gate({"identity": {"REJECTED": 4, "VERIFIED": 1}}) == (False, "REJECTED")
    assert CS.identity_gate({"identity": {"REJECTED": 1, "VERIFIED": 1}})[0] is False     # tie: not verified
