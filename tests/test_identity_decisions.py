"""Identity decisions of the detector + crop classifier (services/verification.decide, class thresholds, the
handle used live): a packet's class is accepted only with sufficient classifier evidence, otherwise UNCERTAIN /
REJECT - never forced into P1. The cycle-level cases (disappearance after placement, missing, duplicate) are in
test_box_cycle.py / test_packet_level_verification.py.

Run:  python -m pytest tests/test_identity_decisions.py -q
"""
import threading

import numpy as np

from vision_platform.services import verification as VS
from vision_platform.services.verification import CORRECTED, UNCERTAIN, VERIFIED, class_thresholds, decide
from vision_platform.specialists import CallTimes

L = ["P1_kw", "P2_kw", "P3_kw"]
F = {"w_det": 1.0, "w_spec": 2.0, "min_identity_conf": 0.6, "min_classifier_conf": 0.7}


def probs(p1, p2, p3):
    return {"P1_kw": p1, "P2_kw": p2, "P3_kw": p3}


def test_p1_is_classified_as_p1():
    r = decide(L, "P1_kw", 0.8, probs(0.93, 0.05, 0.02), F)
    assert r["status"] == VERIFIED and r["final_class"] == "P1_kw"


def test_p2_is_not_accepted_as_p1_when_the_detector_says_p1():
    r = decide(L, "P1_kw", 0.55, probs(0.03, 0.95, 0.02), F)
    assert r["final_class"] == "P2_kw" and r["status"] == CORRECTED                 # an approved classifier corrects
    weak = decide(L, "P1_kw", 0.55, probs(0.30, 0.62, 0.08), F)                     # not sure enough to correct
    assert weak["status"] == UNCERTAIN                                               # flagged, never silently P1


def test_p3_is_never_accepted_as_p1_or_p2_against_strong_p3_evidence():
    for det in ("P1_kw", "P2_kw"):
        r = decide(L, det, 0.6, probs(0.02, 0.03, 0.95), F)
        assert r["final_class"] == "P3_kw" and r["status"] == CORRECTED


def test_ambiguous_crops_are_uncertain_never_p1():
    for p in (probs(0.34, 0.33, 0.33), probs(0.45, 0.45, 0.10)):
        r = decide(L, "P1_kw", 0.5, p, F)
        assert r["status"] == UNCERTAIN, r


def test_class_thresholds_are_calibrated_and_an_untrusted_class_is_never_accepted():
    samples = ([{"truth": "P1_kw", "probs": probs(0.9, 0.05, 0.05)}] * 20 +            # P1 reliable at >= 0.8
               [{"truth": "P2_kw", "probs": probs(0.85, 0.1, 0.05)}] * 2 +             # two P2 called P1 at 0.85
               [{"truth": "P2_kw", "probs": probs(0.05, 0.9, 0.05)}] * 20 +
               [{"truth": "P3_kw", "probs": probs(0.04, 0.92, 0.04)}] * 10 +           # the classifier calls P3 P2
               [{"truth": "P3_kw", "probs": probs(0.1, 0.1, 0.8)}] * 3)
    ct = class_thresholds(samples, L)
    thr = ct["thresholds"]
    assert thr["P1_kw"] == 0.9 and thr["P3_kw"] == 0.5                              # 0.85 P1 was wrong once
    assert thr["P2_kw"] is None                                                     # 20/30 correct: never trusted
    fu = {**F, "class_min_conf": thr}
    assert decide(L, "P2_kw", 0.9, probs(0.05, 0.9, 0.05), fu)["status"] == UNCERTAIN   # P2 untrusted -> review
    r = decide(L, "P1_kw", 0.8, probs(0.86, 0.1, 0.04), fu)
    assert r["status"] == UNCERTAIN and "class threshold" in r["reason"]
    assert decide(L, "P1_kw", 0.8, probs(0.95, 0.03, 0.02), fu)["status"] == VERIFIED
    assert not ct["detail"]["P1_kw"]["reliable"]                                     # < 30 predictions: flagged


class Fixed:
    def __init__(self, labels, p):
        self.labels, self.p = labels, p

    def classify_crops(self, img, boxes):
        return [np.array(self.p, np.float32) for _ in boxes]


def test_a_non_packet_crop_is_rejected_and_an_out_of_distribution_crop_uncertain():
    labels = L + ["not_a_packet"]
    h = object.__new__(VS.ProductVerifierHandle)
    h.groups, h.group_of = [L], {c: 0 for c in L}
    h.routing, h.fusion, h.uncertain_policy = {"strategy": "group"}, dict(F), "uncertain"
    h.reject_label, h.reject_policy, h.status, h.record = "not_a_packet", "uncertain", "t", {}
    h.lock, h.labels, h.timer = threading.Lock(), labels, CallTimes()
    det = [{"class_name": "P1_kw", "conf": 0.6, "box": [0, 0, 10, 10]}]
    h.predictor = Fixed(labels, [0.05, 0.05, 0.05, 0.85])                           # a background object
    final, trace, _, _ = h.apply(None, None, det)
    assert trace[0]["verification"] == VS.REJECTED and final[0]["identity_uncertain"]
    h.predictor = Fixed(labels, [0.3, 0.3, 0.3, 0.1])                               # nothing like any packet
    final, trace, _, _ = h.apply(None, None, det)
    assert trace[0]["verification"] == UNCERTAIN and final[0]["identity_uncertain"]
    assert final[0]["class_name"] == "P1_kw"                                         # flagged, not relabelled
