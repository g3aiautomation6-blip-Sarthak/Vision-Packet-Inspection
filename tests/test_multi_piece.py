"""Multi-piece packets (recognition.multi_piece_classes): a packet whose contents lie in the box as 1, 2, 3 ... separate
pieces / bags is counted ONCE, every further piece joins it at once (no duplicate, no settle delay). Production case
2026-11-05 (cycles 4c86bba7, ca8a4515): the P1 connector set split over two bags -> "duplicate P1" FAIL.

Run:  python -m pytest tests/test_multi_piece.py -q
"""
import pytest

from test_inspection_engine import LOOKALIKE, P, REQ, closed, make, packet, run, six

MULTI = {"recognition": {**LOOKALIKE, "multi_piece_classes": ["P1_3.6kw"]}}


def pieces_of_p1(n, t0=1.0, gap=0.0):
    """n separate P1 pieces / bags lying apart in the box (lower rows, 400 px apart)."""
    spots = [(400, 820), (800, 820), (1200, 820), (1600, 820), (600, 1000), (1000, 1000)]
    return [packet("P1_3.6kw", t0 + i * gap, t0 + i * gap + 1.0, x=spots[i][0], y=spots[i][1], size=120)
            for i in range(n)]


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_p1_in_any_number_of_pieces_counts_once_and_passes(tmp_path, n):
    e = make(tmp_path, over=MULTI)
    e.start(0.0)
    s = run(e, six(P, hide=False) + pieces_of_p1(n - 1 if n > 1 else 0, t0=2.0), 25)
    s = closed(e, 25.5) if s["cycle"]["status"] == "CYCLE_IN_PROGRESS" else s
    assert s["cycle"]["result"] == "PASS", s["cycle"]
    assert s["cycle"]["counts"] == REQ and not s["cycle"]["duplicates"]
    assert s["cycle"]["pieces"] == ({"P1_3.6kw": n} if n > 1 else {})
    if n > 1:
        assert f"P1 in {n} pieces" in s["cycle"]["reason"]


def test_pieces_arriving_one_by_one_never_duplicate(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1}, over=MULTI)
    e.auto_complete_s = None
    e.start(0.0)
    run(e, pieces_of_p1(3, t0=0.5, gap=2.0), 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {"P1_3.6kw": 1}, s["cycle"]
    assert not any(ev["type"] == "packet.duplicate_detected" for ev in e.store.events())
    assert sum(ev["type"] == "packet.piece_joined" for ev in e.store.events()) == 2


def test_extra_piece_placed_last_does_not_delay_completion(tmp_path):
    """The last P1 bag joins at once: the cycle auto-completes as soon as it would without it (no 3 s settle)."""
    e1, e2 = make(tmp_path / "a", over=MULTI), make(tmp_path / "b", over=MULTI)
    for e in (e1, e2):
        e.start(0.0)
    order = ["P1_3.6kw", "P2_3.6kw", "P3_3.6kw", "P4_3.6kw", "P5_3.6kw", "P6_3.6kw"]
    s1 = run(e1, six(order, hide=False), 25)
    s2 = run(e2, six(order, hide=False) + [packet("P1_3.6kw", 13.0, 14.0, x=1600, y=850)], 25)
    assert s1["cycle"]["result"] == s2["cycle"]["result"] == "PASS", s2["cycle"]
    t1 = next(ev["t"] for ev in e1.store.events() if ev["type"] == "cycle.completed")
    t2 = next(ev["t"] for ev in e2.store.events() if ev["type"] == "cycle.completed")
    assert t2 - t1 <= 0.5, (t1, t2)


def test_without_setting_two_p1_bags_stay_a_duplicate(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1})
    e.start(0.0)
    run(e, pieces_of_p1(2, t0=0.5, gap=1.5), 8)
    s = closed(e, 8.5)
    assert s["cycle"]["result"] == "FAIL" and s["cycle"]["duplicates"] == ["P1_3.6kw"]


def test_other_classes_keep_duplicate_detection(tmp_path):
    e = make(tmp_path, required={"P1_3.6kw": 1, "P5_3.6kw": 1}, over=MULTI)
    e.start(0.0)
    run(e, pieces_of_p1(2) + [packet("P5_3.6kw", 0.5, 1.5, x=400, y=300),
                              packet("P5_3.6kw", 2.0, 3.0, x=1300, y=300)], 10)
    s = closed(e, 10.5)
    assert s["cycle"]["result"] == "FAIL" and s["cycle"]["duplicates"] == ["P5_3.6kw"], s["cycle"]
    assert s["cycle"]["counts"]["P1_3.6kw"] == 1


def test_p1_lookalike_elimination_still_works(tmp_path):
    """A box read mostly P1 but with real P3 evidence still becomes P3 when another packet holds P1 (recipe
    elimination) - multi-piece only takes entries that no required identity needs."""
    flip = lambda t: "P3_3.6kw" if int(t * 10) % 3 == 0 else "P1_3.6kw"      # ~1/3 P3 votes
    e = make(tmp_path, required={"P1_3.6kw": 1, "P3_3.6kw": 1}, over=MULTI)
    e.auto_complete_s = None
    e.start(0.0)
    run(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1200, flip=flip)], 10)
    s = closed(e, 10.5)
    assert s["cycle"]["counts"] == {"P1_3.6kw": 1, "P3_3.6kw": 1} and s["cycle"]["result"] == "PASS", s["cycle"]


def test_misread_p2_is_never_hidden_as_a_p1_piece(tmp_path):
    """2026-11-06 cycle ca349428: the P2 bag read mostly P1 (a few P2 votes) was absorbed as a P1 piece -> P2 missing
    without any warning. A box with evidence for a still-missing required packet must stay visible (duplicate)."""
    flip = lambda t: "P2_3.6kw" if int(t * 10) % 8 == 0 else "P1_3.6kw"      # ~1/8 P2 votes, below alt_min_share
    e = make(tmp_path, required={"P1_3.6kw": 1, "P2_3.6kw": 1}, over=MULTI)
    e.auto_complete_s = None
    e.start(0.0)
    run(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1200, flip=flip)], 10)
    s = closed(e, 10.5)
    assert s["cycle"]["result"] == "FAIL" and not s["cycle"]["pieces"], s["cycle"]


# ------------------------------------------------------------------ the look-alike classifier as second opinion
# 2026-11-06 cycle e57fa0a2 (measured): the real P2 bag read P1 by YOLO in 124/124 frames (classifier: P2 16, OTHER 58,
# UNKNOWN 50); a P1 bag (pieces + red ring) read P2/P3 by YOLO (classifier: OTHER 60, UNKNOWN 17) -> counted as P2.
import numpy as np  # noqa: E402

from test_inspection_engine import cfg  # noqa: E402
from vision_platform.inspection_engine.engine import InspectionEngine  # noqa: E402


class ByPlace:
    """Scripted classifier: the answer depends on WHERE the packet lies (crop value = box x / 10) and cycles through
    the given answer list per call, like the real classifier's mix of answers on one bag."""

    def __init__(self, plan, default=("OTHER_UNKNOWN",)):
        self.plan, self.default, self.n = plan, default, {}

    def classify(self, crop, yolo_class=None):
        x = int(crop[0, 0, 0]) * 10
        seq = next((s for (lo, hi), s in self.plan.items() if lo <= x < hi), self.default)
        k = self.n[x] = self.n.get(x, -1) + 1
        st = seq[k % len(seq)]
        ident = {"P2": "P2_3.6kw", "P3": "P3_3.6kw"}.get(st)
        return {"status": st, "identity": ident, "top_prob": 0.95, "margin": 0.8, "reason": "scripted",
                "quality": {"blur_ok": True}}


def crop_at(box):
    return np.full((80, 80, 3), int(box[0] // 10) % 256, np.uint8)


def spec_engine(tmp_path, plan, required):
    c = cfg()
    c["recognition"] = {**MULTI["recognition"], "lookalike_classifier": {"mode": "correct", "checkpoint": "x"}}
    e = InspectionEngine(c, "3_6kw", "standard", {"revision": 4, "required": required, "fail_on_unexpected": True,
                                                  "min_confidence": 0.5}, tmp_path / "store", classifier=ByPlace(plan))
    e.auto_complete_s = None
    return e


def run_c(e, packets, t_end):
    t = 0.0
    while t <= t_end + 1e-9:
        e.process_detections([d for d in (p(t) for p in packets) if d is not None], t, (1920, 1080), crop_at)
        t = round(t + 0.1, 4)
    return e.snapshot()


def test_classifier_veto_p1_bag_read_as_p2_is_never_counted_p2(tmp_path):
    """YOLO says P2, the classifier says 'not P2/P3' most of the time: never a P2 count (unresolved -> FAIL)."""
    other_mostly = ("OTHER_UNKNOWN", "OTHER_UNKNOWN", "UNKNOWN")
    e = spec_engine(tmp_path, {(1100, 1300): other_mostly}, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P2_3.6kw", 0.5, 1.5, x=1200)], 10)
    s = closed(e, 10.5)
    assert s["cycle"]["result"] == "FAIL" and s["cycle"]["counts"].get("P2_3.6kw", 0) == 0, s["cycle"]
    assert "unresolved" in s["cycle"]["reason"]


def test_real_p2_read_as_p1_is_not_absorbed_as_a_p1_piece(tmp_path):
    """YOLO says P1 on the real P2 bag; the classifier says P2 now and then: it must NOT join P1 (duplicate P1)."""
    sometimes_p2 = ("OTHER_UNKNOWN", "UNKNOWN", "OTHER_UNKNOWN", "UNKNOWN", "OTHER_UNKNOWN", "P2", "OTHER_UNKNOWN")
    e = spec_engine(tmp_path, {(1100, 1300): sometimes_p2}, {"P1_3.6kw": 1, "P3_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1200),
              packet("P3_3.6kw", 0.5, 1.5, x=800, y=850)], 10)
    s = closed(e, 10.5)
    assert s["cycle"]["result"] == "FAIL" and not s["cycle"]["pieces"], s["cycle"]
    assert s["cycle"]["duplicates"] == ["P1_3.6kw"]


def test_real_second_p1_bag_confirmed_by_classifier_joins(tmp_path):
    """A second P1 bag the classifier always calls 'not P2/P3' joins P1; the real P2 is still recognised."""
    e = spec_engine(tmp_path, {(1500, 1700): ("P2",)}, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1000),
              packet("P2_3.6kw", 0.5, 1.5, x=1600)], 10)
    s = closed(e, 10.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["pieces"] == {"P1_3.6kw": 2}, s["cycle"]


# ------------------------------------------------------------------ low-confidence pieces (2026-11-18: 6 of 27 FAILs)
# A bag with only SOME pieces of P1 stays below the 0.5 vote confidence: its identity never confirms and the cycle
# failed with "unresolved". With P1 counted elsewhere and the classifier confirming "not P2/P3", it is one more piece.
def test_low_confidence_extra_p1_bag_joins_counted_p1(tmp_path):
    e = spec_engine(tmp_path, {}, {"P1_3.6kw": 1})                 # classifier: OTHER everywhere
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1200, conf=0.35)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["pieces"] == {"P1_3.6kw": 2}, s["cycle"]


@pytest.mark.parametrize("n", [1, 2, 3])
def test_p1_in_faint_bags_only_still_counts_p1(tmp_path, n):
    """EVERY bag of P1 faint (below the vote confidence): with strong classifier confirmation ('not P2/P3' in
    every answer) P1 is still counted once, the other bags are pieces."""
    e = spec_engine(tmp_path, {}, {"P1_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400 + 400 * i, conf=0.35) for i in range(n)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {"P1_3.6kw": 1}, s["cycle"]
    assert s["cycle"]["pieces"] == ({"P1_3.6kw": n} if n > 1 else {})


def test_faint_p1_bag_with_weak_confirmation_never_counts_p1(tmp_path):
    """A faint bag the classifier is unsure about (UNKNOWN half the time): not enough to count P1 - missing P1."""
    e = spec_engine(tmp_path, {(1100, 1300): ("OTHER_UNKNOWN", "UNKNOWN")}, {"P1_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=1200, conf=0.35)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "FAIL" and s["cycle"]["missing"] == {"P1_3.6kw": 1}, s["cycle"]


def test_low_confidence_bag_with_lookalike_answers_stays_unresolved(tmp_path):
    """The classifier says P2 now and then on the faint 'P1' bag: it may be the P2 - never absorbed, FAIL."""
    e = spec_engine(tmp_path, {(1100, 1300): ("OTHER_UNKNOWN", "OTHER_UNKNOWN", "P2", "OTHER_UNKNOWN")},
                    {"P1_3.6kw": 1, "P3_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1200, conf=0.35),
              packet("P3_3.6kw", 0.5, 1.5, x=800, y=850)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "FAIL" and not s["cycle"]["pieces"], s["cycle"]


# ------------------------------------------------------------------ lookalike_other_class (2026-11-19)
# YOLO v019 reads 30 of 62 new P1 photos as P2 / P3; the classifier calls all 62 "not P2 / P3".
def other_engine(tmp_path, plan, required):
    e = spec_engine(tmp_path, plan, required)
    e.transfer.registry.other_class = "P1_3.6kw"
    return e


def test_p1_read_as_p2_firmly_not_p2_counts_as_p1(tmp_path):
    e = other_engine(tmp_path, {(1500, 1700): ("P2",)}, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P2_3.6kw", 0.5, 1.5, x=400),                 # the P1 bag YOLO calls P2 (classifier: OTHER)
              packet("P2_3.6kw", 0.5, 1.5, x=1600)], 12)          # the real P2
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {"P1_3.6kw": 1, "P2_3.6kw": 1}, s["cycle"]


def test_second_p1_bag_read_as_p3_joins_as_piece(tmp_path):
    e = other_engine(tmp_path, {}, {"P1_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P3_3.6kw", 0.5, 1.5, x=1200)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["pieces"] == {"P1_3.6kw": 2}, s["cycle"]


def test_real_p2_with_mixed_answers_never_becomes_p1(tmp_path):
    """The classifier says P2 now and then: not firm - never turned into P1 (P1 missing, FAIL)."""
    e = other_engine(tmp_path, {(300, 500): ("OTHER_UNKNOWN", "OTHER_UNKNOWN", "OTHER_UNKNOWN", "P2")},
                     {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P2_3.6kw", 0.5, 1.5, x=400)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "FAIL" and s["cycle"]["counts"].get("P1_3.6kw", 0) == 0, s["cycle"]


# ------------------------------------------------------------------ 4-class classifier that KNOWS P1 (2026-11-19)
class KnowsP1(ByPlace):
    """Scripted 4-class classifier: answers P1 / P2 / P3 / OTHER_UNKNOWN by place."""
    map = {"P1": "P1_3.6kw", "P2": "P2_3.6kw", "P3": "P3_3.6kw"}

    def classify(self, crop, yolo_class=None):
        r = super().classify(crop, yolo_class)
        if r["status"] == "P1":
            r["identity"] = "P1_3.6kw"
        return r


def p1_engine(tmp_path, plan, required, default=("OTHER_UNKNOWN",)):
    c = cfg()
    c["recognition"] = {**MULTI["recognition"], "lookalike_other_class": "P1_3.6kw",
                        "lookalike_classifier": {"mode": "correct", "checkpoint": "x"}}
    e = InspectionEngine(c, "3_6kw", "standard", {"revision": 4, "required": required, "fail_on_unexpected": True,
                                                  "min_confidence": 0.5}, tmp_path / "store",
                         classifier=KnowsP1(plan, default))
    e.auto_complete_s = None
    return e


def test_classifier_p1_answer_corrects_detector_p2(tmp_path):
    """YOLO reads the P1 bag as P2, the classifier says P1: P1 counted, the real P2 counted - PASS."""
    e = p1_engine(tmp_path, {(300, 500): ("P1",), (1500, 1700): ("P2",)}, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P2_3.6kw", 0.5, 1.5, x=400), packet("P2_3.6kw", 0.5, 1.5, x=1600)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {"P1_3.6kw": 1, "P2_3.6kw": 1}, s["cycle"]


def test_classifier_p2_answer_corrects_detector_p1(tmp_path):
    """The real P2 bag read as P1 by YOLO (2026-11-06 e57fa0a2), the classifier says P2: P2 counted."""
    e = p1_engine(tmp_path, {(300, 500): ("P1",), (1100, 1300): ("P2",)}, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1200)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {"P1_3.6kw": 1, "P2_3.6kw": 1}, s["cycle"]
    assert not s["cycle"]["pieces"]


def test_p1_pieces_with_p1_answers_join(tmp_path):
    e = p1_engine(tmp_path, {}, {"P1_3.6kw": 1}, default=("P1",))
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1200, conf=0.35),
              packet("P3_3.6kw", 0.5, 1.5, x=800, y=850)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["counts"] == {"P1_3.6kw": 1} and s["cycle"]["pieces"] == {"P1_3.6kw": 3}, s["cycle"]


# ------------------------------------------------------------------ customer rule 2026-11-19 (3.6 kW production config)
# P1 = ONE bag; the connector inside is joined or in 2-4 pieces - always ONE P1. A 2nd / 3rd P1 bag = DUPLICATE.
def one_bag_engine(tmp_path, plan, required, default=("P1",)):
    c = cfg()
    c["recognition"] = {**LOOKALIKE, "multi_piece_classes": [], "lookalike_other_class": "P1_3.6kw",
                        "lookalike_classifier": {"mode": "correct", "checkpoint": "x"}}
    e = InspectionEngine(c, "3_6kw", "standard", {"revision": 4, "required": required, "fail_on_unexpected": True,
                                                  "min_confidence": 0.5}, tmp_path / "store",
                         classifier=KnowsP1(plan, default))
    e.auto_complete_s = None
    return e


@pytest.mark.parametrize("pieces", [0, 1, 3])
def test_p1_bag_with_pieces_inside_is_one_p1(tmp_path, pieces):
    """YOLO boxes the bag AND some pieces inside it: one P1, never a duplicate."""
    e = one_bag_engine(tmp_path, {}, {"P1_3.6kw": 1})
    e.start(0.0)
    inner = [packet("P1_3.6kw", 0.5, 1.5, x=940 + 25 * i, y=480 + 15 * i, size=45, conf=0.6 - 0.05 * i)
             for i in range(pieces)]
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=960, y=500, size=180)] + inner, 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {"P1_3.6kw": 1}, s["cycle"]
    assert not s["cycle"]["duplicates"]


def test_two_p1_bags_are_a_duplicate(tmp_path):
    e = one_bag_engine(tmp_path, {}, {"P1_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1300)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "FAIL" and s["cycle"]["duplicates"] == ["P1_3.6kw"], s["cycle"]


def test_three_p1_bags_are_duplicates(tmp_path):
    e = one_bag_engine(tmp_path, {}, {"P1_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=300), packet("P1_3.6kw", 0.5, 1.5, x=900),
              packet("P1_3.6kw", 0.5, 1.5, x=1500)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "FAIL" and s["cycle"]["duplicates"] == ["P1_3.6kw", "P1_3.6kw"], s["cycle"]


def test_second_p1_bag_read_as_p2_is_still_a_duplicate(tmp_path):
    """The 2nd P1 bag misread as P2 by YOLO, the classifier says P1: duplicate P1 (never hidden, never a P2)."""
    e = one_bag_engine(tmp_path, {(1500, 1700): ("P2",)}, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P2_3.6kw", 0.5, 1.5, x=1000),
              packet("P2_3.6kw", 0.5, 1.5, x=1600)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "FAIL" and "P1_3.6kw" in s["cycle"]["duplicates"], s["cycle"]
    assert s["cycle"]["counts"].get("P2_3.6kw") == 1


def test_one_p1_bag_read_as_p2_counts_p1(tmp_path):
    e = one_bag_engine(tmp_path, {(1500, 1700): ("P2",)}, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P2_3.6kw", 0.5, 1.5, x=400), packet("P2_3.6kw", 0.5, 1.5, x=1600)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {"P1_3.6kw": 1, "P2_3.6kw": 1}, s["cycle"]


def test_faint_second_p1_bag_fails(tmp_path):
    e = one_bag_engine(tmp_path, {}, {"P1_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1300, conf=0.35)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "FAIL", s["cycle"]


def test_box_around_two_bags_changes_neither(tmp_path):
    """2026-11-19 f063a253: the P2 bag lies right above the P1 bag; YOLO sometimes boxes BOTH as one 'P1'. That box is
    evidence for neither: P2 stays P2, no duplicate P1."""
    from test_inspection_engine import Det
    # the scripted classifier answers by x only: the bags are offset sideways so it says P2 only for the P2 bag
    e = one_bag_engine(tmp_path, {(800, 870): ("P2",)}, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    big = lambda t: Det((790, 380, 1085, 720), "P1_3.6kw", 0.8) if t >= 4.0 and int(t * 10) % 2 == 0 else None
    run_c(e, [packet("P2_3.6kw", 0.5, 1.5, x=900, y=460, size=150), packet("P1_3.6kw", 0.5, 1.5, x=1000, y=640, size=150),
              big], 14)
    s = closed(e, 14.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {"P1_3.6kw": 1, "P2_3.6kw": 1}, s["cycle"]


# ---------------------------------------------------------------- a packet moved after it was counted (2026-11-21)
def _moved_registry():
    from vision_platform.inspection_engine.config import engine_config
    from vision_platform.inspection_engine.physical import PhysicalRegistry
    c = engine_config()
    reg = PhysicalRegistry(c, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    rng = np.random.default_rng(0)
    bag = rng.integers(0, 255, (100, 200, 3), dtype=np.uint8)     # what lay on the spot
    empty = np.full((100, 200, 3), 200, np.uint8)                  # the bare blue card / box afterwards
    empty[::7] = 40
    a = reg.create([100, 100, 300, 200], 1.0)                      # the real P1, stays
    b = reg.create([400, 100, 600, 200], 1.0)                      # a P2 bag put down here, read P1 ...
    for e in (a, b):
        for _ in range(10):
            e.add("P1_3.6kw", 0.8)
    from vision_platform.inspection_engine.physical import signature
    a.sig, b.sig = signature(bag), signature(bag)
    return reg, a, b, bag, empty


def test_packet_moved_away_after_counting_is_not_a_duplicate():
    """b70ebd53: a P2 bag lay on the blue card, was read P1 there (duplicate P1), then moved to its place and read P2.
    Its old spot is visibly empty -> moved, not a second P1."""
    from vision_platform.inspection_engine.physical import DUPLICATE, MOVED
    reg, a, b, bag, empty = _moved_registry()
    reg.begin_frame()
    a.seen_now = True
    assert reg.allocate(4.5)[b.pid]["status"] == DUPLICATE
    for t in np.arange(4.5, 7.1, 0.1):                              # b's spot empty, nothing over it
        reg.begin_frame()
        a.seen_now = True
        reg.update_vacancy([a.box], t, lambda box: empty)
    al = reg.allocate(7.1)
    assert al[b.pid]["status"] == MOVED and al[a.pid]["status"] == "counted"


def test_real_second_p1_still_lying_there_stays_a_duplicate():
    """Not detected for a while but still there (crop unchanged), or covered by another packet: still a duplicate."""
    from vision_platform.inspection_engine.physical import DUPLICATE
    reg, a, b, bag, empty = _moved_registry()
    for t in np.arange(2.0, 6.0, 0.1):
        reg.begin_frame()
        a.seen_now = True
        reg.update_vacancy([a.box], t, lambda box: bag)              # undetected, but the bag is visibly there
    assert reg.allocate(6.0)[b.pid]["status"] == DUPLICATE
    for t in np.arange(6.0, 9.0, 0.1):
        reg.begin_frame()
        a.seen_now = True
        reg.update_vacancy([a.box, [420, 110, 580, 190]], t, lambda box: empty)   # another packet lies over it
    assert reg.allocate(9.0)[b.pid]["status"] == DUPLICATE


def test_short_gap_is_not_a_move():
    """A hand passing over the spot (< spot_vacated_s) never removes the packet."""
    from vision_platform.inspection_engine.physical import DUPLICATE
    reg, a, b, bag, empty = _moved_registry()
    for t in np.arange(4.0, 5.5, 0.1):
        reg.begin_frame()
        a.seen_now = True
        reg.update_vacancy([a.box], t, lambda box: empty)
    assert reg.allocate(5.5)[b.pid]["status"] == DUPLICATE


def test_one_bag_rule_p2_read_as_p1_is_corrected_by_classifier(tmp_path):
    """2026-11-21: one-bag rule (no multi-piece). The P2 bag lying still is read P1 by YOLO; the classifier (knows P1)
    confidently says P2 -> P2 counted, no duplicate P1."""
    e = one_bag_engine(tmp_path, {(1100, 1300): ("P2",)}, {"P1_3.6kw": 1, "P2_3.6kw": 1})
    e.start(0.0)
    run_c(e, [packet("P1_3.6kw", 0.5, 1.5, x=400), packet("P1_3.6kw", 0.5, 1.5, x=1300)], 12)
    s = closed(e, 12.5)
    assert s["cycle"]["result"] == "PASS" and s["cycle"]["counts"] == {"P1_3.6kw": 1, "P2_3.6kw": 1}, s["cycle"]
    assert not s["cycle"]["duplicates"]


def test_p2_carried_and_read_p1_never_locks_p1_in_the_hand(tmp_path):
    """In the hand the classifier sees the 'P1' is really P2: no P1 vote while carried; placed, it counts as P2."""
    from vision_platform.inspection_engine.router import RecognitionRouter
    from test_inspection_engine import Det
    c = cfg()
    c["recognition"] = {**LOOKALIKE, "multi_piece_classes": [], "lookalike_other_class": "P1_3.6kw",
                        "lookalike_classifier": {"mode": "correct", "checkpoint": "x"}}
    r = RecognitionRouter(c, classifier=KnowsP1({(0, 2000): ("P2",)}))
    d = Det((1000, 400, 1150, 520), "P1_3.6kw", 0.8)
    held = r.vote(d, False, 1.0, lambda: crop_at(d.box))
    assert held["identity"] is None and "not accepted in the hand" in held["reason"]
    put = r.vote(d, True, 2.0, lambda: crop_at(d.box))
    assert put["identity"] == "P2_3.6kw" and put["corrected_from"] == "P1_3.6kw"


def test_real_p1_in_hand_still_votes_p1(tmp_path):
    from vision_platform.inspection_engine.router import RecognitionRouter
    from test_inspection_engine import Det
    c = cfg()
    c["recognition"] = {**LOOKALIKE, "multi_piece_classes": [], "lookalike_other_class": "P1_3.6kw",
                        "lookalike_classifier": {"mode": "correct", "checkpoint": "x"}}
    for answer in ("P1", "UNKNOWN", "OTHER_UNKNOWN"):
        r = RecognitionRouter(c, classifier=KnowsP1({(0, 2000): (answer,)}))
        d = Det((1000, 400, 1150, 520), "P1_3.6kw", 0.8)
        assert r.vote(d, False, 1.0, lambda: crop_at(d.box))["identity"] == "P1_3.6kw", answer
