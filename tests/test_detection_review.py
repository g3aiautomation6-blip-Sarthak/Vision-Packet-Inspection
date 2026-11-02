"""Detect -> Track (ByteTrack) -> Verify -> Auto-correct -> Review -> final result, per product configuration.

Drives the REAL POC2 InspectionPipeline (ByteTrack, temporal identity, correction, cycle) through the platform's
build_pipeline with a scripted detector (SIMULATED detections - they prove the logic, not a model). Class names and
counts are generic; nothing product-specific.

Run:  python -m pytest tests/test_detection_review.py -q
"""
import json

import numpy as np
import pytest

from test_cycle_inspection import HID, HIDDEN, VIS, Scripted, det, engine_ok  # noqa: F401  (fixture)
from vision_platform.services.cycle_state import reviewed_verdict
from vision_platform.services.detection_review import annotation_boxes, change_list, track_rows
from vision_platform.services.rules import FAIL, PASS, UNCERTAIN

FRAME = np.zeros((480, 640, 3), np.uint8)


class ScriptedNMS(Scripted):
    """Scripted detector that also takes the per-recipe NMS settings (as the real adapter) and records them."""
    def predict(self, frame, conf=None, iou=None, agnostic=None):
        self.args = {"conf": conf, "iou": iou, "agnostic": agnostic}
        return Scripted.predict(self, frame, conf)


def build(p, expected, rules=None, placement=None, names=None):
    from vision_platform.services.live_engine import build_pipeline
    rules = {"min_confidence": 0.5, "fail_on_unexpected": False, "auto_finish_s": 0, **(rules or {})}
    names = names or sorted(set(expected) | set(VIS) | {HID})
    m = ScriptedNMS(names)
    model = {"id": "scripted", "name": "scripted", "version": 1, "classes": names, "md5": "0" * 32}
    pipe, blk, mode = build_pipeline(p.cfg, model, "unused.pt", m, expected, rules, require_start=False,
                                     placement=placement or {})
    return pipe, m, rules


def box(x, y, w=70):
    return [x, y, x + w, y + w]


def step(pipe, m, dets, t):
    m.next = [dict(d) for d in dets]
    pipe.process(FRAME, t)


def run(pipe, m, frames, dets_fn, t0=0.0, dt=0.1):
    t = t0
    for k in range(frames):
        step(pipe, m, dets_fn(k), t)
        t += dt
    return t


def verdict(p, pipe, expected, rules):
    from vision_platform.services.live_engine import recipe_verdict
    pipe.finish_inspection()
    return recipe_verdict(pipe, expected, rules, {}, p.cfg["live"])


def frozen(pipe):
    return pipe.platform_cycle.freeze(pipe.tracker.covisible_frames)


# 1 + 10. products with different classes and counts; PASS / FAIL / UNCERTAIN
@pytest.mark.parametrize("expected, scene, result", [
    ({"PK_A": 1, "PK_B": 1}, [("PK_A", 40), ("PK_B", 200)], PASS),
    ({"PK_A": 1, "PK_C": 2}, [("PK_A", 40), ("PK_C", 200), ("PK_C", 400)], PASS),       # two separate C = two
    ({"PK_A": 1, "PK_C": 2}, [("PK_A", 40), ("PK_C", 200)], FAIL),                       # one C missing
    ({"PK_A": 1}, [("PK_A", 40), ("PK_A", 300)], FAIL),                                  # duplicate A
])
def test_products_with_different_classes_and_counts(engine_ok, expected, scene, result):
    pipe, m, rules = build(engine_ok, expected)
    run(pipe, m, 12, lambda k: [{"class_name": c, "conf": 0.9, "box": box(x, 60)} for c, x in scene])
    assert verdict(engine_ok, pipe, expected, rules)["result"] == result


def test_ambiguous_detection_stays_uncertain(engine_ok):
    exp = {"PK_A": 1, "PK_B": 1}
    pipe, m, rules = build(engine_ok, exp)
    # A clearly; B only weakly and briefly (never confirmed) -> UNCERTAIN, never PASS
    run(pipe, m, 10, lambda k: [det("PK_A")] + ([{**det("PK_B"), "conf": 0.3}] if k < 3 else []))
    assert verdict(engine_ok, pipe, exp, rules)["result"] == UNCERTAIN


# 3 + 4 + 5. ByteTrack ids persist; overlapping / repeated detections are one packet; occlusion + reappearance
def test_track_id_persists_and_repeated_detections_count_once(engine_ok):
    exp = {"PK_A": 1}
    pipe, m, rules = build(engine_ok, exp)
    ids = set()

    def scene(k):
        return [{"class_name": "PK_A", "conf": 0.9, "box": box(40 + 3 * k, 60)}]          # moving slowly
    t = 0.0
    for k in range(15):
        step(pipe, m, scene(k), t)
        ids |= {o.id for o in pipe.tracker.objects.values() if o.last_seen == t}
        t += 0.1
    assert len(ids) == 1                                                                  # one ByteTrack id
    rows = track_rows(pipe, pipe.platform_cycle)
    assert len(rows) == 1 and rows[0]["counted"] and rows[0]["observations"] == 15
    # two strongly overlapping boxes of the same packet in one frame are never two packets
    run(pipe, m, 8, lambda k: [{"class_name": "PK_A", "conf": 0.9, "box": box(85, 60)},
                               {"class_name": "PK_A", "conf": 0.8, "box": box(88, 62)}], t0=t)
    v = verdict(engine_ok, pipe, exp, rules)
    assert v["result"] == PASS and v["detected"]["PK_A"] == 1


def test_occlusion_and_reappearance_do_not_create_a_duplicate(engine_ok):
    exp = {"PK_A": 1, "PK_B": 1}
    pipe, m, rules = build(engine_ok, exp)
    t = run(pipe, m, 10, lambda k: [det("PK_A"), det("PK_B")])
    t = run(pipe, m, 6, lambda k: [det("PK_A")], t0=t)                                  # B occluded
    run(pipe, m, 10, lambda k: [det("PK_A"), det("PK_B")], t0=t)                        # B reappears
    v = verdict(engine_ok, pipe, exp, rules)
    assert v["result"] == PASS and v["detected"] == {"PK_A": 1, "PK_B": 1}


# 9. hidden after placement: confirmed placement is kept after the packet disappears
def test_hidden_after_placement_kept_for_the_cycle(engine_ok):
    exp = {"PK_A": 1, HID: 1}
    pipe, m, rules = build(engine_ok, exp, placement=HIDDEN)
    t = run(pipe, m, 4, lambda k: [det("PK_A"), det(HID, 0.9)])
    run(pipe, m, 12, lambda k: [det("PK_A")], t0=t)                                     # hidden inside
    v = verdict(engine_ok, pipe, exp, rules)
    assert v["result"] == PASS
    rows = {r["class"]: r for r in track_rows(pipe, pipe.platform_cycle)}
    assert rows[HID]["counted"] and not rows[HID]["visible"]


# 6 + 7. MobileNet verification and evidence-based correction appear in the change list
def test_mobilenet_verification_correction_in_change_list(engine_ok):
    exp = {"PK_A": 1, "PK_B": 1}
    pipe, m, rules = build(engine_ok, exp)
    from packet_vision.products import CLASS_NAMES

    def verifier(frame, dets):                       # SIMULATED verifier: says the detector's PK_C at x=200 is PK_B
        for d in dets:
            if CLASS_NAMES[d.cls] == "PK_C":
                d.spec = {"yolo_class": "PK_C", "yolo_conf": float(d.conf), "label": "PK_B", "p3": 0.95}
                d.cls, d.conf = CLASS_NAMES.index("PK_B"), 0.9
        return len(dets)
    pipe.specialist, pipe._apply_specialist = object(), verifier
    run(pipe, m, 12, lambda k: [det("PK_A"), {"class_name": "PK_C", "conf": 0.8, "box": box(200, 60)}])
    v = verdict(engine_ok, pipe, exp, rules)
    assert v["result"] == PASS
    rows = {r["class"]: r for r in track_rows(pipe, pipe.platform_cycle)}
    assert rows["PK_B"]["original_class"] == "PK_C" and rows["PK_B"]["auto_corrected"]
    assert rows["PK_B"]["verification"]["detector_class"] == "PK_C"
    ch = change_list(pipe, pipe.platform_cycle)
    assert any(c["previous"] == "PK_C" and c["corrected"] == "PK_B" and c["source"] == "MobileNet verification"
               and c["confidence"] and c["reason"] for c in ch)


def test_identity_correction_needs_strong_continuous_evidence(engine_ok):
    exp = {"PK_A": 1, "PK_B": 1}
    pipe, m, rules = build(engine_ok, exp)
    t = run(pipe, m, 8, lambda k: [det("PK_A"), {"class_name": "PK_C", "conf": 0.9, "box": box(200, 60)}])
    # the same packet (same place) is now clearly and continuously PK_B -> evidence-based correction
    run(pipe, m, 12, lambda k: [det("PK_A"), {"class_name": "PK_B", "conf": 0.95, "box": box(200, 60)}], t0=t)
    ch = change_list(pipe, pipe.platform_cycle)
    assert any(c["source"] == "identity correction" and c["previous"] == "PK_C" and c["corrected"] == "PK_B"
               for c in ch), ch
    assert verdict(engine_ok, pipe, exp, rules)["result"] == PASS
    # one weak contradicting frame is NOT a correction
    pipe2, m2, _ = build(engine_ok, exp)
    t = run(pipe2, m2, 8, lambda k: [det("PK_A"), det("PK_B")])
    run(pipe2, m2, 1, lambda k: [det("PK_A"), {**det("PK_B"), "class_name": "PK_C", "conf": 0.4}], t0=t)
    assert not change_list(pipe2, pipe2.platform_cycle)


# review: confirm / correct / reject / review, with the SAME counting as the engine
def test_review_actions_and_no_decision_equals_the_engine(engine_ok):
    exp = {"PK_A": 1, "PK_B": 1}
    pipe, m, rules = build(engine_ok, exp)
    run(pipe, m, 10, lambda k: [det("PK_A"), {"class_name": "PK_C", "conf": 0.9, "box": box(200, 60)}])
    model = verdict(engine_ok, pipe, exp, rules)
    assert model["result"] == FAIL                                               # B missing, C unexpected
    fz = frozen(pipe)
    rows = {r["class"]: r["track_id"] for r in track_rows(pipe, pipe.platform_cycle)}
    allowed = list(exp)
    same = reviewed_verdict(fz, {}, allowed, False)
    assert same["result"] == model["result"] and same["detected"] == model["detected"]
    fixed = reviewed_verdict(fz, {rows["PK_C"]: {"action": "correct", "class": "PK_B"}}, allowed, False)
    assert fixed["result"] == PASS and fixed["detected"] == {"PK_A": 1, "PK_B": 1}
    rej = reviewed_verdict(fz, {rows["PK_A"]: {"action": "reject"},
                                rows["PK_C"]: {"action": "correct", "class": "PK_B"}}, allowed, False)
    assert rej["result"] == FAIL and "PK_A" in rej["missing"]
    unres = reviewed_verdict(fz, {rows["PK_C"]: {"action": "review"}}, allowed, False)
    assert unres["result"] in (FAIL, UNCERTAIN) and unres["result"] != PASS
    with pytest.raises(ValueError, match="not a packet class of this product"):
        reviewed_verdict(fz, {rows["PK_C"]: {"action": "correct", "class": "OTHER_PRODUCT_CLASS"}}, allowed, False)
    with pytest.raises(ValueError, match="not part of this cycle"):
        reviewed_verdict(fz, {"999": {"action": "confirm"}}, allowed, False)


def test_unresolved_review_never_passes(engine_ok):
    exp = {"PK_A": 1, "PK_B": 1}
    pipe, m, rules = build(engine_ok, exp)
    run(pipe, m, 10, lambda k: [det("PK_A"), det("PK_B")])
    assert verdict(engine_ok, pipe, exp, rules)["result"] == PASS
    fz = frozen(pipe)
    b = next(r["track_id"] for r in track_rows(pipe, pipe.platform_cycle) if r["class"] == "PK_B")
    v = reviewed_verdict(fz, {b: {"action": "review"}}, list(exp), False)
    assert v["result"] == UNCERTAIN                                             # unresolved -> never PASS


# 11. cycle reset: nothing of a finished cycle leaks into the next
def test_cycle_reset_clears_tracks_and_counts(engine_ok):
    exp = {"PK_A": 1, "PK_B": 1}
    pipe, m, rules = build(engine_ok, exp)
    t = run(pipe, m, 10, lambda k: [det("PK_A"), det("PK_B")])
    assert verdict(engine_ok, pipe, exp, rules)["result"] == PASS
    old = set(pipe.tracker.objects)
    pipe.next_cycle(t)
    run(pipe, m, 10, lambda k: [det("PK_A")], t0=t + 0.1)
    v = verdict(engine_ok, pipe, exp, rules)
    assert v["result"] == FAIL and "PK_B" in v["missing"]                      # B of the last cycle not carried
    assert not {r["track_id"] for r in track_rows(pipe, pipe.platform_cycle)} & (old - set(pipe.tracker.objects))


# per-product settings: ByteTrack / IoU / duplicate / detector overrides and the 15 s cycle
def test_recipe_tracking_settings_reach_the_engine(engine_ok):
    from vision_platform.tracking_settings import SettingsError, validate
    exp = {"PK_A": 1}
    tr = {"track_buffer": 45, "match_thresh": 0.7, "track_iou_threshold": 0.3, "dup_min_covisible_frames": 7,
          "min_conf": 0.4, "nms_mode": "class_aware", "correction_enabled": False}
    pipe, m, rules = build(engine_ok, exp, rules={"tracking": tr, "auto_finish_s": 15})
    c = pipe.cfg
    assert c.tracking.bytetrack.track_buffer == 45 and c.tracking.bytetrack.match_thresh == 0.7
    assert c.association.track_iou_threshold == 0.3 and c.duplicate.min_covisible_frames == 7
    assert c.correction.enabled is False and pipe.platform_cycle.min_cov == 7
    assert pipe.detector.conf == 0.4 and pipe.detector.agnostic is False
    step(pipe, m, [det("PK_A")], 0.0)
    assert m.args == {"conf": 0.4, "iou": None, "agnostic": False}                      # reached the detector
    assert pipe.auto_finish_s == 15 and pipe.cycle.auto_finish_s == 15                # the 15 s cycle
    assert pipe.platform_settings["applied"]["track_buffer"] == 45
    with pytest.raises(SettingsError):
        validate({"match_thresh": 2})
    with pytest.raises(SettingsError):
        validate({"unknown_key": 1})


def test_recipe_rules_validate_tracking_and_15s_cycle(platform):
    from vision_platform.services.catalog import CatalogError
    p = platform
    prod = p.catalog.add_product("Kit T")
    pid, vid = prod["id"], prod["variants"][0]["id"]
    pt = p.catalog.create_product_packet_type(pid, "T1")
    r = p.catalog.create_revision(pid, vid, [{"packet_type_id": pt["id"]}])
    assert r["rules"]["auto_finish_s"] == 0 and "tracking" not in r["rules"]        # configured default (manual)
    r15 = p.catalog._validate_rules({"auto_finish_s": 15})                        # a 15 s cycle can be chosen
    assert r15["auto_finish_s"] == 15
    r = p.catalog.update_revision(pid, vid, 1, rules={"tracking": {"track_buffer": 60, "nms_mode": "class_agnostic"}}) \
        if hasattr(p.catalog, "update_revision") else None
    if r is not None:
        assert r["rules"]["tracking"] == {"track_buffer": 60, "nms_mode": "class_agnostic"}
    with pytest.raises(CatalogError):
        p.catalog._validate_rules({"tracking": {"track_buffer": -1}})


# LiveSession: frozen evidence, stored review, explicit annotation saving
def _session(p, pipe, rules, expected, prod):
    from vision_platform.services.inspection import LiveSession
    s = object.__new__(LiveSession)
    s.service, s.pipe, s.rules, s.expected = p.inspection, pipe, rules, expected
    s.labels, s.blockers, s.candidate = {}, [], False
    s.to_engine = s.from_engine = None
    s.st = {"product": {"id": prod["id"], "name": prod["name"]}, "variant": prod["variants"][0],
            "model": {"id": "scripted"}, "revision": {"revision": 1}}
    s.log = type("Log", (), {"cycle_label": staticmethod(lambda rec: "PL-TEST-0001")})()
    s.review, s._best = None, {"cycle": None, "frame": None, "boxes": {}}
    s._keep_review_frame()
    return s


def test_live_session_review_is_stored_and_annotation_only_on_request(engine_ok):
    p = engine_ok
    prod = p.catalog.add_product("Kit L")                          # a real product: its own configured classes
    pts = [p.catalog.create_product_packet_type(prod["id"], k) for k in ("LA", "LB", "LC")]
    p.catalog.create_revision(prod["id"], prod["variants"][0]["id"], [{"packet_type_id": x["id"]} for x in pts[:2]])
    A, B, C = [x["class_name"] for x in pts]
    exp = {A: 1, B: 1}
    pipe, m, rules = build(p, exp, names=[A, B, C])
    s = _session(p, pipe, rules, exp, prod)
    run(pipe, m, 10, lambda k: [{"class_name": A, "conf": 0.9, "box": box(40, 60)},
                                {"class_name": C, "conf": 0.9, "box": box(200, 60)}])
    pipe.finish_inspection()
    n_images = len(p.datasets.list_images())
    s._freeze_review(s._verdict(), {})
    st = s.review_state()
    assert st["model_result"]["result"] == FAIL and st["frame_available"] and len(st["rows"]) == 2
    assert len(p.datasets.list_images()) == n_images                            # nothing saved automatically
    c = next(r["track_id"] for r in st["rows"] if r["class"] == C)
    out = s.apply_review({str(c): {"action": "correct", "class": B}})
    assert out["reviewed"]["result"] == PASS and out["reviewed"]["decided_by"] == "operator review"
    assert out["model_result"]["result"] == FAIL                                # the model's verdict is kept
    files = list(p.inspection.records_dir.rglob("inspection_reviews.jsonl"))
    rec = json.loads(files[0].read_text(encoding="utf-8").splitlines()[-1])
    assert rec["kind"] == "operator review" and rec["reviewed_result"]["result"] == PASS
    assert rec["model_result"]["result"] == FAIL and rec["decisions"] == {str(c): {"action": "correct", "class": B}}
    saved = s.save_review_annotation()                                          # explicit action
    ann = p.datasets.get_annotation(saved["image_id"])
    assert sorted(b["class_name"] for b in ann["boxes"]) == sorted([A, B])
    assert p.datasets.get_meta(saved["image_id"])["product_id"] == s.st["product"]["id"]
    # rows / annotation boxes leave rejected and unresolved tracks out
    assert annotation_boxes(st["rows"], {str(c): {"action": "reject"}}, {r["track_id"]: [0, 0, 5, 5] for r in st["rows"]}) \
        == [{"class_name": A, "x1": 0, "y1": 0, "x2": 5, "y2": 5}]
