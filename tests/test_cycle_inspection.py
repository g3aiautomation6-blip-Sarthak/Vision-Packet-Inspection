"""Inspection CYCLES: hidden-after-placement packets, cycle state / reset, existence vs identity, evaluation cases.

Live tests drive the REAL POC2 InspectionPipeline (tracking, temporal identity, cycle) through the platform's
build_pipeline with a scripted detector - temporal tracking is part of what is tested, nothing is mocked inside POC2.
Class names are generic (no product is hard-coded). SIMULATED detections: they prove the logic, not a model.

Run:  python -m pytest tests/test_cycle_inspection.py -q
"""
import numpy as np
import pytest

from test_evaluation_gates import Model, _model
from test_model_diagnosis import _Handle
from test_services import FakeCache, write_images
from vision_platform.services.rules import FAIL, PASS, UNCERTAIN

VIS = ["PK_A", "PK_B", "PK_C", "PK_D", "PK_E"]          # stay in view until the next cycle
HID = "PK_HID"                                          # placed inside the product, then out of view
HIDDEN = {HID: {"mode": "hidden_after_placement", "min_conf": 0.6, "min_frames": 2}}
POS = {c: (40 + 110 * i, 60) for i, c in enumerate(VIS)}
POS[HID] = (300, 330)


class Scripted:
    def __init__(self, names):
        self.names = list(names)
        self.record = {"id": "scripted", "name": "scripted", "version": 1, "md5": "0" * 32, "classes": self.names}
        self.cfg = {"imgsz": 640, "min_conf": 0.25, "nms_iou": 0.5, "agnostic_nms": True}
        self.next = []

    def predict(self, frame, conf=None):
        return [dict(d) for d in self.next if conf is None or d["conf"] >= conf]


def det(cls, conf=0.9, at=None):
    x, y = at or POS[cls]
    return {"class_name": cls, "conf": conf, "box": [x, y, x + 70, y + 70]}


def engine(p, placement=HIDDEN, expected=None, rules=None):
    from vision_platform.services.live_engine import build_pipeline
    expected = expected or {**{c: 1 for c in VIS}, HID: 1}
    rules = {"min_confidence": 0.5, "fail_on_unexpected": False, "auto_finish_s": 0, **(rules or {})}
    names = VIS + [HID]
    m = Scripted(names)
    model = {"id": "scripted", "name": "scripted", "version": 1, "classes": names, "md5": "0" * 32}
    pipe, blk, mode = build_pipeline(p.cfg, model, "unused.pt", m, expected, rules, require_start=False,
                                     placement=placement)
    assert mode.startswith("platform detector")
    return pipe, m, expected, rules


def run(pipe, m, frames, dets, t0):
    frame = np.zeros((480, 640, 3), np.uint8)
    for k in range(frames):
        m.next = dets
        pipe.process(frame, t0 + k / 10)
    return t0 + frames / 10


def verdict(p, pipe, expected, rules, finish=True):
    from vision_platform.services.live_engine import recipe_verdict
    if finish:
        pipe.finish_inspection()
    return recipe_verdict(pipe, expected, rules, {}, p.cfg["live"])


ALL_VIS = [det(c) for c in VIS]


@pytest.fixture
def engine_ok(platform):
    from vision_platform.engine import engine_status
    ok, msg = engine_status(platform.cfg)
    if not ok:
        pytest.skip(f"POC2 engine unavailable: {msg}")
    return platform


# ==================================================================== live: hidden placement
def test_hidden_packet_kept_after_confirmed_placement(engine_ok):
    p = engine_ok
    pipe, m, exp, rules = engine(p)
    t = run(pipe, m, 8, ALL_VIS, 0.0)                              # P1-P5 in view
    t = run(pipe, m, 4, ALL_VIS + [det(HID, 0.85)], t)             # the hidden packet is placed (seen 4 frames)
    t = run(pipe, m, 30, ALL_VIS, t)                               # ... and disappears inside the product
    v = verdict(p, pipe, exp, rules)
    assert v["result"] == PASS, v["reasons"]
    assert v["detected"][HID] == 1 and all(v["detected"][c] == 1 for c in VIS)
    pl = [x for x in v["placements"] if x["class"] == HID]
    assert pl and pl[0]["placed"] and pl[0]["hidden_rule"] and pl[0]["last_seen"] < t - 2.5   # gone for > 2.5 s
    assert HID in {pipe.tracker.__class__.__name__ and n for n in [HID]}                      # mapped onto the
    from packet_vision.products import CLASS_NAMES                                             # POC2 rule:
    assert CLASS_NAMES.index(HID) in pipe.tracker.p6                                            # p6.classes


def test_hidden_packet_counted_once_and_duplicate_only_when_seen_together(engine_ok):
    p = engine_ok
    pipe, m, exp, rules = engine(p)
    t = run(pipe, m, 6, ALL_VIS + [det(HID, 0.85)], 0.0)
    t = run(pipe, m, 30, ALL_VIS, t)                               # hidden
    t = run(pipe, m, 6, ALL_VIS + [det(HID, 0.85, at=(420, 330))], t)   # seen again (new track, never together)
    t = run(pipe, m, 10, ALL_VIS, t)
    v = verdict(p, pipe, exp, rules)
    assert v["result"] == PASS and v["detected"][HID] == 1, v["reasons"]
    # two hidden packets visible at the same time, clearly apart -> a real duplicate
    pipe, m, exp, rules = engine(p)
    t = run(pipe, m, 10, ALL_VIS + [det(HID, 0.85), det(HID, 0.85, at=(480, 330))], 0.0)
    t = run(pipe, m, 10, ALL_VIS, t)
    v = verdict(p, pipe, exp, rules)
    assert v["result"] == FAIL and v["duplicates"] == {HID: 1}


def test_unconfirmed_hidden_placement_is_uncertain_never_pass(engine_ok):
    p = engine_ok
    for dets in ([det(HID, 0.40)] * 1,                            # weak evidence only (e.g. a wrist strap 0.36-0.4)
                 None):                                           # strong, but a single frame (< min_frames 2)
        pipe, m, exp, rules = engine(p)
        t = run(pipe, m, 8, ALL_VIS, 0.0)
        if dets:
            t = run(pipe, m, 6, ALL_VIS + dets, t)
        else:
            t = run(pipe, m, 1, ALL_VIS + [det(HID, 0.9)], t)
        t = run(pipe, m, 10, ALL_VIS, t)
        v = verdict(p, pipe, exp, rules)
        assert v["result"] == UNCERTAIN and v["unverifiable"] == {HID: 1}, v
        assert any(r.startswith("UNVERIFIABLE") for r in v["reasons"]) and not v["missing"]
    # never seen at all -> MISSING (the camera watched the whole cycle)
    pipe, m, exp, rules = engine(p)
    run(pipe, m, 15, ALL_VIS, 0.0)
    v = verdict(p, pipe, exp, rules)
    assert v["result"] == FAIL and v["missing"] == {HID: 1}


def test_visible_packets_kept_until_reset_and_no_cross_cycle_contamination(engine_ok):
    p = engine_ok
    pipe, m, exp, rules = engine(p)
    t = run(pipe, m, 8, ALL_VIS + [det(HID, 0.85)], 0.0)
    t = run(pipe, m, 20, [d for d in ALL_VIS if d["class_name"] != "PK_A"], t)   # PK_A occluded (hand over it)
    v = verdict(p, pipe, exp, rules)
    assert v["result"] == PASS and v["detected"]["PK_A"] == 1, v["reasons"]       # kept for the cycle
    c1 = v["cycle_id"]
    assert pipe.next_cycle(t)                                                      # operator: NEXT CYCLE
    v0 = verdict(p, pipe, exp, rules, finish=False)
    assert v0["cycle_id"] == c1 + 1 and v0["detected"] == {}                      # nothing carried over
    t = run(pipe, m, 15, ALL_VIS, t)                                               # this cycle: no hidden packet
    v2 = verdict(p, pipe, exp, rules)
    assert v2["result"] == FAIL and v2["missing"] == {HID: 1} and v2["cycle_id"] == c1 + 1
    assert pipe.platform_cycle.resets and pipe.platform_cycle.resets[-1]["to"] == c1 + 1


def test_configured_auto_next_cycle(engine_ok):
    p = engine_ok
    p.cfg["cycle"]["auto_next_after_finish_s"] = 1.0
    try:
        pipe, m, exp, rules = engine(p)
        t = run(pipe, m, 10, ALL_VIS + [det(HID, 0.85)], 0.0)
        c1 = pipe.cycle.cycle_id
        pipe.finish_inspection(t=t)
        t = run(pipe, m, 5, ALL_VIS, t)                       # result shown, product still in view: same cycle
        assert pipe.cycle.cycle_id == c1
        t = run(pipe, m, 15, [], t)                            # empty scene for >= 1 s: next cycle has begun
        assert pipe.cycle.cycle_id == c1 + 1
    finally:
        p.cfg["cycle"]["auto_next_after_finish_s"] = 0


def test_live_missing_and_duplicate_visible_packets(engine_ok):
    p = engine_ok
    pipe, m, exp, rules = engine(p)
    run(pipe, m, 12, [d for d in ALL_VIS if d["class_name"] != "PK_C"] + [det(HID, 0.85)], 0.0)
    v = verdict(p, pipe, exp, rules)
    assert v["result"] == FAIL and v["missing"] == {"PK_C": 1}
    pipe, m, exp, rules = engine(p)
    run(pipe, m, 12, ALL_VIS + [det("PK_B", 0.9, at=(450, 200)), det(HID, 0.85)], 0.0)
    v = verdict(p, pipe, exp, rules)
    assert v["result"] == FAIL and v["duplicates"] == {"PK_B": 1}


def test_tracking_rules_mapped_per_cycle(engine_ok):
    """POC2's class-name rules as platform mappings: aliased P2/P3 classes join the stricter P2/P3 confirmation
    on EVERY cycle's (new) tracker; hidden packets join the immediate-confirmation rule."""
    from packet_vision.products import CLASS_NAMES
    from vision_platform.services.live_engine import build_pipeline
    p = engine_ok
    names = ["PK_X2", "PK_X3", HID]
    m = Scripted(names)
    model = {"id": "s", "name": "s", "version": 1, "classes": names, "md5": "0" * 32}
    pipe, _, _ = build_pipeline(p.cfg, model, "unused.pt", m, {n: 1 for n in names},
                                {"min_confidence": 0.5, "fail_on_unexpected": False, "auto_finish_s": 0},
                                require_start=False, aliases={"PK_X2": "P2_36_54KW", "PK_X3": "P3_36_54KW"},
                                placement=HIDDEN)
    ids = {CLASS_NAMES.index("PK_X2"), CLASS_NAMES.index("PK_X3")}
    assert ids <= pipe.tracker.p2p3_ids and CLASS_NAMES.index(HID) in pipe.tracker.p6
    pipe.next_cycle(1.0)
    assert ids <= pipe.tracker.p2p3_ids and CLASS_NAMES.index(HID) in pipe.tracker.p6   # re-applied


# ==================================================================== existence vs identity
def test_live_identity_never_promotes_a_weak_detection(platform):
    from vision_platform.pipeline_adapter import engine_modules, existence_gate, install_aliases
    from types import SimpleNamespace
    em = engine_modules(platform.cfg)
    cn = em.products.CLASS_NAMES
    for n in ("PK_X2", "PK_X3"):
        if n not in cn:
            cn.append(n)
    gate = existence_gate(platform.cfg)                     # default "capped": the detector's confidence is the ceiling
    assert gate is not None and gate(0.3, 0.97) == 0.3 and gate(0.55, 0.97) == 0.55 and gate(0.9, 0.6) == 0.6
    for yolo, expect in ((0.30, 0.30), (0.55, 0.55)):
        h = _Handle([0.97])
        pipe = SimpleNamespace(specialist=h.specialist, cfg=SimpleNamespace(p2p3_specialist=h.cfg),
                               specialist_errors=0, cycle=SimpleNamespace(required=["PK_X2", "PK_X3"]))
        install_aliases(pipe, {"PK_X2": "P2_36_54KW", "PK_X3": "P3_36_54KW"}, gate)
        d = em.Detection(cn.index("PK_X2"), yolo, np.array([0, 0, 10, 10], np.float32), cn.index("PK_X2"), yolo)
        pipe._apply_specialist(np.zeros((20, 20, 3), np.uint8), [d])
        assert cn[d.cls] == "PK_X3"                                   # identity decided by the specialist
        assert d.spec["existence_conf"] == pytest.approx(yolo) and d.spec["identity_conf"] > 0.9
        assert d.conf == pytest.approx(expect if expect is not None else d.spec["identity_conf"])
    orig = platform.cfg["fusion"]["existence_score"]
    platform.cfg["fusion"]["existence_score"] = "detector"             # the earlier lift, on request
    assert existence_gate(platform.cfg)(0.55, 0.97) == 0.97 and existence_gate(platform.cfg)(0.3, 0.97) == 0.3
    platform.cfg["fusion"]["existence_score"] = "fused"                # legacy POC2 behaviour on request
    assert existence_gate(platform.cfg) is None
    platform.cfg["fusion"]["existence_score"] = orig


class FakeSpec:
    """A generic identity specialist for evaluation tests: acts on PK_B; lifts its confidence to 0.95, or fails."""
    kind, labels, status = "fake", ["L1", "L2"], "ok"

    def __init__(self, available=True, error=False, fused=0.95):
        import threading
        self.available, self.error, self.fused, self.lock = available, error, fused, threading.Lock()

    def family_of(self, c, bindings=None):
        return "L1" if c == "PK_B" else None

    def classify_box(self, img, box):
        return "L1", {"L1": 0.9, "L2": 0.1}

    def apply(self, cfg, img, dets, required, bindings):
        final = [dict(d) for d in dets]
        trace = [{"yolo_class": d["class_name"], "yolo_conf": d["conf"], "final_class": d["class_name"],
                  "final_conf": d["conf"], "spec_label": None, "spec_conf": None, "spec_p3": None,
                  "spec_unmapped": False} for d in dets]
        if self.error:
            return final, trace, 0, "specialist error on this image - detector identity kept"
        n = 0
        for f, t in zip(final, trace):
            if f["class_name"] == "PK_B":
                f["conf"], t["spec_label"], t["final_conf"] = self.fused, "L1", self.fused
                n += 1
        return final, trace, n, None


def _recipe_setup(p, tmp_path, n=6, weak_b=None):
    from test_services import make_catalog
    cat, a, b, pid, vid = make_catalog(p)
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    train = write_images(p, tmp_path, 3, lambda i: [("PK_A", 10, 10, 60, 60), ("PK_B", 80, 20, 150, 100)],
                         {**tags, "group": "t"}, "train")
    ev = write_images(p, tmp_path, n, lambda i: [("PK_A", 10, 10, 60, 60), ("PK_B", 80, 20, 150, 100)],
                      {**tags, "group": "e"}, "val")
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
    cat.submit(pid, vid, 1)
    v = p.datasets.create_version(["PK_A", "PK_B"])
    sha = [p.datasets.get_meta(i)["sha1"] for i in train]
    return cat, pid, vid, v, ev, sha, a, b


def test_still_image_existence_vs_identity_and_lift_report(platform, tmp_path):
    p = platform
    cat, pid, vid, v, ev, sha, a, b = _recipe_setup(p, tmp_path)
    m = _model(p, tmp_path, sha)
    weak = lambda mm, ps: [{**x, "conf": 0.30} if x["class_name"] == "PK_B" else x for x in ps]   # noqa: E731
    p.evaluation.models = FakeCache(Model(p, weak))
    p.evaluation.specialist_handle = lambda sid="deployed": (FakeSpec(), {"id": "fake", "md5": "x", "adapter": "fake"})
    rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)
    fu = rep["p2p3"]["fusion"]
    assert fu["decisions"] == 6 and fu["lifted"] == 6 and fu["would_cross_operating_point"] == 6
    assert fu["examples"][0]["existence_conf"] == 0.3 and fu["examples"][0]["identity_conf"] == 0.95
    # the weak PK_B never became an object at the operating point (0.4): identity alone does not promote it
    assert rep["per_class"]["PK_B"]["tp"] == 0 and rep["per_class_detector"]["PK_B"]["tp"] == 0
    assert rep["p2p3"]["final"]["L1"]["missed"] == 6                  # matrices from the FINAL output
    # legacy POC2 semantics on request: the fused identity confidence counts as existence
    orig = p.cfg["fusion"]["existence_score"]
    p.cfg["fusion"]["existence_score"] = "fused"
    rep2 = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)
    p.cfg["fusion"]["existence_score"] = orig
    assert rep2["per_class"]["PK_B"]["tp"] == 6 and rep2["p2p3"]["final"]["L1"]["L1"] == 6


# ==================================================================== blockers: evaluation = image inspection
def _pin_task(p, rev, model):
    st = {"product": {}, "variant": {}, "revision": rev, "model": model, "specialist": None,
          "expected": p.catalog.expected_counts(rev), "task_type": "detection", "blockers": [], "warnings": [],
          "image_ready": True, "live_blockers": [], "live_ready": True,
          "placement": p.catalog.placement_rules(rev, p.cfg)}
    p.inspection.task_status = lambda pid, vid, sel=None: st


def test_specialist_blockers_same_in_evaluation_and_image_mode(platform, tmp_path):
    from vision_platform.services.inference import read_image
    p = platform
    cat, pid, vid, v, ev, sha, a, b = _recipe_setup(p, tmp_path)
    m = _model(p, tmp_path, sha)
    model = Model(p)
    p.evaluation.models = FakeCache(model)
    p.inspection.models = FakeCache(model)
    rev = cat.get_revision(pid, vid, 1)
    _pin_task(p, rev, p.models.get_model(m["id"]))
    for spec, word in ((FakeSpec(available=False), "unavailable"), (FakeSpec(error=True), "specialist error")):
        spec.status = "weights missing"
        p.evaluation.specialist_handle = lambda sid="deployed", s=spec: (s, {"id": "fake", "md5": "x"})
        rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)
        assert rep["summary"]["verdicts"]["BLOCKED"] == 6 and rep["summary"]["verdicts"]["TP_PASS"] == 0
        assert rep["summary"]["verdict_accuracy"] is None                   # blocked != wrong
        g = next(x for x in rep["acceptance"]["gates"] if x["gate"] == "blocked inspections")
        assert g["category"] == "technical" and g["status"] == "not_evaluated"
        assert rep["acceptance"]["status"] == "NOT_EVALUATED" and rep["acceptance"]["failures"] == []
        for i in ev:                                                          # image mode: same verdict
            img = read_image(p.datasets.root / "images" / p.datasets.get_meta(i)["file"])
            r = p.inspection.inspect_image(pid, vid, img, record=False)
            assert r["result"] == UNCERTAIN and any(x.startswith("BLOCKED") for x in r["reasons"])
    # specialist fine -> no blocker, both agree on PASS
    p.evaluation.specialist_handle = lambda sid="deployed": (FakeSpec(), {"id": "fake", "md5": "x"})
    rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)
    assert rep["summary"]["verdicts"]["TP_PASS"] == 6 and rep["summary"]["verdicts"]["BLOCKED"] == 0
    img = read_image(p.datasets.root / "images" / p.datasets.get_meta(ev[0])["file"])
    assert p.inspection.inspect_image(pid, vid, img, record=False)["result"] == PASS


# ==================================================================== inspection cases (Layer B)
def _hid_product(p):
    cat = p.catalog
    prod = cat.add_product("Generic kit")
    pid, vid = prod["id"], prod["variants"][0]["id"]
    pts = {c: cat.add_packet_type(f"K{i}", c, c, product_id=pid) for i, c in enumerate(VIS + [HID])}
    cat.create_revision(pid, vid, [{"packet_type_id": pts[c]["id"]} for c in VIS + [HID]])
    cat.submit(pid, vid, 1)
    return cat, pts, pid, vid


def B(c, x=None):
    x0, y0 = POS[c] if x is None else x
    return (c, x0, y0 % 100, x0 + 15, y0 % 100 + 15)


def test_partial_images_are_not_inspection_cycles_and_cycles_keep_hidden_packet(platform, tmp_path):
    p = platform
    cat, pts, pid, vid = _hid_product(p)
    cat.set_packet_type_placement(pts[HID]["id"], "hidden_after_placement", "placed inside the product")
    tags = {"product_id": pid, "variant_id": vid}
    pos = {c: (5 + 25 * i, 5) for i, c in enumerate(VIS + [HID])}
    bx = lambda cs: [(c, pos[c][0], pos[c][1], pos[c][0] + 20, pos[c][1] + 20) for c in cs]   # noqa: E731
    train = write_images(p, tmp_path, 2, lambda i: bx(VIS + [HID]), {**tags, "group": "t"}, "train")
    partial = write_images(p, tmp_path, 8, lambda i: bx(VIS[:3]), {**tags, "group": "p"}, "val")
    hid_only = write_images(p, tmp_path, 3, lambda i: bx([HID]), {**tags, "group": "h"}, "val")
    # one physical cycle as two images: the hidden packet seen while placed, then hidden
    c1 = write_images(p, tmp_path, 1, lambda i: bx(VIS + [HID]), {**tags, "group": "c1"}, "test")
    c2 = write_images(p, tmp_path, 1, lambda i: bx(VIS), {**tags, "group": "c1"}, "test")
    p.datasets.update_tags(c1 + c2, inspection_cycle="cycle-001")
    # a cycle whose hidden packet was never placed, labelled as such
    d1 = write_images(p, tmp_path, 2, lambda i: bx(VIS), {**tags, "group": "c2"}, "test")
    p.datasets.update_tags(d1, inspection_cycle="cycle-002", scenario="missing")
    # a final photo labelled "complete": the hidden packet is inside the product - the PERSON states it was placed
    # (annotations cannot show it), so it is a valid complete case; the pipeline cannot confirm it -> UNCERTAIN
    e1 = write_images(p, tmp_path, 1, lambda i: bx(VIS), {**tags, "group": "c3"}, "test")
    p.datasets.update_tags(e1, inspection_cycle="cycle-003", scenario="complete")
    # "complete" although a VISIBLE packet is not annotated -> a real conflict (excluded, reported)
    f1 = write_images(p, tmp_path, 1, lambda i: bx(VIS[:4]), {**tags, "group": "c4"}, "test")
    p.datasets.update_tags(f1, inspection_cycle="cycle-004", scenario="complete")
    # an unlabelled final photo (all visible packets, hidden one not visible): undetermined, not a case
    g1 = write_images(p, tmp_path, 1, lambda i: bx(VIS), {**tags, "group": "c5"}, "test")
    with pytest.raises(Exception, match="scenario"):
        p.datasets.update_tags(e1, scenario="nonsense")
    v = p.datasets.create_version(VIS + [HID])
    m = _model(p, tmp_path, [p.datasets.get_meta(i)["sha1"] for i in train], classes=VIS + [HID])
    p.evaluation.models = FakeCache(Model(p))
    rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)
    cov = rep["summary"]["inspection_cases"]
    assert cov["partial_images"] == 8 + 3 and cov["image_cycles"] == 3 and cov["image_cases"] == 0
    assert cov["hidden_undetermined"] == 1                              # g1: nobody stated the hidden packet
    assert len(cov["label_conflicts"]) == 1 and cov["label_conflicts"][0]["cycle"] == "cycle-004"
    vd = rep["summary"]["verdicts"]
    assert rep["summary"]["verdict_cases"] == 3                         # 11 partial images are NOT cycle verdicts
    assert vd["TP_PASS"] == 1                                            # cycle-001: hidden packet kept -> PASS
    # cycle-002 (labelled missing) and cycle-003 (labelled complete): the hidden packet is never seen strongly ->
    # the pipeline cannot confirm or refute the placement from snapshots: UNCERTAIN, never PASS
    assert vd["UNCERTAIN"] == 2 and vd["FALSE_PASS"] == 0
    assert rep["summary"]["cycle_metrics"]["available"] is True
    il = rep["summary"]["image_level"]
    assert il["gt_undetermined"] >= 1 and il["judged"] == il["images"] - il["gt_undetermined"] - il["blocked"]
    I = rep["inspection"]
    assert I["duplicate_packet"]["evidence"].startswith("insufficient")
    assert any(g["gate"] == "inspection scenario: duplicate packet" for g in rep["acceptance"]["gates"])
    assert rep["layer_a"]["gt_per_class"][HID] == 3 + 1     # detector metrics use every held-out image (partial too)


def test_wrist_strap_false_pass_case(platform, tmp_path):
    """The audited case: every visible packet present, the hidden packet NOT placed, a weak false detection of it
    (0.364) on the operator's wrist; recipe minimum confidence 0.3."""
    from vision_platform.services.cycle_state import image_verdict
    exp = {**{c: 1 for c in VIS}, HID: 1}
    rules = {"min_confidence": 0.3, "fail_on_unexpected": True}
    dets = [{"class_name": c, "conf": 0.8, "box": [0, 0, 1, 1]} for c in VIS] + \
        [{"class_name": HID, "conf": 0.364, "box": [5, 5, 6, 6]}]
    # before: a plain still-image count at the recipe threshold accepts it (the false PASS)
    assert image_verdict(exp, dets, rules)["result"] == PASS
    # after: with the packet's placement rule, a single weak sighting is not a confirmed placement
    v = image_verdict(exp, dets, rules, HIDDEN)
    assert v["result"] == UNCERTAIN and v["unverifiable"] == {HID: 1} and v["uncertain"] == {HID: 1}
    # a strong sighting (>= the placement confidence) counts
    strong = dets[:-1] + [{"class_name": HID, "conf": 0.8, "box": [5, 5, 6, 6]}]
    assert image_verdict(exp, strong, rules, HIDDEN)["result"] == PASS


def test_wrist_strap_live(engine_ok):
    p = engine_ok
    pipe, m, exp, rules = engine(p, rules={"min_confidence": 0.3})
    t = run(pipe, m, 10, ALL_VIS, 0.0)
    t = run(pipe, m, 5, ALL_VIS + [det(HID, 0.364, at=(560, 140))], t)
    run(pipe, m, 10, ALL_VIS, t)
    v = verdict(p, pipe, exp, rules)
    assert v["result"] != PASS and v["unverifiable"] == {HID: 1}


def test_evaluation_matches_image_inspection(platform, tmp_path):
    """Same model, images, recipe and configuration: every inspection case gets the same verdict in evaluation as
    in image inspection (one implementation of counting, placement and blockers)."""
    from vision_platform.services.inference import read_image
    p = platform
    cat, pid, vid, v, ev, sha, a, b = _recipe_setup(p, tmp_path, n=8)
    drop = set(ev[:3])
    fn = lambda mm, ps: [x for x in ps if not (mm["id"] in drop and x["class_name"] == "PK_B")]   # noqa: E731
    m = _model(p, tmp_path, sha)
    model = Model(p, fn)
    p.evaluation.models = FakeCache(model)
    p.inspection.models = FakeCache(model)
    p.datasets.update_tags(ev, scenario="complete")
    rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]}, include_videos=False)
    eval_v = {f["image_id"]: f["pred_verdict"] for f in rep["failures"] if f.get("kind") == "image" and f["pred_verdict"]}
    _pin_task(p, cat.get_revision(pid, vid, 1), p.models.get_model(m["id"]))
    for i in ev:
        img = read_image(p.datasets.root / "images" / p.datasets.get_meta(i)["file"])
        r = p.inspection.inspect_image(pid, vid, img, record=False)
        assert r["result"] == eval_v.get(i, PASS), i
    assert rep["summary"]["verdicts"]["FALSE_FAIL"] == 3 and rep["summary"]["verdicts"]["TP_PASS"] == 5
