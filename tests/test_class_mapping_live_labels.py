"""Class mapping and live identity display (2026-10-29 kW live failures):

* class IDs / names must agree across training data, weights, registry, recipe and classifier - a mismatch fails;
* the live overlay of a product identity verifier must show ITS label (the POC2 overlay read the verifier's
  confidence as a P2/P3 probability and labelled every kW packet "P2"/"P3");
* an EXPERIMENTAL classifier never relabels a detection - a disagreement is flagged (needs review).

Run:  python -m pytest tests/test_class_mapping_live_labels.py -q
"""
import json

import numpy as np
import pytest

from test_cycle_inspection import engine_ok  # noqa: F401  (fixture)
from test_detection_review import FRAME, build
from test_packet_level_verification import LEFT, P1, P2, P3, RIGHT, cycle, d, st, verifier
from vision_platform.services import cycle_state as CS
from vision_platform.services.rules import PASS


# ==================================================================== adapters refuse a mismatched class order
def test_detector_adapter_refuses_weights_whose_class_order_differs(monkeypatch, tmp_path):
    from vision_platform.adapters import ultralytics_yolo as U
    w = tmp_path / "w.pt"
    w.write_bytes(b"x")

    class Fake:
        names = {0: "P2_kw", 1: "P1_kw"}                                   # swapped against the registry

        def predict(self, *a, **k):
            return [type("R", (), {"boxes": None})()]
    monkeypatch.setattr(U, "_yolo", lambda path, task: Fake())
    cfg = {"imgsz": 640, "min_conf": 0.25, "nms_iou": 0.5, "agnostic_nms": True, "device": "cpu"}
    with pytest.raises(Exception, match="do not match its registered classes"):
        U.DetectPredictor({"id": "m", "classes": ["P1_kw", "P2_kw"]}, w, cfg)
    ok = U.DetectPredictor({"id": "m", "classes": ["P2_kw", "P1_kw"]}, w, cfg)      # same order: loads
    assert ok.names == ["P2_kw", "P1_kw"]


def test_classifier_adapter_refuses_a_class_order_different_from_its_record(tmp_path):
    from test_verification import BLUE, RED, colour_onnx
    from vision_platform.adapters.onnx_classifier import OnnxClassifierPredictor
    f = colour_onnx(tmp_path / "c", ["P2_kw", "P3_kw"], [RED, BLUE])
    with pytest.raises(Exception, match="registered classes differ"):
        OnnxClassifierPredictor({"id": "c", "classes": ["P3_kw", "P2_kw"]}, f, {})
    assert OnnxClassifierPredictor({"id": "c", "classes": ["P2_kw", "P3_kw"]}, f, {}).names == ["P2_kw", "P3_kw"]


def test_class_mapping_audit_fails_on_any_mismatch(platform, tmp_path):
    from test_services import register_fake_model
    from vision_platform.services.class_mapping import check
    p = platform
    pr = p.catalog.add_product("Map kit")
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in ("MA", "MB")]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    cls = [x["class_name"] for x in pts]
    m = register_fake_model(p, tmp_path, cls, "map")
    assert check(p, m["id"], pid, vid, load_weights=False)["ok"]
    job = "train_map_test"                                              # its training data.yaml in another order
    (p.training.job_dir(job) / "data").mkdir(parents=True)
    (p.training.job_dir(job) / "data" / "data.yaml").write_text(
        "names:\n  0: %s\n  1: %s\n" % (cls[1], cls[0]), encoding="utf-8")
    rec = {**p.models.get_model(m["id"]), "lineage": {"training_job_id": job}}
    (p.models.dir / m["id"] / "model.json").write_text(json.dumps(rec), encoding="utf-8")
    r = check(p, m["id"], pid, vid, load_weights=False)
    assert not r["ok"] and any("data.yaml order" in x for x in r["problems"])
    other = register_fake_model(p, tmp_path, [cls[0], "SOMETHING_ELSE"], "map2")
    r = check(p, other["id"], pid, vid, load_weights=False)
    assert not r["ok"] and any("not output by the model" in x for x in r["problems"])


# ==================================================================== live overlay: the verifier's own label
def test_live_overlay_shows_the_verifiers_label_never_poc2_p2_p3(engine_ok):
    from vision_platform.pipeline_adapter import existence_gate
    names = sorted({P1, P2, P3})
    pipe, m, rules = build(engine_ok, {P1: 1, P2: 1}, names=names)
    ver = verifier([P1, P2], {40: {P1: 0.95, P2: 0.03}, 200: {P1: 0.45, P2: 0.5}})
    ver.engine_hook(pipe, None, existence_gate(engine_ok.cfg))
    labels = set()
    for k in range(8):
        m.next = [d(P1, LEFT), d(P2, RIGHT, 0.6)]
        views = pipe.process(FRAME, k * 0.1)
        labels |= {v.spec[0] for v in views if getattr(v, "spec", None)}
    assert labels and not labels & {"P2", "P3"}, labels                    # never the POC2 two-class display
    assert P1 in labels                                                    # the verified P1 shows as P1


# ==================================================================== experimental classifier: flag, never relabel
def test_an_experimental_classifier_flags_a_disagreement_and_never_relabels(engine_ok):
    frames = [(12, lambda k: [d(P2, LEFT, 0.7), d(P2, RIGHT, 0.7)])]        # the detector calls BOTH P2
    table = {40: {P2: 0.95, P3: 0.03}, 200: {P2: 0.03, P3: 0.95}}
    _, approved, pipe_a, = cycle(engine_ok, {P2: 1, P3: 1}, frames, ver=verifier([P2, P3], table))[:3]
    assert approved["result"] == PASS                                       # an approved one may correct
    exp = verifier([P2, P3], table)
    exp.experimental = True
    _, v, pipe = cycle(engine_ok, {P2: 1, P3: 1}, frames, ver=exp)
    outcomes = [x["verification"] for x in pipe.platform_cycle.detections if x["verification"]]
    assert "CORRECTED" not in outcomes and "UNCERTAIN" in outcomes
    assert v["result"] != PASS and v["result_code"] == "NG"                 # flagged, never a silent relabel
    assert v["detected"].get(P3, 0) == 0                                    # nothing was turned into P3
    assert st(v, P3) != CS.VERIFIED
