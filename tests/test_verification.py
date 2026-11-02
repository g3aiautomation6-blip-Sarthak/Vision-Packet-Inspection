"""Product-specific identity verification (services/verification.py): YOLO detects, a per-product classifier verifies
the identity of configured look-alike classes.

Synthetic but REAL pipeline: images with coloured packets, a scripted detector that sometimes swaps two look-alike
classes, and a tiny genuine ONNX classifier (mean colour -> class, built with onnx.helper) loaded through the same
adapter / preprocessing as a trained MobileNet. They prove the platform logic (routing, fusion, UNCERTAIN, isolation,
registry, evaluation comparison) - not any model's accuracy. The real MobileNet training is in the slow test.

Run:  python -m pytest tests/test_verification.py -q
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_evaluation_gates import Model
from test_services import FakeCache, register_fake_model
from vision_platform.services import verification as VS
from vision_platform.services.verification import VerificationError, decide, route

ROOT = Path(__file__).resolve().parent.parent
RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 200, 0)            # BGR


# ==================================================================== helpers
def colour_onnx(d, classes, colours, imgsz=32, pad=0.1):
    """A real ONNX classifier: mean of the normalised input -> nearest class colour (softmax of -distance)."""
    import onnx
    from onnx import TensorProto, helper
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    cs = [(np.array(c[::-1]) / 255.0 - mean) / std for c in colours]            # BGR -> RGB, normalised
    W = np.stack(cs, 1).astype(np.float32) * 3.0
    b = np.array([-1.5 * float(c @ c) for c in cs], np.float32)
    g = helper.make_graph(
        [helper.make_node("ReduceMean", ["x"], ["m"], axes=[2, 3], keepdims=0),
         helper.make_node("MatMul", ["m", "W"], ["z"]), helper.make_node("Add", ["z", "b"], ["logits"])],
        "colour", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["b", 3, imgsz, imgsz])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["b", len(classes)])],
        [helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.flatten()), helper.make_tensor("b", TensorProto.FLOAT,
                                                                                          b.shape, b)])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    d.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(d / "model.onnx"))
    (d / "config.json").write_text(json.dumps({"classes": classes, "imgsz": imgsz, "pad": pad}), encoding="utf-8")
    return d / "model.onnx"


def register_clf(p, tmp_path, pid, vid, classes, colours, status="candidate", tag="c"):
    from vision_platform.adapters import get_adapter
    f = colour_onnx(tmp_path / f"clf_{pid}_{tag}", classes, colours)
    ad = get_adapter(VS.ADAPTER)
    x = p.specialists.register(f, f"{pid} classifier {tag}", {"type": "test"}, adapter=VS.ADAPTER,
                               extra={"purpose": VS.PURPOSE, "product_id": pid, "variant_id": vid,
                                      "class_map": p.verification.class_map(pid, vid, classes),
                                      "preprocessing": ad.preprocessing(f), "crop_dataset_id": None})
    if status != "candidate":
        x["status"] = status
        (p.specialists.dir / x["id"] / "spec.json").write_text(json.dumps(x), encoding="utf-8")
    return x


def scene(i, boxes, size=(120, 200)):
    """Grey image with coloured packets; a little unique noise in a corner (import dedups by content)."""
    img = np.full((size[0], size[1], 3), 128, np.uint8)
    img[0:6, 0:40] = np.random.randint(0, 255, (6, 40, 3), np.uint8)
    for colour, (x1, y1, x2, y2) in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, -1)
    return img


def write_scenes(p, tmp_path, n, split, tags, layout):
    """layout(i) -> [(class, colour, box)]; annotations = the classes (ground truth)."""
    files, rows = [], []
    for i in range(n):
        lay = layout(i)
        f = tmp_path / f"{split}_{tags['product_id']}_{i}_{np.random.randint(1e9)}.png"
        cv2.imwrite(str(f), scene(i, [(c, b) for _, c, b in lay]))
        files.append(f)
        rows.append(lay)
    ids = p.datasets.import_images(files, tags, split)["imported"]
    for image_id, lay in zip(ids, rows):
        p.datasets.save_annotation(image_id, [{"class_name": k, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
                                              for k, _, b in lay], expected_revision=None)
    return ids


def product(p, name, codes):
    cat = p.catalog
    pr = cat.add_product(name)
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [cat.create_product_packet_type(pid, c) for c in codes]
    cat.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    cat.submit(pid, vid, 1)
    return pid, vid, [x["class_name"] for x in pts]


def kit(p, tmp_path, n=(6, 6, 6)):
    """A product with two look-alike packets (A red, B blue) + one other (C green), data in train / val / test."""
    pid, vid, (A, B, C) = product(p, "Look-alike kit", ["LA", "LB", "LC"])
    tags = {"product_id": pid, "variant_id": vid}
    lay = lambda i: [(A, RED, (10, 20, 60, 80)), (B, BLUE, (80, 20, 130, 80)), (C, GREEN, (150, 20, 190, 80))]  # noqa
    ids = {}
    for sp, k in zip(("train", "val", "test"), n):
        ids[sp] = write_scenes(p, tmp_path, k, sp, {**tags, "group": f"session_{sp}"}, lay)
    v = p.datasets.create_version(None, "kit", scope=(pid, vid))
    return pid, vid, (A, B, C), v, ids


def swapping_detector(p, A, B, swap_ids, conf=0.55):
    """Predicts the ground truth; on `swap_ids` images it calls the A packet B (a look-alike confusion)."""
    def fn(m, ps):
        if m["id"] in swap_ids:
            return [{**x, "class_name": B, "conf": conf} if x["class_name"] == A else x for x in ps]
        return ps
    return Model(p, fn)


def calibrated_proposal(p, pid, vid, classes, clf, det_model_id, w_spec=2.0, mi=0.6, mc=0.6, strategy="group"):
    return {"enabled": True, "groups": [{"classes": classes}], "detection_model_id": det_model_id,
            "classifier_id": clf["id"], "routing": {"strategy": strategy, "max_detector_conf": 0.7},
            "fusion": {"w_det": 1.0, "w_spec": w_spec, "min_identity_conf": mi, "min_classifier_conf": mc},
            "uncertain_policy": "uncertain"}


# ==================================================================== 1. dynamic groups, any names / counts
def test_dynamic_groups_any_class_names_and_counts(platform):
    p = platform
    pid, vid, cls = product(p, "Three-way kit", ["X1", "X2", "X3"])
    qid, qvid, qcls = product(p, "Pair kit", ["Q", "R"])
    b = p.verification.normalize(pid, vid, {"groups": [{"classes": cls}]})
    assert b["groups"][0]["classes"] == cls and len(cls) == 3
    assert p.verification.normalize(qid, qvid, {"groups": [{"classes": qcls}]})["groups"][0]["classes"] == qcls
    with pytest.raises(VerificationError, match="at least 2"):
        p.verification.normalize(pid, vid, {"groups": [{"classes": cls[:1]}]})
    with pytest.raises(VerificationError, match="not classes of this product"):
        p.verification.normalize(pid, vid, {"groups": [{"classes": [cls[0], qcls[0]]}]})     # another product's
    with pytest.raises(VerificationError, match="one verification group"):
        p.verification.normalize(pid, vid, {"groups": [{"classes": cls[:2]}, {"classes": cls[1:]}]})
    with pytest.raises(VerificationError, match="calibrate"):
        p.verification.normalize(pid, vid, {"enabled": True, "groups": [{"classes": cls}]})  # no thresholds yet


# ==================================================================== 2/4/9. isolation + compatibility
def test_classifier_isolation_and_compatibility(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    qid, qvid, (Q, R) = product(p, "Other kit", ["Q", "R"])
    own = register_clf(p, tmp_path, pid, vid, [A, B], [RED, BLUE], "approved")
    other = register_clf(p, tmp_path, qid, qvid, [Q, R], [RED, BLUE], "approved", tag="o")
    pv = p.verification
    assert pv.classifier_problems(own, pid, vid, [A, B]) == []
    probs = pv.classifier_problems(other, pid, vid, [A, B])
    assert any("another product" in x for x in probs) and any("class map" in x for x in probs)
    assert any("class map" in x for x in pv.classifier_problems(own, pid, vid, [A, C]))       # unsupported class
    cand = register_clf(p, tmp_path, pid, vid, [A, B], [RED, GREEN], tag="cand")
    assert any("only an approved" in x for x in pv.classifier_problems(cand, pid, vid, [A, B]))
    assert pv.classifier_problems(cand, pid, vid, [A, B], for_activation=False) == []
    broken = dict(own, preprocessing=None)
    assert any("preprocessing" in x for x in pv.classifier_problems(broken, pid, vid, [A, B]))
    w = p.specialists.weights_path(own["id"])                     # weights changed on disk -> refused
    raw = w.read_bytes()
    w.write_bytes(raw + b"x")
    assert any("md5" in x for x in pv.classifier_problems(own, pid, vid, [A, B]))
    w.write_bytes(raw)
    # packet type identity is checked by record, not by name
    own2 = dict(own, class_map=[{**x, "packet_type_id": "pt_other"} if x["class_name"] == A else x
                                for x in own["class_map"]])
    assert any("packet type changed" in x for x in pv.classifier_problems(own2, pid, vid, [A, B]))
    # the other product has no configuration -> YOLO only; a configuration naming a foreign classifier -> refused
    assert pv.handle_for(qid, qvid)[1]["mode"] == "YOLO only"
    det = register_fake_model(p, tmp_path, [A, B, C], "det")
    p.evaluation.models = FakeCache(Model(p))
    rep = p.evaluation.run(det["id"], {"type": "dataset_version", "version": v["version"], "splits": ["test"]},
                           include_videos=False, verification=calibrated_proposal(p, pid, vid, [A, B], other, det["id"]))
    assert rep["acceptance"]["status"] == "NOT_EVALUATED" and "another product" in rep["acceptance"]["reason"]
    # a product classifier can never become the platform-wide specialist
    from vision_platform.services.models import ModelError
    with pytest.raises(ModelError, match="per product"):
        p.specialists.deploy(own["id"], "x")
    with pytest.raises(ModelError, match="verification workflow"):
        p.specialists.approve(cand["id"], "x", None)


# ==================================================================== 3/5/10/11. crops, invalid crops, splits, no leakage
def test_crop_dataset_from_annotations_with_exclusions_and_no_leakage(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    # an extra image with an unusable box: tiny + blank
    extra = write_scenes(p, tmp_path, 1, "train", {"product_id": pid, "variant_id": vid, "group": "session_train"},
                         lambda i: [(A, RED, (10, 20, 60, 80)), (B, (128, 128, 128), (100, 90, 106, 96))])
    v = p.datasets.create_version(None, "with extra", scope=(pid, vid))
    ds = p.verification.build_crop_dataset(pid, vid, [A, B])
    assert ds["source"]["dataset_version"] == v["version"]
    assert ds["counts"] == {"train": {A: 7, B: 6}, "val": {A: 6, B: 6}, "test": {A: 6, B: 6}}
    assert all(c["class_name"] in (A, B) for c in ds["crops"])                     # C never included
    ex = ds["excluded"]
    assert len(ex) == 1 and ex[0]["image_id"] == extra[0] and "smaller than" in ex[0]["reason"]
    c0 = ds["crops"][0]
    assert {"image_id", "sha1", "annotation_revision", "box", "split", "session"} <= set(c0)
    ann = p.datasets.get_annotation(c0["image_id"])
    assert c0["annotation_revision"] == ann["revision"]                             # labels taken, never changed
    assert ds["independence"]["verified"] and not ds["independence"]["session_leakage"]
    assert [x["class_name"] for x in ds["class_map"]] == [A, B] and all(x["packet_type_id"] for x in ds["class_map"])
    _, rows = p.verification.manifest_for_training(ds["id"])
    assert {r["split"] for r in rows} == {"train", "val"}                           # test crops never handed over
    with pytest.raises(Exception, match="test crops"):
        p.training.start_verifier(ds, rows + [{**rows[0], "split": "test"}], {"arch": "mnv3s"}, "x")
    with pytest.raises(VerificationError, match="never used for calibration"):
        p.verification.calibration_samples(ds["id"], "x", "y", "test")
    # blank crop + outside + zero box reasons
    img = np.full((50, 50, 3), 128, np.uint8)
    assert "blank" in VS.crop_problem(img, [10, 10, 30, 30], 0.1)
    assert "outside" in VS.crop_problem(img, [60, 60, 80, 80], 0.1)
    assert "empty" in VS.crop_problem(img, [10, 10, 10, 30], 0.1)
    assert VS.crop_problem(None, [1, 1, 2, 2], 0.1) == "source image unreadable"
    # session leakage is detected (same capture session in train and test)
    p.datasets.update_tags([ids["test"][0]], group="session_train")
    p.datasets.create_version(None, "leak", scope=(pid, vid))
    lds = p.verification.build_crop_dataset(pid, vid, [A, B])
    leak = lds["independence"]
    assert leak["session_leakage"] == ["session_train"] and not leak["verified"]
    checks, _ = p.verification.preflight(lds["id"])
    assert not next(c for c in checks if c["check"] == "session independence")["ok"]


# ==================================================================== 6/7/8. fusion decisions
F = {"w_det": 1.0, "w_spec": 2.0, "min_identity_conf": 0.7, "min_classifier_conf": 0.7}


def test_fusion_agreement_disagreement_uncertain():
    L = ["A", "B"]
    r = decide(L, "A", 0.8, {"A": 0.95, "B": 0.05}, F)
    assert r["status"] == "VERIFIED" and r["final_class"] == "A" and r["posterior"] > 0.9
    r = decide(L, "A", 0.55, {"A": 0.03, "B": 0.97}, F)                  # disagreement, classifier sure
    assert r["status"] == "CORRECTED" and r["final_class"] == "B"
    r = decide(L, "A", 0.97, {"A": 0.35, "B": 0.65}, F)                  # disagreement, detector very sure
    assert r["status"] in ("KEPT", "UNCERTAIN") and r["final_class"] == "A"
    r = decide(L, "A", 0.5, {"A": 0.5, "B": 0.5}, F)                     # no evidence either way
    assert r["status"] == "UNCERTAIN" and r["final_class"] == "A"
    r = decide(L, "A", 0.5, {"A": 0.32, "B": 0.68}, {**F, "w_spec": 3.0, "min_identity_conf": 0.6})
    assert r["status"] == "UNCERTAIN" and "only 0.68 sure" in r["reason"]     # weak classifier never overrides
    assert decide(L, "C", 0.9, {"A": 1.0}, F)["status"] == "UNCERTAIN"          # class not supported
    r = decide(L, "A", 0.9, None, F)
    assert r["status"] == "UNCERTAIN" and "crop invalid" in r["reason"]
    # 3-class group: the decision stays inside the group
    r = decide(["X", "Y", "Z"], "X", 0.5, {"X": 0.02, "Y": 0.03, "Z": 0.95}, F)
    assert r["status"] == "CORRECTED" and r["final_class"] == "Z"


def test_routing_strategies():
    g = {"A": 0, "B": 0}
    dets = [{"class_name": "A", "conf": 0.95, "box": [0, 0, 10, 10]}, {"class_name": "B", "conf": 0.6, "box": [50, 0, 60, 10]},
            {"class_name": "C", "conf": 0.3, "box": [80, 0, 90, 10]}]
    grp = {"strategy": "group"}
    assert [route(dets, i, g, grp)[0] for i in range(3)] == [True, True, False]
    amb = {"strategy": "ambiguous", "max_detector_conf": 0.7, "overlap_iou": 0.5}
    assert [route(dets, i, g, amb)[0] for i in range(3)] == [False, True, False]
    dets.append({"class_name": "B", "conf": 0.9, "box": [0, 0, 10, 11]})     # competing B on the A object
    assert route(dets, 0, g, amb) == (True, "competing B detection on the same object")


# ==================================================================== 12/13/14/15/19. end to end (evaluation + inspection)
def _setup_e2e(p, tmp_path, status="approved"):
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path)
    clf = register_clf(p, tmp_path, pid, vid, [A, B], [RED, BLUE], status)
    det = register_fake_model(p, tmp_path, [A, B, C], "det")
    swap = set(ids["test"][:3]) | set(ids["val"][:3])
    p.evaluation.models = FakeCache(swapping_detector(p, A, B, swap))
    return pid, vid, (A, B, C), v, ids, clf, det, swap


def test_comparison_corrects_the_confusion_and_keeps_boxes_and_counts(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids, clf, det, swap = _setup_e2e(p, tmp_path)
    scope = {"type": "dataset_version", "version": v["version"], "splits": ["test"]}
    base = p.evaluation.run(det["id"], scope, include_videos=False)                         # nothing configured
    assert base["pipeline"] == "YOLO only" and "verification" not in base
    off = p.evaluation.run(det["id"], scope, include_videos=False, verification="off")
    assert off["per_class"] == base["per_class"] == off["per_class_detector"]
    rep = p.evaluation.run(det["id"], scope, include_videos=False,
                           verification=calibrated_proposal(p, pid, vid, [A, B], clf, det["id"]))
    assert rep["pipeline"].startswith("YOLO + MobileNet")
    ver, cmp_ = rep["verification"], rep["verification"]["comparison"]
    # detector-only numbers of the same run == the YOLO-only baseline (same images, same inference)
    assert rep["per_class_detector"] == base["per_class"]
    assert rep["per_class"][A]["tp"] == 6 and base["per_class"][A]["tp"] == 3          # 3 swaps corrected
    pe = {(x["truth"], x["predicted"]): (x["yolo"], x["fused"]) for x in cmp_["pair_errors"]}
    assert pe[(A, B)] == (3, 0) and pe[(B, A)] == (0, 0)
    assert cmp_["verdict"] == "improved" and cmp_["identity_errors"] == {"yolo": 3, "fused": 0,
                                                                         "fused_flagged_uncertain": 0, "fused_silent": 0}
    d = ver["decisions"]
    assert d["routed"] == 12 and d["CORRECTED"] == 3 and d["VERIFIED"] == 9 and d["UNCERTAIN"] == 0
    assert rep["per_class"][C] == base["per_class"][C]                                 # outside the group: untouched
    # boxes and counts: same number of detections, same boxes, only classes inside the group can change
    for img_b, img_v in zip(base["per_image"], rep["per_image"]):
        assert len(img_b["outcomes"]) == len(img_v["outcomes"])
    cm = ver["classifier_crop_metrics"]
    assert cm["accuracy"] == 1.0 and cm["crops"] == 12 and set(cm["confusion"]) == {A, B}   # crop metric, apart
    assert ver["latency_ms"]["yolo"]["n"] == 6 and ver["latency_ms"]["end_to_end"]["median"] >= 0
    assert rep["acceptance"]["detection_acceptance"]["profile"] == "precision_recall_balance_v1"   # rule unchanged
    # classifier crop metrics never replace the detection acceptance: detection numbers are from the final boxes
    assert rep["acceptance"]["detection_acceptance"]["classes"][0]["tp"] == rep["per_class"][A]["tp"]


def test_classifier_never_invents_a_missing_packet(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids, clf, det, swap = _setup_e2e(p, tmp_path)
    missing = set(ids["test"][:2])
    p.evaluation.models = FakeCache(Model(p, lambda m, ps: [x for x in ps if not (m["id"] in missing and
                                                                                 x["class_name"] == A)]))
    scope = {"type": "dataset_version", "version": v["version"], "splits": ["test"]}
    rep = p.evaluation.run(det["id"], scope, include_videos=False,
                           verification=calibrated_proposal(p, pid, vid, [A, B], clf, det["id"]))
    assert rep["per_class"][A]["fn"] == 2 and rep["per_class_detector"][A]["fn"] == 2   # still missing
    assert rep["verification"]["decisions"]["routed"] == 10                             # only existing detections


def test_uncertain_identity_never_passes_and_keeps_counts(platform, tmp_path):
    from vision_platform.services.cycle_state import image_verdict
    rules = {"min_confidence": 0.4, "fail_on_unexpected": False}
    d = [{"class_name": "A", "conf": 0.9, "box": [0, 0, 1, 1]}, {"class_name": "B", "conf": 0.9, "box": [2, 0, 3, 1]}]
    assert image_verdict({"A": 1, "B": 1}, d, rules)["result"] == "PASS"
    d[1]["identity_uncertain"] = True
    v = image_verdict({"A": 1, "B": 1}, d, rules)
    assert v["result"] == "UNCERTAIN" and v["counts"] == {"A": 1, "B": 1}
    v = image_verdict({"A": 2, "B": 1}, d, rules)                                       # a FAIL stays FAIL
    assert v["result"] == "FAIL"


def test_registry_approval_activation_disable_rollback_and_inspection(platform, tmp_path):
    p = platform
    pid, vid, (A, B, C), v, ids, clf, det, swap = _setup_e2e(p, tmp_path, status="candidate")
    pv = p.verification
    pv.model_cache = p.evaluation.models
    ds = pv.build_crop_dataset(pid, vid, [A, B])
    cal = pv.calibrate(ds["id"], clf["id"], det["id"])                                   # validation only
    assert cal["split"] == "val" and cal["samples"] == 12 and cal["best"]["wrong"] == 0
    assert cal["best"]["yolo_wrong"] == 3                                                 # 3 val swaps corrected
    prop = pv.proposal_from_calibration(cal["id"])
    with pytest.raises(VerificationError, match="only an approved classifier"):
        pv.save(pid, vid, prop, "too early")                                              # candidate: refused
    assert pv.status(pid, vid)["mode"] == "YOLO only"
    val_cmp = p.evaluation.run(det["id"], {"type": "dataset_version", "version": v["version"], "splits": ["val"]},
                               include_videos=False, verification=prop)
    with pytest.raises(VerificationError, match="TEST split"):
        pv.approve_classifier(clf["id"], "ok", val_cmp)
    test_cmp = p.evaluation.run(det["id"], {"type": "dataset_version", "version": v["version"], "splits": ["test"]},
                                include_videos=False, verification=prop)
    with pytest.raises(VerificationError, match="reason"):
        pv.approve_classifier(clf["id"], "", test_cmp)
    pv.approve_classifier(clf["id"], "fewer A/B identity errors on test", test_cmp)
    v1 = pv.save(pid, vid, prop, "activate after comparison")
    st = pv.status(pid, vid)
    assert st["mode"] == "YOLO + MobileNet verification" and st["active_version"] == v1["version"]
    # inspection uses it (image mode): the swapped test image is inspected correctly
    p.inspection.models = p.evaluation.models
    sel = {"model_id": det["id"], "revision": 1}                     # explicit selection (demonstration)
    img = cv2.imread(str(p.datasets.image_path(sorted(swap & set(ids["test"]))[0])))
    r = p.inspection.inspect_image(pid, vid, img, record=False, sel=sel)
    assert r["verification"]["mode"].startswith("YOLO + MobileNet") and r["result"] == "PASS", r["reasons"]
    assert sorted(x["class_name"] for x in r["detections"]) == sorted([A, B, C])
    assert any(t.get("verification") == "CORRECTED" for t in r["trace"])
    # disable -> YOLO only again (the swapped image now fails: duplicate B, missing A)
    pv.disable(pid, vid, "maintenance")
    assert pv.status(pid, vid)["mode"] == "YOLO only"
    r = p.inspection.inspect_image(pid, vid, img, record=False, sel=sel)
    assert r["verification"]["mode"] == "YOLO only" and r["result"] == "FAIL"
    # rollback to the first version (re-validated)
    pv.activate_version(pid, vid, v1["version"], "back")
    assert pv.status(pid, vid)["active_version"] == v1["version"]
    # a configured classifier that breaks -> BLOCKED, never a silent YOLO-only fallback
    w = p.specialists.weights_path(clf["id"])
    w.write_bytes(w.read_bytes() + b"x")
    pv._handles.clear()
    st = p.inspection.task_status(pid, vid, sel)
    assert any("identity verification blocked" in b for b in st["blockers"]) and not st["image_ready"]
    rep = p.evaluation.run(det["id"], {"type": "dataset_version", "version": v["version"], "splits": ["test"]},
                           include_videos=False)
    assert rep["acceptance"]["status"] == "NOT_EVALUATED" and "blocked" in rep["acceptance"]["reason"]


def test_ui_has_identity_verification_workflow():
    sec = (ROOT / "vision_platform/web/static/js/verification.js").read_text(encoding="utf-8")
    prod = (ROOT / "vision_platform/web/static/js/products.js").read_text(encoding="utf-8")
    assert 'id="verif-card"' in prod and "loadVerification(" in prod
    assert "/api/verification/" in sec and "YOLO only" in sec and "Advanced training settings" in sec
    assert "<details" in sec                                         # advanced settings collapsed
    for internal in ("onnx", "tensor", "md5", "class_index", "weights_path"):
        assert internal not in sec.lower(), internal
    # the active state is only ever shown from the backend response (s.mode / st.mode)
    assert "s.mode" in sec and "st.mode" in sec


# ==================================================================== 17. real CPU training (slow)
@pytest.mark.slow
def test_real_mobilenet_training_offline_cpu(platform, tmp_path):
    from vision_platform.adapters import get_adapter
    from vision_platform.adapters.mobilenet_verifier import pretrained_available
    p = platform
    if not pretrained_available("mnv3s")[0]:
        pytest.skip("MobileNetV3-Small ImageNet weights not in the offline cache")
    pid, vid, (A, B, C), v, ids = kit(p, tmp_path, n=(10, 4, 4))
    ds = p.verification.build_crop_dataset(pid, vid, [A, B])
    _, rows = p.verification.manifest_for_training(ds["id"])
    jd = tmp_path / "job"
    jd.mkdir()
    (jd / "m.json").write_text(json.dumps(rows), encoding="utf-8")
    job = {"manifest": str(jd / "m.json"), "classes": [A, B],
           "params": {"arch": "mnv3s", "imgsz": 64, "pad": 0.1, "epochs": 2, "patience": 2, "batch": 8, "lr": 1e-3,
                      "augment": "basic", "seed": 0}}
    logs = []
    best, metrics = get_adapter(VS.ADAPTER).train(job, jd, {"log": logs.append, "progress": lambda **k: None,
                                                            "cancelled": lambda: False})
    assert Path(best).exists() and metrics["val"]["acc"] is not None and metrics["device"] == "cpu"
    pre = get_adapter(VS.ADAPTER).load({"classes": [A, B]}, best, p.cfg["inference"])
    probs = pre.classify_crops(cv2.imread(str(p.datasets.image_path(ids["test"][0]))), [[10, 20, 60, 80]])
    assert len(probs[0]) == 2 and abs(sum(probs[0]) - 1) < 1e-4
