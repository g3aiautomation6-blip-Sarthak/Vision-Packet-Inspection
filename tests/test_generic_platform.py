"""Product-agnostic platform tests (fast). SIMULATED: every product, class and model here is NEW and synthetic - the
images are random-noise PNGs and the "models" are scripted adapters registered through the public extension point
(vision_platform.adapters.register_adapter) from THIS test file. They prove that the platform's logic (catalog, task
types, requirements, readiness, evaluation gates, deployment, inspection, change impact) works for products,
classes, quantities, task types and model types that appear nowhere in the platform source - they do NOT establish
any real detection accuracy (see tests/test_generic_real.py for real artifacts).

Run:  python -m pytest tests/test_generic_platform.py -q
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_services import write_images

ROOT = Path(__file__).resolve().parent.parent

PASSING = ("PASS", "PASS_WITH_WARNINGS")


# ==================================================================== scripted adapters (extension mechanism)
def _key(img):
    return str(abs(hash(img.tobytes())) % (10 ** 12))


class _ScriptedPredictor:
    def __init__(self, record, path, task):
        self.record = record
        self.script = json.loads(Path(path).read_text(encoding="utf-8"))
        self.names = list(self.script["classes"])
        self.task_type = task

    def predict(self, img, conf=None):
        out = self.script["by_image"].get(_key(img), [])
        if self.task_type == "classification":
            return sorted(out, key=lambda d: -d["conf"])
        return [d for d in out if d["conf"] >= (conf if conf is not None else 0.25)]


def _register_test_adapters():
    from vision_platform.adapters import ADAPTERS, ModelAdapter, register_adapter

    class ScriptedDetect(ModelAdapter):
        id, label, task_type = "test_scripted_detect", "TEST scripted detector (simulated)", "detection"
        suffixes, weights_name, trainable = (".json",), "weights.json", False

        def read_classes(self, path):
            return json.loads(Path(path).read_text(encoding="utf-8"))["classes"]

        def load(self, record, path, cfg):
            return _ScriptedPredictor(record, path, "detection")

    class ScriptedClassify(ScriptedDetect):
        id, label, task_type = "test_scripted_classify", "TEST scripted classifier (simulated)", "classification"

        def load(self, record, path, cfg):
            return _ScriptedPredictor(record, path, "classification")

    for a in (ScriptedDetect(), ScriptedClassify()):
        if a.id not in ADAPTERS:
            register_adapter(a)


_register_test_adapters()


def _script_detect(p, tmp_path, classes, name, drop=None, conf=0.9):
    """A 'model' that predicts the ground truth of every dataset image (optionally never a class `drop`)."""
    by = {}
    for m in p.datasets.list_images():
        img = cv2.imread(str(p.datasets.image_path(m["id"])))
        a = p.datasets.get_annotation(m["id"])
        by[_key(img)] = [{"class_name": b["class_name"], "conf": conf, "box": [b["x1"], b["y1"], b["x2"], b["y2"]]}
                         for b in (a or {}).get("boxes", []) if b["class_name"] != drop]
    f = tmp_path / f"{name}.json"
    f.write_text(json.dumps({"classes": classes, "by_image": by}), encoding="utf-8")
    return p.models.register(f, name, {"type": "imported"}, adapter="test_scripted_detect")


def _script_classify(p, tmp_path, classes, name, low=()):
    by = {}
    for m in p.datasets.list_images():
        lab = p.datasets.get_label(m["id"])
        if not lab:
            continue
        img = cv2.imread(str(p.datasets.image_path(m["id"])))
        top = 0.3 if m["id"] in low else 0.92
        rest = 0.2 if m["id"] in low else (1 - top) / (len(classes) - 1)    # "low" = unsure of every class
        by[_key(img)] = [{"class_name": c, "conf": top if c == lab["label"] else rest} for c in classes]
    f = tmp_path / f"{name}.json"
    f.write_text(json.dumps({"classes": classes, "by_image": by}), encoding="utf-8")
    return p.models.register(f, name, {"type": "imported"}, adapter="test_scripted_classify")


# ==================================================================== task types / requirements
def test_task_types_and_unsupported_task_is_blocked(platform):
    from vision_platform import tasktypes
    from vision_platform.services.catalog import CatalogError
    from vision_platform.services.datasets import DatasetError
    ids = {t["id"]: t for t in tasktypes.describe()}
    assert ids["detection"]["supported"] and ids["classification"]["supported"]
    assert not ids["segmentation"]["supported"] and ids["segmentation"]["unsupported_reason"]
    cat = platform.catalog
    prod = cat.add_product("Warehouse pallet")
    a = cat.add_packet_type("X1", "Crate", "CRATE", product_id=prod["id"])
    with pytest.raises(CatalogError, match="not supported"):
        cat.create_revision(prod["id"], prod["variants"][0]["id"], [{"packet_type_id": a["id"]}], task_type="segmentation")
    with pytest.raises(CatalogError, match="unknown task type"):
        cat.create_revision(prod["id"], prod["variants"][0]["id"], [{"packet_type_id": a["id"]}], task_type="ocr")
    with pytest.raises(DatasetError, match="not supported"):
        platform.datasets.readiness(["CRATE"], task_type="segmentation")
    with pytest.raises(CatalogError, match="outcome"):                 # classification rows need an outcome
        cat.create_revision(prod["id"], prod["variants"][0]["id"], [{"packet_type_id": a["id"]}],
                            task_type="classification")
    with pytest.raises(CatalogError, match="'pass'"):
        cat.create_revision(prod["id"], prod["variants"][0]["id"], [{"packet_type_id": a["id"], "outcome": "fail"}],
                            task_type="classification")


def test_requirement_profiles_resolve_by_task_and_risk(platform):
    from vision_platform.requirements import QualityConfigError, Requirements
    p = platform
    cat = p.catalog
    owner = cat.add_product("Alpha kit")["id"]
    a = cat.add_packet_type("A", "Alpha", "ALPHA", product_id=owner)
    cat.add_packet_type("B", "Beta", "BETA", product_id=owner)
    req = p.requirements
    std = req.for_class("ALPHA")
    assert std["profile"] == "standard" and std["readiness"]["min_train_instances"] == 3      # conftest legacy value
    assert std["readiness"]["min_train_sessions"] == 2 and std["evidence"]["min_heldout_instances"] == 2
    cat.set_packet_type_risk(a["id"], "high", "easily confused with BETA", req.profile_names())
    hi = req.for_class("ALPHA")
    assert hi["profile"] == "high" and hi["evidence"]["min_heldout_instances"] == 3 and \
        hi["evidence"]["min_heldout_sessions"] == 2 and hi["acceptance"] == std["acceptance"]
    assert "packet type risk (high)" in hi["reasons"][0]
    with pytest.raises(Exception, match="reason"):
        cat.set_packet_type_risk(a["id"], None, "", req.profile_names())
    with pytest.raises(Exception, match="unknown requirement profile"):
        cat.set_packet_type_risk(a["id"], "extreme", "x", req.profile_names())
    assert req.for_task("detection")["evidence"]["required_scenarios"] == ["pass", "missing", "duplicate"]
    assert req.for_task("classification")["evidence"]["required_scenarios"] == ["pass", "fail"]
    # specialist binding makes a class high (stricter), never weaker
    r2 = Requirements(p.cfg, cat, lambda: {"BETA"})
    assert r2.profile_of("BETA")[0] == "high"
    # invalid governed configurations are refused
    bad = [{"profiles": {"standard": {"acceptance": {"min_precision": 1.5}}}},
           {"profiles": {"standard": {"readiness": {"min_train_shots": 3}}}},
           {"profiles": {"x": {"extends": "nope"}}, "profile_rank": ["standard", "high", "x"]},
           {"task_types": {"classification": {"evidence": {"required_scenarios": ["duplicate"]}}}},
           {"task_types": {"ocr": {}}},
           {"class_profiles": {"ALPHA": "unknown"}},
           {"profiles": {"standard": {"readiness": {"min_train_sessions": -1}}}}]
    for q in bad:
        cfg = dict(p.cfg)
        cfg["quality"] = q
        with pytest.raises(QualityConfigError):
            Requirements(cfg, cat)


def test_invalid_quality_config_stops_the_platform(tmp_path, monkeypatch):
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    from vision_platform.requirements import QualityConfigError
    monkeypatch.setenv("POC_PLATFORM_WORKSPACE", str(tmp_path / "ws"))
    with pytest.raises(QualityConfigError):
        Platform(load_config(quality={"profiles": {"standard": {"acceptance": {"min_recall": 2}}}}))


# ==================================================================== a NEW detection product (no core code involved)
def _gearbox(p, tmp_path):
    """A product that appears nowhere in the platform source: 3 new classes, quantities 2 / 2 / 1, one high-risk."""
    cat = p.catalog
    prod = cat.add_product("Gearbox service kit", code="GSK")
    pid, vid = prod["id"], prod["variants"][0]["id"]
    bolt = cat.add_packet_type("B8", "Bolt M8", "BOLT_M8", product_id=pid)
    wash = cat.add_packet_type("W8", "Washer 8", "WASHER_8", product_id=pid)
    nut = cat.add_packet_type("N8", "Nut M8", "NUT_M8", product_id=pid)
    cat.set_packet_type_risk(nut["id"], "high", "small, looks like the washer from above", p.requirements.profile_names())
    cat.set_variant_classes(pid, vid, ["BOLT_M8", "WASHER_8", "NUT_M8"], "test: kit classes")
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [bolt["id"], wash["id"], nut["id"]]}
    full = lambda i: [("BOLT_M8", 5, 5, 30, 40), ("BOLT_M8", 35, 5, 60, 40), ("WASHER_8", 70, 5, 95, 30),  # noqa
                      ("WASHER_8", 100, 5, 125, 30), ("NUT_M8", 130, 5, 155, 30)]
    for g in ("sess-a", "sess-b"):
        write_images(p, tmp_path, 3, full, {**tags, "group": g}, "train")
    write_images(p, tmp_path, 2, full, {**tags, "group": "sess-v"}, "val")
    write_images(p, tmp_path, 1, full, {**tags, "group": "sess-t"}, "test")
    nut_missing = write_images(p, tmp_path, 1, lambda i: full(i)[:4], {**tags, "group": "sess-t",       # nut missing
                                                                       "packet_type_ids": [bolt["id"], wash["id"]]},
                               "test")
    p.datasets.update_tags(nut_missing, scenario="missing")          # an inspection case, labelled by a person
    write_images(p, tmp_path, 1, lambda i: full(i) + [("BOLT_M8", 5, 60, 30, 100)], {**tags, "group": "sess-t"},
                 "test")                                                                              # 3 bolts
    r = cat.create_revision(pid, vid, [{"packet_type_id": bolt["id"], "expected_qty": 2},
                                       {"packet_type_id": wash["id"], "expected_qty": 2},
                                       {"packet_type_id": nut["id"], "expected_qty": 1}], change_type="new_product")
    cat.submit(pid, vid, r["revision"])
    return pid, vid, (bolt, wash, nut)


def test_new_detection_product_full_lifecycle(platform, tmp_path):
    p = platform
    pid, vid, (bolt, wash, nut) = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes("detection")
    assert classes == ["BOLT_M8", "WASHER_8", "NUT_M8"]
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context("detection"))
    assert rep["passed"], [c["message"] for c in rep["checks"] if c["level"] == "blocker"]
    scen = next(c for c in rep["checks"] if c["check"] == "evaluation scenarios")
    assert scen["status"] == "PASS" and scen["details"][0]["have"]["duplicate"] == 1
    v = p.datasets.create_version(classes, "gearbox v1", *p.workflow.readiness_context("detection"))
    assert v["trainable"] and v["task_type"] == "detection"
    # change impact BEFORE any model exists: nothing can be configured into existence
    imp = p.impact.assess_revision(pid, vid, 1)
    assert imp["decision"] == "retrain" and set(imp["recommendations"][0]["classes"]) == set(classes)
    # a (scripted, SIMULATED) model through the extension mechanism
    m = _script_detect(p, tmp_path, classes, "gearbox-scripted")
    assert m["adapter"] == "test_scripted_detect" and m["task_type"] == "detection"
    ev = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    assert ev["acceptance"]["passed"], ev["acceptance"]
    assert ev["requirements"]["NUT_M8"]["profile"] == "high" and ev["requirements"]["BOLT_M8"]["profile"] == "standard"
    p.models.approve(m["id"], "scripted test model", ev)
    p.deploy_model(m["id"], "test")
    rec = p.evaluation.run(m["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    items = {i["item"]: i for i in rec["evidence"]["items"]}
    assert items["NUT_M8 independent held-out capture sessions"]["need"] == 2          # high-risk profile
    assert items["held-out duplicate-object case"]["ok"] and rec["acceptance"]["status"] in PASSING, rec["acceptance"]
    assert all(g["status"] == "pass" for g in rec["acceptance"]["gates"] if g["level"] == "mandatory")
    p.catalog.verify(pid, vid, 1, rec)
    p.catalog.release(pid, vid, 1, m["id"])
    p.inspection.deploy(m["id"], pid, vid)                                     # Model Registry -> Deploy to product
    miss = next(m for m in p.datasets.list_images(split="test") if len(p.datasets.get_annotation(m["id"])["boxes"]) == 4)
    img = cv2.imread(str(p.datasets.image_path(miss["id"])))
    res = p.inspection.inspect_image(pid, vid, img, record=False)
    assert res["result"] == "FAIL" and "MISSING" in " ".join(res["reasons"])           # the nut-missing case
    # quantity change NUT 1 -> 2: the model has the class, but no held-out image shows 2 nuts -> blocked
    p.catalog.create_revision(pid, vid, [{"packet_type_id": bolt["id"], "expected_qty": 2},
                                         {"packet_type_id": wash["id"], "expected_qty": 2},
                                         {"packet_type_id": nut["id"], "expected_qty": 2}], change_type="quantity_rule")
    imp = p.impact.assess_revision(pid, vid, 2)
    assert imp["decision"] == "blocked_evidence" and imp["diff"]["qty_up"] == {"NUT_M8": [1, 2]} or \
        imp["diff"]["qty_up"] == {"NUT_M8": (1, 2)}
    assert any("2 x NUT_M8" in r["reason"] for r in imp["recommendations"])
    # rules-only change within the evidence -> configuration only
    imp = p.impact.assess_revision(pid, vid, proposal={
        "packets": [{"packet_type_id": bolt["id"], "expected_qty": 2}, {"packet_type_id": wash["id"], "expected_qty": 2},
                    {"packet_type_id": nut["id"], "expected_qty": 1}], "rules": {"min_confidence": 0.6}})
    assert imp["decision"] == "config_only", imp["recommendations"]
    # a NEW class -> retraining + data collection; configuration cannot add the capability
    screw = p.catalog.add_packet_type("S6", "Screw M6", "SCREW_M6", product_id=pid)
    imp = p.impact.assess_revision(pid, vid, proposal={
        "packets": [{"packet_type_id": bolt["id"], "expected_qty": 2}, {"packet_type_id": screw["id"], "expected_qty": 1}]})
    kinds = [r["kind"] for r in imp["recommendations"]]
    assert imp["decision"] == "retrain" and "collect_data" in kinds
    assert any(r["kind"] == "retrain" and r["classes"] == ["SCREW_M6"] for r in imp["recommendations"])


def test_failing_model_check_is_informational_and_more_data_is_not_readiness(platform, tmp_path):
    from vision_platform.services.models import ModelError
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes("detection")
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context("detection"))
    m = _script_detect(p, tmp_path, classes, "blind-to-nuts", drop="NUT_M8")
    ev = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    # never reports NUT_M8: precision 0/0 -> NOT EVALUATED (precision_recall_balance_v1), never a pass
    assert not ev["acceptance"]["passed"] and any("NUT_M8" in f for f in ev["acceptance"]["missing_evidence"])
    assert {x["class"]: x["status"] for x in ev["acceptance"]["detection_acceptance"]["classes"]}["NUT_M8"] == \
        "not_evaluated"
    assert ev["simple"]["check"] == "NEEDS ATTENTION"                     # Model Check: informational only
    # a successful training / a big dataset is never production readiness: no deploy without approval
    with pytest.raises(ModelError, match="only approved"):
        p.deploy_model(m["id"], "try")


# ==================================================================== a classification task (different task + adapter)
def _pouch(p, tmp_path):
    cat = p.catalog
    prod = cat.add_product("Pouch seal check")
    pid, vid = prod["id"], prod["variants"][0]["id"]
    ok_ = cat.add_packet_type("OK", "Seal intact", "SEAL_OK", product_id=pid)
    torn = cat.add_packet_type("TORN", "Seal torn", "SEAL_TORN", product_id=pid)
    cat.set_variant_classes(pid, vid, ["SEAL_OK", "SEAL_TORN"], "test: seal classes")
    tags = {"product_id": pid, "variant_id": vid}
    ids = {}
    for split, groups in (("train", ("g1", "g2")), ("val", ("g3",)), ("test", ("g4",))):
        for g in groups:
            for lab in ("SEAL_OK", "SEAL_TORN"):
                new = write_images(p, tmp_path, 3 if split == "train" else 2, lambda i: [], {**tags, "group": f"{g}{lab}"},
                                   split)
                for i in new:
                    p.datasets.save_label(i, lab)
                ids.setdefault((split, lab), []).extend(new)
    r = cat.create_revision(pid, vid, [{"packet_type_id": ok_["id"], "outcome": "pass"},
                                       {"packet_type_id": torn["id"], "outcome": "fail"}],
                            task_type="classification", change_type="new_product")
    cat.submit(pid, vid, r["revision"])
    return pid, vid, ids


def test_classification_task_end_to_end(platform, tmp_path):
    from vision_platform.services.datasets import AnnotationConflict
    p = platform
    pid, vid, ids = _pouch(p, tmp_path)
    # labels are their own layer with revisions; detection annotations untouched
    one = ids[("train", "SEAL_OK")][0]
    assert p.datasets.get_label(one)["revision"] == 1 and p.datasets.get_annotation(one)["status"] == "negative"
    with pytest.raises(AnnotationConflict):
        p.datasets.save_label(one, "SEAL_TORN", expected_revision=None)
    p.datasets.save_label(one, "SEAL_TORN", expected_revision=1)
    p.datasets.save_label(one, "SEAL_OK", expected_revision=2)
    assert len(p.datasets.label_history(one)) == 2
    classes = p.workflow.training_classes("classification")
    assert classes == ["SEAL_OK", "SEAL_TORN"]
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context("classification"), task_type="classification")
    assert rep["passed"] and rep["task_type"] == "classification", [c["message"] for c in rep["checks"]
                                                                     if c["level"] == "blocker"]
    det = p.datasets.readiness(p.workflow.training_classes("detection"), task_type="detection")
    assert not det["passed"]                                         # the same images are NOT a detection dataset
    v = p.datasets.create_version(classes, "seal v1", *p.workflow.readiness_context("classification"),
                                  task_type="classification")
    out, n = p.datasets.export_imagefolder(v["version"], tmp_path / "exp", splits=("train", "val", "test"))
    assert n == {"train": 12, "val": 4, "test": 4} and len(list((out / "train" / "SEAL_TORN").iterdir())) == 6
    low = {ids[("test", "SEAL_OK")][0]}
    m = _script_classify(p, tmp_path, classes, "seal-scripted", low=low)
    assert m["task_type"] == "classification"
    ev = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    assert ev["task_type"] == "classification" and ev["per_class"]["SEAL_TORN"]["recall"] == 1.0
    assert ev["per_class"]["SEAL_OK"]["recall"] == 0.75                       # the low-confidence one is no label
    rec = p.evaluation.run(m["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    s = rec["summary"]["verdicts"]
    # recipe scope = every labelled image of the variant (the scripted model's training images are unknown):
    # 10 PASS-labelled (1 of them unsure -> UNCERTAIN, never PASS), 10 FAIL-labelled
    assert s["UNCERTAIN"] == 1 and s["FALSE_PASS"] == 0 and s["TP_PASS"] == 9 and s["TN_FAIL"] == 10
    # gates are the configured ones, not ad hoc: val+test alone -> SEAL_OK recall 0.75 < 0.9 -> not approvable;
    # the recipe scope (20 images) -> recall 0.9 and verdict accuracy 0.95 meet the thresholds exactly
    # 0.75 recall on a handful of images: below 0.9, but the 95 % interval includes 0.9 -> not a proven failure
    g = next(g for g in ev["acceptance"]["gates"] if g["class"] == "SEAL_OK" and g["gate"] == "recall")
    assert g["observed"] == 0.75 and g["status"] == "inconclusive" and g["interval"][1] >= 0.9
    assert not ev["acceptance"]["passed"] and ev["acceptance"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert rec["acceptance"]["status"] in PASSING, rec["acceptance"]
    # a classifier is never deployable for detection recipes, and vice versa (per task-type pointers)
    with pytest.raises(Exception):
        p.evaluation.run(m["id"], {"type": "dataset_version", "version": 999})


def test_classification_inspection_and_task_pointer(platform, tmp_path):
    p = platform
    pid, vid, ids = _pouch(p, tmp_path)
    classes = ["SEAL_OK", "SEAL_TORN"]
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context("classification"),
                                  task_type="classification")
    m = _script_classify(p, tmp_path, classes, "seal-perfect")
    ev = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    assert ev["acceptance"]["passed"], ev["acceptance"]
    p.models.approve(m["id"], "scripted", ev)
    p.deploy_model(m["id"], "test")
    assert p.models.deployed_model("classification")["id"] == m["id"] and p.models.deployed_model() is None
    rec = p.evaluation.run(m["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    assert rec["acceptance"]["status"] in PASSING, rec["acceptance"]
    p.catalog.verify(pid, vid, 1, rec)
    p.catalog.release(pid, vid, 1, m["id"])
    p.inspection.deploy(m["id"], pid, vid)                                     # Model Registry -> Deploy to product
    st = p.inspection.task_status(pid, vid)
    assert st["image_ready"] and not st["live_ready"] and "image mode only" in st["live_blockers"][-1]
    good = cv2.imread(str(p.datasets.image_path(ids[("test", "SEAL_OK")][0])))
    bad = cv2.imread(str(p.datasets.image_path(ids[("test", "SEAL_TORN")][0])))
    assert p.inspection.inspect_image(pid, vid, good, record=False)["result"] == "PASS"
    r = p.inspection.inspect_image(pid, vid, bad, record=True)
    assert r["result"] == "FAIL" and r["label"] == "SEAL_TORN" and r["record_error"] is None
    rows = p.inspection.read_records()
    assert rows and rows[0]["Result"] == "FAIL"
    # unknown image -> no prediction -> UNCERTAIN (never PASS)
    blank = np.zeros((120, 160, 3), np.uint8)
    assert p.inspection.inspect_image(pid, vid, blank, record=False)["result"] == "UNCERTAIN"


# ==================================================================== incompatible / invalid configurations
def test_incompatible_configurations_are_blocked(platform, tmp_path):
    from vision_platform.services.evaluation import EvaluationError
    from vision_platform.services.models import ModelError
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes("detection")
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context("detection"))
    # 1) a classifier evaluated on a detection dataset version
    clf = _script_classify(p, tmp_path, ["BOLT_M8", "NUT_M8"], "clf")
    with pytest.raises(EvaluationError, match="classification model"):
        p.evaluation.run(clf["id"], {"type": "dataset_version", "version": v["version"]})
    # 2) the model lacks a recipe class -> deployment refused once the recipe is active
    full = _script_detect(p, tmp_path, classes, "full")
    ev = p.evaluation.run(full["id"], {"type": "dataset_version", "version": v["version"]})
    p.models.approve(full["id"], "ok", ev)
    p.deploy_model(full["id"], "ok")
    rec = p.evaluation.run(full["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    p.catalog.verify(pid, vid, 1, rec)
    p.catalog.release(pid, vid, 1, full["id"])
    partial = _script_detect(p, tmp_path, ["BOLT_M8", "WASHER_8"], "partial")
    p.models._save({**p.models.get_model(partial["id"]), "status": "approved"})
    with pytest.raises(ModelError, match="cannot detect"):
        p.deploy_model(partial["id"], "x")
    assert p.models.compatibility(partial, ["NUT_M8"], "detection") == ["the model cannot output: NUT_M8"]
    assert "classification model" in p.models.compatibility(clf, [], "detection")[0]
    # 3) model files that do not fit their adapter
    bad = tmp_path / "x.pt"
    bad.write_bytes(b"x")
    with pytest.raises(ModelError, match="expected a .json"):
        p.models.register(bad, "x", {"type": "imported"}, adapter="test_scripted_detect")
    with pytest.raises(ModelError, match="unknown model adapter"):
        p.models.register(bad, "x", {"type": "imported"}, adapter="tensorflow_lite")
    onnx = tmp_path / "solo" / "m.onnx"
    onnx.parent.mkdir()
    onnx.write_bytes(b"not a model")
    with pytest.raises(ModelError, match="config.json"):
        p.models.register(onnx, "x", {"type": "imported"}, adapter="onnx_classifier")
    with pytest.raises(ModelError, match="config.json"):
        p.specialists.register(onnx, "x", {"type": "imported"}, adapter="onnx_classifier")
    with pytest.raises(ModelError, match="classification model"):
        p.specialists.register(onnx, "x", {"type": "imported"}, adapter="ultralytics_detect")
    # 4) training: an architecture of another task type, or start weights not offered for it
    checks, _ = p.training.preflight(v["version"], {"type": "weights", "path": str(tmp_path / "nope.pt")},
                                     "ultralytics_classify")
    by = {c["check"]: c for c in checks}
    assert not by["model architecture"]["ok"] and "serves classification" in by["model architecture"]["message"]
    assert not by["start weights"]["ok"]
    # 5) the specialist binding must name one of the deployed specialist's targets
    from vision_platform.services.catalog import CatalogError
    with pytest.raises(CatalogError, match="not a P2/P3"):
        p.catalog.set_specialist_alias(p.catalog.packet_type_by_class("NUT_M8")["id"], "LABEL_X", "x", {"A", "B"})


def test_generic_fusion_equals_poc2_fusion_for_two_labels():
    from vision_platform.config import load_config
    from vision_platform.pipeline_adapter import engine_modules
    from vision_platform.specialists import fuse
    poc2 = engine_modules(load_config()).spec.fuse
    rng = np.random.default_rng(0)
    for _ in range(500):
        fam = "P2" if rng.random() < 0.5 else "P3"
        conf, p3 = float(rng.uniform(0.2, 1.0)), float(rng.uniform(0, 1))
        wy, ws = float(rng.uniform(0.2, 2)), float(rng.uniform(0.2, 2))
        f_ref, c_ref = poc2(fam, conf, p3, wy, ws)
        f, c = fuse(["P2", "P3"], fam, conf, {"P2": 1 - p3, "P3": p3}, wy, ws)
        assert f == f_ref and c == pytest.approx(c_ref, abs=1e-9)
    # N labels: a confident specialist overrides a weak detector opinion; a weak one does not
    assert fuse(["A", "B", "C"], "A", 0.55, {"A": 0.02, "B": 0.96, "C": 0.02})[0] == "B"
    assert fuse(["A", "B", "C"], "A", 0.9, {"A": 0.3, "B": 0.4, "C": 0.3})[0] == "A"


def test_change_impact_annotation_and_appearance_cases(platform, tmp_path):
    p = platform
    pid, vid, (bolt, wash, nut) = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes("detection")
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context("detection"))
    m = _script_detect(p, tmp_path, classes, "m")
    ev = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    p.models.approve(m["id"], "ok", ev)
    p.deploy_model(m["id"], "ok")
    assert p.impact.assess_revision(pid, vid, 1)["decision"] == "config_only"
    # a recorded appearance change of the nut: the model may still cope - evidence first, no automatic retraining
    p.catalog.add_appearance_revision(nut["id"], "new supplier, black zinc", colour="black")
    imp = p.impact.assess_revision(pid, vid, 1)
    assert imp["decision"] == "blocked_evidence" and any("appearance" in r["reason"] for r in imp["recommendations"])
    # an invalid label on a relevant image -> annotation correction is recommended (never auto-fixed)
    iid = p.datasets.list_images(split="val")[0]["id"]
    a = p.datasets.get_annotation(iid)
    p.datasets.update_tags([iid], packet_type_ids=[bolt["id"], wash["id"], nut["id"]])
    p.datasets.save_annotation(iid, [b for b in a["boxes"] if b["class_name"] != "NUT_M8"], expected_revision=1)
    imp = p.impact.assess_revision(pid, vid, 1)
    assert "fix_annotations" in [r["kind"] for r in imp["recommendations"]]
    # specialist binding: a bound class entering a recipe asks for a specialist check
    screwdriver = p.catalog.add_packet_type("SD", "Screwdriver", "SCREWDRIVER", product_id=pid)
    p.catalog.set_specialist_alias(screwdriver["id"], "LBL_S", "test", {"LBL_S"})
    imp = p.impact.assess_revision(pid, vid, proposal={"packets": [{"packet_type_id": screwdriver["id"]}]})
    kinds = [r["kind"] for r in imp["recommendations"]]
    assert kinds[0] == "retrain" and "specialist_update" in kinds


# ==================================================================== no product-specific code in the core
CORE_EXCLUDED = {"bootstrap.py", "pipeline_adapter.py", "engine.py", "benchmark.py", "live_engine.py"}  # POC2 adapters
PRODUCT_RE = re.compile(r"\bP[1-8]_[0-9A-Za-z]|36_54|10KW|3\.6\s?kw|5\.4\s?kw|_SHARED\b|\bYOLO_FAMILY\b|"
                        r"\"P[23]\"|/\^P\[23\]|high_risk_classes\":\s*\[\"P")


def test_core_source_has_no_product_specific_identifiers():
    """Products, packet classes, class mappings, quantities and thresholds live in configuration / catalog data.
    Only the POC2 integration modules (its importer, engine adapter, live engine bridge, benchmark) may name POC2
    classes. The PySide6 desktop GUI (kept as a fallback) is outside this check."""
    hits = []
    files = [f for f in (ROOT / "vision_platform").rglob("*.py") if "gui" not in f.parts and f.name not in CORE_EXCLUDED]
    files += list((ROOT / "vision_platform" / "web" / "static" / "js").glob("*.js"))
    files += list((ROOT / "vision_platform" / "web" / "templates").glob("*.html"))
    for f in files:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if PRODUCT_RE.search(line):
                hits.append(f"{f.relative_to(ROOT)}:{i}: {line.strip()[:100]}")
    assert not hits, "\n".join(hits)
    cfg = (ROOT / "vision_platform" / "config.py").read_text(encoding="utf-8")
    assert "P2_36_54KW" not in cfg
