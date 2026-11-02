"""Readiness gates: TRAINING ELIGIBILITY (train with the data you have) is separate from PRODUCTION APPROVAL (held-out
evidence + acceptance gates). Synthetic products / scripted models (SIMULATED - no accuracy claim).

Run:  python -m pytest tests/test_readiness_gates.py -q
"""
import json

import pytest

from test_generic_platform import _gearbox, _key, _pouch, _script_detect  # noqa: F401  (adapters)
from test_services import write_images


def _set(p, pid, vid=None, task="detection", **kw):
    return p.catalog.save_requirement_set({"product_id": pid, "variant_id": vid, "task_type": task, **kw},
                                          "test configuration", p.requirements.validate_set)


def _chk(rep, name, level=None):
    xs = [c for c in rep["checks"] if c["check"] == name and (level is None or c["level"] == level)]
    return xs[0] if xs else None


# 1 + 2: a valid dataset far below the recommended 490/105/105 and the 140/30/30 targets trains
def test_valid_small_dataset_is_trainable_and_targets_only_warn(platform, tmp_path):
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    _set(p, pid, minimum={"train": 140, "val": 30, "test": 30}, recommended={"train": 490, "val": 105, "test": 105},
         sessions={"min_train": 5, "min_eval": 4})
    classes = p.workflow.training_classes()
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    assert rep["passed"] and rep["training_status"]["status"] == "READY_WITH_WARNINGS"
    assert rep["training_status"]["blockers"] == []
    for name in ("class coverage", "recommended targets", "capture sessions"):
        assert _chk(rep, name)["level"] == "warning", name                     # visible, never a blocker
    assert not [c for c in rep["checks"] if c["level"] == "blocker"]
    rows = {r["class"]: r for r in rep["class_table"]}
    b = rows["BOLT_M8"]
    # actual per-split instances, unique images and capture sessions
    assert (b["train"], b["val"], b["test"]) == (12, 4, 7)
    assert b["images_split"] == {"train": 6, "val": 2, "test": 3}
    assert b["sessions_split"] == {"train": 2, "val": 1, "test": 1} and b["leaked_session_count"] == 0
    assert b["need_train"] == 140 and b["recommended"]["train"] == 490 and b["mandatory"] == {}
    assert b["status"] == "WARNING" and b["blocked_by"] == []
    v = p.datasets.create_version(classes, "small but valid", *p.workflow.readiness_context())
    assert v["trainable"]
    base = p.training.base_options("ultralytics_detect")[-1][1]
    checks, _ = p.training.preflight(v["version"], base, "ultralytics_detect")
    assert next(c for c in checks if c["check"] == "dataset readiness")["level"] == "ok"
    size = [c for c in checks if c["check"] == "dataset size"]
    assert size and all(c["level"] == "warning" for c in size) and "TARGET" in size[0]["message"]
    # nothing was fabricated or reshuffled
    assert sum(1 for _ in p.datasets.list_images()) == 11
    assert {m["split"] for m in p.datasets.list_images() if m["group"] == "sess-v"} == {"val"}


# 3: configuration errors and invalid annotations are still caught
def test_invalid_annotations_mapping_and_config_still_block(platform, tmp_path):
    from vision_platform.services.catalog import CatalogError
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes()
    # weaker acceptance / unknown fields in a requirement set are refused
    with pytest.raises(CatalogError):
        _set(p, pid, acceptance={"min_precision": 0.1})
    with pytest.raises(CatalogError):
        _set(p, pid, minimum={"train": -3})
    with pytest.raises(CatalogError):
        _set(p, pid, made_up_field=1)
    # class mapping defect
    p.catalog.add_class("bolt-m8", "packet", "other spelling")
    from test_services import write_imported
    write_imported(p, tmp_path, 2, lambda i: [("bolt-m8", 5, 5, 30, 40)],
                   {"product_id": pid, "variant_id": vid, "group": "imp"}, "train")
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    assert _chk(rep, "class mapping")["level"] == "blocker" and rep["training_status"]["status"] == "BLOCKED"
    assert any(b.startswith("class mapping:") for b in rep["training_status"]["blockers"])
    # structurally invalid box
    some = p.datasets.list_images(split="train")[0]["id"]
    f = p.datasets.root / "annotations" / f"{some}.json"
    a = json.loads(f.read_text(encoding="utf-8"))
    a["boxes"][0]["x2"] = 99999
    f.write_text(json.dumps(a), encoding="utf-8")
    p.datasets.reload()
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    assert _chk(rep, "label validity")["level"] == "blocker" and some in _chk(rep, "label validity")["images"]
    assert not p.datasets.create_version(classes, "", *p.workflow.readiness_context())["trainable"]


def test_no_validation_split_blocks_with_reason_and_empty_test_only_warns(platform, tmp_path):
    p = platform
    cat = p.catalog
    prod = cat.add_product("Solo")
    a = cat.add_packet_type("A", "a", "PK_A", product_id=prod["id"])
    cat.set_variant_classes(prod["id"], prod["variants"][0]["id"], ["PK_A"], "test")
    tags = {"product_id": prod["id"], "variant_id": prod["variants"][0]["id"], "packet_type_ids": [a["id"]]}
    write_images(p, tmp_path, 4, lambda i: [("PK_A", 10, 10, 60, 60)], {**tags, "group": "t"}, "train")
    rep = p.datasets.readiness(["PK_A"])
    sp = _chk(rep, "splits")
    assert sp["level"] == "blocker" and "fake the evaluation" in sp["message"] and not rep["passed"]
    write_images(p, tmp_path, 2, lambda i: [("PK_A", 10, 10, 60, 60)], {**tags, "group": "v"}, "val")
    rep = p.datasets.readiness(["PK_A"])
    assert _chk(rep, "splits") is None and _chk(rep, "test split")["level"] == "warning"
    assert _chk(rep, "test split")["scope"] == "evaluation" and rep["passed"]
    # a class list where NO class has a training instance has nothing to learn
    cat.add_packet_type("Z", "z", "PK_Z", product_id=prod["id"])
    rep = p.datasets.readiness(["PK_Z"])
    assert _chk(rep, "training data")["level"] == "blocker" and not rep["passed"]


# 4: a class without training examples is explained, blocking only when configured
def test_missing_training_examples_reported_honestly(platform, tmp_path):
    p = platform
    pid, vid, (bolt, wash, nut) = _gearbox(p, tmp_path)
    for m in p.datasets.list_images(split="train"):                       # remove NUT boxes from train only
        ann = p.datasets.get_annotation(m["id"])
        p.datasets.save_annotation(m["id"], [b for b in ann["boxes"] if b["class_name"] != "NUT_M8"],
                                   expected_revision=ann["revision"])
    classes = p.workflow.training_classes()
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    mc = _chk(rep, "missing class")
    assert mc["level"] == "warning" and "NUT_M8 (val 2, test 2)" in mc["message"] and "CANNOT learn" in mc["message"]
    assert rep["passed"]
    nut_row = next(r for r in rep["class_table"] if r["class"] == "NUT_M8")
    assert nut_row["train"] == 0 and nut_row["status"] == "WARNING"
    p.cfg["readiness"]["block_class_without_train_data"] = True
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    assert _chk(rep, "missing class")["level"] == "blocker" and not rep["passed"]
    assert next(r for r in rep["class_table"] if r["class"] == "NUT_M8")["blocked_by"] == [
        "no training instance (configured to block)"]
    p.cfg["readiness"]["block_class_without_train_data"] = False


# 5: leakage is detected (recording groups across splits, near-duplicates) and reduces the approval evidence
def test_leakage_detected_and_excluded_from_evidence(platform, tmp_path):
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes()
    before = {r["class"]: r["heldout_independent"] for r in p.datasets.readiness(
        classes, *p.workflow.readiness_context())["class_table"]}
    # put one val image into a TRAINING session -> the session spans train and val
    val = p.datasets.list_images(split="val")
    p.datasets.update_tags([val[0]["id"]], group="sess-a")
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    si = _chk(rep, "split integrity")
    assert si["level"] == "warning" and si["scope"] == "evaluation" and "LEAKAGE" in si["message"]
    assert val[0]["id"] in si["images"]
    rows = {r["class"]: r for r in rep["class_table"]}
    assert rows["BOLT_M8"]["leaked_session_count"] == 1 and "sess-a" in rows["BOLT_M8"]["leaked_sessions"][0]
    assert rows["BOLT_M8"]["heldout_independent"] == before["BOLT_M8"] - 2        # its 2 bolts are not evidence
    assert rep["passed"]                                                       # training itself is unaffected
    p.cfg["readiness"]["block_split_leakage"] = True                           # configurable to block
    assert not p.datasets.readiness(classes, *p.workflow.readiness_context())["passed"]
    p.cfg["readiness"]["block_split_leakage"] = False


# 6: insufficient held-out evidence prevents approval even when training was allowed and the model is perfect
def test_insufficient_evidence_prevents_approval(platform, tmp_path):
    from vision_platform.services.models import ModelError
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    _set(p, pid, acceptance={"min_eval_instances": 50})                        # stricter: allowed
    classes = p.workflow.training_classes()
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    assert rep["passed"] and rep["production_status"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert {x["class"] for x in rep["production_status"]["classes_insufficient"]} == set(classes)
    assert "weak evidence" in rep["production_status"]["message"]
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context())
    assert v["trainable"]
    m = _script_detect(p, tmp_path, classes, "perfect")                         # predicts the ground truth
    ev = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    assert not ev["acceptance"]["passed"]                       # the detailed (diagnostic) gates still say so
    assert all("insufficient evidence" in f for f in ev["acceptance"]["failures"]), ev["acceptance"]["failures"]
    # simple evaluation: few held-out instances are not an approval gate - the metrics themselves are in range
    assert ev["simple"]["status"] == "PASS"
    with pytest.raises(ModelError):
        p.deploy_model(m["id"], "x")                             # not approved yet -> cannot be selected
    p.models.approve(m["id"], "trained fine", ev)
    assert p.models.get_model(m["id"])["status"] == "approved" and p.models.deployed_ids().get("detection") is None


# 7: requirements are dynamic per product / variant / task type
def test_readiness_is_dynamic_per_product_variant_and_task(platform, tmp_path):
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    ppid, pvid, _ = _pouch(p, tmp_path)
    det, cls = p.workflow.training_classes("detection"), p.workflow.training_classes("classification")
    # gearbox: mandatory minimum on ONE variant; pouch (classification): targets only
    _set(p, pid, vid, minimum={"train": 10}, minimum_mandatory=True)
    _set(p, ppid, pvid, task="classification", minimum={"train": 100, "val": 50})
    rd = p.datasets.readiness(det, *p.workflow.readiness_context("detection"), scope=(pid, vid))
    rows = {r["class"]: r for r in rd["class_table"]}
    assert rows["NUT_M8"]["mandatory"]["min_train_instances"] == 10 and rows["NUT_M8"]["status"] == "BLOCKED"
    assert rows["BOLT_M8"]["status"] != "BLOCKED"                              # 12 >= 10
    assert rows["NUT_M8"]["profile"] == "high" and rows["BOLT_M8"]["profile"] == "standard"
    assert not rd["passed"] and any("NUT_M8 train 6/10" in b for b in rd["training_status"]["blockers"])
    rc = p.datasets.readiness(cls, *p.workflow.readiness_context("classification"), task_type="classification",
                              scope=(ppid, pvid))
    assert rc["task_type"] == "classification" and rc["passed"]
    crow = {r["class"]: r for r in rc["class_table"]}
    assert crow["SEAL_OK"]["need_train"] == 100 and crow["SEAL_OK"]["train"] == 6 and crow["SEAL_OK"]["status"] == "WARNING"
    assert _chk(rc, "class coverage")["level"] == "warning"
    # unticking "mandatory" turns the gearbox blocker into guidance
    _set(p, pid, vid, minimum={"train": 10})
    assert p.datasets.readiness(det, *p.workflow.readiness_context("detection"), scope=(pid, vid))["passed"]
    # a global switch makes profile minimums mandatory again (explicit configuration, not a default)
    p.cfg["readiness"]["enforce_minimums"] = True
    q = p.requirements.for_class("NUT_M8", "detection")
    prof = p.requirements._profile(q["profile"])["readiness"]
    assert q["mandatory"]["min_train_instances"] == prof["min_train_instances"]          # profile values block
    assert q["readiness"]["min_train_instances"] == 10                                  # the set's 10 stays a target
    p.cfg["readiness"]["enforce_minimums"] = False
