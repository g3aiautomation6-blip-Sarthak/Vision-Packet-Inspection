"""Dynamic requirements, readiness repair, training preflight, failure diagnosis and guided retraining (fast).

SIMULATED: products, classes and models are synthetic (random-noise images, scripted models registered through the
public adapter extension point in tests/test_generic_platform.py). They prove the platform logic for several
product configurations; they do not establish real detection accuracy.

Run:  python -m pytest tests/test_dynamic_workflow.py -q
"""
import json

import cv2
import pytest

from test_generic_platform import _gearbox, _key, _pouch, _script_classify, _script_detect  # noqa: F401  (adapters)
from test_services import write_images


def _set(p, pid, vid=None, task="detection", **kw):
    return p.catalog.save_requirement_set({"product_id": pid, "variant_id": vid, "task_type": task, **kw},
                                          "test configuration", p.requirements.validate_set)


# ==================================================================== 1. requirement sets
def test_requirement_sets_are_per_product_and_never_weaken_gates(platform, tmp_path):
    from vision_platform.services.catalog import CatalogError
    p = platform
    gpid, gvid, (bolt, wash, nut) = _gearbox(p, tmp_path)
    s = _set(p, gpid, minimum={"train": 5, "val": 2, "test": 1}, recommended={"train": 8, "val": 3, "test": 3},
             note="experiment minimum")
    assert set(p.requirements.set_classes(s)) == {"BOLT_M8", "WASHER_8", "NUT_M8"}
    r = p.requirements.for_class("BOLT_M8", "detection")
    assert r["readiness"]["min_train_instances"] == 5 and r["readiness"]["min_val_instances"] == 2
    assert r["recommended"] == {"train": 8, "val": 3, "test": 3} and r["sources"][0]["id"] == s["id"]
    # a class of another product is untouched
    cat = p.catalog
    prod2 = cat.add_product("Other kit")
    other = cat.add_packet_type("Q", "Other", "OTHER_CLS", product_id=prod2["id"])
    cat.create_revision(prod2["id"], prod2["variants"][0]["id"], [{"packet_type_id": other["id"]}])
    assert p.requirements.for_class("OTHER_CLS")["readiness"]["min_train_instances"] == 3      # conftest baseline
    bad = [dict(acceptance={"min_precision": 0.5}),                    # weaker than governed 0.9
           dict(acceptance={"max_false_pass": 3}),
           dict(evidence={"required_scenarios": ["pass"]}),           # drops missing / duplicate
           dict(evidence={"min_heldout_instances": 0}),
           dict(minimum={"train": 10}, recommended={"train": 5}),     # recommended below minimum
           dict(minimum={"train": -1}), dict(minimum={"bogus": 3}), dict(color="red")]
    for b in bad:
        with pytest.raises(CatalogError):
            _set(p, gpid, **b)
    with pytest.raises(CatalogError, match="reason"):
        p.catalog.save_requirement_set({"product_id": gpid, "task_type": "detection"}, "", p.requirements.validate_set)
    stricter = _set(p, gpid, minimum={"train": 5, "val": 2, "test": 1}, acceptance={"min_precision": 0.95})
    assert stricter["id"] == s["id"] and len(stricter["history"]) == 2                     # replaced, history kept
    assert p.requirements.for_class("NUT_M8")["acceptance"]["min_precision"] == 0.95


def rows_status(rep):
    return {r["status"] for r in rep["class_table"]}


def test_readiness_counts_targets_and_mandatory_recommendation(platform, tmp_path):
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes()
    _set(p, pid, minimum={"train": 6, "val": 2, "test": 1}, recommended={"train": 50, "val": 10, "test": 10})
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    rows = {r["class"]: r for r in rep["class_table"]}
    assert rows["BOLT_M8"]["train"] == 12 and rows["NUT_M8"]["train"] == 6                # actual counted instances
    assert rows["NUT_M8"]["need_train"] == 6 and rows["NUT_M8"]["recommended"]["train"] == 50
    assert rows["NUT_M8"]["short_of_recommended"]["train"] == 44 and rows["NUT_M8"]["status"] == "WARNING"
    rc = next(c for c in rep["checks"] if c["check"] == "recommended targets")
    assert rc["level"] == "warning" and rep["passed"]                                      # guidance only
    assert all(c.get("link") for c in rep["checks"] if c["level"] != "ok")                # every problem has a link
    _set(p, pid, minimum={"train": 6, "val": 2, "test": 1}, recommended={"train": 50, "val": 10, "test": 10},
         recommended_mandatory=True)
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    assert not rep["passed"] and next(c for c in rep["checks"] if c["check"] == "recommended targets")["level"] == "blocker"
    # 140/30/30 minimum + 490/105/105 recommended are TARGETS: reported with actual counts, training allowed
    _set(p, pid, minimum={"train": 140, "val": 30, "test": 30}, recommended={"train": 490, "val": 105, "test": 105})
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    cov = [c for c in rep["checks"] if c["check"] == "class coverage"]
    assert len(cov) == 1 and cov[0]["level"] == "warning"
    assert "BOLT_M8 train 12/140, val 4/30, test 7/30" in cov[0]["message"]                 # one check, all classes
    assert {d["class"] for d in cov[0]["details"]} == {"BOLT_M8", "WASHER_8", "NUT_M8"} and cov[0]["count"] == 3
    assert rep["passed"] and rep["training_status"]["status"] == "READY_WITH_WARNINGS"
    assert rows_status(rep) == {"WARNING"}
    assert "never guarantee" in rep["note"]
    # the same minimum marked MANDATORY blocks, with the exact reason
    _set(p, pid, minimum={"train": 140, "val": 30, "test": 30}, minimum_mandatory=True)
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    cov = [c for c in rep["checks"] if c["check"] == "class coverage"]
    assert [c["level"] for c in cov] == ["blocker"] and "MANDATORY" in cov[0]["message"]
    assert not rep["passed"] and rep["training_status"]["status"] == "BLOCKED"
    assert any("BOLT_M8 train 12/140" in b for b in rep["training_status"]["blockers"])
    assert rows_status(rep) == {"BLOCKED"}


# ==================================================================== 2. class mapping repair
def test_class_mapping_defect_detected_and_repaired_with_history(platform, tmp_path):
    p = platform
    pid, vid, (bolt, wash, nut) = _gearbox(p, tmp_path)
    p.catalog.add_class("bolt-m8", "packet", "imported under another spelling")
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [], "group": "import-x"}
    from test_services import write_imported
    ids = write_imported(p, tmp_path, 3, lambda i: [("bolt-m8", 5, 5, 30, 40)], tags, "train")
    classes = p.workflow.training_classes()
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    cm = next(c for c in rep["checks"] if c["check"] == "class mapping")
    assert cm["level"] == "blocker" and cm["details"][0]["suggested"] == "BOLT_M8" and set(cm["images"]) == set(ids)
    plan = p.datasets.plan_class_remap("bolt-m8", "BOLT_M8")
    assert plan["n_boxes"] == 3 and all(p.datasets.get_annotation(i)["revision"] == 1 for i in ids)   # preview only
    res = p.datasets.apply_class_remap(plan["id"])
    assert res["images"] == 3
    for i in ids:
        a = p.datasets.get_annotation(i)
        assert a["revision"] == 2 and a["boxes"][0]["class_name"] == "BOLT_M8"
        assert p.datasets.annotation_history(i)[0]["boxes"][0]["class_name"] == "bolt-m8"   # history kept
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())                # recalculated
    assert next(c for c in rep["checks"] if c["check"] == "class mapping")["level"] == "ok"
    with pytest.raises(Exception, match="expired"):
        p.datasets.apply_class_remap(plan["id"])


# ==================================================================== 3. preflight
def test_preflight_separates_blockers_warnings_and_suggests(platform, tmp_path, monkeypatch):
    p = platform
    # this test is about the dataset / export checks: the machine's momentary free RAM (e.g. while another training
    # runs) must not decide it - the RAM gate itself is tested in test_resources_operator.py
    from vision_platform.services import resources
    monkeypatch.setattr(resources, "snapshot", lambda: {"ram_available_gb": 32.0, "ram_total_gb": 64.0, "cpu_percent": 5.0,
                                                        "cores": 8, "measured": True})
    pid, vid, _ = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes()
    _set(p, pid, minimum={"train": 3, "val": 1, "test": 1}, recommended={"train": 400, "val": 90, "test": 90})
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context())
    assert v["trainable"]
    base = p.training.base_options("ultralytics_detect")[-1][1]
    checks, _ = p.training.preflight(v["version"], base, "ultralytics_detect")
    by = {}
    for c in checks:
        by.setdefault(c["check"], []).append(c)
    assert by["class mapping / export"][0]["level"] == "ok", by["class mapping / export"]
    assert by["split validity"][0]["level"] == "ok"
    assert by["dataset size"][0]["level"] == "warning" and "RECOMMENDED" in by["dataset size"][0]["message"]
    assert by["capture diversity"][0]["level"] == "warning"
    assert not [c for c in checks if c["level"] == "blocker" and c["check"] not in ("live inspection", "other jobs")]
    sug = p.training.suggest_params(v["version"], "ultralytics_detect")
    assert sug["params"]["epochs"] >= 1 and "guarantee" in sug["disclaimer"]
    # a version whose class list drops an annotated class -> export round trip finds it -> BLOCKER
    v2 = p.datasets.create_version(["BOLT_M8", "WASHER_8"], "", *p.workflow.readiness_context())
    checks, _ = p.training.preflight(v2["version"], base, "ultralytics_detect")
    ex = next(c for c in checks if c["check"] == "class mapping / export")
    assert ex["level"] == "blocker" and "dropped" in ex["message"]
    # classification: image-folder round trip
    ppid, pvid, _ = _pouch(p, tmp_path)
    vc = p.datasets.create_version(["SEAL_OK", "SEAL_TORN"], "", *p.workflow.readiness_context("classification"),
                                   task_type="classification", scope=(ppid, pvid))
    tb = p.training.base_options("ultralytics_classify")[-1][1]
    checks, _ = p.training.preflight(vc["version"], tb, "ultralytics_classify")
    assert next(c for c in checks if c["check"] == "class mapping / export")["level"] == "ok"
    assert p.training.suggest_params(vc["version"])["task_type"] == "classification"


# ==================================================================== 4. diagnosis
def _scripted(p, tmp_path, classes, name, mutate):
    """Scripted detector whose prediction per ground-truth box is mutate(box) -> list of predictions."""
    by = {}
    for m in p.datasets.list_images():
        img = cv2.imread(str(p.datasets.image_path(m["id"])))
        a = p.datasets.get_annotation(m["id"])
        out = []
        for b in (a or {}).get("boxes", []):
            out += mutate(b, m)
        by[_key(img)] = out
    f = tmp_path / f"{name}.json"
    f.write_text(json.dumps({"classes": classes, "by_image": by}), encoding="utf-8")
    return p.models.register(f, name, {"type": "trained", "dataset_version": 1}, adapter="test_scripted_detect")


def _box(b, cls=None, conf=0.9, dx=0):
    return {"class_name": cls or b["class_name"], "conf": conf, "box": [b["x1"] + dx, b["y1"], b["x2"] + dx, b["y2"]]}


def test_diagnosis_distinguishes_causes(platform, tmp_path):
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes()
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context())
    cases = {
        # washer always called "nut" with HIGH confidence -> suspicious labels / mapping (annotation)
        "confident-confusion": (lambda b, m: [_box(b, "NUT_M8", 0.95) if b["class_name"] == "WASHER_8" else _box(b)],
                                "WASHER_8", "annotation"),
        # washer called "nut" at moderate confidence -> look-alike (model)
        "lookalike": (lambda b, m: [_box(b, "NUT_M8", 0.6) if b["class_name"] == "WASHER_8" else _box(b)],
                      "WASHER_8", "model"),
        # nut seen at 0.3 (< operating conf 0.4) -> threshold / configuration, NOT "more data" first
        "low-confidence": (lambda b, m: [_box(b, conf=0.3) if b["class_name"] == "NUT_M8" else _box(b)],
                           "NUT_M8", "configuration"),
        # bolt boxes shifted -> localisation (box annotation consistency)
        "shifted": (lambda b, m: [_box(b, dx=12) if b["class_name"] == "BOLT_M8" else _box(b)], "BOLT_M8", "annotation"),
        # nut never detected; trained on only 2 capture sessions -> data
        "blind": (lambda b, m: [] if b["class_name"] == "NUT_M8" else [_box(b)], "NUT_M8", "data"),
    }
    for name, (mut, cls, cat) in cases.items():
        m = _scripted(p, tmp_path, classes, name, mut)
        ev = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
        if name == "shifted":
            # every BOLT box mis-placed: precision 0 % = recall 0 % -> BALANCED; precision_recall_balance_v1 passes it
            # (it measures balance, not accuracy) - the values stay visible, the diagnosis is not triggered
            b = next(x for x in ev["acceptance"]["detection_acceptance"]["classes"] if x["class"] == "BOLT_M8")
            assert (b["precision"], b["recall"], b["status"]) == (0.0, 0.0, "pass")
            assert ev["error_breakdown"]["BOLT_M8"]["localisation"] > 0
            continue
        assert not ev["acceptance"]["passed"], name
        d = p.diagnosis.diagnose(ev["id"])
        mine = [f for f in d["findings"] if cls in f["classes"]]
        assert mine and mine[0]["category"] == cat, (name, [(f["title"], f["category"]) for f in d["findings"]])
        assert mine[0]["evidence"] and mine[0]["recommendations"]
        assert [s["step"] for s in d["next_actions"]][-1] == 7 and "never changes" in d["note"]
        if name == "low-confidence":
            assert any("separately evaluated experiment" in r for r in mine[0]["recommendations"])
            assert ev["error_breakdown"]["NUT_M8"]["below_threshold"] > 0
        if name == "shifted":
            assert ev["error_breakdown"]["BOLT_M8"]["localisation"] > 0
    # missing evidence is reported as EVIDENCE, not as a model defect
    rec = p.evaluation.run(m["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    _set(p, pid, evidence={"min_heldout_instances": 50})
    rec = p.evaluation.run(m["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    d = p.diagnosis.diagnose(rec["id"])
    # the "blind" model demonstrably misses NUT_M8 -> FAIL; the missing evidence is still reported as EVIDENCE
    assert rec["acceptance"]["status"] == "FAIL" and rec["acceptance"]["missing_evidence"]
    assert any(f["category"] == "evidence" for f in d["findings"])
    assert rec["versions"]["recipe"]["revision"] == 1 and rec["versions"]["requirement_sets"]
    assert rec["per_scenario"] and list(rec["per_variant"].values())[0]["images"] == rec["summary"]["images"]


# ==================================================================== 5. guided retraining: compare + lineage
def test_candidates_compared_on_same_scope_with_lineage(platform, tmp_path):
    p = platform
    pid, vid, _ = _gearbox(p, tmp_path)
    classes = p.workflow.training_classes()
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context())
    good = _script_detect(p, tmp_path, classes, "baseline")
    e0 = p.evaluation.run(good["id"], {"type": "dataset_version", "version": v["version"]})
    p.models.approve(good["id"], "baseline", e0)
    p.deploy_model(good["id"], "baseline")
    a = _scripted(p, tmp_path, classes, "cand-a", lambda b, m: [] if b["class_name"] == "NUT_M8" else [_box(b)])
    f = tmp_path / "cand-b.json"
    f.write_text((tmp_path / "cand-a.json").read_text(encoding="utf-8"), encoding="utf-8")
    b = p.models.register(f, "cand-b", {"type": "trained", "dataset_version": v["version"],
                                        "base": {"type": "model", "model_id": a["id"]}},
                          adapter="test_scripted_detect", lineage={"base_model_id": a["id"]})
    for m in (a, b):
        p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    cmp_ = p.diagnosis.compare(b["id"], v["version"])
    roles = {r["model_id"]: r["role"] for r in cmp_["rows"]}
    assert roles[b["id"]] == "candidate" and roles[a["id"]] == "previous candidate" and roles[good["id"]] == "deployed baseline"
    assert cmp_["same_held_out_images"] and not cmp_["missing"]
    row_b = next(r for r in cmp_["rows"] if r["model_id"] == b["id"])
    assert row_b["per_class"]["NUT_M8"]["recall"] == 0.0 and row_b["acceptance"] == "FAIL"
    assert [x["id"] for x in p.diagnosis.lineage(b["id"])] == [b["id"], a["id"]]           # lineage preserved
    p.models.approve(b["id"], "try", p.evaluation.get(row_b["evaluation_id"]))              # approval: the user's click
    assert p.models.deployed_model()["id"] == good["id"]                                    # approval replaced nothing
