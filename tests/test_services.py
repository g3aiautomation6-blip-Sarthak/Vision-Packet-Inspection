"""Service-layer tests on a temporary workspace (no ML model: evaluation uses an injected predictor).

Run:  python -m pytest tests -q -m "not slow"
"""
import cv2
import numpy as np
import pytest

from vision_platform.services.catalog import (ACTIVE, APP_PENDING, APP_RETRAIN, APP_VERIFIED, DRAFT, PENDING,
                                              SUPERSEDED, VERIFIED, CatalogError)
from vision_platform.services.datasets import AnnotationConflict, DatasetError
from vision_platform.services.models import ModelError
from vision_platform.services.rules import evaluate_counts, rule_scenarios
from vision_platform.services.training import TrainingError


# ==================================================================== helpers
def make_catalog(p):
    cat = p.catalog
    prod = cat.add_product("Inverter X", code="INVX")
    v = prod["variants"][0]
    a = cat.add_packet_type("P1", "Cable kit", "PK_A", product_id=prod["id"])   # a packet type belongs to one product
    b = cat.add_packet_type("P2", "Screw bag", "PK_B", product_id=prod["id"])
    cat.set_variant_classes(prod["id"], v["id"], ["PK_A", "PK_B"], "test: its classes, before the recipe exists")
    return cat, a, b, prod["id"], v["id"]


def write_images(p, tmp_path, n, boxes_fn, tags, split):
    """n synthetic images; boxes_fn(i) -> list of (class, x1, y1, x2, y2) saved as manual annotations."""
    files = []
    for i in range(n):
        img = np.random.randint(0, 255, (120, 160, 3), np.uint8)          # unique content (import dedups by SHA-1)
        cv2.putText(img, f"{split}{i}", (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        f = tmp_path / f"{split}_{tags.get('product_id')}_{i}_{np.random.randint(1e9)}.png"
        cv2.imwrite(str(f), img)
        files.append(f)
    res = p.datasets.import_images(files, tags, split)
    ids = res["imported"]
    for i, image_id in enumerate(ids):
        bx = [{"class_name": c, "x1": x1, "y1": y1, "x2": x2, "y2": y2} for c, x1, y1, x2, y2 in boxes_fn(i)]
        p.datasets.save_annotation(image_id, bx, negative=not bx, expected_revision=None)
    return ids


def write_imported(p, tmp_path, n, boxes_fn, tags, split):
    """Like write_images, but the boxes are stored the way an IMPORT stores them (labels kept as they are, not
    validated against the variant) - e.g. a YOLO export with another class spelling. Readiness must flag them."""
    ids = write_images(p, tmp_path, n, lambda i: [], tags, split)
    for i, image_id in enumerate(ids):
        bx = [{"class_name": c, "x1": x1, "y1": y1, "x2": x2, "y2": y2} for c, x1, y1, x2, y2 in boxes_fn(i)]
        (p.datasets.root / "annotations" / f"{image_id}.json").unlink()
        p.datasets.reload()
        p.datasets._write_annotation(image_id, bx, "annotated" if bx else "negative", source="yolo_import")
    return ids


class FakeModel:
    """Predicts the ground truth, optionally dropping one class (a model that cannot see it)."""

    def __init__(self, p, drop=None):
        self.p, self.drop = p, drop

    def predict(self, img, conf=None):
        # identify the image by content: find the dataset image with identical pixels
        for m in self.p.datasets.list_images():
            ref = cv2.imread(str(self.p.datasets.image_path(m["id"])))
            if ref is not None and ref.shape == img.shape and np.array_equal(ref, img):
                a = self.p.datasets.get_annotation(m["id"])
                return [{"class_name": b["class_name"], "conf": 0.9, "box": [b["x1"], b["y1"], b["x2"], b["y2"]]}
                        for b in a["boxes"] if b["class_name"] != self.drop]
        return []


class FakeCache:
    def __init__(self, model):
        self.model = model

    def get(self, _):
        return self.model


def register_fake_model(p, tmp_path, classes, name="m"):
    w = tmp_path / f"{name}.pt"
    w.write_bytes(np.random.bytes(64))
    return p.models.register(w, name, {"type": "imported"}, classes=classes)


def box_both(i):
    return [("PK_A", 10, 10, 60, 60), ("PK_B", 80, 20, 150, 100)]


# ==================================================================== rules
def test_rules_quantities_missing_duplicate_unexpected():
    exp = {"A": 2, "B": 1}
    assert evaluate_counts(exp, {"A": 2, "B": 1})["result"] == "PASS"
    r = evaluate_counts(exp, {"A": 1, "B": 2, "C": 1})
    assert r["result"] == "FAIL" and r["missing"] == {"A": 1} and r["duplicates"] == {"B": 1}
    assert r["unexpected"] == {"C": 1} and not any("UNEXPECTED" in x for x in r["reasons"])
    assert evaluate_counts(exp, {"A": 2, "B": 1, "C": 1}, fail_on_unexpected=True)["result"] == "FAIL"
    assert all(c["ok"] for c in rule_scenarios(exp))


# ==================================================================== catalog: products / revisions
def test_new_product_lifecycle_and_no_hardcoded_limits(platform):
    cat, a, b, pid, vid = make_catalog(platform)
    for i in range(5):                                       # any number of products / variants / packet types
        pr = cat.add_product(f"Product {i}")
        cat.add_packet_type(f"X{i}", f"extra {i}", f"EXTRA_{i}", product_id=pr["id"])
    cat.add_variant(pid, "Export")
    assert len(cat.list_products()) == 6 and len(cat.get_product(pid)["variants"]) == 2
    r = cat.create_revision(pid, vid, [{"packet_type_id": a["id"], "expected_qty": 2},
                                       {"packet_type_id": b["id"], "expected_qty": 1}], change_type="new_product")
    assert r["status"] == DRAFT and cat.expected_counts(r) == {"PK_A": 2, "PK_B": 1}
    with pytest.raises(CatalogError):
        cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}])        # only one open draft
    cat.update_draft(pid, vid, 1, packets=[{"packet_type_id": a["id"], "expected_qty": 3}])
    cat.submit(pid, vid, 1)
    with pytest.raises(CatalogError):
        cat.update_draft(pid, vid, 1, note="x")                              # submitted = immutable
    with pytest.raises(CatalogError):
        cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": a["id"]}])  # listed twice
    with pytest.raises(CatalogError):
        cat.release(pid, vid, 1, "anything")                                 # not verified


def test_verify_requires_passing_recipe_evaluation(platform):
    cat, a, b, pid, vid = make_catalog(platform)
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}])
    cat.submit(pid, vid, 1)
    good = {"id": "e1", "model_id": "m1", "scope": {"type": "recipe", "product_id": pid, "variant_id": vid,
                                                    "revision": 1}, "acceptance": {"passed": True, "summary": "ok"}}
    with pytest.raises(CatalogError):
        cat.verify(pid, vid, 1, {**good, "acceptance": {"passed": False}})
    with pytest.raises(CatalogError):
        cat.verify(pid, vid, 1, {**good, "scope": {**good["scope"], "revision": 2}})
    cat.verify(pid, vid, 1, good)
    with pytest.raises(CatalogError):
        cat.release(pid, vid, 1, "another_model")                            # verified with m1, not deployed one
    assert cat.release(pid, vid, 1, "m1")["status"] == ACTIVE


def test_existing_product_new_packet_keeps_active_revision(platform):
    cat, a, b, pid, vid = make_catalog(platform)
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}])
    cat.submit(pid, vid, 1)
    ev = lambda rev: {"id": f"e{rev}", "model_id": "m1", "acceptance": {"passed": True, "summary": ""},
                      "scope": {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": rev}}
    cat.verify(pid, vid, 1, ev(1))
    cat.release(pid, vid, 1, "m1")
    newpt = cat.add_packet_type("P9", "New gland", "PK_NEW", product_id=pid)
    r2 = cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": newpt["id"]}],
                             change_type="new_packet", note="customer added gland")
    cat.submit(pid, vid, r2["revision"])
    assert cat.active_revision(pid, vid)["revision"] == 1                    # production unchanged meanwhile
    cat.verify(pid, vid, 2, ev(2))
    cat.release(pid, vid, 2, "m1")
    assert cat.get_revision(pid, vid, 1)["status"] == SUPERSEDED
    assert cat.active_revision(pid, vid)["revision"] == 2


def test_appearance_revision_flow(platform):
    cat, a, b, pid, vid = make_catalog(platform)
    pt = cat.add_appearance_revision(a["id"], "bag colour clear -> blue", colour="blue")
    assert pt["current_appearance"] == 2 and pt["appearance_revisions"][1]["status"] == APP_PENDING
    with pytest.raises(CatalogError):
        cat.set_appearance_status(a["id"], 2, APP_VERIFIED, "")             # reason required
    cat.set_appearance_status(a["id"], 2, APP_RETRAIN, "recall too low")
    app = cat.set_appearance_status(a["id"], 2, APP_VERIFIED, "retrained model ok", "e9", "m2")
    assert app["status"] == APP_VERIFIED and len(app["history"]) == 2
    assert cat.get_packet_type(a["id"])["appearance_revisions"][0]["status"] == "baseline"   # history preserved


# ==================================================================== datasets / annotations
def test_annotation_revisions_conflict_and_validation(platform, tmp_path):
    cat, a, b, pid, vid = make_catalog(platform)
    ids = write_images(platform, tmp_path, 1, lambda i: [], {"product_id": pid, "variant_id": vid}, "train")
    ds, iid = platform.datasets, ids[0]
    assert ds.status_of(iid) == "negative"
    with pytest.raises(DatasetError):
        ds.save_annotation(iid, [{"class_name": "UNKNOWN", "x1": 1, "y1": 1, "x2": 20, "y2": 20}], expected_revision=1)
    with pytest.raises(DatasetError):
        ds.save_annotation(iid, [{"class_name": "PK_A", "x1": 1, "y1": 1, "x2": 500, "y2": 20}], expected_revision=1)
    a2 = ds.save_annotation(iid, [{"class_name": "PK_A", "x1": 1, "y1": 1, "x2": 40, "y2": 40}], expected_revision=1)
    assert a2["revision"] == 2 and len(ds.annotation_history(iid)) == 1
    same = ds.save_annotation(iid, [{"class_name": "PK_A", "x1": 1, "y1": 1, "x2": 40, "y2": 40}], expected_revision=2)
    assert same["revision"] == 2                                              # unchanged content: no new revision
    with pytest.raises(AnnotationConflict):
        ds.save_annotation(iid, [], negative=True, expected_revision=1)       # stale editor
    ds.reload()
    assert ds.get_annotation(iid)["boxes"][0]["class_name"] == "PK_A"         # persisted on disk


def test_import_dedup_and_yolo_import_keeps_labels(platform, tmp_path):
    cat, a, b, pid, vid = make_catalog(platform)
    root = tmp_path / "yolo"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    img = np.zeros((100, 200, 3), np.uint8)
    cv2.imwrite(str(root / "images" / "train" / "a.jpg"), img)
    (root / "labels" / "train" / "a.txt").write_text("1 0.5 0.5 0.2 0.4\n")
    cv2.imwrite(str(root / "images" / "val" / "b.jpg"), img + 5)
    (root / "labels" / "val" / "b.txt").write_text("")
    cv2.imwrite(str(root / "images" / "val" / "c.jpg"), img + 9)              # no label file -> unannotated
    (root / "data.yaml").write_text("names: [PK_A, PK_B]\n")
    res = platform.datasets.import_yolo_dataset(root)
    assert (res["annotated"], res["negative"], res["unannotated"]) == (1, 1, 1)
    m = [x for x in platform.datasets.list_images() if x["original_name"] == "a.jpg"][0]
    ann = platform.datasets.get_annotation(m["id"])
    assert ann["boxes"][0]["class_name"] == "PK_B" and abs(ann["boxes"][0]["x1"] - 80) < 0.5
    assert m["packet_type_ids"] == [b["id"]] and m["split"] == "train"
    again = platform.datasets.import_yolo_dataset(root)
    assert len(again["duplicates"]) == 3 and not again["imported"]
    (root / "data.yaml").write_text("names: [PK_A, NOT_REGISTERED]\n")
    with pytest.raises(DatasetError):
        platform.datasets.import_yolo_dataset(root)


def test_readiness_is_not_image_count(platform, tmp_path):
    cat, a, b, pid, vid = make_catalog(platform)
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    # many images but class PK_B never annotated (incomplete labels) -> blocked
    write_images(platform, tmp_path, 20, lambda i: [("PK_A", 10, 10, 60, 60)], tags, "train")
    write_images(platform, tmp_path, 3, lambda i: [("PK_A", 10, 10, 60, 60)], tags, "val")
    rep = platform.datasets.readiness(["PK_A", "PK_B"])
    lv = {(c["check"], c["level"]) for c in rep["checks"]}
    # default rule: tags without a box only WARN (a packet need not be visible); PK_B has no box at all -> reported
    # as a genuine gap (the model cannot learn PK_B), training of the available data is allowed
    assert ("label completeness", "warning") in lv and ("missing class", "warning") in lv and rep["passed"]
    pb = next(r for r in rep["class_table"] if r["class"] == "PK_B")
    assert pb["train"] == 0 and pb["evidence_status"] == "INSUFFICIENT"
    assert rep["production_status"]["status"] in ("INSUFFICIENT_EVIDENCE", "NO_INDEPENDENT_TEST")   # never approvable
    v = platform.datasets.create_version(["PK_A", "PK_B"])
    assert v["trainable"] and len(v["images"]) == 23
    platform.cfg["readiness"]["block_class_without_train_data"] = True                # configured: it blocks
    assert ("missing class", "blocker") in {(c["check"], c["level"]) for c in platform.datasets.readiness(
        ["PK_A", "PK_B"])["checks"]}
    platform.cfg["readiness"]["block_class_without_train_data"] = False
    # configured strict rule: tagged packets need boxes -> those images are excluded and the check blocks
    platform.cfg["readiness"]["tags_require_boxes"] = True
    rep = platform.datasets.readiness(["PK_A", "PK_B"])
    assert ("label completeness", "blocker") in {(c["check"], c["level"]) for c in rep["checks"]}
    with pytest.raises(DatasetError):
        platform.datasets.create_version(["PK_A", "PK_B"])                   # every label incomplete: nothing usable
    write_images(platform, tmp_path, 3, lambda i: [("PK_A", 10, 10, 60, 60)],
                 {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"]]}, "train")
    v = platform.datasets.create_version(["PK_A", "PK_B"])
    assert not v["trainable"] and len(v["images"]) == 3
    with pytest.raises(TrainingError):
        platform.training.start(v["version"], {"type": "weights", "path": __file__})


def test_readiness_passes_and_version_freezes(platform, tmp_path):
    cat, a, b, pid, vid = make_catalog(platform)
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    write_images(platform, tmp_path, 4, box_both, tags, "train")
    write_images(platform, tmp_path, 2, box_both, tags, "val")
    rep = platform.datasets.readiness(["PK_A", "PK_B"], [(pid, vid, "x")])
    assert rep["passed"], rep["checks"]
    v = platform.datasets.create_version(["PK_A", "PK_B"], "first")
    assert v["trainable"] and v["split_counts"] == {"train": 4, "val": 2, "test": 0}
    some = v["images"][0]["id"]
    with pytest.raises(DatasetError):
        platform.datasets.delete_images([some])                              # versions stay reproducible
    platform.datasets.save_annotation(some, [{"class_name": "PK_A", "x1": 1, "y1": 1, "x2": 30, "y2": 30},
                                             {"class_name": "PK_B", "x1": 40, "y1": 40, "x2": 90, "y2": 90}],
                                      expected_revision=1)
    frozen = platform.datasets.version_annotation(v["images"][0])
    assert frozen["revision"] == 1 and frozen["boxes"][0]["x2"] == 60        # version keeps its revision
    out, n = platform.datasets.export_yolo(1, tmp_path / "exp")
    assert n == {"train": 4, "val": 2} and (tmp_path / "exp" / "labels" / "train").exists()


# ==================================================================== evaluation + model lifecycle
def setup_eval(platform, tmp_path, drop=None):
    cat, a, b, pid, vid = make_catalog(platform)
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    write_images(platform, tmp_path, 4, box_both, tags, "train")
    write_images(platform, tmp_path, 3, box_both, tags, "val")
    # a real "missing packet" case: only PK_A in the box - explicitly LABELLED as an inspection case (an unlabelled
    # image showing part of the recipe is a partial image, not a cycle verdict)
    miss = write_images(platform, tmp_path, 1, lambda i: [("PK_A", 10, 10, 60, 60)],
                        {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"]]}, "test")
    platform.datasets.update_tags(miss, scenario="missing")
    # a real "duplicate packet" case: two PK_A + PK_B
    write_images(platform, tmp_path, 1, lambda i: [("PK_A", 5, 5, 40, 40), ("PK_A", 45, 45, 75, 75),
                                                   ("PK_B", 80, 20, 150, 100)],
                 {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}, "test")
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
    cat.submit(pid, vid, 1)
    v = platform.datasets.create_version(["PK_A", "PK_B"])
    platform.evaluation.models = FakeCache(FakeModel(platform, drop))
    return cat, pid, vid, v


def test_evaluation_perfect_model_passes_with_recipe_verdicts(platform, tmp_path):
    cat, pid, vid, v = setup_eval(platform, tmp_path)
    m = register_fake_model(platform, tmp_path, ["PK_A", "PK_B"])
    rep = platform.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    assert rep["acceptance"]["passed"], rep["acceptance"]
    s = rep["summary"]
    assert s["images"] == 5 and s["verdicts"]["TP_PASS"] == 3 and s["verdicts"]["TN_FAIL"] == 2
    assert rep["per_class_detector"] and rep["pipeline"] == "YOLO only"      # no specialist registered here
    assert rep["acceptance"]["status"] in ("PASS", "PASS_WITH_WARNINGS")
    assert all(g["status"] == "pass" for g in rep["acceptance"]["gates"] if g["level"] == "mandatory")
    rec = platform.evaluation.run(m["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    assert rec["acceptance"]["passed"] and all(c["ok"] for c in rec["rule_checks"])
    assert all(i["ok"] for i in rec["evidence"]["items"]) and rec["summary"]["cases"]["duplicate"] == 1
    assert platform.models.get_model(m["id"])["evaluations"][-1]["passed"]


def test_evaluation_detects_missing_capability_and_excludes_training_images(platform, tmp_path):
    cat, pid, vid, v = setup_eval(platform, tmp_path, drop="PK_B")
    m = register_fake_model(platform, tmp_path, ["PK_A"])                     # cannot detect PK_B
    rep = platform.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    # the model's class map does not cover the product's classes: refused (recorded, never passing) with the
    # reason - not measured as if every PK_B were a model miss
    assert not rep["acceptance"]["passed"] and rep["acceptance"]["status"] == "NOT_EVALUATED"
    assert "cannot output PK_B" in rep["acceptance"]["reason"]
    # training-image exclusion
    sha = [platform.datasets.get_meta(i["id"])["sha1"] for i in v["images"] if i["split"] == "val"]
    w = tmp_path / "t.pt"
    w.write_bytes(b"x")
    m2 = platform.models.register(w, "t", {"type": "trained"}, classes=["PK_A", "PK_B"], training_image_sha1=sha)
    platform.evaluation.models = FakeCache(FakeModel(platform))
    rep2 = platform.evaluation.run(m2["id"], {"type": "dataset_version", "version": v["version"]})
    assert rep2["excluded"]["used_for_training"] == 3 and rep2["summary"]["images"] == 2


def test_model_approval_rejection_deploy_and_rollback(platform, tmp_path):
    cat, pid, vid, v = setup_eval(platform, tmp_path)
    m1 = register_fake_model(platform, tmp_path, ["PK_A", "PK_B"], "first")
    assert m1["status"] == "candidate" and platform.models.deployed_model() is None
    with pytest.raises(ModelError):
        platform.deploy_model(m1["id"], "go")                                # candidate cannot be deployed
    a = platform.models.approve(m1["id"], "", None)                          # immediate: no check, no reason needed
    assert a["status"] == "approved" and platform.models.deployed_model() is None   # approval never deploys
    with pytest.raises(ModelError):
        platform.models.approve(m1["id"], "again", None)                     # only candidates
    platform.deploy_model(m1["id"], "initial deployment")
    # recipe verified + released with m1
    rec = platform.evaluation.run(m1["id"], {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1})
    cat.verify(pid, vid, 1, rec)
    cat.release(pid, vid, 1, m1["id"])
    # a failing candidate is rejected; production unchanged
    platform.evaluation.models = FakeCache(FakeModel(platform, drop="PK_B"))
    bad = register_fake_model(platform, tmp_path, ["PK_A", "PK_B"], "bad")
    evb = platform.evaluation.run(bad["id"], {"type": "dataset_version", "version": v["version"]})
    assert not evb["acceptance"]["passed"]                                   # Model Check: informational
    platform.models.reject(bad["id"], "recall on PK_B 0.0")
    assert platform.models.deployed_model()["id"] == m1["id"]
    with pytest.raises(ModelError):
        platform.deploy_model(bad["id"], "x")
    # an incompatible approved model cannot replace production
    platform.evaluation.models = FakeCache(FakeModel(platform))
    narrow = register_fake_model(platform, tmp_path, ["PK_A", "PK_B"], "good2")
    ev2 = platform.evaluation.run(narrow["id"], {"type": "dataset_version", "version": v["version"]})
    platform.models.approve(narrow["id"], "better", ev2)
    platform.deploy_model(narrow["id"], "upgrade")
    with pytest.raises(ModelError):
        platform.models.reject(narrow["id"], "deployed")                     # deployed cannot be rejected
    targets = [t["model"]["id"] for t in platform.models.rollback_targets()]
    assert targets == [m1["id"]]
    platform.deploy_model(m1["id"], "field issue with good2", rollback=True)
    assert platform.models.deployed_model()["id"] == m1["id"]
    assert [h["action"] for h in platform.models.registry()["history"]] == ["deploy", "deploy", "rollback"]


def test_workflow_flags_retraining_and_appearance(platform, tmp_path):
    cat, pid, vid, v = setup_eval(platform, tmp_path)
    m1 = register_fake_model(platform, tmp_path, ["PK_A", "PK_B"])
    ev = platform.evaluation.run(m1["id"], {"type": "dataset_version", "version": v["version"]})
    platform.models.approve(m1["id"], "ok", ev)
    platform.deploy_model(m1["id"], "go")
    newpt = cat.add_packet_type("P9", "Gland", "PK_NEW", product_id=pid)
    r = cat.create_revision(pid, vid, [{"packet_type_id": newpt["id"]}], change_type="new_packet")
    cat.submit(pid, vid, r["revision"])
    p, var = cat.get_variant(pid, vid)
    st = platform.workflow.variant_status(p, var)
    assert st["level"] == "error" and "retraining" in st["next_step"]
    assert "PK_NEW" in platform.workflow.training_classes()[-1]
    assert platform.workflow.training_classes()[:2] == ["PK_A", "PK_B"]     # deployed order kept
    a = cat.list_packet_types()[0]
    cat.add_appearance_revision(a["id"], "new colour")
    assert any("appearance" in x["text"] for x in platform.workflow.attention())


def test_inspection_unavailable_states(platform, tmp_path):
    cat, a, b, pid, vid = make_catalog(platform)
    st = platform.inspection.task_status(pid, vid)
    assert not st["image_ready"] and len(st["blockers"]) == 2 and not st["live_ready"]
