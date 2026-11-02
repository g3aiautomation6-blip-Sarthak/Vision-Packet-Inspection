"""Regression tests for the defects found in the YOLOv8n v4 failure audit.

1. per-image diagnosis: class-agnostic matching separates wrong-class / missed / false-positive (a P3 found as P4
   was reported as "missed P3 + extra P4"); evaluations store a confusion matrix + per-image outcomes
2. the POC2 P2/P3 specialist was never applied to platform classes (P2_3.6kw / P3_3.6kw): an explicit, recorded
   packet-type -> POC2-class mapping now routes them through POC2's unchanged _apply_specialist
3. high-risk evidence requirements follow the mapping (stricter, never weaker)
4. images without a recording group: burst photos of one arrangement were split image by image (test images were
   near-copies of training images) -> capture-time grouping (preview + confirm) and a readiness warning
5. model lineage: a fine-tuned model inherits its base model's training images; a POC2 detector imported as a file
   gets POC2's training list (its own training images were counted as held-out evidence)

Run:  python -m pytest tests/test_model_diagnosis.py -q
"""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from test_services import FakeCache, FakeModel, make_catalog, register_fake_model, setup_eval, write_images


# ==================================================================== 1. diagnosis
def test_diagnose_image_separates_confusion_miss_and_false_positive():
    from vision_platform.services.evaluation import BACKGROUND, diagnose_image
    gt = [{"class_name": "P3", "x1": 0, "y1": 0, "x2": 10, "y2": 10},
          {"class_name": "P1", "x1": 20, "y1": 0, "x2": 30, "y2": 10},
          {"class_name": "P5", "x1": 40, "y1": 0, "x2": 50, "y2": 10}]
    preds = [{"class_name": "P4", "conf": 0.7, "box": [0, 0, 10, 10]},          # P3 found, wrong class
             {"class_name": "P5", "conf": 0.9, "box": [40, 0, 50, 10]},         # correct
             {"class_name": "P1", "conf": 0.5, "box": [80, 80, 90, 90]}]        # nothing there
    out = {(o["gt"], o["pred"]): o["outcome"] for o in diagnose_image(gt, preds, 0.5)}
    assert out == {("P3", "P4"): "wrong_class", ("P5", "P5"): "correct", ("P1", BACKGROUND): "missed",
                   (BACKGROUND, "P1"): "false_positive"}
    # a same-class overlapping prediction is preferred over a higher-IoU wrong-class one
    preds2 = [{"class_name": "P4", "conf": 0.9, "box": [0, 0, 10, 10]}, {"class_name": "P3", "conf": 0.6, "box": [1, 1, 10, 10]}]
    o2 = diagnose_image(gt[:1], preds2, 0.5)
    assert [(o["gt"], o["pred"], o["outcome"]) for o in o2] == [("P3", "P3", "correct"), (BACKGROUND, "P4", "false_positive")]


def test_evaluation_stores_confusion_and_per_image_outcomes(platform, tmp_path):
    cat, pid, vid, v = setup_eval(platform, tmp_path)
    m = register_fake_model(platform, tmp_path, ["PK_A", "PK_B"])

    class Swap(FakeModel):                                   # predicts PK_B boxes as PK_A
        def predict(self, img, conf=None):
            return [{**d, "class_name": "PK_A"} for d in super().predict(img, conf)]
    platform.evaluation.models = FakeCache(Swap(platform))
    rep = platform.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    cm = rep["confusion"]
    assert cm["PK_B"] == {"PK_A": cm["PK_B"]["PK_A"]} and cm["PK_B"]["PK_A"] > 0     # every PK_B confused with PK_A
    assert cm["PK_A"].get("PK_A", 0) > 0 and "(none)" not in cm["PK_B"]
    assert len(rep["per_image"]) == rep["summary"]["images"]
    x = next(i for i in rep["per_image"] if i["errors"])
    assert {o["outcome"] for o in x["outcomes"]} >= {"wrong_class"} and x["image_id"]
    assert any("no recording group" in n for n in rep["notes"])                         # ungrouped held-out images


def test_diagnosis_image_endpoint(platform, tmp_path):
    from vision_platform.web import create_app
    cat, pid, vid, v = setup_eval(platform, tmp_path, drop="PK_B")                    # every PK_B is MISSED
    m = register_fake_model(platform, tmp_path, ["PK_A", "PK_B"])

    class Extra(FakeModel):                                                          # + a false positive
        def predict(self, img, conf=None):
            return super().predict(img, conf) + [{"class_name": "PK_A", "conf": 0.8, "box": [100, 100, 150, 115]}]
    platform.evaluation.models = FakeCache(Extra(platform, "PK_B"))
    rep = platform.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    kinds = {o["outcome"] for x in rep["per_image"] for o in x["outcomes"]}
    assert {"missed", "false_positive", "correct"} <= kinds
    c = create_app(platform, testing=True).test_client()
    for x in rep["per_image"]:                                       # every outcome kind renders (a missed box has
        r = c.get(f"/api/evaluations/{rep['id']}/images/{x['image_id']}/diagnosis.jpg")      # no confidence)
        assert r.status_code == 200 and r.mimetype == "image/jpeg" and r.data[:2] == b"\xff\xd8"
    assert c.get(f"/api/evaluations/{rep['id']}/images/img_nope/diagnosis.jpg").status_code == 404
    d = c.get(f"/api/evaluations/{rep['id']}").get_json()["data"]
    assert d["confusion"] and d["per_image"] and "detector_outcomes" not in d["per_image"][0]


# ==================================================================== 2./3. specialist mapping
def test_specialist_alias_catalog_rules(platform):
    cat, a, b, pid, vid = make_catalog(platform)
    allowed = {"P2_36_54KW", "P3_36_54KW", "P2_10KW", "P3_10KW"}
    with pytest.raises(Exception, match="reason"):
        cat.set_specialist_alias(a["id"], "P2_36_54KW", "", allowed)
    with pytest.raises(Exception, match="not a P2/P3"):
        cat.set_specialist_alias(a["id"], "P5_SHARED", "same", allowed)
    cat.set_specialist_alias(a["id"], "P2_36_54KW", "specialist check 88/88", allowed)
    with pytest.raises(Exception, match="already mapped"):
        cat.set_specialist_alias(b["id"], "P2_36_54KW", "x", allowed)
    cat.set_specialist_alias(b["id"], "P3_36_54KW", "specialist check", allowed)
    assert cat.specialist_aliases() == {"PK_A": "P2_36_54KW", "PK_B": "P3_36_54KW"}
    pt = cat.get_packet_type(a["id"])
    assert pt["specialist_alias_history"][-1]["reason"] == "specialist check 88/88"
    # evidence: mapped classes inherit the high-risk requirement (stricter)
    assert {"PK_A", "PK_B"} <= platform.evaluation.high_risk_classes()
    cat.set_specialist_alias(a["id"], None, "undo", allowed)
    assert cat.specialist_aliases() == {"PK_B": "P3_36_54KW"} and "PK_A" not in platform.evaluation.high_risk_classes()


def _Handle(p3):
    """The POC2 specialist handle (POC2 crops / fusion / variant mapping) around a scripted P2P3Specialist."""
    from vision_platform.config import load_config
    from vision_platform.pipeline_adapter import Poc2SpecialistHandle, engine_modules
    h = Poc2SpecialistHandle.__new__(Poc2SpecialistHandle)
    h.specialist = SimpleNamespace(predict_p3=lambda frame, boxes: np.array(p3[:len(boxes)], np.float32))
    h.cfg = SimpleNamespace(w_yolo=1.0, w_spec=1.0)
    h.lock = threading.Lock()
    h.em = engine_modules(load_config())
    h.labels = list(h.em.spec.FAMILIES)
    h.status = "scripted"
    return h


def test_specialist_applied_to_aliased_platform_classes(platform):
    from vision_platform.pipeline_adapter import engine_modules, run_pipeline_on_image
    cfg = platform.cfg
    cn = engine_modules(cfg).products.CLASS_NAMES
    frozen = list(cn[:12])
    img = np.zeros((100, 100, 3), np.uint8)
    dets = [{"class_name": "P2_3.6kw", "conf": 0.6, "box": [0, 0, 20, 20]},
            {"class_name": "P5_3.6kw", "conf": 0.9, "box": [50, 50, 70, 70]}]
    required = ["P2_3.6kw", "P3_3.6kw", "P5_3.6kw"]
    # WITHOUT a mapping: the specialist never touches platform classes (the v4 situation)
    final, info = run_pipeline_on_image(cfg, img, dets, _Handle([0.99]), required)
    assert info["specialist_applied"] == 0 and [d["class_name"] for d in final] == ["P2_3.6kw", "P5_3.6kw"]
    # WITH the mapping: POC2's own method runs, the fused identity comes back as the platform class
    al = {"P2_3.6kw": "P2_36_54KW", "P3_3.6kw": "P3_36_54KW"}
    final, info = run_pipeline_on_image(cfg, img, dets, _Handle([0.99]), required, al)
    assert info["specialist_applied"] == 1
    assert [d["class_name"] for d in final] == ["P3_3.6kw", "P5_3.6kw"]
    assert info["trace"][0]["yolo_class"] == "P2_3.6kw" and info["trace"][0]["spec_p3"] == pytest.approx(0.99, 1e-3)
    final, info = run_pipeline_on_image(cfg, img, dets, _Handle([0.01]), required, al)
    # specialist agrees: the IDENTITY confidence rises, the EXISTENCE score stays the detector's own confidence
    assert final[0]["class_name"] == "P2_3.6kw" and final[0]["identity_conf"] > 0.6
    assert final[0]["conf"] == pytest.approx(0.6) and info["trace"][0]["lifted"] is True
    # only P2 mapped: a P3 verdict has no platform class -> YOLO identity kept (nothing invented)
    final, info = run_pipeline_on_image(cfg, img, dets, _Handle([0.99]), required, {"P2_3.6kw": "P2_36_54KW"})
    assert final[0]["class_name"] == "P2_3.6kw" and final[0]["conf"] == pytest.approx(0.6)
    assert info["trace"][0]["spec_unmapped"] is True
    assert list(cn[:12]) == frozen                                                       # POC2 class list intact


def test_live_pipeline_hook_uses_aliases(platform):
    from vision_platform.pipeline_adapter import engine_modules, install_aliases
    em = engine_modules(platform.cfg)
    cn = em.products.CLASS_NAMES
    for n in ("P2_3.6kw", "P3_3.6kw"):
        if n not in cn:
            cn.append(n)
    h = _Handle([0.97])
    pipe = SimpleNamespace(specialist=h.specialist, cfg=SimpleNamespace(p2p3_specialist=h.cfg), specialist_errors=0,
                           cycle=SimpleNamespace(required=["P2_3.6kw", "P3_3.6kw"]))
    install_aliases(pipe, {"P2_3.6kw": "P2_36_54KW", "P3_3.6kw": "P3_36_54KW"})
    d = em.Detection(cn.index("P2_3.6kw"), 0.55, np.array([0, 0, 10, 10], np.float32), cn.index("P2_3.6kw"), 0.55)
    assert pipe._apply_specialist(np.zeros((20, 20, 3), np.uint8), [d]) == 1
    assert cn[d.cls] == "P3_3.6kw" and pipe.cycle.required == ["P2_3.6kw", "P3_3.6kw"]   # recipe untouched


# ==================================================================== 4. capture-session groups
def test_capture_groups_preview_apply_and_readiness(platform, tmp_path):
    p = platform
    cat, a, b, pid, vid = make_catalog(p)
    ids = write_images(p, tmp_path, 6, lambda i: [("PK_A", 10, 10, 60, 60)], {"packet_type_ids": [a["id"]]}, "train")
    names = ["WIN_20260923_15_42_23_Pro.jpg", "WIN_20260923_15_42_25_Pro.jpg", "WIN_20260923_15_42_34_Pro.jpg",
             "WIN_20260923_15_40_47_Pro.jpg", "WIN_20260923_15_40_49_Pro.jpg", "no_timestamp.jpg"]
    for i, n in zip(ids, names):
        m = p.datasets.get_meta(i)
        m["original_name"] = n
        from vision_platform.storage import write_json
        write_json(p.datasets.root / "meta" / f"{i}.json", m)
    p.datasets.reload()
    p.datasets.update_tags([ids[2], ids[4]], split="test")              # 15_42_34 + 15_40_49 in test
    r = p.datasets.readiness(["PK_A"])
    rg = next(c for c in r["checks"] if c["check"] == "recording groups")
    assert rg["status"] == "WARNING" and sorted(rg["images"]) == sorted([ids[2], ids[4]])
    plan = p.datasets.plan_capture_groups(gap_s=15)
    assert [g["ids"] for g in plan["groups"]] == [ids[3:5], ids[0:3]] and plan["untimed"] == [ids[5]]
    assert plan["mixed_groups"] == 2
    assert all(not p.datasets.get_meta(i).get("group") for i in ids)    # preview changes nothing
    res = p.datasets.apply_capture_groups(plan["id"])
    assert res == {"groups": 2, "images": 5, "mixed_groups": 2}
    assert p.datasets.get_meta(ids[2])["group"] == p.datasets.get_meta(ids[0])["group"] == "capture-20260923-154223"
    assert p.datasets.get_meta(ids[2])["split"] == "test"                # splits are NOT changed silently
    r = p.datasets.readiness(["PK_A"])
    assert next(c for c in r["checks"] if c["check"] == "recording groups")["status"] == "PASS"
    si = next(c for c in r["checks"] if c["check"] == "split integrity")
    assert si["status"] == "WARNING" and si["count"] == 2 and si["scope"] == "evaluation"   # the leak is now visible
    with pytest.raises(Exception, match="unknown or expired"):
        p.datasets.apply_capture_groups(plan["id"])
    # smaller gap -> more sessions
    assert len(p.datasets.plan_capture_groups(gap_s=5, only_ungrouped=False)["groups"]) == 3


# ==================================================================== 5. lineage / imported POC2 model
def test_fine_tuned_model_inherits_base_training_images(platform, tmp_path):
    p = platform
    w = tmp_path / "b.pt"
    w.write_bytes(b"base")
    base = p.models.register(w, "base", {"type": "imported"}, classes=["PK_A"], training_image_sha1=["aaa", "bbb"])
    v = {"images": [{"sha1": "ccc", "split": "train"}, {"sha1": "ddd", "split": "val"}]}
    assert p.training.training_images_for(v, {"type": "model", "model_id": base["id"]}) == ["aaa", "bbb", "ccc"]
    assert p.training.training_images_for(v, {"type": "weights", "path": "x"}) == ["ccc"]


def test_imported_poc2_detector_gets_its_training_images(platform, tmp_path, monkeypatch):
    import hashlib

    import vision_platform.bootstrap as bs
    p = platform
    w = tmp_path / "best.pt"
    w.write_bytes(b"poc2-weights")
    md5 = hashlib.md5(b"poc2-weights").hexdigest()
    m = p.models.register(w, "Model v2", {"type": "imported", "source_path": "best.pt"}, classes=["PK_A"])
    other = register_fake_model(p, tmp_path, ["PK_A"], name="other")
    assert p.models.training_image_sha1(m["id"]) == set()
    monkeypatch.setattr(bs, "poc2_model_md5", lambda platform: md5)
    monkeypatch.setattr(bs, "poc2_training_sha1", lambda platform: ["s1", "s2"])
    assert bs.link_poc2_training_images(p) == [m["id"]]
    assert p.models.training_image_sha1(m["id"]) == {"s1", "s2"}
    assert p.models.training_image_sha1(other["id"]) == set()            # other models untouched
    assert bs.link_poc2_training_images(p) == []                         # idempotent
