"""Generalisation checks with REAL artifacts and REAL data (slow). Uses a COPY of the platform workspace (the real
3.6 kW dataset, the trained YOLOv8n v4 detector) and the unchanged POC2 P2/P3 MobileNet ONNX - nothing original is
modified.

1. a generic adapter reproduces a production model: the POC2 specialist loaded by the GENERIC onnx_classifier adapter
   (config.json preprocessing, no POC2 code) gives the same probabilities as POC2's own loader on every real P2 / P3
   box of the 3.6 kW dataset
2. the existing 3.6 kW configuration through the generalised pipeline: the v4 evaluation reproduces the earlier
   per-class result; the same specialist run through the generic path after re-binding gives the same result;
   readiness (requirement profiles, capture sessions) and change impact report the real gaps
3. a different architecture and task type, trained for real: a NEW product ("Packet identity check", image
   classification) built from crops of the real images, trained with the ultralytics_classify adapter on CPU
   (a few epochs - this does NOT establish production accuracy), registered as a CANDIDATE with lineage,
   evaluated against the classification gates; nothing is approved or deployed automatically

Run:  python -m pytest tests/test_generic_real.py -q -m slow
"""
import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parent.parent
REAL_WS = ROOT / "workspace"
V4 = "model_v004_1352bd"
POC2_SPEC = ROOT / "engine" / "poc2" / "models" / "p2_p3_specialist_v2" / "model.onnx"
REF_EVAL = "eval_20261013_111204_94174d"              # full-pipeline evaluation of v4 recorded during the audit

if not (REAL_WS / "models" / V4).exists() or not POC2_SPEC.exists():
    pytest.skip("real workspace / POC2 specialist not available", allow_module_level=True)


@pytest.fixture(scope="module")
def ws_copy(tmp_path_factory):
    dst = tmp_path_factory.mktemp("real_ws") / "ws"
    shutil.copytree(REAL_WS, dst, ignore=shutil.ignore_patterns("tmp", "backups", "training_jobs"))
    return dst


@pytest.fixture(scope="module")
def P(ws_copy):
    os.environ["POC_PLATFORM_WORKSPACE"] = str(ws_copy)
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    return Platform(load_config())


def _p2p3_boxes(P):
    out = []
    for m in P.datasets.list_images():
        a = P.datasets.get_annotation(m["id"])
        for b in (a or {}).get("boxes", []):
            if b["class_name"] in ("P2_3.6kw", "P3_3.6kw"):
                out.append((m, b))
    return out


def test_generic_onnx_adapter_reproduces_poc2_specialist(P):
    from vision_platform.pipeline_adapter import Poc2SpecialistHandle
    from vision_platform.services.inference import read_image
    from vision_platform.specialists import GenericSpecialistHandle
    poc2 = Poc2SpecialistHandle(P.cfg, POC2_SPEC)
    gen = GenericSpecialistHandle(P.cfg, {"adapter": "onnx_classifier", "classes": []}, POC2_SPEC)
    assert poc2.available and gen.available and gen.labels == ["P2", "P3"]
    boxes = _p2p3_boxes(P)                     # every real P2 / P3 box of the CURRENT workspace (it grows over time)
    assert len(boxes) >= 88
    diffs, agree, same = [], 0, 0
    for m, b in boxes:
        img = read_image(P.datasets.image_path(m["id"]))
        box = [b["x1"], b["y1"], b["x2"], b["y2"]]
        l1, p1 = poc2.classify_box(img, box)
        l2, p2 = gen.classify_box(img, box)
        if l1 is None and l2 is None:          # degenerate crop for both loaders
            same += 1
            continue
        diffs.append(abs(p1["P3"] - p2["P3"]))
        same += l1 == l2
        agree += l1 == l2 == b["class_name"][:2]
    print(f"\nmax |P(P3) POC2 - generic| = {max(diffs):.2e} over {len(boxes)} real boxes; both agree with the "
          f"annotation on {agree}/{len(boxes)}")
    assert max(diffs) < 1e-5 and same == len(boxes)       # parity: the generic adapter reproduces the POC2 specialist


def test_existing_3_6kw_configuration_through_the_generic_pipeline(P):
    ref = json.loads((REAL_WS / "evaluations" / f"{REF_EVAL}.json").read_text(encoding="utf-8"))
    # (a) v4 + the POC2 baseline specialist (deployed in the workspace) = the recorded audit result
    e1 = P.evaluation.run(V4, {"type": "dataset_version", "version": 2}, include_videos=False)
    pc = {c: (v["tp"], v["fp"], v["fn"]) for c, v in e1["per_class"].items()}
    # since the audit the images carry their capture-session groups. Excluded now as leakage: the 2 test images
    # taken in the same session as training images (15:42:34, each with its 5 packets correct) and all 11 val/test
    # P6 images (P6 has ONE capture session, shared with training) - P6 has no held-out evidence at all
    assert e1["excluded"]["same_recording_as_training"] == 13 and e1["summary"]["images"] == ref["summary"]["images"] - 13
    exp = {c: (v["tp"] - 2, v["fp"], v["fn"]) for c, v in ref["per_class"].items() if c != "P6_3.6kw"}
    assert {c: x for c, x in pc.items() if c != "P6_3.6kw"} == exp, (pc, exp)
    assert e1["per_class"].get("P6_3.6kw", {}).get("gt", 0) == 0
    assert any("P6_3.6kw" in f for f in e1["acceptance"]["missing_evidence"])          # insufficient evidence
    assert not any("P6_3.6kw" in f for f in e1["acceptance"]["failures"])              # ... not a model failure
    assert e1["pipeline"].startswith("YOLO + P2/P3 specialist") and e1["p2p3"]["labels"] == ["P2", "P3"]
    assert e1["requirements"]["P3_3.6kw"]["profile"] == "high" and e1["requirements"]["P5_3.6kw"]["profile"] == "standard"
    assert not e1["acceptance"]["passed"]
    # (b) the SAME ONNX through the generic adapter as a separate specialist: re-bind the classes to its labels
    rec = P.specialists.register(POC2_SPEC, "POC2 P2/P3 via generic ONNX adapter", {"type": "test"},
                                 status="approved", adapter="onnx_classifier")
    assert rec["adapter"] == "onnx_classifier" and rec["classes"] == ["P2", "P3"]
    P.specialists.deploy(rec["id"], "generic-adapter regression test")
    for cls, lab in (("P2_3.6kw", "P2"), ("P3_3.6kw", "P3")):
        P.catalog.set_specialist_alias(P.catalog.packet_type_by_class(cls)["id"], lab, "test: generic labels",
                                       set(P.evaluation.specialist_handle("deployed")[0].targets()))
    e2 = P.evaluation.run(V4, {"type": "dataset_version", "version": 2}, include_videos=False)
    assert e2["pipeline"].startswith("detector + identity specialist (onnx_classifier)")
    assert {c: (v["tp"], v["fp"], v["fn"]) for c, v in e2["per_class"].items()} == pc
    assert e2["p2p3"]["specialist_on_gt_box"] == e1["p2p3"]["specialist_on_gt_box"]      # 14/14 P2, 14/14 P3
    print("\nspecialist alone on GT boxes:", e2["p2p3"]["specialist_on_gt_box"])
    # (c) readiness with requirement profiles: the real gaps of this dataset are reported, nothing is lowered
    s36 = next((p["id"], v["id"]) for p, v in P.catalog.variants() if "P1_3.6kw" in P.datasets.variant_classes(p["id"], v["id"]))
    rep = P.datasets.readiness(P.datasets.variant_classes(*s36), *P.workflow.readiness_context(), scope=s36)
    rows = {r["class"]: r for r in rep["class_table"]}
    assert {f"P{i}_3.6kw" for i in range(1, 7)} <= set(rows)
    for c in rep["checks"]:                    # the live data is judged, and every blocker says what to do
        if c["level"] == "blocker":
            assert c["action"] and not rep["passed"]
    # (d) change impact for the 3.6 kW recipe: the model has every class -> no retraining claim; evidence blocks
    p, v = next((p, v) for p, v in P.catalog.variants() if "P1_3.6kw" in P.datasets.variant_classes(p["id"], v["id"]))   # the 3.6 kW product (by its classes)
    rev = P.catalog.list_revisions(p["id"], v["id"])[-1]
    P.models._save({**P.models.get_model(V4), "status": "approved"})                 # test copy only
    P.deploy_model(V4, "test copy: impact assessment against v4")
    imp = P.impact.assess_revision(p["id"], v["id"], rev["revision"])
    print("\n3.6 kW impact:", imp["decision"], [r["reason"] for r in imp["recommendations"]][:4])
    assert imp["decision"] != "retrain" and imp["decision"] in ("blocked_evidence", "fix_annotations", "specialist_update")


def test_new_classification_product_real_training_different_architecture(P, tmp_path):
    """A NEW product + task type + architecture, trained for real on CPU. Few epochs: this proves the generic
    training / registration / evaluation path, NOT production accuracy."""
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    src = P
    ws = tmp_path / "cls_ws"
    os.environ["POC_PLATFORM_WORKSPACE"] = str(ws)
    Q = Platform(load_config())
    os.environ["POC_PLATFORM_WORKSPACE"] = str(src.ws.root)
    # crops of the real P1..P5 boxes, grouped by their real capture session, split by session
    split_of = {"capture-20260923-154132": "train", "capture-20260923-154200": "train",
                "capture-20260923-154223": "train", "capture-20260923-154034": "val", "capture-20260923-154347": "test"}
    names = ["P1_3.6kw", "P2_3.6kw", "P3_3.6kw", "P4_3.6kw", "P5_3.6kw"]
    prod = Q.catalog.add_product("Packet identity check")
    pid, vid = prod["id"], prod["variants"][0]["id"]
    pts = {c: Q.catalog.add_packet_type(c[:2], f"packet {c[:2]}", f"PKT_{c[:2]}", product_id=pid) for c in names}
    Q.catalog.set_variant_classes(pid, vid, [f"PKT_{c[:2]}" for c in names], "test: identity labels")
    crops = tmp_path / "crops"
    n = 0
    for m in src.datasets.list_images():
        g = m.get("group")
        if g not in split_of:
            continue
        img = cv2.imread(str(src.datasets.image_path(m["id"])))
        for k, b in enumerate(src.datasets.get_annotation(m["id"])["boxes"]):
            if b["class_name"] not in names:
                continue
            c = img[int(b["y1"]):int(b["y2"]), int(b["x1"]):int(b["x2"])]
            f = crops / g / f"{m['id']}_{k}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(f), c)
            res = Q.datasets.import_images([f], {"product_id": pid, "variant_id": vid, "group": g}, split_of[g])
            for iid in res["imported"]:
                Q.datasets.save_label(iid, f"PKT_{b['class_name'][:2]}")
                n += 1
    assert n >= 150
    r = Q.catalog.create_revision(pid, vid, [{"packet_type_id": pts[c]["id"], "outcome": "pass" if c != "P4_3.6kw"
                                              else "fail"} for c in names], task_type="classification")
    Q.catalog.submit(pid, vid, r["revision"])
    classes = Q.workflow.training_classes("classification")
    rep = Q.datasets.readiness(classes, *Q.workflow.readiness_context("classification"), task_type="classification",
                               scope=(pid, vid))
    print("\nreadiness blockers:", [c["message"] for c in rep["checks"] if c["level"] == "blocker"])
    assert rep["passed"]
    v = Q.datasets.create_version(classes, "crops", *Q.workflow.readiness_context("classification"),
                                  task_type="classification", scope=(pid, vid))
    bases = Q.training.base_options("ultralytics_classify")
    assert bases and bases[-1][1]["type"] == "transfer"
    job = Q.training.start(v["version"], bases[-1][1], epochs=3, imgsz=96, batch=16, patience=0, threads=4,
                           name="identity-cls test", adapter_id="ultralytics_classify")
    t0 = time.time()
    while time.time() - t0 < 900:
        j = Q.training.get_job(job["id"]) if hasattr(Q.training, "get_job") else \
            json.loads((Q.training.dir / job["id"] / "job.json").read_text(encoding="utf-8"))
        if j["status"] not in ("queued", "running"):
            break
        time.sleep(3)
    log = (Q.training.dir / job["id"] / "train.log").read_text(encoding="utf-8", errors="replace")
    assert j["status"] == "completed", log[-2000:]
    m = Q.models.get_model(j["result_model_id"])
    assert m["status"] == "candidate" and m["adapter"] == "ultralytics_classify" and m["task_type"] == "classification"
    assert sorted(m["classes"]) == sorted(classes) and m["lineage"]["dataset_version"] == v["version"]
    assert Q.models.deployed_model("classification") is None                           # never auto-deployed
    ev = Q.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"]})
    print("\nclassification candidate (3 CPU epochs):", {c: (x["precision"], x["recall"]) for c, x in ev["per_class"].items()},
          ev["acceptance"]["status"], ev["acceptance"]["failures"][:3])
    assert ev["task_type"] == "classification" and set(ev["per_class"]) >= set(classes)
    assert ev["summary"]["images"] > 0 and ev["excluded"]["used_for_training"] == 0     # held-out = val + test


def test_poc2_detector_survives_extended_engine_class_list(P):
    """Regression: POC2's engine keeps ONE process-wide class list. After any non-POC2 model has been used in the
    process (platform classes appended), POC2's own Detector startup check failed for the 12-class POC2 model
    ("needs exactly the N frozen classes") - live and recorded-cycle runs broke. Now the platform detector adapter
    runs the same weights in that case."""
    from vision_platform.pipeline_adapter import ensure_classes
    from vision_platform.services.live_engine import build_pipeline
    poc2 = next(m for m in P.models.list_models() if m["md5"] == "0bdaab8de851aa7d7d76a6ad551333dc")
    ensure_classes(P.cfg, ["P1_3.6kw", "PK_EXTENDED_BY_ANOTHER_MODEL"])
    expected = {"P1_36KW": 1, "P5_SHARED": 1}
    pipe, blockers, mode = build_pipeline(P.cfg, poc2, P.models.weights_path(poc2["id"]), P.model_cache.get(poc2["id"]),
                                          expected, {"auto_finish_s": 0}, require_start=False)
    assert mode.startswith("platform detector"), mode
    pipe.process(np.zeros((480, 640, 3), np.uint8), 0.0)                 # runs, no startup-check failure


def test_six_class_experiment_targets_and_diagnosis_on_real_data(P):
    """The current six-class 3.6 kW configuration as REQUIREMENT DATA (no code): experiment minimum 140/30/30,
    recommended 490/105/105 per class. Readiness counts the real valid instances against it; a fresh evaluation
    of the real v4 detector is diagnosed from its own evidence."""
    p, v = next((p, v) for p, v in P.catalog.variants() if "P1_3.6kw" in P.datasets.variant_classes(p["id"], v["id"]))   # the 3.6 kW product (by its classes)
    s = P.catalog.save_requirement_set({"product_id": p["id"], "variant_id": v["id"], "task_type": "detection",
                                        "minimum": {"train": 140, "val": 30, "test": 30},
                                        "recommended": {"train": 490, "val": 105, "test": 105}},
                                       "six-class experiment", P.requirements.validate_set)
    assert len(P.requirements.set_classes(s)) == 6
    rep = P.datasets.readiness(P.datasets.variant_classes(p["id"], v["id"]), *P.workflow.readiness_context(),
                               scope=(p["id"], v["id"]))
    six = {f"P{i}_3.6kw" for i in range(1, 7)}
    rows = {r["class"]: r for r in rep["class_table"] if r["class"] in six}
    assert set(rows) == six
    # independent count from the valid annotations of the live data (the workspace grows over time)
    names = set(P.catalog.class_names())
    exp = {c: {"train": 0, "val": 0, "test": 0} for c in six}
    for m in P.datasets.list_images():
        a = P.datasets.get_annotation(m["id"])
        if not a or P.datasets.annotation_issues(m, a, names):
            continue
        for b in a["boxes"]:
            if b["class_name"] in exp:
                exp[b["class_name"]][m["split"]] += 1
    for c, r in rows.items():
        assert r["need_train"] == 140 and r["need_val"] == 30 and r["need_test"] == 30
        assert r["recommended"] == {"train": 490, "val": 105, "test": 105}
        assert (r["train"], r["val"], r["test"]) == (exp[c]["train"], exp[c]["val"], exp[c]["test"]), (c, r, exp[c])
        short = any(r[sp] < r[f"need_{sp}"] for sp in ("train", "val", "test")) or \
            r["sessions_train"] < r["need_sessions_train"] or r["sessions_eval"] < r["need_sessions_eval"]
        # targets (not mandatory): short -> WARNING with the actual counts, never BLOCKED
        assert r["status"] != "BLOCKED" and (not short or r["status"] == "WARNING"), (c, r)
        assert sum(r["images_split"].values()) > 0 and r["sessions_split"]["train"] >= 1
    # the real dataset trains with the data it has, unless a GENUINE defect blocks it (reported exactly)
    genuine = [c for c in rep["checks"] if c["level"] == "blocker"]
    assert rep["passed"] == (not genuine), genuine
    assert not [c for c in genuine if c["check"] in ("class coverage", "capture sessions", "recommended targets")]
    print("\ntraining:", rep["training_status"]["status"], "| production evidence:", rep["production_status"]["status"],
          "-", rep["production_status"]["message"])
    ver = P.datasets.create_version(None, "real data, targets as guidance", *P.workflow.readiness_context(),
                                    scope=(p["id"], v["id"]))
    assert ver["trainable"] == rep["passed"]
    # the same set with the minimum marked MANDATORY blocks with the exact per-class reason
    base = {"product_id": p["id"], "variant_id": v["id"], "task_type": "detection",
            "minimum": {"train": 140, "val": 30, "test": 30}, "recommended": {"train": 490, "val": 105, "test": 105}}
    P.catalog.save_requirement_set({**base, "minimum_mandatory": True}, "mandatory", P.requirements.validate_set)
    rep_m = P.datasets.readiness(P.datasets.variant_classes(p["id"], v["id"]), *P.workflow.readiness_context(),
                                 scope=(p["id"], v["id"]))
    if any(r["train"] < 140 or r["val"] < 30 or r["test"] < 30 for r in rows.values()):
        assert not rep_m["passed"] and any("MANDATORY" in b for b in rep_m["training_status"]["blockers"])
    P.catalog.save_requirement_set(base, "back to targets", P.requirements.validate_set)
    print("six-class targets:", {c: (r["train"], r["val"], r["test"]) for c, r in rows.items()})
    # unchanged production gates: the set did not touch acceptance
    assert P.requirements.for_class("P5_3.6kw")["acceptance"]["min_precision"] == 0.9
    ev = P.evaluation.run(V4, {"type": "dataset_version", "version": 2}, include_videos=False)
    d = P.diagnosis.diagnose(ev["id"])
    assert not d["approximate"]
    by = {}
    for f in d["findings"]:
        for c in f["classes"][:1]:
            by.setdefault(c, []).append(f["category"])
    print("diagnosis:", [(f["category"], f["title"]) for f in d["findings"]])
    assert ev["error_breakdown"]["P3_3.6kw"]["wrong_class"].get("P4_3.6kw", 0) > 0                 # audit finding
    # precision_recall_balance_v1: every class the rule fails (or that has ground truth but is never reported) is
    # diagnosed - balanced classes are not
    bad = {x["class"] for x in ev["acceptance"]["detection_acceptance"]["classes"]
           if x["status"] == "fail" or (x["status"] == "not_evaluated" and x["gt"] > 0)}
    print("balance:", {x["class"]: (x["status"], x["difference_pp"] and round(x["difference_pp"], 1))
                       for x in ev["acceptance"]["detection_acceptance"]["classes"]})
    assert bad and bad <= set(by), (bad, set(by))
    assert d["next_actions"][-1]["step"] == 7
