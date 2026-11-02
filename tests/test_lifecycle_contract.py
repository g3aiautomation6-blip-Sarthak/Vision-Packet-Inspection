"""Evaluation contract + registry policy + dataset-version integrity + diagnostics (services/lifecycle.py,
integrity.py, diagnostics.py). Synthetic data and scripted detectors, generic class names - nothing product-specific.

Run:  python -m pytest tests/test_lifecycle_contract.py -q
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_evaluation_gates import Model, _model, _run, _setup
from test_services import FakeCache, write_images
from test_web_api import j, post, web  # noqa: F401  (fixture)
from vision_platform.services import lifecycle as LC
from vision_platform.services.diagnostics import f1_table, threshold_sweep, training_diagnosis
from vision_platform.services.integrity import version_integrity
from vision_platform.services.models import ModelError

ROOT = Path(__file__).resolve().parent.parent


def _fail(p, ev):
    miss = set(ev[:10])                                               # second class missed on 10 of 40 images
    return FakeCache(Model(p, lambda mm, ps: [x for x in ps if not (mm["id"] in miss and x["class_name"] == "PK_B")]))


# ==================================================================== 1. metrics + manifest
def test_manifest_types_failure_kinds_and_metrics(platform, tmp_path):
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    p.evaluation.models = _fail(p, ev)
    m = _model(p, tmp_path, sha)
    r = _run(p, m, v)
    mf = r["manifest"]
    assert mf["model"]["md5"] == m["md5"] and mf["model"]["class_map_version"] == LC.class_map_version(m["classes"])
    assert mf["dataset"]["version"] == v["version"] and mf["profile"]["acceptance_profile"] == "precision_recall_balance_v1"
    assert mf["operating_point"]["conf"] == r["params"]["conf"] and "IoU" in mf["operating_point"]["matching"]
    assert r["run"]["seq"] and len(r["run"]["finished_at"]) > 19 and mf["fingerprint"]
    assert r["evaluation_types"]["A_detector"]["status"] == "measured"
    assert r["evaluation_types"]["D_cycle"]["status"] == "NOT EVALUATED"                 # never inferred
    assert r["evaluation_types"]["C_combined"]["status"].startswith("not applicable")
    g = next(x for x in r["acceptance"]["gates"] if x["gate"] == "precision-recall balance" and x["class"] == "PK_B")
    assert g["status"] == "fail" and g["failure_kind"] == "model_failure"
    # F1 / threshold sweep agree with the saved counts at the operating point (sweep never changes the result)
    f = r["diagnostics"]["f1_detector"]["PK_B"]
    assert (f["tp"], f["fn"]) == (30, 10) and f["f1"] == pytest.approx(2 * 1.0 * 0.75 / 1.75)
    op = next(x for x in r["diagnostics"]["threshold_sweep"]["classes"]["PK_B"] if x["operating_point"])
    d = r["per_class_detector"]["PK_B"]
    assert (op["tp"], op["fp"], op["fn"]) == (d["tp"], d["fp"], d["fn"]) and op["balance"] == "fail"
    assert r["acceptance"]["status"] == "FAIL"                                          # unchanged by diagnostics
    # a configuration error is an invalid evaluation, not a model failure
    foreign = _model(p, tmp_path, sha, "foreign", classes=("OTHER_1", "OTHER_2"))
    bad = _run(p, foreign, v)
    assert bad["acceptance"]["gates"][0]["failure_kind"] == "invalid_evaluation" and bad["manifest"]["fingerprint"]


def test_metric_functions_on_synthetic_counts():
    t = f1_table({"X": {"tp": 8, "fp": 2, "fn": 0}, "Y": {"tp": 0, "fp": 0, "fn": 4}})
    assert t["X"]["precision"] == 0.8 and t["X"]["recall"] == 1.0 and t["X"]["f1"] == pytest.approx(16 / 18)
    assert t["Y"]["precision"] is None and t["Y"]["f1"] is None                          # undefined, not 0
    store = {"X": {"n_gt": 3, "preds": [(0.9, [True]), (0.6, [True]), (0.3, [False]), (0.2, [True])]}}
    sw = threshold_sweep(store, ["X"], [0.1, 0.5], 0.4)["classes"]["X"]
    assert [(x["conf"], x["tp"], x["fp"], x["fn"]) for x in sw] == [(0.1, 3, 1, 0), (0.4, 2, 0, 1), (0.5, 2, 0, 1)]


# ==================================================================== 2. registry policy
def test_policy_states_and_latest_evidence(web, tmp_path):
    """The latest Model Check is shown (newest by the precise run stamp) but never decides: every candidate can be
    approved, with or without a check, whatever its result."""
    app, c, p = web
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    p.evaluation.models = FakeCache(Model(p))
    m = _model(p, tmp_path, sha)
    el = p.policy.eligibility(m["id"])
    assert el["state"] == LC.CANDIDATE and el["eligible"] and el["evidence"] is None and not el["blockers"]
    good = _run(p, m, v)
    el = p.policy.eligibility(m["id"])
    assert el["eligible"] and el["evidence"]["id"] == good["id"] and el["evidence"]["check"] == "GOOD"
    p.evaluation.models = _fail(p, ev)
    bad = _run(p, m, v)                                    # newer result with a 25-point gap, precise run stamp
    assert LC.order_key(bad) > LC.order_key(good)
    el = p.policy.eligibility(m["id"])
    assert el["evidence"]["id"] == bad["id"] and el["evidence"]["check"] == "NEEDS ATTENTION" and el["eligible"]
    assert not el["requires_acknowledgement"] and any("PK_B" in w for w in el["warnings"])
    api = j(c.get(f"/api/models/{m['id']}"))["data"]["eligibility"]
    assert api["state"] == el["state"] and api["eligible"] is True                     # one decision everywhere
    out = j(post(c, f"/api/models/{m['id']}/approve", {}))["data"]
    assert out["status"] == "approved" and out["decisions"][-1]["model_check_id"] == bad["id"]
    el = p.policy.eligibility(m["id"])
    assert el["state"] == LC.APPROVED and not el["eligible"]                           # approved once


def test_legacy_same_second_ordering_and_changed_file_after_approval(web, tmp_path):
    app, c, p = web
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    p.evaluation.models = FakeCache(Model(p))
    m = _model(p, tmp_path, sha)
    good = _run(p, m, v)
    bad = json.loads(json.dumps(good))
    for rep in (good, bad):                                # legacy reports: 1-second stamp, no sequence
        rep.pop("run", None)
        rep["finished_at"] = "2026-01-01T10:00:00"
    bad["id"] = "eval_legacy_conflict"
    bad["acceptance"]["status"] = "NOT_EVALUATED"
    el = p.policy.eligibility(m["id"], reports=[good, bad])
    assert el["evidence"]["id"] == "eval_legacy_conflict" and el["evidence"]["check"] == "INSUFFICIENT DATA"
    assert el["eligible"]                                  # deterministic order; the check never blocks approval
    # approval records the model file; deployment refuses a model file changed afterwards
    m3 = _model(p, tmp_path, sha, "m3")
    r3 = _run(p, m3, v)
    out = j(post(c, f"/api/models/{m3['id']}/approve", {}))["data"]
    d = out["decisions"][-1]
    assert d["model_md5"] == m3["md5"] and d["model_check_id"] == r3["id"] and d["model_check_status"] == "PASS"
    rec = p.models.get_model(m3["id"])
    rec["md5"] = "f" * 32
    p.models._save(rec)
    with pytest.raises(ModelError, match="changed after approval"):
        p.models.deploy(m3["id"], "go")


# ==================================================================== 3. dataset-version integrity
def _named(p, tmp_path, names_splits, tags, box=("PK_A", 5, 5, 40, 40)):
    files = []
    for name, split in names_splits:
        img = np.random.randint(0, 255, (60, 80, 3), np.uint8)
        f = tmp_path / name
        cv2.imwrite(str(f), img)
        ids = p.datasets.import_images([f], tags, split)["imported"]
        p.datasets.save_annotation(ids[0], [dict(zip(("class_name", "x1", "y1", "x2", "y2"), box))], expected_revision=None)
        files.append(ids[0])
    return files


def test_integrity_detects_leakage_kinds_and_unverified_independence(platform, tmp_path):
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=6)
    it = version_integrity(p.datasets, p.catalog, p.cfg, v["version"])
    assert it["independence"] in ("verified", "unverified")
    tags = {"product_id": pid, "variant_id": vid}
    # frames of one video and one capture burst on both sides; no group metadata
    _named(p, tmp_path, [("lineA_frame_000010.png", "train"), ("lineA_frame_000025.png", "test"),
                         ("WIN_20260101_10_00_01_Pro.png", "train"), ("WIN_20260101_10_00_04_Pro.png", "test")], tags)
    v2 = p.datasets.create_version(["PK_A", "PK_B"])
    it = version_integrity(p.datasets, p.catalog, p.cfg, v2["version"])
    assert it["independence"] == "violated" and {"video", "capture burst"} <= set(it["leakage"])
    assert any(f["check"] == "capture-session metadata" for f in it["findings"])
    # a recording group spanning splits; an identical image in two splits (corrupted version file)
    one = p.datasets.list_images(split="test")[0]["id"]
    p.datasets.update_tags([one], group="t")                           # "t" = the training images' group
    v3 = p.datasets.create_version(["PK_A", "PK_B"])
    vf = p.datasets.root / "versions" / f"v{v3['version']:04d}.json"
    data = json.loads(vf.read_text(encoding="utf-8"))
    tr = next(x for x in data["images"] if x["split"] == "train")
    te = next(x for x in data["images"] if x["split"] == "test")
    te["sha1"] = tr["sha1"]
    vf.write_text(json.dumps(data), encoding="utf-8")
    it = version_integrity(p.datasets, p.catalog, p.cfg, v3["version"])
    assert "recording group" in it["leakage"] and "identical images" in it["leakage"] and it["blockers"] >= 1


def test_integrity_counts_imbalance_and_evaluation_instances(platform, tmp_path):
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=1)
    tags = {"product_id": pid, "variant_id": vid, "group": "extra"}
    write_images(p, tmp_path, 12, lambda i: [("PK_A", 10, 10, 60, 60)], tags, "train")
    v2 = p.datasets.create_version(["PK_A", "PK_B"])
    p.cfg["acceptance"]["min_eval_instances_per_class"] = 5
    it = version_integrity(p.datasets, p.catalog, p.cfg, v2["version"])
    assert it["counts"]["train"]["PK_A"] == 16 and it["imbalance_ratio"] == 4.0
    checks = {f["check"] for f in it["findings"]}
    assert "class imbalance" in checks and "val evidence" in checks


# ==================================================================== 4. training diagnosis
def _curves(train_cls, val_cls, maps):
    return [{"epoch": i + 1, "train_cls": a, "val_cls": b, "map50": c, "train_box": None, "val_box": None,
             "precision": None, "recall": None, "map50_95": None, "acc": None} for i, (a, b, c) in
            enumerate(zip(train_cls, val_cls, maps))]


def test_training_diagnosis_signals(platform):
    cfg = platform.cfg
    n = 30
    over = _curves([1.0 - 0.03 * i for i in range(n)], [1.0 - 0.05 * i if i < 10 else 0.5 + 0.03 * (i - 10) for i in range(n)],
                   [0.6 + 0.01 * min(i, 10) for i in range(n)])
    s = {x["signal"] for x in training_diagnosis(over, cfg, best_epoch=10)["signals"]}
    assert "overfitting" in s
    under = _curves([1.0 - 0.001 * i for i in range(n)], [1.0] * n, [0.1 + 0.005 * i for i in range(n)])
    assert "underfitting" in {x["signal"] for x in training_diagnosis(under, cfg)["signals"]}
    unstable = _curves([1.0 - 0.02 * i for i in range(n)], [0.8] * n, [0.6 + (0.15 if i % 2 else 0) for i in range(n)])
    assert "unstable validation" in {x["signal"] for x in training_diagnosis(unstable, cfg)["signals"]}
    good = _curves([1.0 - 0.02 * i for i in range(n)], [1.0 - 0.015 * i for i in range(n)], [0.5 + 0.015 * i if i < 20 else 0.8 for i in range(n)])
    assert [x["signal"] for x in training_diagnosis(good, cfg)["signals"]] == ["no training problem detected"]
    assert training_diagnosis(good[:3], cfg)["signals"][0]["signal"] == "insufficient evidence"


# ==================================================================== 5. UI shows the policy only
def test_ui_uses_the_server_policy():
    js = (ROOT / "vision_platform/web/static/js/models.js").read_text(encoding="utf-8")
    assert "passingDV" not in js and "m.eligibility" in js and "data-ack" not in js
    assert "lifecycleHtml(EL)" in js and "/diagnostics" in js and "deployToProduct" in js and "/deploy-targets" in js
    ev = (ROOT / "vision_platform/web/static/js/evaluation.js").read_text(encoding="utf-8")
    assert "function diagnosticsHtml" in ev and "evaluation_types" in ev
    rd = (ROOT / "vision_platform/web/static/js/readiness.js").read_text(encoding="utf-8")
    assert "/integrity" in rd and "data-integrity" in rd
