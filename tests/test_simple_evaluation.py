"""Simple model evaluation (vision_platform/services/simple_eval.py): PASS / WARNING / FAIL from stored metrics.

  * precision-recall difference in percentage points; WARNING above 10 (exactly 10 passes), per class and overall;
  * missing metrics are N/A (never 0); a class present but never detected is a WARNING;
  * accuracy is N/A for detection; for classification it is flagged for REVIEW at >= 99.5 %, never "overfitting";
  * over/underfitting only from training evidence (curves / training-time validation mAP50);
  * FAIL only when the evaluation could not run or is invalid (NOT_EVALUATED, no images, other model file);
  * YOLO-only and the YOLO + MobileNet pipeline are listed separately; classes are whatever the report contains.

Run:  python -m pytest tests/test_simple_evaluation.py -q
"""
import pytest

from vision_platform.services.simple_eval import FAIL, PASS, WARNING, simple_result


def _rep(per, task="detection", acc_status="PASS", images=20, **kw):
    return {"task_type": task, "acceptance": {"status": acc_status}, "summary": {"images": images, **kw.pop("summary", {})},
            "per_class": per, "scope": {"type": "dataset_version", "version": 1, "splits": ["test"]}, **kw}


def _c(gt, tp, fp):
    return {"gt": gt, "tp": tp, "fp": fp, "fn": gt - tp}


def _metric(res, name):
    return next(m for m in res["metrics"] if m["metric"].startswith(name))


# ---------------------------------------------------------------- precision-recall difference (percentage points)
@pytest.mark.parametrize("tp, fp, gt, status", [
    (6, 4, 10, PASS),         # precision 60 %, recall 60 % -> 0 points
    (10, 0, 10, PASS),        # 100 / 100
    (9, 0, 10, PASS),         # 100 / 90 -> exactly 10 points passes
    (8, 0, 10, WARNING),      # 100 / 80 -> 20 points
    (3, 0, 4, WARNING),       # 100 / 75 -> 25 points (the real 3.6 kW P3 shape)
])
def test_difference_in_percentage_points(tp, fp, gt, status):
    r = simple_result(_rep({"PX": _c(gt, tp, fp)}), {})
    row = r["pipelines"][0]["classes"][0]
    assert row["difference_pp"] == pytest.approx(abs(tp / (tp + fp) - tp / gt) * 100)
    assert row["result"] == status and r["status"] == status
    assert _metric(r, "Precision-recall difference")["unit"] == "pp"


def test_one_unbalanced_class_warns_even_if_overall_is_balanced():
    per = {"A": _c(100, 100, 0), "B": _c(100, 100, 0), "C": _c(10, 8, 0)}       # C: 100 / 80
    r = simple_result(_rep(per), {})
    assert r["status"] == WARNING and _metric(r, "Precision-recall difference")["result"] == PASS
    assert any("C: precision 100.0 % vs recall 80.0 % - 20.0 points apart" in w for w in r["warnings"])


def test_threshold_is_configurable():
    per = {"A": _c(10, 9, 0)}                                                   # 10 points
    assert simple_result(_rep(per), {})["status"] == PASS
    cfg = {"simple_evaluation": {"max_precision_recall_difference_pp": 5}}
    assert simple_result(_rep(per), cfg)["status"] == WARNING


# ---------------------------------------------------------------- N/A and never detected
def test_missing_metrics_are_na_never_zero():
    r = simple_result(_rep({"A": _c(10, 10, 0), "EMPTY": _c(0, 0, 0)}), {})
    row = {x["class"]: x for x in r["pipelines"][0]["classes"]}["EMPTY"]
    assert row["result"] == "N/A" and row["precision"] is None and row["recall"] is None
    assert _metric(r, "mAP50")["result"] == "N/A" and _metric(r, "mAP50")["value"] is None   # no map in the report
    assert r["status"] == PASS


def test_never_detected_class_is_a_warning_not_a_fail():
    r = simple_result(_rep({"A": _c(10, 10, 0), "B": _c(5, 0, 0)}), {})
    row = {x["class"]: x for x in r["pipelines"][0]["classes"]}["B"]
    assert row["result"] == WARNING and row["precision"] is None and row["recall"] == 0.0
    assert r["status"] == WARNING and "B: never detected in 5 annotated instance(s)" in r["warnings"]


def test_detection_shows_map_and_no_accuracy():
    r = simple_result(_rep({"A": _c(10, 10, 0)}, map={"map50": 0.91, "map50_95": 0.62}), {})
    assert _metric(r, "mAP50")["value"] == 0.91 and _metric(r, "mAP50-95")["value"] == 0.62
    a = _metric(r, "Accuracy")
    assert a["value"] is None and a["result"] == "N/A"


# ---------------------------------------------------------------- accuracy (classification only)
@pytest.mark.parametrize("acc, status", [(0.95, PASS), (0.994, PASS), (0.995, WARNING), (1.0, WARNING)])
def test_classification_accuracy_flagged_for_review_not_overfitting(acc, status):
    r = simple_result(_rep({"A": _c(10, 10, 0)}, task="classification", summary={"count_agreement": acc}), {})
    a = _metric(r, "Accuracy (top-1)")
    assert a["result"] == status and r["status"] == status
    if status == WARNING:
        w = " ".join(r["warnings"])
        assert "review" in w and "not by itself a sign of overfitting" in w
    assert _metric(r, "Training fit")["result"] == "N/A"                    # accuracy never creates a fit warning


# ---------------------------------------------------------------- training fit only from training evidence
def test_training_fit_from_curves_and_training_validation():
    rep = _rep({"A": _c(10, 10, 0)}, map={"map50": 0.70})
    assert _metric(simple_result(rep, {}), "Training fit")["result"] == "N/A"
    assert simple_result(rep, {}, training_signals=[])["status"] == PASS
    r = simple_result(rep, {}, training_signals=[{"signal": "overfitting", "evidence": "val loss rising"}])
    assert r["status"] == WARNING and "overfitting: val loss rising" in r["warnings"]
    r = simple_result(rep, {}, training_val_map50=0.95)                     # 0.25 above this evaluation
    assert r["status"] == WARNING and any("possible overfitting" in w for w in r["warnings"])
    assert simple_result(rep, {}, training_val_map50=0.80)["status"] == PASS   # 0.10 gap is within fit_gap
    r = simple_result(rep, {}, training_signals=[{"signal": "too few epochs"}])  # not a fit signal
    assert r["status"] == PASS


# ---------------------------------------------------------------- FAIL only when the evaluation is invalid
def test_fail_cases():
    ok = {"A": _c(10, 10, 0)}
    r = simple_result({**_rep(ok, acc_status="NOT_EVALUATED"), "acceptance": {"status": "NOT_EVALUATED",
                                                                              "reason": "model cannot output B"}}, {})
    assert r["status"] == FAIL and "cannot output B" in r["reason"]
    assert simple_result(_rep(ok, images=0), {})["status"] == FAIL
    assert simple_result(_rep({}), {})["status"] == FAIL
    rep = _rep(ok, model_md5="a" * 32)
    assert simple_result(rep, {}, model_md5="b" * 32)["status"] == FAIL     # another model file was evaluated
    assert simple_result(rep, {}, model_md5="a" * 32)["status"] == PASS
    r = simple_result(_rep({"A": _c(10, 0, 0), "B": _c(4, 0, 0)}), {})     # objects present, nothing detected
    assert r["status"] == FAIL and "no detection at all" in r["reason"]
    # a stored acceptance FAIL (old gate) is NOT a simple FAIL - the metrics decide
    assert simple_result(_rep(ok, acc_status="FAIL"), {})["status"] == PASS


# ---------------------------------------------------------------- pipelines and dynamic classes
def test_yolo_only_and_mobilenet_pipeline_listed_separately():
    det = {"P3": _c(8, 6, 0)}                                               # YOLO alone: 100 / 75
    both = {"P3": _c(8, 8, 0)}                                              # with the verifier: 100 / 100
    r = simple_result(_rep(both, per_class_detector=det, specialist_id="spec_x", pipeline="YOLO + MobileNet"), {})
    assert [p["name"] for p in r["pipelines"]] == ["YOLO only", "YOLO + MobileNet"]
    assert r["pipelines"][0]["classes"][0]["result"] == WARNING and r["pipelines"][1]["classes"][0]["result"] == PASS
    assert any(w.startswith("YOLO only P3") for w in r["warnings"])
    r = simple_result(_rep(both), {})                                       # no specialist configured
    assert [p["name"] for p in r["pipelines"]] == ["YOLO only"]


def test_any_product_classes_are_used_as_given():
    per = {"widget_screw_M4": _c(12, 12, 0), "kit-9 gasket": _c(7, 7, 0), "Ω label": _c(3, 3, 0)}
    r = simple_result(_rep(per), {})
    assert {x["class"] for x in r["pipelines"][0]["classes"]} == set(per) and r["status"] == PASS


# ---------------------------------------------------------------- imported POC2 model: best_epoch is a plain number
def test_best_epoch_record_tolerates_imported_models():
    from vision_platform.services.diagnostics import best_epoch_record
    assert best_epoch_record({"training_metrics": {"best_epoch": 87}}) == {"epoch": 87}          # POC2 bootstrap
    assert best_epoch_record({"training_metrics": {"best_epoch": {"epoch": 3, "mAP50": 0.9}}})["mAP50"] == 0.9
    assert best_epoch_record({"training_metrics": {}}) == {} and best_epoch_record(None) == {}


def test_registry_policy_with_an_imported_poc2_style_model(platform, tmp_path):
    """GET /api/models/<id> crashed ('int' object has no attribute 'get') for the POC2 detector before the fix."""
    from test_services import register_fake_model
    p = platform
    m = register_fake_model(p, tmp_path, ["A"], "poc2like")
    rec = p.models.get_model(m["id"])
    rec["training_metrics"] = {"source": "POC2", "best_epoch": 87}
    rec["origin"] = {**(rec.get("origin") or {}), "training_job_id": "job_missing"}
    p.models._save(rec)
    rep = {"id": "eval_x", "model_id": m["id"], "task_type": "detection", "acceptance": {"status": "PASS"},
           "summary": {"images": 5}, "per_class": {"A": _c(5, 5, 0)}, "scope": {"type": "dataset_version", "version": 1}}
    assert p.policy.simple_for(p.models.get_model(m["id"]), rep)["status"] == PASS
    assert p.policy.eligibility(m["id"], reports=[rep])["state"] == "CANDIDATE" and p.policy.eligibility(m["id"], reports=[rep])["eligible"]
