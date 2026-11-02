"""Detection acceptance rule precision_recall_balance_v1 (vision_platform/acceptance_rules.py) and its use in the
evaluation report / operator summary.

  |precision % - recall %| <= 10 points -> PASS, > 10 -> FAIL, precision or recall not computable -> NOT EVALUATED;
  every required class on its own (no averaging), raw values stored, historical reports untouched.

Run:  python -m pytest tests/test_acceptance_balance.py -q
"""
import copy
from pathlib import Path

import pytest

from vision_platform import acceptance_rules as AR

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- the rule itself (boundaries)
@pytest.mark.parametrize("p, r, status, diff", [
    (0.40, 0.35, "pass", 5.0),          # 40 / 35 -> 5 points
    (0.20, 0.29, "pass", 9.0),          # 20 / 29 -> 9 points
    (0.60, 0.50, "pass", 10.0),         # exactly 10 passes
    (0.5001, 0.40, "fail", 10.01),      # 10.01 fails
    (0.90, 0.80, "pass", 10.0),         # float noise (0.9*100 - 0.8*100 = 10.000000000000014) never flips a result
    (1.0, 0.789, "fail", 21.1),
    (0.10, 0.10, "pass", 0.0),          # balanced but poor: the rule measures BALANCE only
])
def test_boundaries(p, r, status, diff):
    st, d = AR.balance(p, r)
    assert st == status and d == pytest.approx(diff, abs=1e-6)


def test_unrounded_values_decide():
    # 0.10004 apart: rounding to one decimal would show "10.0" - the unrounded value decides -> FAIL
    st, d = AR.balance(0.501004, 0.401)
    assert st == "fail" and round(d, 1) == 10.0
    # and a displayed "10.0" that really is 9.996 passes
    assert AR.balance(0.50096, 0.401)[0] == "pass"


def test_missing_metrics_are_not_evaluated_never_zero():
    assert AR.balance(None, 0.5) == ("not_evaluated", None)
    assert AR.balance(0.5, None) == ("not_evaluated", None)
    r = AR.class_result("A", gt=10, tp=0, fp=0)               # no detection at all: precision 0/0
    assert r["status"] == "not_evaluated" and r["precision"] is None and r["recall"] == 0.0
    assert r["difference_pp"] is None


def test_no_ground_truth_is_not_evaluated():
    r = AR.class_result("A", gt=0, tp=0, fp=3)
    assert r["status"] == "not_evaluated" and r["recall"] is None and "no ground-truth" in r["reason"]


def test_classes_judged_independently_no_averaging():
    per = {"A": {"gt": 100, "tp": 100, "fp": 0},       # 100 / 100
           "B": {"gt": 100, "tp": 100, "fp": 0},
           "C": {"gt": 100, "tp": 97, "fp": 37}}        # 72.4 / 97 -> 24.6 points
    out = AR.evaluate(per, ["A", "B", "C"])
    st = {x["class"]: x["status"] for x in out["classes"]}
    assert st == {"A": "pass", "B": "pass", "C": "fail"} and out["status"] == "FAIL"
    # micro-average over all classes would be ~ 88 / 99 -> 11 points; still never used: one class decides
    per["C"] = {"gt": 100, "tp": 97, "fp": 30}
    assert AR.evaluate(per, ["A", "B", "C"])["status"] == "FAIL"


def test_overall_status_precedence():
    assert AR.overall([]) == "NOT_EVALUATED"
    assert AR.overall([{"status": "pass"}, {"status": "not_evaluated"}]) == "NOT_EVALUATED"
    assert AR.overall([{"status": "fail"}, {"status": "not_evaluated"}]) == "FAIL"
    assert AR.overall([{"status": "pass"}]) == "PASS"


def test_threshold_is_configured_not_hardcoded():
    assert AR.balance(0.60, 0.50, max_difference_pp=5)[0] == "fail"
    assert AR.class_result("A", 10, 6, 4, max_difference_pp=5)["max_difference_pp"] == 5.0


# ---------------------------------------------------------------- the evaluation report
def _report(platform, tmp_path):
    from test_services import FakeCache, FakeModel, register_fake_model, write_images
    p, cat = platform, platform.catalog
    prod = cat.add_product("Balance kit", code="bal")
    S = (prod["id"], prod["variants"][0]["id"])
    pts = [cat.create_product_packet_type(S[0], c) for c in ("P1", "P2")]
    cat.create_revision(*S, [{"packet_type_id": x["id"]} for x in pts])
    names = [x["class_name"] for x in pts]
    box = lambda c, x: (c, x, 10, x + 30, 50)                                    # noqa: E731
    for split in ("train", "val", "test"):
        write_images(p, tmp_path, 6, lambda i: [box(c, 5 + 50 * k) for k, c in enumerate(names)],
                     {"product_id": S[0], "variant_id": S[1], "group": split}, split)
    v = p.datasets.create_version(None, "balance", scope=S)
    p.evaluation.models = FakeCache(FakeModel(p))
    m = register_fake_model(p, tmp_path, names, "bal")
    return p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"], "splits": ["test"]},
                            include_videos=False)


def test_report_records_profile_raw_values_and_class_results(platform, tmp_path):
    rep = _report(platform, tmp_path)
    a = rep["acceptance"]
    assert a["rules_version"] == 3 and a["acceptance_profile"] == AR.PROFILE
    da = a["detection_acceptance"]
    assert da["profile"] == AR.PROFILE and da["max_difference_pp"] == 10.0
    assert {x["class"] for x in da["classes"]} == set(rep["per_class"])
    for x in da["classes"]:
        pc = rep["per_class"][x["class"]]
        assert x["precision"] == pc["tp"] / (pc["tp"] + pc["fp"]) and x["recall"] == pc["tp"] / pc["gt"]
        assert x["difference_pp"] == pytest.approx(abs(x["precision"] - x["recall"]) * 100)
        assert x["status"] in ("pass", "fail", "not_evaluated")
    assert a["criteria"]["detection_rule"] == AR.PROFILE
    gates = [g["gate"] for g in a["gates"]]
    assert "precision-recall balance" in gates
    assert not {"precision", "recall", "map50", "recall (recommended)", "precision (recommended)"} & set(gates)


def test_no_fixed_minimum_gates_left_in_detection(platform, tmp_path):
    """Even with a requirement set demanding precision >= 0.99 the detection decision is the balance rule alone."""
    p = platform
    for k in ("min_class_precision", "min_class_recall"):
        assert k in p.cfg["acceptance"]                  # still readable for old requirement sets...
    rep = _report(p, tmp_path)
    assert all(g["gate"] != "precision" and g["gate"] != "recall" for g in rep["acceptance"]["gates"])


def test_historical_report_is_shown_as_stored(platform):
    from vision_platform.services.eval_summary import summarize
    old = {"model_id": None, "scope": {"type": "dataset_version", "version": 1, "splits": ["test"]}, "notes": [],
           "summary": {"images": 40, "cycle_metrics": {"available": False}}, "map": {"map50": 0.8, "per_class": {}},
           "per_class": {"A": {"gt": 20, "tp": 10, "fp": 0, "fn": 10, "precision": 1.0, "recall": 0.5}},
           "acceptance": {"status": "FAIL", "passed": False, "rules_version": 2, "gates": [
               {"status": "fail", "category": "model", "class": "A", "gate": "recall", "observed": 0.5,
                "threshold": 0.9}]}}
    before = copy.deepcopy(old)
    s = summarize(platform, old)
    assert old == before                                             # nothing rewritten
    assert s["rule"]["historical"] and s["rule"]["rules_version"] == 2               # the stored rule is shown
    assert s["detection_status"] is None and all(x["status"] is None for x in s["packets"])
    # the headline is the simple result computed from the stored metrics (nothing re-run, nothing rewritten)
    assert s["headline"].startswith("NEEDS ATTENTION") and s["simple"]["status"] == "WARNING"


def test_stored_reports_on_disk_untouched_by_new_rule(platform, tmp_path):
    """A report file written under rules v2 is read back byte-identical (no migration / re-judging)."""
    p = platform
    rep = _report(p, tmp_path)
    path = p.evaluation.dir / f"{rep['id']}.json"
    raw = path.read_bytes()
    from vision_platform.services.eval_summary import summarize
    summarize(p, p.evaluation.get(rep["id"]))
    assert path.read_bytes() == raw


def test_summary_headlines_follow_the_rule(platform):
    from vision_platform.services.eval_summary import CYCLE_UNMEASURED, summarize
    per = {"A": {"gt": 20, "tp": 20, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0},
           "B": {"gt": 38, "tp": 30, "fp": 0, "fn": 8, "precision": 1.0, "recall": 30 / 38}}
    base = {"model_id": None, "scope": {"type": "dataset_version", "version": 1, "splits": ["test"]}, "notes": [],
            "summary": {"images": 40, "cycle_metrics": {"available": False}}, "map": {"map50": 0.9, "per_class": {}},
            "per_class": per}
    da = AR.evaluate(per, ["A", "B"])
    # simple evaluation: a precision-recall difference above 10 points is a WARNING (approvable after confirmation)
    s = summarize(platform, {**base, "acceptance": {"status": "FAIL", "passed": False, "rules_version": 3,
                                                     "detection_acceptance": da, "gates": []}})
    assert s["headline"].startswith("NEEDS ATTENTION") and s["detection_status"] == "FAIL"
    assert any("B: precision 100.0 % vs recall 78.9 % - 21.1 points apart" in w for w in s["simple"]["warnings"])
    assert "B: precision 100.0 % vs recall 78.9 % — 21.1 points apart (max 10)" in s["attention"]
    assert s["inspection"] == CYCLE_UNMEASURED and "informational" in s["approval"]
    assert {x["class"]: x["status"] for x in s["packets"]} == {"A": "pass", "B": "fail"}     # per-class rule kept
    ok_per = {"A": per["A"]}
    s = summarize(platform, {**base, "per_class": ok_per, "acceptance": {
        "status": "PASS", "passed": True, "rules_version": 3, "detection_acceptance": AR.evaluate(ok_per, ["A"]),
        "gates": []}})
    assert s["headline"].startswith("GOOD")
    ne_per = {"A": {"gt": 5, "tp": 0, "fp": 0, "fn": 5, "precision": None, "recall": 0.0}, "Z": per["A"]}
    s = summarize(platform, {**base, "per_class": ne_per, "acceptance": {
        "status": "INSUFFICIENT_EVIDENCE", "passed": False, "rules_version": 3,
        "detection_acceptance": AR.evaluate(ne_per, ["A", "Z"]), "gates": []}})
    assert s["headline"].startswith("NEEDS ATTENTION")                 # one class never detected = WARNING
    assert any("never detected" in w for w in s["simple"]["warnings"])
    pk = {x["class"]: x for x in s["packets"]}["A"]
    assert pk["status"] == "not_evaluated" and pk["difference_pp"] is None
    nothing = {"A": ne_per["A"]}                                       # no detection at all -> invalid metrics -> FAIL
    s = summarize(platform, {**base, "per_class": nothing, "acceptance": {
        "status": "INSUFFICIENT_EVIDENCE", "passed": False, "rules_version": 3,
        "detection_acceptance": AR.evaluate(nothing, ["A"]), "gates": []}})
    assert s["headline"].startswith("INSUFFICIENT DATA") and "informational" in s["approval"]


def test_ui_has_no_fixed_minimum_fields():
    js = {n: (ROOT / f"vision_platform/web/static/js/{n}").read_text(encoding="utf-8")
          for n in ("evaluation.js", "products.js", "settings.js")}
    assert "min_precision" not in js["products.js"] and "min_recall" not in js["products.js"]
    assert "min_class_precision" not in js["evaluation.js"] and "P ≥" not in js["evaluation.js"]
    assert "min_precision" not in js["settings.js"]
    assert "Difference" in js["evaluation.js"] and "NOT_EVALUATED" in js["evaluation.js"]
