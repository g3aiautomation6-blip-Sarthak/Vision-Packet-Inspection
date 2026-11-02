"""Evaluation outcomes (rules v3: detection classes judged by precision_recall_balance_v1): PASS / PASS_WITH_WARNINGS / FAIL / INSUFFICIENT_EVIDENCE / NOT_EVALUATED, decision
gates with thresholds + sources + intervals, Layer A (detector, mAP) and Layer B (inspection decisions).
Synthetic images and scripted predictors (SIMULATED - they prove the evaluation logic, not any model's accuracy).

Run:  python -m pytest tests/test_evaluation_gates.py -q
"""
import json
from pathlib import Path

import pytest

from conftest import own

from test_services import FakeCache, make_catalog, register_fake_model, write_images
from test_web_api import j, post, web  # noqa: F401  (fixture)
from vision_platform.services.inference import read_image

BOTH = lambda i: [("PK_A", 10, 10, 60, 60), ("PK_B", 80, 20, 150, 100)]          # noqa: E731


class Model:
    """Predicts each dataset image's ground truth, transformed by fn(image_meta, predictions) -> predictions."""

    def __init__(self, p, fn=None, conf=0.9, boom=False):
        self.p, self.fn, self.conf, self.boom = p, fn, conf, boom
        self.index = {}
        for m in p.datasets.list_images():
            img = read_image(p.datasets.root / "images" / m["file"])
            self.index[hash(img.tobytes())] = m

    def predict(self, img, conf=None):
        if self.boom:
            raise RuntimeError("inference runtime crashed")
        m = self.index.get(hash(img.tobytes()))
        if m is None:
            return []
        a = self.p.datasets.get_annotation(m["id"])
        out = [{"class_name": b["class_name"], "conf": self.conf, "box": [b["x1"], b["y1"], b["x2"], b["y2"]]}
               for b in a["boxes"]]
        out = self.fn(m, out) if self.fn else out
        return [x for x in out if conf is None or x["conf"] >= conf]


def _setup(p, tmp_path, n_eval=40, recipe=False, eval_split="val", group="e", fn_images=BOTH):
    cat, a, b, pid, vid = make_catalog(p)
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    train = write_images(p, tmp_path, 4, BOTH, {**tags, "group": "t"}, "train")
    ev = write_images(p, tmp_path, n_eval, fn_images, {**tags, "group": group}, eval_split)
    if recipe:
        cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
        cat.submit(pid, vid, 1)
    v = p.datasets.create_version(["PK_A", "PK_B"])
    sha = [p.datasets.get_meta(i)["sha1"] for i in train]
    return cat, pid, vid, v, train, ev, sha


def _model(p, tmp_path, sha, name="m", classes=("PK_A", "PK_B")):
    w = tmp_path / f"{name}.pt"
    w.write_bytes(name.encode() * 16)
    return p.models.register(w, name, {"type": "trained"}, classes=list(classes), training_image_sha1=sha)


def _run(p, m, v, **scope):
    return p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"], **scope})


def _gate(rep, gate, cls=None):
    return next(g for g in rep["acceptance"]["gates"] if g["gate"] == gate and g.get("class") == cls)


# 1. every mandatory gate met on enough independent data -> PASS (nothing approved automatically)
def test_model_meeting_all_mandatory_gates_passes(platform, tmp_path):
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(Model(p))
    rep = _run(p, m, v)
    a = rep["acceptance"]
    assert a["status"] == "PASS" and a["passed"] and a["rules_version"] == 3, a["reason"]
    assert all(g["status"] == "pass" for g in a["gates"])
    r = _gate(rep, "precision-recall balance", "PK_B")
    assert (r["n"], r["observed"], r["threshold"]) == (40, 0.0, 10.0) and r["source"] == "precision_recall_balance_v1"
    assert r["balance"]["precision"] == 1.0 and r["balance"]["recall"] == 1.0 and r["balance"]["status"] == "pass"
    assert rep["layer_a"]["map"]["map50"] == 1.0 and rep["layer_a"]["map"]["map50_95"] == 1.0
    assert rep["layer_a"]["gt_per_class"] == {"PK_A": 40, "PK_B": 40}
    assert p.models.get_model(m["id"])["status"] == "candidate"                        # never auto-approved


# 2. recommended precision / recall targets are no longer detection gates (precision_recall_balance_v1 decides);
#    a warning still needs an explicit acknowledgement before approval
def test_recommended_target_alone_is_a_warning(platform, tmp_path):
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, recipe=True)
    p.catalog.save_requirement_set({"product_id": pid, "variant_id": vid, "task_type": "detection",
                                    "acceptance": {"recommended_recall": 0.99}}, "stretch target",
                                   p.requirements.validate_set)
    miss = ev[0]
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(Model(p, lambda mm, ps: [x for x in ps if not (
        mm["id"] == miss and x["class_name"] == "PK_B")]))
    rep = _run(p, m, v)
    a = rep["acceptance"]
    assert not [g for g in a["gates"] if g["gate"] in ("recall (recommended)", "recall", "precision")]
    b = _gate(rep, "precision-recall balance", "PK_B")
    assert b["status"] == "pass" and b["observed"] == pytest.approx(2.5)          # 100 % vs 97.5 %
    assert a["failures"] == [] and a["passed"]
    # Model Check: diagnostic warnings (e.g. untested recipe scenarios) are not check warnings; metrics in range -> GOOD
    assert rep["simple"]["status"] == "PASS" and rep["simple"]["check"] == "GOOD" and rep["simple"]["warnings"] == []
    p.models.approve(m["id"], "looks fine", rep)
    assert p.models.get_model(m["id"])["decisions"][-1]["model_check_status"] == "PASS"


# 3. precision and recall more than 10 points apart -> FAIL (explained); a class never reported -> NOT EVALUATED
def test_mandatory_threshold_failure_is_explained(platform, tmp_path):
    from vision_platform.services.models import ModelError
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path)
    miss = set(ev[:10])                                                          # PK_B missed on 10 of 40 images
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(Model(p, lambda mm, ps: [x for x in ps if not (
        mm["id"] in miss and x["class_name"] == "PK_B")]))
    rep = _run(p, m, v)
    a = rep["acceptance"]
    assert a["status"] == "FAIL" and not a["passed"]
    g = _gate(rep, "precision-recall balance", "PK_B")
    assert g["status"] == "fail" and g["observed"] == pytest.approx(25.0) and g["n"] == 40
    assert g["category"] == "model" and g["next_step"] and "misses" in g["next_step"]
    assert any("PK_B: precision 100.0 % vs recall 75.0 %: 25.0 points apart" in f for f in a["failures"])
    assert _gate(rep, "precision-recall balance", "PK_A")["status"] == "pass"    # judged on its own
    da = a["detection_acceptance"]
    assert da["status"] == "FAIL" and {x["class"]: x["status"] for x in da["classes"]} == {"PK_A": "pass",
                                                                                          "PK_B": "fail"}
    # Model Check: the 25-point gap is NEEDS ATTENTION - informational, approval is still the user's click
    assert rep["simple"]["check"] == "NEEDS ATTENTION" and any("PK_B" in w for w in rep["simple"]["warnings"])
    assert p.models.approve(m["id"], "please", rep)["status"] == "approved"
    # never reported at all: precision 0/0 is NOT EVALUATED (never treated as 0)
    p.evaluation.models = FakeCache(Model(p, lambda mm, ps: [x for x in ps if x["class_name"] != "PK_B"]))
    rep = _run(p, _model(p, tmp_path, sha, "blind"), v)
    g = _gate(rep, "precision-recall balance", "PK_B")
    assert g["status"] == "insufficient" and g["balance"]["status"] == "not_evaluated"
    assert g["balance"]["precision"] is None and g["balance"]["recall"] == 0.0 and g["category"] == "model"
    assert rep["acceptance"]["status"] == "INSUFFICIENT_EVIDENCE" and not rep["acceptance"]["passed"]
    assert rep["layer_a"]["per_class"]["PK_B"]["fn"] == 40 and rep["confusion"]["PK_B"]["(none)"] == 40


def test_below_threshold_on_few_samples_is_insufficient_not_fail(platform, tmp_path):
    """Few samples: the balance result is reported as computed (no interval softens it); too few held-out instances
    is separate EVIDENCE that blocks approval."""
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=4)
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(Model(p, lambda mm, ps: [x for x in ps if not (
        mm["id"] == ev[0] and x["class_name"] == "PK_A")]))
    p.cfg["acceptance"]["min_eval_instances_per_class"] = 5
    from vision_platform.requirements import Requirements
    p.evaluation.requirements = Requirements(p.cfg, p.catalog)
    rep = _run(p, m, v)
    g = _gate(rep, "precision-recall balance", "PK_A")
    assert g["observed"] == pytest.approx(25.0) and g["status"] == "fail" and not g.get("interval")
    e = _gate(rep, "evaluation instances", "PK_A")
    assert e["status"] == "insufficient" and e["observed"] == 4 and e["category"] == "data"
    assert rep["acceptance"]["status"] == "FAIL" and not rep["acceptance"]["passed"]
    assert rep["acceptance"]["detection_acceptance"]["classes"][1]["status"] == "pass"     # PK_B


# 4. technical / configuration / data problems -> NOT_EVALUATED or INSUFFICIENT_EVIDENCE, never a model FAIL
def test_unmeasurable_evaluations_are_not_performance_failures(platform, tmp_path):
    from vision_platform.services.models import ModelError
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=6)
    # (a) inference crashes
    m = _model(p, tmp_path, sha, "crash")
    p.evaluation.models = FakeCache(Model(p, boom=True))
    rep = _run(p, m, v)
    assert rep["acceptance"]["status"] == "NOT_EVALUATED" and rep["acceptance"]["category"] == "technical"
    assert "inference runtime crashed" in rep["acceptance"]["reason"] and rep["acceptance"]["failures"] == []
    assert p.models.get_model(m["id"])["evaluations"][-1]["status"] == "NOT_EVALUATED"      # kept in history
    assert rep["simple"]["check"] == "INSUFFICIENT DATA" and p.models.get_model(m["id"])["status"] == "candidate"
    # (b) weights changed on disk
    p.evaluation.models = FakeCache(Model(p))
    m2 = _model(p, tmp_path, sha, "tampered")
    p.models.weights_path(m2["id"]).write_bytes(b"something else")
    rep = _run(p, m2, v)
    assert rep["acceptance"]["status"] == "NOT_EVALUATED" and "md5" in rep["acceptance"]["reason"]
    # (c) the model's class names do not map to the dataset's classes
    m3 = _model(p, tmp_path, sha, "foreign", classes=("OTHER_1", "OTHER_2"))
    rep = _run(p, m3, v)
    assert rep["acceptance"]["status"] == "NOT_EVALUATED" and rep["acceptance"]["category"] == "configuration"
    assert "mapping" in rep["acceptance"]["next_step"]
    # (d) a class without held-out instances -> NOT EVALUATED for it (insufficient evidence), not FAIL
    for i in ev:
        a = p.datasets.get_annotation(i)
        p.datasets.save_annotation(i, [b for b in a["boxes"] if b["class_name"] != "PK_B"],
                                   expected_revision=a["revision"])
    v2 = p.datasets.create_version(["PK_A", "PK_B"])
    m4 = _model(p, tmp_path, sha, "fine")
    rep = _run(p, m4, v2)
    g = _gate(rep, "precision-recall balance", "PK_B")
    assert g["status"] == "insufficient" and g["n"] == 0 and g["category"] == "data" and g["observed"] is None
    assert g["balance"]["status"] == "not_evaluated" and g["balance"]["recall"] is None
    assert rep["acceptance"]["status"] == "INSUFFICIENT_EVIDENCE" and rep["acceptance"]["failures"] == []
    assert rep["layer_a"]["map"]["per_class"].get("PK_B", {}).get("map50") is None      # no metric invented


# 7. leakage is detected and excluded - it never turns into a model failure
def test_leakage_excluded_not_counted_as_failure(platform, tmp_path):
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=6, group="t")       # SAME recording as training
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(Model(p, lambda mm, ps: []))                       # would fail if evaluated
    rep = _run(p, m, v)
    assert rep["excluded"]["same_recording_as_training"] == 6 and rep["summary"]["images"] == 0
    a = rep["acceptance"]
    assert a["status"] == "NOT_EVALUATED" and a["failures"] == []
    assert _gate(rep, "held-out data")["category"] == "data"
    assert any("same recording" in q["message"] for q in rep["data_quality"])


# 5. per-class metrics follow the model's class mapping (index-based, like the YOLO adapter)
class _IndexedPredictor:
    task_type = "detection"

    def __init__(self, record, path):
        self.script = json.loads(Path(path).read_text(encoding="utf-8"))
        self.names = list(record["classes"])             # output index -> CURRENT platform name (as DetectPredictor)

    def predict(self, img, conf=None):
        return [{"class_name": self.names[k], "conf": c, "box": b}
                for k, c, b in self.script["by_image"].get(str(hash(img.tobytes())), [])
                if conf is None or c >= conf]


def _register_indexed():
    from vision_platform.adapters import ADAPTERS, ModelAdapter, register_adapter

    class Indexed(ModelAdapter):
        id, label, task_type = "test_indexed_detect", "TEST indexed detector (simulated)", "detection"
        suffixes, weights_name, trainable = (".json",), "weights.json", False

        def read_classes(self, path):
            return json.loads(Path(path).read_text(encoding="utf-8"))["classes"]

        def load(self, record, path, cfg):
            return _IndexedPredictor(record, path)
    if "test_indexed_detect" not in ADAPTERS:
        register_adapter(Indexed())


def test_per_class_metrics_use_the_declared_output_mapping(platform, tmp_path):
    from vision_platform.services.models import ModelError
    _register_indexed()
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=8)
    idx = {"PK_A": 0, "PK_B": 1}                         # the foreign model calls PK_A "ALPHA" and PK_B "BETA"
    by = {}
    for m_ in p.datasets.list_images():
        img = read_image(p.datasets.root / "images" / m_["file"])
        by[str(hash(img.tobytes()))] = [[idx[b["class_name"]], 0.9, [b["x1"], b["y1"], b["x2"], b["y2"]]]
                                        for b in p.datasets.get_annotation(m_["id"])["boxes"]]
    f = tmp_path / "foreign.json"
    f.write_text(json.dumps({"classes": ["ALPHA", "BETA"], "by_image": by}), encoding="utf-8")
    m = p.models.register(f, "foreign", {"type": "trained"}, adapter="test_indexed_detect", training_image_sha1=sha)
    assert _run(p, m, v)["acceptance"]["status"] == "NOT_EVALUATED"                   # names do not map
    with pytest.raises(ModelError, match="unknown platform class"):
        p.models.set_output_mapping(m["id"], {"ALPHA": "NOPE"}, "x", p.catalog.class_names())
    with pytest.raises(ModelError, match="same class"):
        p.models.set_output_mapping(m["id"], {"ALPHA": "PK_A", "BETA": "PK_A"}, "x", p.catalog.class_names())
    with pytest.raises(ModelError, match="reason"):
        p.models.set_output_mapping(m["id"], {"ALPHA": "PK_A"}, "", p.catalog.class_names())
    # a WRONG mapping is measured as what it is: every PK_A reported as PK_B and vice versa
    p.models.set_output_mapping(m["id"], {"ALPHA": "PK_B", "BETA": "PK_A"}, "wrong on purpose", p.catalog.class_names())
    p.model_cache.forget(m["id"])
    rep = _run(p, m, v)
    assert rep["per_class"]["PK_A"]["tp"] == 0 and rep["confusion"]["PK_A"].get("PK_B") == 8
    # precision 0 % and recall 0 %: BALANCED, so precision_recall_balance_v1 does not fail it - the rule measures
    # balance, not accuracy; the values are stored and the operator summary shows a caution
    b = _gate(rep, "precision-recall balance", "PK_A")["balance"]
    assert (b["precision"], b["recall"], b["status"]) == (0.0, 0.0, "pass")
    from vision_platform.services.eval_summary import summarize
    assert any(x.startswith("Caution:") and "precision 0.0 %" in x for x in summarize(p, rep)["limitations"])
    # the correct mapping -> per-class metrics under the platform's names
    p.models.set_output_mapping(m["id"], {"ALPHA": "PK_A", "BETA": "PK_B"}, "vendor class table", p.catalog.class_names())
    p.model_cache.forget(m["id"])
    rep = _run(p, m, v)
    assert rep["per_class"]["PK_A"]["tp"] == 8 and rep["per_class"]["PK_B"]["tp"] == 8
    assert rep["acceptance"]["passed"]
    rec = p.models.get_model(m["id"])
    assert rec["weights_classes"] == ["ALPHA", "BETA"] and rec["classes"] == ["PK_A", "PK_B"]
    assert [x["reason"] for x in rec["class_mappings"]] == ["wrong on purpose", "vendor class table"]


# 6. confidence and IoU thresholds are applied consistently (operating point vs mAP)
def test_confidence_and_iou_applied_consistently(platform, tmp_path):
    from vision_platform.requirements import Requirements
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=10)

    def fn(mm, ps):
        out = []
        for x in ps:
            if x["class_name"] == "PK_B":
                x = {**x, "conf": 0.35}                                                # below the operating conf 0.4
            else:
                x = {**x, "box": [x["box"][0] + 20, x["box"][1], x["box"][2] + 20, x["box"][3]]}   # IoU 0.43 < 0.5
            out.append(x)
        return out
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(Model(p, fn))
    rep = _run(p, m, v)
    assert rep["params"]["conf"] == 0.4 and rep["params"]["iou"] == 0.5
    assert rep["per_class"]["PK_B"]["tp"] == 0 and rep["error_breakdown"]["PK_B"]["below_threshold"] == 10
    assert rep["per_class"]["PK_A"]["tp"] == 0 and rep["error_breakdown"]["PK_A"]["localisation"] == 10
    mp = rep["layer_a"]["map"]["per_class"]
    assert mp["PK_B"]["map50"] == 1.0                     # mAP ranks every confidence: the boxes are right
    assert mp["PK_A"]["map50"] == 0.0                     # IoU 0.43 never matches at 0.50 ... 0.95
    assert rep["layer_a"]["operating_point"]["conf"] == 0.4
    # a changed operating point is a configuration change, recorded in the next report (never silent)
    p.cfg["acceptance"]["conf"], p.cfg["acceptance"]["iou"] = 0.3, 0.4
    p.evaluation.requirements = Requirements(p.cfg, p.catalog)
    rep2 = _run(p, m, v)
    assert rep2["params"]["conf"] == 0.3 and rep2["params"]["iou"] == 0.4
    assert rep2["per_class"]["PK_B"]["tp"] == 10 and rep2["per_class"]["PK_A"]["tp"] == 10
    assert rep2["acceptance"]["criteria"]["conf"] == 0.3


# 8. Layer B: missing / duplicate / complete cases through the recipe rules
def test_inspection_decisions_missing_duplicate_and_false_pass(platform, tmp_path):
    p = platform
    cat, a, b, pid, vid = make_catalog(p)
    tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
    train = write_images(p, tmp_path, 4, BOTH, {**tags, "group": "t"}, "train")
    write_images(p, tmp_path, 6, BOTH, {**tags, "group": "c"}, "val")                          # complete
    miss = write_images(p, tmp_path, 3, lambda i: [("PK_A", 10, 10, 60, 60)], {**tags, "group": "m"}, "test")
    p.datasets.update_tags(miss, scenario="missing")                 # labelled inspection cases (not partial images)
    dup = write_images(p, tmp_path, 2, lambda i: [("PK_A", 5, 5, 40, 40), ("PK_A", 45, 45, 75, 75),
                                                  ("PK_B", 80, 20, 150, 100)], {**tags, "group": "d"}, "test")
    cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
    cat.submit(pid, vid, 1)
    v = p.datasets.create_version(["PK_A", "PK_B"])
    sha = [p.datasets.get_meta(i)["sha1"] for i in train]
    m = _model(p, tmp_path, sha)
    p.evaluation.models = FakeCache(Model(p))
    I = _run(p, m, v)["inspection"]
    assert I["complete_accepted"] == {"cases": 6, "correct": 6, "uncertain": 0, "false_pass": 0, "false_fail": 0,
                                      "blocked": 0, "evidence": "available"}
    assert I["missing_packet"]["cases"] == 3 and I["missing_packet"]["right_reason"] == 3
    assert I["duplicate_packet"]["cases"] == 2 and I["duplicate_packet"]["right_reason"] == 2
    assert I["false_pass"] == 0 and I["defects_identified_correctly"] == 5
    # a model that never sees PK_B: complete -> false FAIL; the missing cases (PK_B truly absent) FAIL for the right
    # reason; the duplicate case FAILs, but for the WRONG reason (it reports PK_B missing, not the extra PK_A)
    p.evaluation.models = FakeCache(Model(p, lambda mm, ps: [x for x in ps if x["class_name"] != "PK_B"]))
    I = _run(p, m, v)["inspection"]
    assert I["complete_accepted"]["false_fail"] == 6 and I["false_fail"] == 6
    assert I["missing_packet"]["right_reason"] == 3
    assert I["duplicate_packet"]["correct"] == 2 and I["duplicate_packet"]["right_reason"] == 0
    # a model that merges the duplicate -> FALSE PASS -> mandatory FAIL
    def merge(mm, ps):
        if mm["id"] in dup:
            seen, out = set(), []
            for x in ps:
                if x["class_name"] not in seen:
                    seen.add(x["class_name"])
                    out.append(x)
            return out
        return ps
    p.evaluation.models = FakeCache(Model(p, merge))
    rep = _run(p, m, v)
    assert rep["inspection"]["false_pass"] == 2 and rep["inspection"]["duplicate_packet"]["false_pass"] == 2
    g = _gate(rep, "false PASS verdicts")
    assert g["status"] == "fail" and g["observed"] == 2 and rep["acceptance"]["status"] == "FAIL"


# 9. different products / variants -> their own evaluation profiles
def test_products_use_their_own_evaluation_profiles(platform, tmp_path):
    p = platform
    cat = p.catalog
    strict, loose = cat.add_product("Strict kit"), cat.add_product("Loose kit")
    a = cat.add_packet_type("A", "a", "PK_A", product_id=strict["id"])
    b = cat.add_packet_type("B", "b", "PK_B", product_id=strict["id"])
    own(cat, loose["id"], a, b, reason="test: the same packets, judged with another profile")
    ids = {}
    for prod in (strict, loose):
        pid, vid = prod["id"], prod["variants"][0]["id"]
        cat.set_variant_classes(pid, vid, ["PK_A", "PK_B"], "test")
        tags = {"product_id": pid, "variant_id": vid, "packet_type_ids": [a["id"], b["id"]]}
        ids[pid] = write_images(p, tmp_path, 40, BOTH, {**tags, "group": "e" + pid}, "val")
        cat.create_revision(pid, vid, [{"packet_type_id": a["id"]}, {"packet_type_id": b["id"]}])
        cat.submit(pid, vid, 1)
    p.catalog.save_requirement_set({"product_id": strict["id"], "task_type": "detection",
                                    "acceptance": {"min_recall": 0.99}}, "safety-critical kit",
                                   p.requirements.validate_set)
    m = register_fake_model(p, tmp_path, ["PK_A", "PK_B"])
    # the same model misses PK_B on 2 of 40 images of each product (recall 0.95)
    drop = set(ids[strict["id"]][:2] + ids[loose["id"]][:2])
    p.evaluation.models = FakeCache(Model(p, lambda mm, ps: [x for x in ps if not (
        mm["id"] in drop and x["class_name"] == "PK_B")]))

    def run(prod):
        return p.evaluation.run(m["id"], {"type": "recipe", "product_id": prod["id"],
                                          "variant_id": prod["variants"][0]["id"], "revision": 1}, include_videos=False)
    rs, rl = run(strict), run(loose)
    # detection is judged by precision_recall_balance_v1 for every product: a product's old min_recall does not gate
    gs, gl = _gate(rs, "precision-recall balance", "PK_B"), _gate(rl, "precision-recall balance", "PK_B")
    assert gs["observed"] == gl["observed"] == pytest.approx(5.0) and gs["status"] == gl["status"] == "pass"
    assert not [g for g in rs["acceptance"]["gates"] if g["gate"] == "recall"]
    assert rs["requirements"]["PK_B"]["acceptance"]["min_recall"] == 0.99      # recorded, not a detection gate
    # a requirement set can still never WEAKEN a governed value (validation unchanged)
    from vision_platform.services.catalog import CatalogError
    with pytest.raises(CatalogError, match="WEAKEN"):
        p.catalog.save_requirement_set({"product_id": loose["id"], "task_type": "detection",
                                        "acceptance": {"min_recall": 0.5}}, "x", p.requirements.validate_set)


# history: rules-v1 reports are kept unchanged and only mapped for display
def test_legacy_reports_are_preserved_and_mapped(platform):
    from vision_platform.services.evaluation import outcome_of
    assert outcome_of({"status": "VALIDATED", "passed": True}) == "PASS"
    assert outcome_of({"status": "FAILED", "passed": False}) == "FAIL"
    assert outcome_of({"status": "BLOCKED", "passed": False}) == "INSUFFICIENT_EVIDENCE"
    assert outcome_of({"status": "PASS_WITH_WARNINGS", "passed": True}) == "PASS_WITH_WARNINGS"


# web: the evaluation list / model view expose the outcome; output mapping through the API
def test_api_outcomes_and_output_mapping(web, tmp_path):
    app, c, p = web
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=6)
    m = _model(p, tmp_path, sha, classes=("OTHER_1", "OTHER_2"))
    p.evaluation.models = FakeCache(Model(p))
    _run(p, m, v)
    lst = j(c.get("/api/evaluations"))["data"]
    assert lst[0]["status"] == "NOT_EVALUATED" and lst[0]["passed"] is False
    r = post(c, f"/api/models/{m['id']}/output-mapping", {"mapping": {"OTHER_1": "PK_A", "OTHER_2": "PK_B"},
                                                         "reason": "same objects"})
    assert r.status_code == 200, r.get_json()
    assert j(c.get(f"/api/models/{m['id']}"))["data"]["classes"] == ["PK_A", "PK_B"]
    assert post(c, f"/api/models/{m['id']}/output-mapping", {"mapping": "nope", "reason": "x"}).status_code == 400
    r = post(c, "/api/evaluations", {"model_id": m["id"], "scope": {"type": "dataset_version", "version": v["version"],
                                                                     "splits": ["train"]}})
    assert r.status_code == 400                                         # never evaluate on training data
