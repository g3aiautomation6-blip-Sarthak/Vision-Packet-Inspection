"""Product-isolated detection evaluation + the operator summary.

  * the identity specialist joins an evaluation only when the evaluated product's classes are declared for it;
    otherwise it is not in the path and the report carries no specialist / alias data of another product;
  * hidden-after-placement rules are per product (packet types are product-scoped);
  * the resolver offers only compatible models of the product and defaults to the independent test split;
  * the summary keeps validity / detection / inspection / approval apart: a genuine model failure stays visible,
    missing cycle evidence is "not measured", a configuration mismatch is "invalid".

Run:  python -m pytest tests/test_eval_isolation.py -q
"""
from pathlib import Path

from test_services import FakeCache, FakeModel, register_fake_model, write_images

ROOT = Path(__file__).resolve().parent.parent


class FakeSpecialist:
    """A specialist that acts ONLY on explicitly bound classes (like the POC2 P2/P3 one via aliases)."""
    kind, available, status, labels = "poc2_p2p3", True, "ok", ["P2", "P3"]

    def family_of(self, c, aliases):
        return {"P2": "P2", "P3": "P3"}.get((aliases or {}).get(c))

    def targets(self):
        return ["P2", "P3"]


def _two_products(p, tmp_path):
    cat = p.catalog
    big = cat.add_product("Big kit", code="big")
    small = cat.add_product("Small kit", code="small")
    B = (big["id"], big["variants"][0]["id"])
    S = (small["id"], small["variants"][0]["id"])
    b1, b2 = (cat.create_product_packet_type(B[0], c) for c in ("P2", "P6"))
    s1, s2 = (cat.create_product_packet_type(S[0], c) for c in ("P1", "P2"))
    cat.create_revision(*B, [{"packet_type_id": b1["id"]}, {"packet_type_id": b2["id"]}])
    cat.create_revision(*S, [{"packet_type_id": s1["id"]}, {"packet_type_id": s2["id"]}])
    cat.set_packet_type_placement(b2["id"], "hidden_after_placement", "big kit: P6 placed inside, then hidden")
    cat.set_specialist_alias(b1["id"], "P2", "big kit P2 is the specialist's P2", {"P2", "P3"})   # declared for BIG only
    box = lambda c, x: (c, x, 10, x + 30, 50)                                           # noqa: E731
    for name, sc, (c1, c2) in (("b", B, (b1, b2)), ("s", S, (s1, s2))):
        tags = {"product_id": sc[0], "variant_id": sc[1]}
        for split in ("train", "val", "test"):
            write_images(p, tmp_path, 3, lambda i: [box(c1["class_name"], 5), box(c2["class_name"], 60)],
                         {**tags, "group": f"{name}{split}"}, split)
    return B, S, (b1, b2), (s1, s2)


def test_specialist_only_for_products_declared_for_it(platform, tmp_path, monkeypatch):
    p = platform
    B, S, bpts, spts = _two_products(p, tmp_path)
    monkeypatch.setattr(p.evaluation, "specialist_handle", lambda sid="deployed": (FakeSpecialist(), {"id": "spec_x", "md5": "m", "adapter": "poc2_p2p3"}))
    p.evaluation.models = FakeCache(FakeModel(p))
    vs = p.datasets.create_version(None, "small", scope=S)
    m = register_fake_model(p, tmp_path, [x["class_name"] for x in spts], "small")
    rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": vs["version"], "splits": ["test"]},
                           include_videos=False)
    assert rep["pipeline"] == "YOLO only" and rep["specialist_id"] is None
    assert rep["specialist_aliases"] == {}                                     # no other product's mapping
    assert any("specialist not used" in n for n in rep["notes"])
    assert set(rep["per_class"]) == {x["class_name"] for x in spts}           # only this product's classes
    assert rep["acceptance"]["status"] != "NOT_EVALUATED"


def test_hidden_rules_are_per_product(platform, tmp_path):
    p = platform
    B, S, bpts, spts = _two_products(p, tmp_path)
    rb = p.catalog.placement_rules(p.catalog.list_revisions(*B)[-1], p.cfg)
    rs = p.catalog.placement_rules(p.catalog.list_revisions(*S)[-1], p.cfg)
    assert rb[bpts[1]["class_name"]]["mode"] == "hidden_after_placement"
    assert all(r["mode"] == "visible" for r in rs.values())                   # never inherited
    from vision_platform.services.live_engine import hidden_rule_overrides
    assert hidden_rule_overrides(p.catalog.expected_counts(p.catalog.list_revisions(*S)[-1]), rs, 0.6)[1] == []


def test_resolver_offers_only_compatible_models_and_prefers_test(platform, tmp_path):
    from vision_platform.services.eval_summary import resolve
    p = platform
    B, S, bpts, spts = _two_products(p, tmp_path)
    v = p.datasets.create_version(None, "small", scope=S)
    own = register_fake_model(p, tmp_path, [x["class_name"] for x in spts], "own")
    register_fake_model(p, tmp_path, [x["class_name"] for x in bpts], "other")            # big kit's classes
    register_fake_model(p, tmp_path, [spts[0]["class_name"]], "partial")                  # cannot see P2
    r = resolve(p, *S)
    assert [m["id"] for m in r["models"]] == [own["id"]]
    assert r["dataset_version"] == v["version"] and r["default_split"] == "test" and r["ready"]
    empty = p.catalog.add_product("New kit")
    r2 = resolve(p, empty["id"], empty["variants"][0]["id"])
    assert not r2["ready"] and r2["model"] is None and r2["problems"]


def test_summary_keeps_validity_detection_inspection_and_approval_apart(platform):
    from vision_platform.services.eval_summary import CYCLE_UNMEASURED, summarize
    p = platform
    base = {"model_id": None, "scope": {"type": "dataset_version", "version": 1, "splits": ["test"]}, "notes": [],
            "summary": {"images": 40, "cycle_metrics": {"available": False}}, "map": {"map50": 0.8, "per_class": {}},
            "per_class": {"A": {"gt": 20, "tp": 20, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0},
                          "B": {"gt": 20, "tp": 10, "fp": 0, "fn": 10, "precision": 1.0, "recall": 0.5}}}
    from vision_platform import acceptance_rules as AR
    fail = {**base, "acceptance": {"status": "FAIL", "passed": False, "rules_version": 3, "gates": [],
                                   "detection_acceptance": AR.evaluate(base["per_class"], ["A", "B"])}}
    s = summarize(p, fail)
    assert s["headline"].startswith("NEEDS ATTENTION") and "B: precision 100.0 % vs recall 50.0 %" in s["attention"]
    assert s["inspection"] == CYCLE_UNMEASURED and s["overall"]["recall"] == 0.75   # detection metrics still there
    assert "informational" in s["approval"]
    ok = {**base, "per_class": {"A": base["per_class"]["A"]}, "acceptance": {"status": "PASS", "passed": True, "rules_version": 3, "gates": [],
                                 "detection_acceptance": AR.evaluate({"A": base["per_class"]["A"]}, ["A"])}}
    assert summarize(p, ok)["headline"].startswith("GOOD")
    bad = {**base, "acceptance": {"status": "NOT_EVALUATED", "passed": False, "reason": "the model cannot output B",
                                  "gates": [{"next_step": "evaluate on its own product"}]}}
    s = summarize(p, bad)
    assert s["headline"].startswith("INSUFFICIENT DATA") and "cannot output B" in s["validity"]


def test_evaluation_page_is_product_data_run():
    html = (ROOT / "vision_platform/web/templates/evaluation.html").read_text(encoding="utf-8")
    js = (ROOT / "vision_platform/web/static/js/evaluation.js").read_text(encoding="utf-8")
    simple = js[js.index("async function renderSimple"):js.index("function summaryHtml")]
    assert 'id="simple"' in html and "s-prod" in simple and "s-split" in simple and "s-run" in simple
    assert "e-spec" not in simple and "specialist" not in simple.lower() and "class map" not in simple.lower()
    assert "/api/evaluation/resolve" in simple and 'value="test"' in simple
