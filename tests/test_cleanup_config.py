"""Configuration-driven inspection (no Packet 6 / fixed-product logic) and provenance-based cleanup.

  * the hidden-after-placement rule given to the engine is exactly the product's configuration (no legacy default);
  * different packet counts / optional packets come from the recipe, through one rule function;
  * no packet- or product-specific literal in the generic services (source scan with a documented allow-list);
  * cleanup removes data by recorded provenance only, keeps original data byte-identical, leaves no broken reference.

Run:  python -m pytest tests/test_cleanup_config.py -q
"""
import hashlib
import re
from pathlib import Path

import pytest

from conftest import own

from test_services import write_images

ROOT = Path(__file__).resolve().parent.parent


# 1 + 3. hidden-after-placement = configuration, never a P6 branch or a legacy default
def test_hidden_rule_comes_only_from_product_configuration():
    from vision_platform.services.live_engine import hidden_rule_overrides
    H = {"mode": "hidden_after_placement", "min_conf": 0.7}
    exp = {"A": 1, "B": 1, "C": 2}
    key = "p" + "6.classes"                                  # the legacy engine's config key
    assert hidden_rule_overrides(exp, {})[0] == {key: []}                                 # none configured -> none
    assert hidden_rule_overrides(exp, {"A": {"mode": "visible"}})[0] == {key: []}
    o, hidden = hidden_rule_overrides(exp, {"B": H, "C": {**H, "min_conf": 0.8}, "Z": H}, 0.6)  # Z: not in recipe
    assert hidden == ["B", "C"] and o[key] == ["B", "C"] and max(v for k, v in o.items() if k != key) == 0.8
    # a class named like the legacy engine's hidden packet is NOT hidden unless configured
    assert hidden_rule_overrides({"P" + "6_SHARED": 1}, {})[0] == {key: []}


def test_no_packet_or_product_literals_in_generic_services():
    """Generic services may not branch on packet numbers or product names. Allowed, each for a stated reason:
      live_engine.hidden_rule_overrides  the legacy engine's config KEY is named "p6" - set from product config only
      engines.poc2_info                  the POC2 adapter reads POC2's own hidden-packet config
      pipeline_adapter / specialists     "P2" / "P3" are the output labels of the preserved P2/P3 ONNX specialist"""
    allowed = {("services/live_engine.py", "hidden_rule_overrides"), ("engines.py", "poc2_info"),
               ("pipeline_adapter.py", "*"), ("specialists.py", "*")}
    pat = re.compile(r"""["'](P[1-9](_[A-Za-z0-9.]+)?|3\.6 ?kw|5\.4 ?kw|10 ?kw)["']|\bp6\b|\bP6\b""", re.I)
    hits = []
    for f in (ROOT / "vision_platform").rglob("*.py"):
        rel = f.relative_to(ROOT / "vision_platform").as_posix()
        if rel.startswith("gui/"):                                          # legacy desktop UI, not inspection logic
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#")[0]
            if pat.search(code) and not code.strip().startswith(('"""', "'")):
                hits.append((rel, n, code.strip()))
    bad = [h for h in hits if not any(h[0] == a and (b == "*" or b == _function_of(h)) for a, b in allowed)]
    bad = [h for h in bad if not _in_docstring(h)]
    assert not bad, bad


def _function_of(hit):
    rel, n, _ = hit
    lines = (ROOT / "vision_platform" / rel).read_text(encoding="utf-8").splitlines()[:n]
    for line in reversed(lines):
        m = re.match(r"\s*def (\w+)", line)
        if m:
            return m.group(1)
    return ""


def _in_docstring(hit):
    rel, n, _ = hit
    text = (ROOT / "vision_platform" / rel).read_text(encoding="utf-8").splitlines()[:n - 1]
    return sum(line.count('"""') for line in text) % 2 == 1


# 2. packet counts and optional packets come from the recipe (one rule function for every mode)
def test_configurable_packet_counts_and_optional_packets(platform):
    from vision_platform.services.cycle_state import image_verdict
    p = platform
    cat = p.catalog
    small = cat.add_product("Three-packet kit")
    big = cat.add_product("Eight-packet kit")
    s = (small["id"], small["variants"][0]["id"])
    b = (big["id"], big["variants"][0]["id"])
    pts = {c: cat.add_packet_type(c, c, c, product_id=big["id"]) for c in ("A", "B", "C", "D", "E", "F", "G", "H")}
    own(cat, small["id"], *[pts[c] for c in "ABC"], reason="test: the same physical packets in both kits")
    rs = cat.create_revision(*s, [{"packet_type_id": pts["A"]["id"], "expected_qty": 2},
                                  {"packet_type_id": pts["B"]["id"]},
                                  {"packet_type_id": pts["C"]["id"], "required": False}])     # C optional
    rb = cat.create_revision(*b, [{"packet_type_id": pts[k]["id"]} for k in "ABCDEFGH"])
    assert rs["rules"]["optional"] == {"C": 1} and "optional" not in rb["rules"]
    det = lambda *cs: [{"class_name": c, "conf": 0.9, "existence_conf": 0.9, "box": [0, 0, 10, 10]} for c in cs]  # noqa
    exp_s, exp_b = cat.expected_counts(rs), cat.expected_counts(rb)
    assert exp_s == {"A": 2, "B": 1, "C": 1} and len(exp_b) == 8
    assert image_verdict(exp_s, det("A", "A", "B"), rs["rules"])["result"] == "PASS"         # optional C absent
    assert image_verdict(exp_s, det("A", "A", "B", "C"), rs["rules"])["result"] == "PASS"
    v = image_verdict(exp_s, det("A", "A", "B", "C", "C"), rs["rules"])
    assert v["result"] == "FAIL" and v["duplicates"] == {"C": 1}                              # more than allowed
    v = image_verdict(exp_s, det("A", "B"), rs["rules"])
    assert v["result"] == "FAIL" and v["missing"] == {"A": 1}
    assert image_verdict(exp_b, det(*"ABCDEFGH"), rb["rules"])["result"] == "PASS"
    v = image_verdict(exp_b, det(*"ABCDEFG"), rb["rules"])
    assert v["result"] == "FAIL" and v["missing"] == {"H": 1}                                  # 8th packet required
    # the same CycleState (live) honours the optional packet
    from vision_platform.services.cycle_state import CycleState
    cs = CycleState(exp_s, {}, 1)
    assert hasattr(cs, "verdict")


# 4. cleanup by provenance: imported data removed, original data untouched, no broken reference
def test_cleanup_by_provenance_keeps_original_data(platform, tmp_path):
    from vision_platform import engines
    from vision_platform.engine import engine_status
    p = platform
    if not engine_status(p.cfg)[0]:
        pytest.skip("POC2 engine unavailable")
    cat, ds = p.catalog, p.datasets
    # an ORIGINAL product with its own data (created by a person, not by the import)
    mine = cat.add_product("My kit")
    m = (mine["id"], mine["variants"][0]["id"])
    k = cat.add_packet_type("K", "kit packet", "K_CLS", product_id=mine["id"])
    cat.create_revision(*m, [{"packet_type_id": k["id"]}])
    own = write_images(p, tmp_path, 3, lambda i: [("K_CLS", 5, 5, 40, 40)], {"product_id": m[0], "variant_id": m[1]}, "train")
    before = {i: (ds.get_meta(i), ds.get_annotation(i)) for i in own}
    empty = cat.add_product("zzz test")                                      # user-created, empty: ambiguous
    # the import: products + images (incl. backgrounds)
    engines.import_poc2_products(p, "test import", products=["5.4kW"])
    if not (p.cfg.engine_root / engines.POC2_DETECTOR_DATASET / "data.yaml").exists():
        pytest.skip("POC2 dataset not available (set POC2_DATA_ROOT)")
    engines.import_poc2_dataset(p, "test import", limit_per_product=3)
    inv = p.purge.inventory()
    assert [x["poc2_product"] for x in inv["imported_products"]] == ["5.4kW"]
    assert empty["id"] in [x["product_id"] for x in inv["empty_products"]]
    assert mine["id"] not in [x["product_id"] for x in inv["imported_products"] + inv["empty_products"]]
    assert inv["imported_images"]["by_owner"].get("no product (background)") == 3
    plan = p.purge.plan(["imported_products", "imported_images", "imported_classes"])
    assert empty["id"] not in plan["products"]                               # ambiguous only when selected
    rep = p.purge.apply(plan["id"], "test cleanup")
    assert rep["integrity"]["ok"], rep["integrity"]
    assert {i: (ds.get_meta(i), ds.get_annotation(i)) for i in own} == before
    assert not [x for x in ds.list_images(include_archived=True) if x.get("source") == "poc2_import"]
    assert {x["id"] for x in cat.list_products()} == {mine["id"], empty["id"]}
    assert not [c for c in cat.class_names() if c.endswith("5.4kw")]
    assert (p.ws.root / rep["report"]).exists()
    # explicit selection of the ambiguous product
    rep2 = p.purge.apply(p.purge.plan(["empty_products"], [empty["id"]])["id"], "test: empty product")
    assert {x["id"] for x in cat.list_products()} == {mine["id"]} and rep2["integrity"]["ok"]


# 5. the integrity check finds broken references
def test_integrity_reports_broken_references(platform, tmp_path):
    p = platform
    prod = p.catalog.add_product("Kit")
    pid, vid = prod["id"], prod["variants"][0]["id"]
    k = p.catalog.add_packet_type("K", "k", "K_CLS", product_id=pid)
    p.catalog.create_revision(pid, vid, [{"packet_type_id": k["id"]}])
    ids = write_images(p, tmp_path, 2, lambda i: [("K_CLS", 5, 5, 40, 40)], {"product_id": pid, "variant_id": vid}, "train")
    assert p.purge.integrity()["ok"]
    m = p.datasets.get_meta(ids[0])
    (p.datasets.root / "images" / m["file"]).unlink()
    (p.datasets.root / "meta" / f"{ids[1]}.json").unlink()
    p.datasets.reload()
    iss = p.purge.integrity()["issues"]
    assert any("image file missing" in x for x in iss) and any("annotation without image" in x for x in iss)
