"""Product-centric data: the legacy annotated detector dataset (POC2 yolo_dataset_v2) imported into each product's
dataset - boxes exact, classes mapped to the product's own packets, split / capture group / provenance kept,
idempotent, source untouched - and usable by the normal platform workflows. Fast: a few real images per product.

Run:  python -m pytest tests/test_product_data.py -q
The whole dataset (1380 images) is checked by the real-data smoke test (README: product data import)."""
import hashlib
from collections import Counter
from pathlib import Path

import pytest

from test_web_api import j, post, web  # noqa: F401  (fixture)

N = 6                                              # manifest rows per product in the fast tests


@pytest.fixture
def eng_ok(platform):
    from vision_platform.engine import engine_status
    ok, msg = engine_status(platform.cfg)
    if not ok:
        pytest.skip(f"POC2 engine unavailable: {msg}")
    from vision_platform import engines
    if not (Path(platform.cfg.engine_root) / engines.POC2_DETECTOR_DATASET / "data.yaml").exists():
        pytest.skip("POC2 dataset not available (set POC2_DATA_ROOT)")
    return platform


def _setup(p, n=N):
    from vision_platform import engines
    prods = {r["poc2_product"]: r for r in engines.import_poc2_products(p, "test: product configurations")}
    rep = engines.import_poc2_dataset(p, "test: annotated product images", limit_per_product=n)
    return prods, rep


def _src(p):
    from vision_platform import engines
    return Path(p.cfg.engine_root) / engines.POC2_DETECTOR_DATASET


def test_imported_images_belong_to_their_products_with_exact_boxes(eng_ok):
    from packet_vision.products import PRODUCTS
    from vision_platform import engines
    p = eng_ok
    prods, rep = _setup(p)
    assert not rep["refused"], rep["refused"]
    names = engines.poc2_classes(p.cfg)
    by_product = Counter()
    for m in p.datasets.list_images():
        pv = m["provenance"]
        assert m["source"] == "poc2_import" and pv["source"] == "POC2 yolo_dataset_v2"
        a = p.datasets.get_annotation(m["id"])
        src = [ln.split() for ln in (_src(p) / pv["source_label"]).read_text().splitlines() if ln.strip()]
        assert len(src) == len(a["boxes"]) == len(pv["poc2_classes"])
        assert a["status"] == ("annotated" if src else "negative")
        if pv["poc2_product"] is None:                                   # background: shared negative, no product
            assert m["product_id"] is None and not src
            continue
        key = next(k for k in PRODUCTS if k.lower() == pv["poc2_product"])
        r = prods[key]
        assert (m["product_id"], m["variant_id"]) == (r["product_id"], r["variant_id"])
        by_product[m["product_id"]] += 1
        rev = p.catalog.get_revision(r["product_id"], r["variant_id"], r["revision"])
        to_engine = engines.class_map(p.catalog, rev, engines.POC2)
        for s, b, pc in zip(src, a["boxes"], pv["poc2_classes"]):
            assert names[int(s[0])] == pc                                 # the source class, recorded
            assert to_engine[b["class_name"]] == pc                       # the product's own class for it
            cx, cy, bw, bh = map(float, s[1:])
            got = ((b["x1"] + b["x2"]) / 2 / m["width"], (b["y1"] + b["y2"]) / 2 / m["height"],
                   (b["x2"] - b["x1"]) / m["width"], (b["y2"] - b["y1"]) / m["height"])
            assert max(abs(x - y) for x, y in zip(got, (cx, cy, bw, bh))) < 2e-6   # exact at the label's precision
        assert m["split"] == pv["source_image"].split("/")[1]             # POC2 split kept
        assert m["group"] and "split_manifest" in pv["split_source"]
        assert sorted(m["packet_type_ids"]) == sorted({p.catalog.packet_type_by_class(b["class_name"])["id"]
                                                       for b in a["boxes"]})
    assert set(by_product.values()) == {N} and len(by_product) == len(PRODUCTS)


def test_reimport_creates_nothing_and_never_changes_the_source(eng_ok):
    from vision_platform import engines
    p = eng_ok
    src = _src(p)
    before = {f: hashlib.md5(f.read_bytes()).hexdigest() for f in sorted((src / "labels").rglob("*.txt"))[:200]}
    _, first = _setup(p)
    n_imgs, n_ann = len(p.datasets.list_images()), {m["id"]: p.datasets.get_annotation(m["id"])["revision"]
                                                     for m in p.datasets.list_images()}
    again = engines.import_poc2_dataset(p, "test: again", limit_per_product=N)
    assert all(v["imported"] == 0 for v in again["products"].values())
    assert sum(v["already_present"] for v in again["products"].values()) == \
        sum(v["imported"] for v in first["products"].values())
    assert len(p.datasets.list_images()) == n_imgs
    assert {m["id"]: p.datasets.get_annotation(m["id"])["revision"] for m in p.datasets.list_images()} == n_ann
    assert before == {f: hashlib.md5(f.read_bytes()).hexdigest() for f in before}       # source labels unchanged


def test_dry_run_writes_nothing_and_existing_images_are_never_overwritten(eng_ok):
    from vision_platform import engines
    p = eng_ok
    engines.import_poc2_products(p, "test")
    dry = engines.import_poc2_dataset(p, "test", dry_run=True, limit_per_product=N)
    assert p.datasets.list_images() == [] and sum(v["imported"] for v in dry["products"].values()) == 4 * N
    # an image someone already has, under ANOTHER product, with their own annotation: kept, reported as a conflict
    src = _src(p)
    import csv
    row = next(r for r in csv.DictReader(open(src / "v2_manifest.csv", encoding="utf-8-sig")) if r["product"] == "10kw")
    other = p.catalog.add_product("Someone else's product")
    res = p.datasets.import_images([src / row["image_path"]], tags={"product_id": other["id"],
                                                                     "variant_id": other["variants"][0]["id"]})
    iid = res["imported"][0]
    rep = engines.import_poc2_dataset(p, "test", limit_per_product=N)
    m = p.datasets.get_meta(iid)
    assert m["product_id"] == other["id"] and "provenance" not in m and p.datasets.get_annotation(iid) is None
    assert any(row["image_path"] in c for v in rep["products"].values() for c in v["conflicts"])


def test_unmappable_data_is_refused_and_reported(eng_ok):
    """A product whose recorded mapping lacks a POC2 class: its images are refused with the reason, not guessed."""
    from vision_platform import engines
    p = eng_ok
    prods = {r["poc2_product"]: r for r in engines.import_poc2_products(p, "test")}
    r = prods["5.4kW"]
    rev = p.catalog.get_revision(r["product_id"], r["variant_id"], r["revision"])
    pt = p.catalog.packet_type_by_class(rev["packets"][0]["class_name"])
    p.catalog.set_packet_type_engine_class(pt["id"], "poc2", "SOMETHING_ELSE", "test: break the mapping")
    rep = engines.import_poc2_dataset(p, "test", limit_per_product=N)
    bad = [x for x in rep["refused"] if x["product"] == "5.4kw"]
    assert bad and all("has no mapping" in x["reason"] for x in bad)
    assert rep["products"][r["product_id"]]["imported"] + len(bad) == N
    for m in p.datasets.list_images(product_id=r["product_id"]):               # what WAS imported is complete
        assert len(p.datasets.get_annotation(m["id"])["boxes"]) == len(m["provenance"]["poc2_classes"])


def test_product_dataset_annotation_and_workflows_via_api(web, eng_ok):
    app, c, p = web
    prods, _ = _setup(p)
    r = prods["10kW"]
    q = j(c.get(f"/api/datasets/images?product_id={r['product_id']}&variant_id={r['variant_id']}&limit=50"))["data"]
    # the product's Dataset section: its own N images + the POC2 backgrounds explicitly shared with it (N rows)
    owned = [x for x in q["items"] if x["product_id"] == r["product_id"]]
    assert len(owned) == N and q["total"] == 2 * N and q["stats"]["annotated"] + q["stats"]["negative"] == 2 * N
    img = next(x for x in q["items"] if x["status"] == "annotated")
    det = j(c.get(f"/api/datasets/images/{img['id']}"))["data"]                     # what the annotation UI opens
    ann = p.datasets.get_annotation(img["id"])
    assert det["annotation"]["boxes"] == ann["boxes"] and det["annotation"]["revision"] == 1
    assert det["meta"]["product_id"] == r["product_id"] and det["meta"]["provenance"]["source"] == "POC2 yolo_dataset_v2"
    # the normal readiness check runs on the imported data and states what is missing (no test split in the source)
    from vision_platform import tasktypes  # noqa: F401
    rep = p.datasets.readiness(p.datasets.variant_classes(r["product_id"], r["variant_id"]),
                               *p.workflow.readiness_context("detection"), task_type="detection",
                               scope=(r["product_id"], r["variant_id"]))
    msgs = " ".join(ch["message"] for ch in rep["checks"]).lower()
    assert "test" in msgs                                                   # never silently 'ready'
    # identity: the product of an image is the same stable id on every page's API
    v = j(c.get(f"/api/inspection/resolve?product_id={r['product_id']}&variant_id={r['variant_id']}"))["data"]
    assert v["product"]["id"] == r["product_id"]


def test_import_data_api_is_a_reasoned_task(web, eng_ok):
    app, c, p = web
    from test_web_api import wait_task
    from vision_platform import engines
    engines.import_poc2_products(p, "test")
    assert post(c, "/api/engines/poc2/import-data", {}).status_code == 400          # a reason is required
    t = wait_task(c, post(c, "/api/engines/poc2/import-data", {"reason": "test", "dry_run": True}), timeout=120)
    assert t["status"] == "done" and t["result"]["dry_run"] and not t["result"]["refused"]
    assert p.datasets.list_images() == []
