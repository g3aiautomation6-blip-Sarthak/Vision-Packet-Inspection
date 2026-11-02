"""Product / variant OWNERSHIP of data, enforced in the services (not by UI filters):

  * every image is owned by at most one existing variant; other variants use it only through an explicit share;
  * annotations may only use the class configuration of the image's variant;
  * readiness, dataset versions and splits run on ONE variant's dataset (workspace-wide operations are refused once
    two variants have data); versions record their scope, class map and split revision; splits are per variant;
  * training / evaluation refuse mixed versions and incompatible class maps;
  * deleting a variant / product removes only what it exclusively owns (archived with a manifest), never shared
    images, other products, global classes or model weights.

Fast, synthetic products on a temporary workspace.   Run:  python -m pytest tests/test_ownership.py -q
"""
import hashlib
import json

import cv2
import numpy as np
import pytest

from conftest import own

from test_services import FakeCache, FakeModel, register_fake_model, write_images
from test_web_api import j, post, web  # noqa: F401  (fixture)


def _two_products(p, tmp_path, shared_class=True):
    """Product A (classes PA1, PA2 [, SCREW]) and product B (PB1 [, SCREW]) - SCREW is a same-named class both use."""
    cat = p.catalog
    A = cat.add_product("Product A", code="prod_a")
    B = cat.add_product("Product B", code="prod_b")
    pa1, pa2 = (cat.add_packet_type(c, c, c, product_id=A["id"]) for c in ("PA1", "PA2"))
    pb1 = cat.add_packet_type("PB1", "PB1", "PB1", product_id=B["id"])
    screw = cat.add_packet_type("SC", "screw bag", "SCREW", product_id=A["id"]) if shared_class else None
    if screw:                                        # the same physical screw bag: shared EXPLICITLY, never by name
        own(cat, B["id"], screw, reason="test: same physical screw bag in both products")
    a, b = (A["id"], A["variants"][0]["id"]), (B["id"], B["variants"][0]["id"])
    cat.create_revision(*a, [{"packet_type_id": pa1["id"]}, {"packet_type_id": pa2["id"]}] +
                        ([{"packet_type_id": screw["id"]}] if screw else []))
    cat.create_revision(*b, [{"packet_type_id": pb1["id"]}] + ([{"packet_type_id": screw["id"]}] if screw else []))
    box = lambda c, x=5: (c, x, 10, x + 30, 50)                                           # noqa: E731
    ta, tb = {"product_id": a[0], "variant_id": a[1]}, {"product_id": b[0], "variant_id": b[1]}
    ids = {"a_train": [], "a_val": [], "b_train": [], "b_val": []}
    for g in range(4):
        ids["a_train"] += write_images(p, tmp_path, 2, lambda i: [box("PA1"), box("PA2", 40), box("SCREW", 80)],
                                       {**ta, "group": f"a{g}"}, "train")
        ids["b_train"] += write_images(p, tmp_path, 2, lambda i: [box("PB1"), box("SCREW", 80)],
                                       {**tb, "group": f"b{g}"}, "train")
    ids["a_val"] = write_images(p, tmp_path, 2, lambda i: [box("PA1"), box("PA2", 40), box("SCREW", 80)],
                                {**ta, "group": "av"}, "val")
    ids["b_val"] = write_images(p, tmp_path, 2, lambda i: [box("PB1"), box("SCREW", 80)], {**tb, "group": "bv"}, "val")
    return a, b, ids


def _img(tmp_path, name, seed):
    f = tmp_path / f"{name}.png"
    cv2.imwrite(str(f), np.random.RandomState(seed).randint(0, 255, (120, 160, 3), np.uint8))
    return f


# 1. ownership is enforced in the service layer
def test_ownership_integrity_in_the_service_layer(platform, tmp_path):
    from vision_platform.services.datasets import DatasetError
    p = platform
    a, b, ids = _two_products(p, tmp_path)
    ds = p.datasets
    with pytest.raises(DatasetError, match="unknown product variant"):            # owner must exist: whole upload
        ds.import_images([_img(tmp_path, "x", 1)], {"product_id": a[0], "variant_id": "nope"})   # refused up front
    with pytest.raises(DatasetError, match="unknown product variant"):
        ds.update_tags(ids["a_train"][:1], variant_id="nope")
    # moving an image whose boxes are product A's classes to product B: refused (B has no PA1 / PA2)
    with pytest.raises(DatasetError, match="not packets of Product B"):
        ds.update_tags(ids["a_train"][:1], product_id=b[0], variant_id=b[1])
    assert ds.get_meta(ids["a_train"][0])["product_id"] == a[0]                    # nothing changed (all or nothing)
    # the same file imported for another product becomes THAT product's own record; A's image is never moved
    src = ds.image_path(ids["a_train"][0])
    r = ds.import_images([src], {"product_id": b[0], "variant_id": b[1]})
    assert len(r["imported"]) == 1 and r["imported"][0] != ids["a_train"][0] and r["also_in_other_products"] == 1
    assert ds.owner_of(ds.get_meta(r["imported"][0])) == tuple(b) and ds.get_meta(ids["a_train"][0])["product_id"] == a[0]
    assert ds.get_annotation(r["imported"][0]) is None and ds.get_annotation(ids["a_train"][0]) is not None
    ds.delete_images(r["imported"])                                                # back to the previous state
    # an image in a frozen version cannot change owner
    ds.create_version(None, "A v1", scope=a)
    with pytest.raises(DatasetError, match="frozen dataset version"):
        ds.update_tags(ids["a_val"][:1], product_id=None, variant_id=None)
    # workspace-wide operations are refused once two products have data
    for fn in (lambda: ds.plan_split({"train": 70, "val": 30, "test": 0}),
               lambda: ds.create_version(["PA1"], "mixed"),
               lambda: ds.readiness(["PA1"])):
        with pytest.raises(DatasetError, match="2 product variants have data"):
            fn()


# 2. annotation views and saves cannot cross variant boundaries
def test_annotation_classes_and_saves_are_variant_scoped(web, tmp_path):
    from vision_platform.services.datasets import DatasetError
    app, c, p = web
    a, b, ids = _two_products(p, tmp_path)
    ia, ib = ids["a_train"][0], ids["b_train"][0]
    assert [x["name"] for x in j(c.get(f"/api/classes?image_id={ia}"))["data"]] == ["PA1", "PA2", "SCREW"]
    assert [x["name"] for x in j(c.get(f"/api/classes?image_id={ib}"))["data"]] == ["PB1", "SCREW"]
    ann = p.datasets.get_annotation(ib)
    bad = ann["boxes"] + [{"class_name": "PA1", "x1": 100, "y1": 60, "x2": 130, "y2": 100}]
    with pytest.raises(DatasetError, match="class PA1 is not a packet of Product B"):
        p.datasets.save_annotation(ib, bad, expected_revision=ann["revision"])
    r = c.put(f"/api/annotations/{ib}", data=json.dumps({"boxes": bad, "expected_revision": ann["revision"]}),
              content_type="application/json", headers={"X-VP-Request": "1"})
    assert r.status_code == 400 and "not a packet of Product B" in j(r)["error"]["message"]
    assert p.datasets.get_annotation(ib)["revision"] == ann["revision"]          # nothing saved
    # zero-box images are fine (a reviewed image without packets)
    p.datasets.save_annotation(ib, [], negative=True, expected_revision=ann["revision"])
    # the product's image list contains only its dataset
    q = j(c.get(f"/api/datasets/images?product_id={a[0]}&variant_id={a[1]}&limit=500"))["data"]
    assert {x["id"] for x in q["items"]} == set(ids["a_train"] + ids["a_val"])


# 3. same-named classes across variants stay with their own variant's data
def test_same_named_class_does_not_merge_variants(platform, tmp_path):
    p = platform
    a, b, ids = _two_products(p, tmp_path)
    va = p.datasets.create_version(None, "A", scope=a)
    vb = p.datasets.create_version(None, "B", scope=b)
    assert {x["id"] for x in va["images"]} == set(ids["a_train"] + ids["a_val"])
    assert {x["id"] for x in vb["images"]} == set(ids["b_train"] + ids["b_val"])
    assert va["classes"] == ["PA1", "PA2", "SCREW"] and vb["classes"] == ["PB1", "SCREW"]
    assert va["class_map"] == {"0": "PA1", "1": "PA2", "2": "SCREW"} and vb["class_map"] == {"0": "PB1", "1": "SCREW"}
    assert va["scope"]["product_id"] == a[0] and vb["scope"]["product_id"] == b[0]
    # SCREW boxes of B never count for A
    ra = p.datasets.readiness(None or va["classes"], scope=a)
    assert ra["per_class"]["SCREW"]["train"] == len(ids["a_train"])


# 4 + 5. splits contain only the variant's images; groups / near-duplicates never cross splits
def test_split_is_variant_scoped_grouped_and_leak_free(platform, tmp_path):
    from vision_platform.services.datasets import DatasetError
    p = platform
    a, b, ids = _two_products(p, tmp_path)
    ds = p.datasets
    # a near-duplicate of an A image in another group: must land in the same split as its original
    orig = cv2.imread(str(ds.image_path(ids["a_train"][0])))
    nd = orig.copy()
    nd[0, 0] = (nd[0, 0] + 1) % 255
    f = tmp_path / "near.png"
    cv2.imwrite(str(f), nd)
    near = ds.import_images([f], {"product_id": a[0], "variant_id": a[1], "group": "other"}, "val")["imported"][0]
    b_before = {i: ds.get_meta(i)["split"] for i in ids["b_train"] + ids["b_val"]}
    plan = ds.plan_split({"train": 60, "val": 20, "test": 20}, seed=5, scope=a)
    full = ds._plans[plan["id"]]
    assert set(full["assignment"]) == set(ids["a_train"] + ids["a_val"] + [near])         # A only
    assert plan["scope"]["product_id"] == a[0]
    assert plan["leakage"]["groups_spanning_splits"] == 0 and plan["leakage"]["near_duplicate_pairs_across_splits"] == 0
    assert full["assignment"][near] == full["assignment"][ids["a_train"][0]]
    rec = ds.apply_split(plan["id"], confirm_overwrite=True)
    assert rec["scope"]["product_id"] == a[0]
    assert (ds.root / "splits" / f"{a[0]}__{a[1]}" / f"split_{rec['revision']:04d}.json").exists()
    assert {i: ds.get_meta(i)["split"] for i in b_before} == b_before                     # B untouched
    assert [x["revision"] for x in ds.list_split_revisions(b) if not x.get("legacy")] == []
    # a plan tampered with an image of B is refused at apply time
    plan2 = ds.plan_split({"train": 60, "val": 20, "test": 20}, seed=6, scope=a)
    ds._plans[plan2["id"]]["assignment"][ids["b_train"][0]] = "test"
    with pytest.raises(DatasetError):
        ds.apply_split(plan2["id"], confirm_overwrite=True)
    # the version records the split revision it was frozen with
    v = ds.create_version(None, "after split", scope=a)
    assert v["split_revision"] == rec["revision"]


# 6 + 7. training / evaluation: exact references; mixed versions and incompatible class maps are refused
def test_training_and_evaluation_refuse_mismatched_scopes(platform, tmp_path):
    p = platform
    a, b, ids = _two_products(p, tmp_path)
    va = p.datasets.create_version(None, "A", scope=a)
    # a legacy version mixing both products (frozen before scoping existed - written like the old code did)
    items = [{"id": i, "split": p.datasets.get_meta(i)["split"], "annotation_revision": 1,
              "sha1": p.datasets.get_meta(i)["sha1"]} for i in ids["a_val"] + ids["b_val"]]
    n = len(p.datasets.list_versions()) + 1
    mixed = {**va, "version": n, "images": items, "classes": ["PA1", "PA2", "PB1", "SCREW"]}
    mixed.pop("scope")
    (p.datasets.root / "versions" / f"v{n:04d}.json").write_text(json.dumps(mixed), encoding="utf-8")
    assert p.datasets.version_scope(p.datasets.get_version(n))["source"] == "mixed"
    assert p.datasets.version_scope(va)["source"] == "recorded"
    base = p.training.base_options("ultralytics_detect")[-1][1]
    checks, _ = p.training.preflight(n, base, "ultralytics_detect")
    sc = next(c for c in checks if c["check"] == "dataset scope")
    assert sc["level"] == "blocker" and "mixes several product variants" in sc["message"]
    checks, _ = p.training.preflight(va["version"], base, "ultralytics_detect")
    assert next(c for c in checks if c["check"] == "dataset scope")["level"] == "ok"
    # evaluation
    p.evaluation.models = FakeCache(FakeModel(p))
    m_a = register_fake_model(p, tmp_path, ["PA1", "PA2", "SCREW"], "a")
    rep = p.evaluation.run(m_a["id"], {"type": "dataset_version", "version": n})
    assert rep["acceptance"]["status"] == "NOT_EVALUATED" and "several product variants" in rep["acceptance"]["reason"]
    p.catalog.submit(*b, 1)
    rep = p.evaluation.run(m_a["id"], {"type": "recipe", "product_id": b[0], "variant_id": b[1], "revision": 1})
    assert rep["acceptance"]["status"] == "NOT_EVALUATED" and "cannot output PB1" in rep["acceptance"]["reason"]
    rep = p.evaluation.run(m_a["id"], {"type": "dataset_version", "version": va["version"], "splits": ["val"]})
    assert rep["acceptance"]["status"] != "NOT_EVALUATED"
    ds_scope = rep["versions"]["dataset_scope"]
    assert (ds_scope["product_id"], ds_scope["variant_id"]) == a and ds_scope["source"] == "recorded"


# 8 + 10. product deletion removes only what the product owns
def test_product_deletion_preview_confirmation_and_isolation(web, tmp_path):
    app, c, p = web
    a, b, ids = _two_products(p, tmp_path)
    ds = p.datasets
    # one of B's images is explicitly shared with A: refused while its boxes are B's classes ...
    from vision_platform.services.datasets import DatasetError
    with pytest.raises(DatasetError, match="cannot be shared"):
        ds.share_images(ids["b_val"][:1], *a, "test")
    # ... allowed for a reviewed background without packets
    ds.save_annotation(ids["b_val"][0], [], negative=True, expected_revision=ds.get_annotation(ids["b_val"][0])["revision"])
    ds.share_images(ids["b_val"][:1], *a, "test: a common background")
    va = ds.create_version(None, "A", scope=a)
    weights = {d.name: hashlib.md5((d / "weights.pt").read_bytes()).hexdigest() for d in (p.ws.root / "models").glob("model_*")
               if (d / "weights.pt").exists()}
    b_ann = {i: ds.get_annotation(i) for i in ids["b_train"] + ids["b_val"]}
    pv = j(c.get(f"/api/products/{a[0]}/delete-preview"))["data"]
    assert pv["delete"]["images"] == len(ids["a_train"] + ids["a_val"])
    assert pv["variants"][0]["keep"]["shared_images_unshared"] == 1
    assert pv["needs_confirmation"] and pv["variants"][0]["dependents"]["dataset_versions"][0]["version"] == va["version"]
    r = c.delete(f"/api/products/{a[0]}", data=json.dumps({"reason": "discontinued"}), content_type="application/json",
                 headers={"X-VP-Request": "1"})
    assert r.status_code == 400 and "confirm" in j(r)["error"]["message"]          # dependents need confirmation
    assert a[0] in [x["id"] for x in p.catalog.list_products()]
    r = c.delete(f"/api/products/{a[0]}", data=json.dumps({"reason": "discontinued", "confirm_dependents": True}),
                 content_type="application/json", headers={"X-VP-Request": "1"})
    assert r.status_code == 200, j(r)
    out = j(r)["data"]
    assert out["images_removed"] == len(ids["a_train"] + ids["a_val"]) and out["shares_ended"] == 1
    assert a[0] not in [x["id"] for x in p.catalog.list_products()]
    left = {m["id"] for m in ds.list_images(include_archived=True)}
    assert not (set(ids["a_train"] + ids["a_val"]) & left)                         # A's data gone from the platform
    assert {i: ds.get_annotation(i) for i in b_ann} == b_ann                      # B untouched
    assert ds.get_meta(ids["b_val"][0]).get("shared_with") == []                   # the shared image stays B's
    assert "SCREW" in p.catalog.class_names() and "PA1" in p.catalog.class_names()  # global classes kept
    assert weights == {d.name: hashlib.md5((d / "weights.pt").read_bytes()).hexdigest()
                       for d in (p.ws.root / "models").glob("model_*") if (d / "weights.pt").exists()}
    arch = p.ws.root / out["archive"]
    man = json.loads((arch / "manifest.json").read_text(encoding="utf-8"))
    assert set(man["images"]) == set(ids["a_train"] + ids["a_val"])
    assert (arch / "catalog" / "products" / f"{a[0]}.json").exists()               # recoverable
    assert all((arch / "datasets" / "main" / "meta" / f"{i}.json").exists() for i in man["images"])
    assert ds.get_version(va["version"])["images"]                                 # history kept
    assert any(x.get("id") == a[0] for x in json.loads((p.catalog.dir / "deleted.json").read_text())["products"])


# 9. variant deletion does not affect sibling variants
def test_variant_deletion_leaves_siblings_untouched(platform, tmp_path):
    p = platform
    cat = p.catalog
    prod = cat.add_product("Kit")
    pid, v1 = prod["id"], prod["variants"][0]["id"]
    k = cat.add_packet_type("K", "k", "K_CLS", product_id=pid)
    cat.add_variant(pid, "Export")
    v2 = next(v["id"] for v in cat.get_product(pid)["variants"] if v["name"] == "Export")
    for vid in (v1, v2):
        cat.create_revision(pid, vid, [{"packet_type_id": k["id"]}])
    i1 = write_images(p, tmp_path, 3, lambda i: [("K_CLS", 5, 5, 40, 40)], {"product_id": pid, "variant_id": v1}, "train")
    i2 = write_images(p, tmp_path, 3, lambda i: [("K_CLS", 5, 5, 40, 40)], {"product_id": pid, "variant_id": v2}, "train")
    p.datasets.plan_split({"train": 60, "val": 40, "test": 0}, scope=(pid, v2))
    pv = p.deletion.preview_variant(pid, v2)
    assert pv["delete"]["images"] == 3 and not pv["needs_confirmation"]
    before = {i: (p.datasets.get_meta(i), p.datasets.get_annotation(i)) for i in i1}
    r = p.deletion.delete_variant(pid, v2, "not produced")
    assert r["images_removed"] == 3
    assert [v["id"] for v in cat.get_product(pid)["variants"]] == [v1]
    assert {i: (p.datasets.get_meta(i), p.datasets.get_annotation(i)) for i in i1} == before
    assert not ({m["id"] for m in p.datasets.list_images(include_archived=True)} & set(i2))
    assert p.datasets.owners_with_data() == [(pid, v1)]           # no orphaned image of the deleted variant remains
    with pytest.raises(Exception, match="only variant"):
        p.deletion.delete_variant(pid, v1, "x")


# 11. POC2 background images: shared explicitly (not owned by a product), idempotent
def test_poc2_backgrounds_are_shared_explicitly_and_idempotently(platform):
    from vision_platform import engines
    from vision_platform.engine import engine_status
    p = platform
    if not engine_status(p.cfg)[0]:
        pytest.skip("POC2 engine unavailable")
    if not (p.cfg.engine_root / engines.POC2_DETECTOR_DATASET / "data.yaml").exists():
        pytest.skip("POC2 dataset not available (set POC2_DATA_ROOT)")
    engines.import_poc2_products(p, "test")
    rep = engines.import_poc2_dataset(p, "test", limit_per_product=3)
    bg = [m for m in p.datasets.list_images() if not p.datasets.owner_of(m)]
    assert bg and all(len(m["shared_with"]) == 3 for m in bg)
    assert all(s["reason"].startswith("POC2 background negative") for m in bg for s in m["shared_with"])
    again = engines.import_poc2_dataset(p, "test", limit_per_product=3)
    assert all(x["newly_shared"] == 0 for x in again["background_shared_with"])
    assert sum(x["newly_shared"] for x in rep["background_shared_with"]) == 3 * len(bg)
