"""Product-owned packet identity across the whole platform (regression for 2026-10-26: the packets P1-P3 of a deleted
product became "shared", were offered to every product and ended up in another product's recipe and annotations).

A packet type belongs to exactly ONE product; another product may use it only through an explicit, recorded share.
A missing owner never means "shared"; a deleted product's packet types are RETIRED (history only). Same codes (P1 ...)
of two products are independent packet types. Every stage - recipes, annotation classes, dataset versions, training,
evaluation, registry, deployment, live inspection - checks ownership by identity, never by name.

Run:  python -m pytest tests/test_packet_ownership.py -q
"""
import json

import cv2
import numpy as np
import pytest

from test_split_grouping import _add
from vision_platform.services.catalog import CatalogError
from vision_platform.services.datasets import DatasetError


def _product(p, name, codes=("P1", "P2", "P3")):
    pr = p.catalog.add_product(name)
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in codes]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    return pid, vid, pts


def _client(p):
    from vision_platform.web import create_app
    c = create_app(p).test_client()
    c.environ_base["HTTP_X_VP_REQUEST"] = "1"
    return c


# ---------------------------------------------------------------- 1-3, 13: independent definitions per product
def test_same_codes_are_independent_packet_types_of_each_product(platform):
    p = platform
    a, av, apts = _product(p, "Alpha 0.1")
    b, bv, bpts = _product(p, "Beta 2")                                    # P1..P3 again: new, independent types
    assert {x["id"] for x in apts}.isdisjoint({x["id"] for x in bpts})
    assert {x["class_name"] for x in apts}.isdisjoint({x["class_name"] for x in bpts})
    assert [x["id"] for x in p.catalog.packet_types_for(a)] == [x["id"] for x in apts]
    assert [x["id"] for x in p.catalog.packet_types_for(b)] == [x["id"] for x in bpts]
    c = _client(p)
    offered = [x["id"] for x in c.get(f"/api/products/{b}/packet-types").get_json()["data"]]
    assert offered == [x["id"] for x in bpts]                              # the Add Packet dialog of B
    # A's packet cannot be put into B's recipe - not by API, not by service
    with pytest.raises(CatalogError, match="belongs to product"):
        p.catalog.update_draft(b, bv, 1, packets=[{"packet_type_id": apts[0]["id"]}])
    res = c.put(f"/api/products/{b}/variants/{bv}/revisions/1", json={"packets": [{"packet_type_id": apts[0]["id"]}]})
    assert res.status_code == 400
    # adding a packet to A changes nothing of B
    before_b = (p.catalog.get_revision(b, bv, 1), p.datasets.variant_classes(b, bv))
    extra = p.catalog.create_product_packet_type(a, "P4")
    p.catalog.update_draft(a, av, 1, packets=[{"packet_type_id": x["id"]} for x in apts + [extra]])
    assert (p.catalog.get_revision(b, bv, 1), p.datasets.variant_classes(b, bv)) == before_b
    assert p.catalog.create_product_packet_type(b, "P4")["id"] != extra["id"]          # P4 of B: its own


def test_sharing_happens_only_explicitly_and_is_recorded(platform):
    p = platform
    a, av, apts = _product(p, "Alpha")
    b, bv, bpts = _product(p, "Beta", ("Q1",))
    with pytest.raises(CatalogError, match="reason"):
        p.catalog.share_packet_type(apts[0]["id"], b, "")
    p.catalog.share_packet_type(apts[0]["id"], b, "the same physical cable gland in both products")
    assert apts[0]["id"] in [x["id"] for x in p.catalog.packet_types_for(b)]
    p.catalog.update_draft(b, bv, 1, packets=[{"packet_type_id": bpts[0]["id"]}, {"packet_type_id": apts[0]["id"]}])
    assert p.catalog.class_ownership(b, p.datasets.variant_classes(b, bv)) == []
    hist = p.catalog.get_packet_type(apts[0]["id"])["share_history"]
    assert hist[0]["product_id"] == b and hist[0]["reason"]
    assert any(e["action"] == "packet_type.share" for e in p.ws.read_audit(50))
    with pytest.raises(CatalogError, match="choose the product"):
        p.catalog.add_packet_type("X", "x", "X_CLS")                       # no owner -> refused


# ---------------------------------------------------------------- 4, 11: annotation classes and shared image files
def test_annotation_classes_are_only_the_products_own(platform, tmp_path):
    p = platform
    a, av, apts = _product(p, "Alpha")
    b, bv, bpts = _product(p, "Beta", ("P1", "P2"))
    img = _add(p, tmp_path, b, bv, "b0.png", [bpts[0]["class_name"]])
    c = _client(p)
    names = [x["name"] for x in c.get(f"/api/classes?image_id={img}").get_json()["data"]]
    assert names == [x["class_name"] for x in bpts]
    names = [x["name"] for x in c.get(f"/api/classes?product_id={a}&variant_id={av}").get_json()["data"]]
    assert names == [x["class_name"] for x in apts]
    with pytest.raises(DatasetError):                                      # a box of A's class on B's image
        p.datasets.save_annotation(img, [{"class_name": apts[0]["class_name"], "x1": 5, "y1": 5, "x2": 40, "y2": 40}],
                                   expected_revision=p.datasets.get_annotation(img)["revision"])
    # the same stored file imported into both products: two records, separate annotations
    f = tmp_path / "same.png"
    cv2.imwrite(str(f), np.random.randint(0, 255, (80, 120, 3), np.uint8))
    ia = p.datasets.import_images([f], {"product_id": a, "variant_id": av}, "train")["imported"][0]
    ib = p.datasets.import_images([f], {"product_id": b, "variant_id": bv}, "train")["imported"][0]
    p.datasets.save_annotation(ia, [{"class_name": apts[2]["class_name"], "x1": 5, "y1": 5, "x2": 40, "y2": 40}])
    assert p.datasets.get_annotation(ib) is None or not p.datasets.get_annotation(ib)["boxes"]
    assert p.datasets.image_path(ia) == p.datasets.image_path(ib)
    # an image of no product gets no classes at all (never every product's classes)
    g = tmp_path / "loose.png"
    cv2.imwrite(str(g), np.random.randint(0, 255, (80, 120, 3), np.uint8))
    loose = p.datasets.import_images([g], {}, "train")["imported"][0]
    assert c.get(f"/api/classes?image_id={loose}").get_json()["data"] == []


# ---------------------------------------------------------------- 5-8: versions, export, augmentation, training, evaluation
def test_versions_freeze_the_products_own_class_map_and_refuse_foreign_classes(platform, tmp_path):
    p = platform
    a, av, apts = _product(p, "Alpha", ("P1", "P2"))
    for i in range(6):
        _add(p, tmp_path, a, av, f"a{i}.png", [x["class_name"] for x in apts],
             split=("train", "train", "train", "val", "test", "train")[i], group=f"g{i}")
    v1 = p.datasets.create_version(None, "v1", scope=(a, av))
    assert v1["classes"] == [x["class_name"] for x in apts]
    assert v1["class_map"] == {str(i): x["class_name"] for i, x in enumerate(apts)}
    out, _ = p.datasets.export_yolo(v1["version"], tmp_path / "y", splits=("train", "val"))
    ids = {int(ln.split()[0]) for f in (tmp_path / "y" / "labels").rglob("*.txt") for ln in f.read_text().splitlines() if ln}
    assert ids == {0, 1}                                                    # the product's own indices
    # the recipe changes later: the frozen version keeps its map
    extra = p.catalog.create_product_packet_type(a, "P3")
    p.catalog.update_draft(a, av, 1, packets=[{"packet_type_id": x["id"]} for x in apts + [extra]])
    assert p.datasets.get_version(v1["version"])["class_map"] == v1["class_map"]
    # augmentation keeps the frozen class ids
    man = p.augment.generate(v1["version"], a, av)
    assert man["label_classes"] == v1["classes"] and man["validation"]["summary"]["invalid"] == 0
    # a contaminated class map (another product's packet in the recipe, written around the validation) is refused
    b, bv, bpts = _product(p, "Beta", ("Z1",))
    rf = p.catalog._rdir(a, av) / "rev_0001.json"
    r = json.loads(rf.read_text(encoding="utf-8"))
    r["packets"].append({"slot": "Z1", "packet_type_id": bpts[0]["id"], "class_name": bpts[0]["class_name"], "expected_qty": 1})
    rf.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(DatasetError, match="does not\\s+own|not own"):
        p.datasets.create_version(None, "v2", scope=(a, av))
    st = p.inspection.task_status(a, av, {"revision": 1})
    assert any("does not own" in x for x in st["blockers"])                 # live inspection refuses it too


def test_training_and_evaluation_refuse_mixed_class_maps(platform, tmp_path):
    p = platform
    a, av, apts = _product(p, "Alpha", ("P1",))
    b, bv, bpts = _product(p, "Beta", ("P1",))
    for i in range(6):
        _add(p, tmp_path, a, av, f"a{i}.png", [apts[0]["class_name"]],
             split=("train", "train", "train", "val", "test", "train")[i], group=f"g{i}")
    v = p.datasets.create_version(None, "v", scope=(a, av))
    vf = p.datasets.root / "versions" / f"v{v['version']:04d}.json"
    d = json.loads(vf.read_text(encoding="utf-8"))
    d["classes"] = d["classes"] + [bpts[0]["class_name"]]                  # a contaminated frozen map (legacy)
    vf.write_text(json.dumps(d), encoding="utf-8")
    p.datasets._versions_cache = None if hasattr(p.datasets, "_versions_cache") else None
    checks, _ = p.training.preflight(v["version"], {"type": "weights", "path": __file__})
    c = next(x for x in checks if x["check"] == "class ownership")
    assert c["level"] == "blocker" and bpts[0]["class_name"] in c["message"]
    from vision_platform.services.eval_integrity import integrity_flags
    rep = {"task_type": "detection", "scope": {"type": "dataset_version", "version": v["version"], "splits": ["val"]},
           "per_class_detector": {}, "per_class": {}, "class_coverage": {"classes": d["classes"]}}
    flags = integrity_flags(rep, {"classes": d["classes"]}, p.models, p.datasets, p.cfg)
    assert any(f["code"] == "class_ownership" and f["class"] == bpts[0]["class_name"] for f in flags)


# ---------------------------------------------------------------- 9, 10: registry, deployment, live inspection
def test_registry_and_deployment_refuse_another_products_or_flagged_model(platform, tmp_path):
    from test_services import FakeCache, FakeModel
    p = platform
    p.inspection.models = FakeCache(FakeModel(p))
    a, av, apts = _product(p, "Alpha", ("P1",))
    b, bv, bpts = _product(p, "Beta", ("P1",))
    for pid, vid in ((a, av), (b, bv)):
        p.catalog.submit(pid, vid, 1)
    for i in range(6):
        _add(p, tmp_path, a, av, f"a{i}.png", [apts[0]["class_name"]], split="train", group=f"g{i}")
    va = p.datasets.create_version(None, "va", scope=(a, av))
    w = tmp_path / "m.pt"
    w.write_bytes(b"model" * 30)
    # a model trained on A's data, carrying B's class name (contaminated lineage): refused for B
    m = p.models.register(w, "m", {"type": "trained"}, classes=[bpts[0]["class_name"]],
                          lineage={"dataset_version": va["version"]})
    p.models.approve(m["id"], "test")
    chk = p.inspection.deployment_checks(m["id"], b, bv)
    assert not chk["ok"] and any("trained on a dataset of product" in msg for c in chk["checks"] for msg in c["messages"])
    # a flagged (contaminated) class map is never approved
    m2 = p.models.register(w, "m2", {"type": "trained"}, classes=[apts[0]["class_name"]])
    m2["class_map_status"] = {"status": "contaminated", "reason": "test"}
    p.models._save(m2)
    from vision_platform.services.models import ModelError
    with pytest.raises(ModelError, match="CONTAMINATED"):
        p.models.approve(m2["id"], "x")
    # the right model per product: live inspection resolves each product's own deployment
    ma = p.models.register(w, "ma", {"type": "trained"}, classes=[apts[0]["class_name"]],
                           lineage={"dataset_version": va["version"]})
    p.models.approve(ma["id"], "ok")
    p.inspection.deploy(ma["id"], a, av, "test")
    assert p.inspection.task_status(a, av)["model"]["id"] == ma["id"]
    assert (p.inspection.task_status(b, bv).get("model") or {}).get("id") != ma["id"]


# ---------------------------------------------------------------- 12: the 2026-10-26 scenario, audited and repaired
def test_deleted_products_packets_are_retired_and_the_contamination_is_repaired(platform, tmp_path):
    p = platform
    old, ov, opts = _product(p, "Old 0.1")
    for i in range(3):
        _add(p, tmp_path, old, ov, f"o{i}.png", [x["class_name"] for x in opts], group=f"o{i}")
    p.datasets.create_version(None, "history", scope=(old, ov))           # keeps the packet types referenced
    p.deletion.delete_product(old, "end of line", confirm_dependents=True)
    for x in opts:                                                          # retired, owner kept, offered to nobody
        pt = p.catalog.get_packet_type(x["id"])
        assert pt["product_id"] == old and pt["status"] == "retired"
    # the platform as it was before this fix: the deletion had made them unowned ("shared") ...
    pts = p.catalog.list_packet_types()
    for x in pts:
        if x["id"] in {o["id"] for o in opts}:
            x.update(product_id=None, status="active")
    p.catalog._save_packet_types(pts)
    new, nv, npts = _product(p, "New 2", ("P4",))
    # ... so the new product's recipe and annotations used them (written as the old code allowed)
    rf = p.catalog._rdir(new, nv) / "rev_0001.json"
    r = json.loads(rf.read_text(encoding="utf-8"))
    r["packets"] = [{"slot": x["code"], "packet_type_id": x["id"], "class_name": x["class_name"], "expected_qty": 1}
                    for x in opts] + r["packets"]
    rf.write_text(json.dumps(r), encoding="utf-8")
    imgs = []
    for i in range(3):
        f = tmp_path / f"n{i}.png"
        cv2.imwrite(str(f), np.random.randint(0, 255, (80, 120, 3), np.uint8))
        iid = p.datasets.import_images([f], {"product_id": new, "variant_id": nv}, "train")["imported"][0]
        ann_dir = p.datasets.root / "annotations"
        (ann_dir / f"{iid}.json").write_text(json.dumps({"image_id": iid, "status": "annotated", "revision": 1,
                                                          "boxes": [{"class_name": opts[2]["class_name"], "x1": 5, "y1": 5,
                                                                     "x2": 40, "y2": 40}]}), encoding="utf-8")
        imgs.append(iid)
    p.datasets.reload()
    a = p.ownership.audit()
    acts = {t["id"]: t["action"] for t in a["packet_types"] if t.get("action")}
    assert acts == {x["id"]: "restore_owner_retire" for x in opts}         # evidence: the creation record
    assert a["recipes"][0]["product_id"] == new and a["recipes"][0]["action"] == "update_draft"
    ann = a["annotations"][0]
    assert ann["class"] == opts[2]["class_name"] and ann["images"] == 3 and ann["action"] == "relabel_to_owned"
    # apply WITHOUT relabelling: catalog fixed, annotations untouched and reported as awaiting confirmation
    rep = p.ownership.apply(confirm_relabel=False)
    assert (p.ws.root / rep["backup"]).exists()
    assert all(p.catalog.get_packet_type(x["id"])["status"] == "retired" for x in opts)
    classes = p.datasets.variant_classes(new, nv)
    assert not set(classes) & {x["class_name"] for x in opts} and p.catalog.class_ownership(new, classes) == []
    assert all(p.datasets.get_annotation(i)["boxes"][0]["class_name"] == opts[2]["class_name"] for i in imgs)
    assert any(u.get("awaiting_confirmation") for u in rep["unresolved"])
    # with confirmation: relabelled to the product's own P3 as a NEW revision, the old one kept
    rep2 = p.ownership.apply(confirm_relabel=True)
    own_p3 = next(x for x in p.catalog.packet_types_for(new) if x["code"] == "P3")
    for i in imgs:
        an = p.datasets.get_annotation(i)
        assert an["boxes"][0]["class_name"] == own_p3["class_name"] and an["revision"] == 2
    assert p.ownership.audit()["summary"] == {"packet_types_to_fix": 0, "packet_types_unresolved": 0, "recipes": 0,
                                              "annotation_groups": 0, "contaminated_versions": 0, "contaminated_models": 0}
    assert rep2["backup"] != rep["backup"] or rep2["backup"]


def test_an_unowned_type_without_evidence_is_reported_not_guessed(platform):
    p = platform
    pt = p.catalog.add_packet_type("LG", "legacy", "LEGACY_CLS", unowned_reason="legacy import, owner unknown")
    a = p.ownership.audit()
    row = next(t for t in a["packet_types"] if t["id"] == pt["id"])
    assert row["action"] == "unresolved"
    rep = p.ownership.apply()
    assert any(u["kind"] == "packet_type" and u["id"] == pt["id"] for u in rep["unresolved"])
    assert p.catalog.get_packet_type(pt["id"]).get("product_id") is None     # nothing guessed
    prod = p.catalog.add_product("Decided")
    p.catalog.assign_owner(pt["id"], prod["id"], "operator confirmed: it is this product's packet")
    assert pt["id"] in [x["id"] for x in p.catalog.packet_types_for(prod["id"])]
    with pytest.raises(CatalogError, match="already belongs"):
        p.catalog.assign_owner(pt["id"], p.catalog.add_product("Other")["id"], "no")
