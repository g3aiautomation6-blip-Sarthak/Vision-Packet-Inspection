"""Variant dataset cleanup (keep chosen classes, drop unannotated images) - synthetic products, real storage format.
Run:  python -m pytest tests/test_dataset_cleanup.py -q
"""
import zipfile

import pytest

from test_services import write_images
from test_web_api import j, post, wait_task, web  # noqa: F401  (fixture)


def _setup(p, tmp_path):
    cat = p.catalog
    for n in ("JUNK_1", "JUNK_2"):
        cat.add_class(n, "packet")
    prod = cat.add_product("Kit")
    pid, vid = prod["id"], prod["variants"][0]["id"]
    k1 = cat.add_packet_type("K1", "keep 1", "K1_CLS", product_id=pid)
    k2 = cat.add_packet_type("K2", "keep 2", "K2_CLS", product_id=pid)
    shared = cat.add_packet_type("S", "shared", "SHARED_CLS", product_id=pid)     # used by the second variant
    cat.add_variant(pid, "Other")
    vid2 = next(v["id"] for v in cat.get_product(pid)["variants"] if v["name"] == "Other")
    cat.create_revision(pid, vid, [{"packet_type_id": k1["id"]}, {"packet_type_id": k2["id"]}])
    cat.create_revision(pid, vid2, [{"packet_type_id": shared["id"]}])
    T = {"product_id": pid, "variant_id": vid}
    box = lambda c, x=5: (c, x, 10, x + 20, 50)                                         # noqa: E731
    ids = {}
    ids["keep"] = write_images(p, tmp_path, 2, lambda i: [box("K1_CLS"), box("K2_CLS", 40)], {**T, "group": "a"}, "train")
    # LEGACY mixed data (written before variant ownership was enforced - the guarded save now refuses foreign
    # classes): stored at the persistence layer, exactly as an old workspace holds it. Cleanup exists to repair it.
    def legacy(n, boxes_fn, tags, split):
        out = write_images(p, tmp_path, n, lambda i: [], tags, split)
        for k, i in enumerate(out):
            bx = [{"class_name": c, "x1": x1, "y1": y1, "x2": x2, "y2": y2} for c, x1, y1, x2, y2 in boxes_fn(k)]
            (p.datasets.root / "annotations" / f"{i}.json").unlink()
            p.datasets.reload()
            p.datasets._write_annotation(i, bx, "annotated", source="legacy")
        return out
    ids["mixed"] = legacy(1, lambda i: [box("K1_CLS"), box("JUNK_1", 40), box("SHARED_CLS", 80)],
                          {**T, "group": "a"}, "train")
    ids["junk"] = legacy(1, lambda i: [box("JUNK_2")], {**T, "group": "b"}, "val")
    ids["empty"] = write_images(p, tmp_path, 2, lambda i: [], {**T, "group": "b"}, "val")
    # truly unannotated: no annotation record at all
    for i in ids["empty"]:
        (p.datasets.root / "annotations" / f"{i}.json").unlink()
    p.datasets.reload()
    ids["other_variant"] = write_images(p, tmp_path, 1, lambda i: [box("SHARED_CLS")],
                                        {"product_id": pid, "variant_id": vid2, "group": "c"}, "train")
    ids["untagged_ok"] = write_images(p, tmp_path, 1, lambda i: [box("K2_CLS")], {"group": "d"}, "train")
    ids["untagged_junk"] = write_images(p, tmp_path, 1, lambda i: [box("JUNK_2")], {"group": "d"}, "test")
    return pid, vid, vid2, ids


def test_cleanup_preview_apply_and_protection(web, tmp_path):
    app, c, p = web
    pid, vid, vid2, ids = _setup(p, tmp_path)
    # one image to remove is in a frozen version -> it must survive there
    frozen_v = p.datasets.create_version(["K1_CLS", "K2_CLS"], "freeze", task_type="detection", scope=(pid, vid))
    assert p.datasets.version_scope(frozen_v)["variant_id"] == vid             # only Kit / Standard's data
    other_ann_before = p.datasets.get_annotation(ids["other_variant"][0])
    plan = j(post(c, "/api/datasets/cleanup/plan", {"product_id": pid, "variant_id": vid,
                                                   "keep": ["K1_CLS", "K2_CLS"], "include_untagged": False}))["data"]
    assert plan["images_in_scope"] == 6 and plan["keep_images"] == 2 and len(plan["strip"]) == 1
    assert {r["id"] for r in plan["remove"]} == set(ids["junk"] + ids["empty"])
    assert plan["boxes_removed"] == 3                                   # JUNK_1 + SHARED in mixed, JUNK_2 alone
    cls = {x["class"]: x for x in plan["classes"]}
    assert cls["JUNK_1"]["delete_definition"] and not cls["SHARED_CLS"]["delete_definition"]
    assert "recipes" in cls["SHARED_CLS"]["kept_because"]
    assert not cls["JUNK_2"]["delete_definition"]                       # still used by an UNTAGGED image (out of scope)
    assert p.datasets.get_annotation(ids["mixed"][0])["revision"] == 1  # preview changes nothing
    t = wait_task(c, post(c, "/api/datasets/cleanup/apply", {"plan_id": plan["id"], "reason": "keep K only"}))
    assert t["status"] == "done", t
    rep = t["result"]
    # backup first, verified, restorable
    with zipfile.ZipFile(rep["backup"]) as z:
        assert any(n.endswith(f"annotations/{ids['mixed'][0]}.json") for n in z.namelist())
    # retained annotations intact, other classes stripped as a NEW revision (history kept)
    a = p.datasets.get_annotation(ids["mixed"][0])
    assert [b["class_name"] for b in a["boxes"]] == ["K1_CLS"] and a["revision"] == 2
    assert len(p.datasets.annotation_history(ids["mixed"][0])[0]["boxes"]) == 3
    for i in ids["keep"]:
        assert p.datasets.get_annotation(i)["revision"] == 1
    # removed from the working dataset
    work = {m["id"] for m in p.datasets.list_images()}
    assert not (set(ids["junk"] + ids["empty"]) & work)
    # images not in a frozen version are gone completely; frozen ones are only archived
    for i in ids["junk"] + ids["empty"]:
        in_v = any(x["id"] == i for x in frozen_v["images"])
        meta = p.datasets.root / "meta" / f"{i}.json"
        assert meta.exists() == in_v
    # out of scope: other variant + untagged untouched
    assert p.datasets.get_annotation(ids["other_variant"][0]) == other_ann_before
    assert ids["untagged_ok"][0] in work and ids["untagged_junk"][0] in work
    assert "JUNK_1" not in p.catalog.class_names() and {"SHARED_CLS", "JUNK_2"} <= set(p.catalog.class_names())
    assert rep["deleted_classes"] == ["JUNK_1"] and rep["images_after"] == 3
    # readiness reflects the cleaned data
    r2 = p.datasets.readiness(["K1_CLS", "K2_CLS"], *p.workflow.readiness_context(), scope=(pid, vid))
    # readiness is per variant: the out-of-scope untagged image with a K2 box does NOT count for Kit / Standard
    assert r2["per_class"]["K1_CLS"]["train"] == 3 and r2["per_class"]["K2_CLS"]["train"] == 2
    assert rep["zero_in_split"]                                       # e.g. no val / test boxes: reported, not faked


def test_cleanup_with_untagged_scope_and_recipe_guard(web, tmp_path):
    app, c, p = web
    pid, vid, vid2, ids = _setup(p, tmp_path)
    plan = p.cleanup.plan(pid, vid, ["K1_CLS", "K2_CLS"], include_untagged=True)
    assert plan["untagged_in_scope"] == 2 and plan["untagged_to_tag"] == 1
    assert ids["untagged_junk"][0] in {r["id"] for r in plan["remove"]}
    assert {x["class"]: x for x in plan["classes"]}["JUNK_2"]["delete_definition"]
    rep = p.cleanup.apply(plan["id"], "include the YOLO import")
    assert p.datasets.get_meta(ids["untagged_ok"][0])["variant_id"] == vid           # tagged with the variant
    assert set(rep["deleted_classes"]) == {"JUNK_1", "JUNK_2"}
    with pytest.raises(Exception, match="expired"):
        p.cleanup.apply(plan["id"], "again")
    # a recipe of the variant that still uses a removed class blocks the cleanup (nothing changed)
    j_ = p.catalog.add_packet_type("J", "junk", "JUNK_3", product_id=pid)
    p.catalog.update_draft(pid, vid, 1, packets=[{"packet_type_id": j_["id"]},
                                                 {"packet_type_id": p.catalog.packet_type_by_class("K1_CLS")["id"]}])
    plan = p.cleanup.plan(pid, vid, ["K1_CLS", "K2_CLS"])
    assert plan["recipe_revisions_with_other_classes"] == [1]
    with pytest.raises(Exception, match="recipe revision"):
        p.cleanup.apply(plan["id"], "x")
