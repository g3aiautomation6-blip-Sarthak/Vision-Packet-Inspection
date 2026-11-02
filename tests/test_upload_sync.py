"""Upload tagging + Dataset / Annotation synchronisation.

  * upload tagging offers only the packet types configured for the selected variant (never another product's);
  * an upload creates ONE canonical image record, visible under the same variant in Dataset and Annotation (same
    query, same ids); counts update immediately; annotation saves update that record and the counts;
  * a file another product already owns is reported as such, never silently "a duplicate" and never moved;
  * a variant without packet configuration refuses packet tags with a clear message (no global fallback).

Run:  python -m pytest tests/test_upload_sync.py -q
"""
import json

import cv2
import numpy as np
import pytest

from test_web_api import j, post, put, web  # noqa: F401  (fixture)


def _img(tmp_path, name, seed):
    f = tmp_path / f"{name}.png"
    cv2.imwrite(str(f), np.random.RandomState(seed).randint(0, 255, (120, 160, 3), np.uint8))
    return f


def _setup(c, p):
    a = j(post(c, "/api/products", {"name": "Kit A"}))["data"]
    b = j(post(c, "/api/products", {"name": "Kit B"}))["data"]
    A, B = (a["id"], a["variants"][0]["id"]), (b["id"], b["variants"][0]["id"])
    pa = [j(post(c, f"/api/products/{A[0]}/packet-types", {"code": k}))["data"] for k in ("P1", "P2", "P3")]
    pb = j(post(c, f"/api/products/{B[0]}/packet-types", {"code": "Packet 1"}))["data"]
    # A's recipe uses P1 + P2 only (P3 exists but is not configured for the variant)
    j(post(c, f"/api/products/{A[0]}/variants/{A[1]}/revisions", {"packets": [{"packet_type_id": pa[0]["id"]},
                                                                              {"packet_type_id": pa[1]["id"]}]}))
    return A, B, pa, pb


def _scope_ids(c, s):
    """The SAME query the Dataset grid and the Annotation list use."""
    q = f"product_id={s[0]}&variant_id={s[1]}"
    grid = j(c.get(f"/api/datasets/images?{q}&limit=1000"))["data"]
    annot = j(c.get(f"/api/datasets/images?{q}&ids_only=1"))["data"]
    return {x["id"] for x in grid["items"]}, set(annot["ids"]), grid["stats"]


# 1 + 2 + 7: only the variant's configured packet types; none for a variant without configuration
def test_upload_tagging_offers_only_the_variants_packets(web):
    app, c, p = web
    A, B, pa, pb = _setup(c, p)
    cfg = j(c.get(f"/api/products/{A[0]}/variants/{A[1]}/packet-types"))["data"]
    assert cfg["configured"] and [x["code"] for x in cfg["packet_types"]] == ["P1", "P2"]    # not P3, not Packet 1
    assert cfg["label"] == "Kit A"
    cfg_b = j(c.get(f"/api/products/{B[0]}/variants/{B[1]}/packet-types"))["data"]
    assert not cfg_b["configured"] and cfg_b["packet_types"] == []                          # no global fallback


# 3 + 4 + 5 + 6 + 9: one canonical record, same ids in Dataset and Annotation, live counts, variant switching
def test_upload_is_one_record_seen_by_dataset_and_annotation(web, tmp_path):
    from vision_platform.services.datasets import DatasetError
    app, c, p = web
    A, B, pa, pb = _setup(c, p)
    ds = p.datasets
    n0 = len(ds.list_images(include_archived=True))
    res = ds.import_images([_img(tmp_path, f"a{i}", i) for i in range(3)],
                           {"product_id": A[0], "variant_id": A[1], "packet_type_ids": [pa[0]["id"]]})
    ids = set(res["imported"])
    grid, annot, st = _scope_ids(c, A)
    assert grid == annot == ids and st["total"] == 3 and st["unannotated"] == 3           # same records, counted
    assert len(ds.list_images(include_archived=True)) == n0 + 3                            # no extra record
    assert _scope_ids(c, B)[0] == set()                                                    # B shows none of them
    # annotation save -> same record, counts update
    iid = sorted(ids)[0]
    r = put(c, f"/api/annotations/{iid}", {"boxes": [{"class_name": pa[0]["class_name"], "x1": 5, "y1": 5, "x2": 50, "y2": 50}],
                                           "expected_revision": None})
    assert r.status_code == 200, j(r)
    grid, annot, st = _scope_ids(c, A)
    assert grid == annot == ids and st["annotated"] == 1 and st["unannotated"] == 2
    assert ds.get_annotation(iid)["revision"] == 1 and len(ds.list_images(include_archived=True)) == n0 + 3
    # the same files uploaded for product B: B's own records (unannotated), A's records not moved or changed
    again = ds.import_images([_img(tmp_path, f"a{i}", i) for i in range(3)], {"product_id": B[0], "variant_id": B[1]})
    assert len(again["imported"]) == 3 and again["also_in_other_products"] == 3 and not again["duplicates"]
    assert all(ds.owner_of(ds.get_meta(i)) == A for i in ids) and ds.get_annotation(iid)["revision"] == 1
    assert _scope_ids(c, B)[0] == set(again["imported"]) and all(ds.get_annotation(i) is None for i in again["imported"])
    ds.delete_images(again["imported"])                                                    # A's files stay
    assert all(ds.image_path(i).exists() for i in ids)
    assert _scope_ids(c, B)[0] == set() and len(ds.list_images(include_archived=True)) == n0 + 3
    # B has no packet configuration: tagging refused with the reason, upload without tags allowed
    with pytest.raises(DatasetError, match="no packets configured"):
        ds.import_images([_img(tmp_path, "b0", 99)], {"product_id": B[0], "variant_id": B[1], "packet_type_ids": [pb["id"]]})
    assert len(ds.list_images(include_archived=True)) == n0 + 3                            # nothing half-imported
    rb = ds.import_images([_img(tmp_path, "b1", 98)], {"product_id": B[0], "variant_id": B[1]})
    assert _scope_ids(c, B)[0] == set(rb["imported"])


# 2 + 8: another product's packet can never be tagged; bulk tagging never moves images; existing data intact
def test_foreign_packet_tags_refused_and_existing_data_kept(web, tmp_path):
    app, c, p = web
    A, B, pa, pb = _setup(c, p)
    ds = p.datasets
    from vision_platform.services.datasets import DatasetError
    with pytest.raises(DatasetError, match="not configured for Kit A"):
        ds.import_images([_img(tmp_path, "x", 1)], {"product_id": A[0], "variant_id": A[1], "packet_type_ids": [pb["id"]]})
    with pytest.raises(DatasetError, match="not configured for Kit A"):                    # P3: product's, not variant's
        ds.import_images([_img(tmp_path, "x", 1)], {"product_id": A[0], "variant_id": A[1], "packet_type_ids": [pa[2]["id"]]})
    ids = ds.import_images([_img(tmp_path, f"k{i}", 10 + i) for i in range(2)], {"product_id": A[0], "variant_id": A[1]})["imported"]
    for i in ids:
        ds.save_annotation(i, [{"class_name": pa[1]["class_name"], "x1": 5, "y1": 5, "x2": 50, "y2": 50}], expected_revision=None)
    v = ds.create_version(None, "keep", scope=A)
    before = ({i: ds.get_annotation(i) for i in ids}, ds.get_version(v["version"]))
    r = post(c, "/api/datasets/images/tags", {"ids": ids, "changes": {"packet_type_ids": [pb["id"]]}})
    assert r.status_code == 400 and "not configured for Kit A" in j(r)["error"]["message"]
    r = post(c, "/api/datasets/images/tags", {"ids": ids, "changes": {"packet_type_ids": [pa[1]["id"]]}})
    assert r.status_code == 200
    assert all(ds.owner_of(ds.get_meta(i)) == A for i in ids)
    assert ({i: ds.get_annotation(i) for i in ids}, ds.get_version(v["version"])) == before


def test_upload_dialog_uses_the_variant_endpoint_not_a_global_list():
    from pathlib import Path
    js = (Path(__file__).resolve().parent.parent / "vision_platform/web/static/js/datasets.js").read_text(encoding="utf-8")
    body = js[js.index("async function tagsDialog"):js.index("// ==================================================================== import")]
    assert "/packet-types" in body and "SUMMARY.packet_types" not in body and "PRODUCTS.map" not in body
    assert "renderKpis(SUMMARY.stats)" not in js                         # KPIs always for the selected scope
