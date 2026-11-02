"""Products & Recipes: packet types are product-scoped, recipe rows are explicit (never a default P1), duplicates are
refused, variants are isolated, removing a row / deleting a packet type never touches annotations, deletion keeps
unrelated records. API level (the browser flow is checked against a workspace copy separately).

Run:  python -m pytest tests/test_recipes.py -q
"""
import json
from pathlib import Path

import pytest

from test_services import write_images
from test_web_api import j, post, put, web  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parent.parent
H = {"X-VP-Request": "1"}


def _delete(c, url, payload):
    return c.delete(url, data=json.dumps(payload), content_type="application/json", headers=H)


def _product(c, name):
    prod = j(post(c, "/api/products", {"name": name}))["data"]
    return prod["id"], prod["variants"][0]["id"]


def _new_pt(c, pid, code, name=""):
    return post(c, f"/api/products/{pid}/packet-types", {"code": code, "name": name})


# 1 + 2 + 3: no default packet; new packet types are product-scoped with stable ids; explicit selection
def test_packet_types_are_product_scoped_and_never_defaulted(web):
    app, c, p = web
    a, av = _product(c, "Kit A")
    b, bv = _product(c, "Kit B")
    assert j(c.get(f"/api/products/{a}/packet-types"))["data"] == []          # nothing pre-made, nothing defaulted
    r = _new_pt(c, a, "P1", "Cable bag")
    assert r.status_code == 201
    pt = j(r)["data"]
    assert pt["product_id"] == a and pt["code"] == "P1" and pt["id"] and not pt["shared"]
    assert j(_new_pt(c, a, "p1"))["error"]["message"] == "This packet already exists."    # case-insensitive, in scope
    assert j(_new_pt(c, a, " "))["error"]["message"] == "Enter a packet name."
    pt_b = j(_new_pt(c, b, "P1"))["data"]                                        # same code, other product: allowed
    assert pt_b["id"] != pt["id"] and pt_b["class_name"] != pt["class_name"]
    assert [x["id"] for x in j(c.get(f"/api/products/{a}/packet-types"))["data"]] == [pt["id"]]
    assert [x["id"] for x in j(c.get(f"/api/products/{b}/packet-types"))["data"]] == [pt_b["id"]]
    # creating a packet type adds it to no recipe
    assert p.catalog.list_revisions(a, av) == [] and p.catalog.list_revisions(b, bv) == []
    # a recipe row must name its packet type explicitly
    r = post(c, f"/api/products/{a}/variants/{av}/revisions", {"packets": [{"expected_qty": 1}]})
    assert r.status_code == 400
    r = post(c, f"/api/products/{a}/variants/{av}/revisions", {"packets": [{"packet_type_id": pt["id"], "expected_qty": 2}]})
    assert r.status_code in (200, 201) and [x["packet_type_id"] for x in j(r)["data"]["packets"]] == [pt["id"]]


# 4: duplicate rows refused; cross-product packet refused (backend, not only the UI)
def test_duplicates_and_foreign_packets_are_refused(web):
    app, c, p = web
    a, av = _product(c, "Kit A")
    b, bv = _product(c, "Kit B")
    pa = j(_new_pt(c, a, "P1"))["data"]
    pb = j(_new_pt(c, b, "Q1"))["data"]
    url = f"/api/products/{a}/variants/{av}/revisions"
    r = post(c, url, {"packets": [{"packet_type_id": pa["id"]}, {"packet_type_id": pa["id"]}]})
    assert r.status_code == 400 and "already in the recipe" in j(r)["error"]["message"]
    r = post(c, url, {"packets": [{"packet_type_id": pb["id"]}]})
    assert r.status_code == 400 and "belongs to product" in j(r)["error"]["message"]
    assert p.catalog.list_revisions(a, av) == []                                 # nothing saved


# 5 + 9: editing one variant never touches its sibling; what is saved is what is read back (incl. optional)
def test_variant_isolation_and_round_trip(web):
    app, c, p = web
    a, v1 = _product(c, "Kit A")
    j(post(c, f"/api/products/{a}/variants", {"name": "Export"}))
    v2 = next(v["id"] for v in p.catalog.get_product(a)["variants"] if v["name"] == "Export")
    p1, p2 = j(_new_pt(c, a, "P1"))["data"], j(_new_pt(c, a, "P2"))["data"]
    base = f"/api/products/{a}/variants"
    r1 = j(post(c, f"{base}/{v1}/revisions", {"packets": [{"packet_type_id": p1["id"], "expected_qty": 2, "slot": "P1"},
                                                         {"packet_type_id": p2["id"], "required": False, "slot": "P2"}]}))["data"]
    before = p.catalog.get_revision(a, v1, r1["revision"])
    j(post(c, f"{base}/{v2}/revisions", {"packets": [{"packet_type_id": p1["id"], "expected_qty": 5}]}))
    r = put(c, f"{base}/{v2}/revisions/1", {"packets": [{"packet_type_id": p2["id"], "expected_qty": 3}]})
    assert r.status_code == 200
    assert p.catalog.get_revision(a, v1, r1["revision"]) == before                    # sibling untouched
    got = j(c.get(f"{base}/{v1}/revisions/{r1['revision']}"))["data"]
    assert [(x["packet_type_id"], x["expected_qty"], x["slot"], x.get("required", True)) for x in got["packets"]] == \
        [(p1["id"], 2, "P1", True), (p2["id"], 1, "P2", False)]
    assert got["rules"]["optional"] == {p2["class_name"]: 1} and got["status"] == "draft"   # saved != approved


# 6 + 7: removing a row keeps the packet type + annotations; deleting a packet type checks dependencies
def test_remove_row_and_delete_packet_type_with_dependency_check(web, tmp_path):
    app, c, p = web
    a, av = _product(c, "Kit A")
    p1, p2 = j(_new_pt(c, a, "P1"))["data"], j(_new_pt(c, a, "P2"))["data"]
    url = f"/api/products/{a}/variants/{av}/revisions"
    j(post(c, url, {"packets": [{"packet_type_id": p1["id"]}, {"packet_type_id": p2["id"]}]}))
    ids = write_images(p, tmp_path, 2, lambda i: [(p2["class_name"], 5, 5, 40, 40)], {"product_id": a, "variant_id": av}, "train")
    ann = {i: p.datasets.get_annotation(i) for i in ids}
    assert put(c, f"{url}/1", {"packets": [{"packet_type_id": p1["id"]}]}).status_code == 200     # row removed
    assert p.catalog.get_packet_type(p2["id"])                                                    # type kept
    assert {i: p.datasets.get_annotation(i) for i in ids} == ann                                 # annotations kept
    u = j(c.get(f"/api/packet-types/{p2['id']}/usage"))["data"]
    assert u["annotated_images"] == 2 and not u["can_delete"]
    r = _delete(c, f"/api/packet-types/{p2['id']}", {"reason": "x"})
    assert r.status_code == 400 and "annotated image(s) use this packet" in j(r)["error"]["message"]
    r = _delete(c, f"/api/packet-types/{p1['id']}", {"reason": "x"})
    assert r.status_code == 400 and "Remove it from those recipes first" in j(r)["error"]["message"]
    p3 = j(_new_pt(c, a, "P3"))["data"]                                         # unused -> deletable
    assert _delete(c, f"/api/packet-types/{p3['id']}", {"reason": "typo"}).status_code == 200
    assert p3["id"] not in {x["id"] for x in p.catalog.list_packet_types()}
    assert {i: p.datasets.get_annotation(i) for i in ids} == ann


# 8: deleting a product removes its own packet types, keeps unrelated products and leaves no broken reference
def test_product_deletion_keeps_unrelated_records(web, tmp_path):
    app, c, p = web
    a, av = _product(c, "Kit A")
    b, bv = _product(c, "Kit B")
    pa, pb = j(_new_pt(c, a, "P1"))["data"], j(_new_pt(c, b, "P1"))["data"]
    j(post(c, f"/api/products/{a}/variants/{av}/revisions", {"packets": [{"packet_type_id": pa["id"]}]}))
    j(post(c, f"/api/products/{b}/variants/{bv}/revisions", {"packets": [{"packet_type_id": pb["id"]}]}))
    ib = write_images(p, tmp_path, 2, lambda i: [(pb["class_name"], 5, 5, 40, 40)], {"product_id": b, "variant_id": bv}, "train")
    before_b = (p.catalog.get_product(b), p.catalog.get_revision(b, bv, 1), {i: p.datasets.get_annotation(i) for i in ib})
    pv = j(c.get(f"/api/products/{a}/delete-preview"))["data"]
    assert pv["delete"]["packet_types"] == ["P1"]
    r = _delete(c, f"/api/products/{a}", {"reason": "test"})
    assert r.status_code == 200 and j(r)["data"]["packet_types"][0]["action"] == "deleted"
    assert pa["id"] not in {x["id"] for x in p.catalog.list_packet_types()}
    assert (p.catalog.get_product(b), p.catalog.get_revision(b, bv, 1), {i: p.datasets.get_annotation(i) for i in ib}) == before_b
    assert p.purge.integrity()["ok"], p.purge.integrity()


# 10: existing records stay readable; the one-time migration scopes packet types by their recipe usage
def test_migration_scopes_existing_packet_types(platform):
    p = platform
    cat = p.catalog
    k1, k2 = cat.add_product("K1"), cat.add_product("K2")
    a = cat.add_packet_type("X1", "x", "X1_CLS", product_id=k1["id"])
    s = cat.add_packet_type("S1", "used by two", "S1_CLS", product_id=k1["id"])
    cat.share_packet_type(s["id"], k2["id"], "test: build the legacy recipes")
    for k in (k1, k2):
        cat.create_revision(k["id"], k["variants"][0]["id"], [{"packet_type_id": s["id"]}] +
                            ([{"packet_type_id": a["id"]}] if k is k1 else []))
    pts = cat.list_packet_types()
    for x in pts:                                                       # as written before scoping existed
        for f in ("product_id", "shared_with", "status", "share_history"):
            x.pop(f, None)
    cat._save_packet_types(pts)
    out = dict(cat.ensure_packet_type_scopes())
    assert out == {a["id"]: k1["id"], s["id"]: None}                    # one user -> its product; several -> UNASSIGNED
    s_now = cat.get_packet_type(s["id"])
    assert s_now["unowned_reason"] and not any(x["id"] == s["id"] for k in (k1, k2)
                                               for x in cat.packet_types_for(k["id"]))   # never implicitly shared
    assert cat.ensure_packet_type_scopes() == []                        # idempotent
    assert cat.get_revision(k1["id"], k1["variants"][0]["id"], 1)["packets"]   # recipes still readable


# 11: one view - no Operator / Technical toggle; the editor never pre-fills a packet row
def test_products_page_has_no_view_toggle_and_no_default_row():
    js = (ROOT / "vision_platform/web/static/js/products.js").read_text(encoding="utf-8")
    assert "Technical view" not in js and "Operator view" not in js and "vp.products.view" not in js
    assert "[{}]" not in js                                            # no empty row (= first packet type) by default
    assert 'input[name="pk"]:checked' in js and "Select a packet" in js  # adding needs an explicit selection
