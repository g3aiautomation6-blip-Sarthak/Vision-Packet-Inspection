"""Operator workflow: the inspection configuration is RESOLVED from the product configuration (never chosen by the
operator, never silently substituted), the technical assignment is validated, and the WebRTC transport refuses
requests it cannot serve. Fast tests (temporary workspace, POC2's real code / product table, no weights loaded).

Run:  python -m pytest tests/test_operator.py -q
The camera / video path itself is checked end-to-end in a real browser (see README: operator live inspection)."""
import hashlib
import json
from pathlib import Path

import pytest

from test_web_api import j, post, put, web  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def eng_ok(platform):
    from vision_platform.engine import engine_status
    ok, msg = engine_status(platform.cfg)
    if not ok:
        pytest.skip(f"POC2 engine unavailable: {msg}")
    return platform


def _import(p):
    from vision_platform import engines
    return {r["poc2_product"]: r for r in engines.import_poc2_products(p, "test: POC2 product configurations")}


def _files(p):
    d = Path(p.ws.root)
    return {str(f.relative_to(d)): hashlib.md5(f.read_bytes()).hexdigest()
            for sub in ("catalog/products", "catalog/recipes", "models", "datasets") if (d / sub).exists()
            for f in sorted((d / sub).rglob("*")) if f.is_file()}


def test_without_configuration_the_operator_is_blocked_with_a_plain_message(eng_ok):
    p = eng_ok
    r = _import(p)["5.4kW"]
    res = p.inspection.resolve(r["product_id"], r["variant_id"])
    assert not res["ready"] and res["source"] == "none"
    assert "No deployed model available" in res["message"]
    assert "Model Registry" in res["message"]                                     # tells where, in plain words
    assert res["problems"]                                                         # technical reasons kept separately


def test_each_poc2_product_resolves_without_manual_model_setup(eng_ok):
    """After the technician's one-time assignment, every POC2 product resolves to the POC2 pipeline + its recipe."""
    from packet_vision.products import PRODUCTS
    p = eng_ok
    rep = _import(p)
    for key, r in rep.items():
        p.inspection.assign_configuration(r["product_id"], r["variant_id"], {"engine": "poc2", "revision": r["revision"]},
                                          "proven pipeline")
    for key, r in rep.items():
        res = p.inspection.resolve(r["product_id"], r["variant_id"])
        assert res["ready"], (key, res["problems"])
        assert res["selection"] == {"engine": "poc2", "model_id": None, "revision": r["revision"], "source": "assigned"}
        st = res["status"]
        assert st["engine"] == "poc2" and st["demonstration"]                     # honest: not production-verified
        by_slot = {x["slot"]: st["class_map"][x["class_name"]] for x in st["revision"]["packets"]}
        assert by_slot == PRODUCTS[key]                                            # the correct POC2 pipeline mapping
        assert res["message"].startswith("Inspection configuration ready")


def test_assignment_changes_only_that_variant(eng_ok):
    p = eng_ok
    rep = _import(p)
    a, b = rep["3.6kW"], rep["10kW"]
    before = _files(p)
    p.inspection.assign_configuration(a["product_id"], a["variant_id"], {"engine": "poc2", "revision": a["revision"]}, "x")
    after = _files(p)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed == {str(Path("catalog/products") / f"{a['product_id']}.json")}   # no weights, datasets, others
    assert p.inspection.resolve(b["product_id"], b["variant_id"])["source"] == "none"
    _, v = p.catalog.get_variant(a["product_id"], a["variant_id"])
    assert v["inspection_assignment_history"][-1]["reason"] == "x"


def test_unsupported_combinations_cannot_be_assigned(eng_ok):
    p = eng_ok
    r = _import(p)["5.4kW"]
    pid, vid = r["product_id"], r["variant_id"]
    from vision_platform.services.inspection import InspectionUnavailable
    pt = p.catalog.add_packet_type("PX", "packet POC2 does not know", "PX_UNKNOWN", product_id=pid)
    prev = p.catalog.get_revision(pid, vid, r["revision"])
    nr = p.catalog.create_revision(pid, vid, [{"packet_type_id": x["packet_type_id"], "expected_qty": x["expected_qty"]}
                                              for x in prev["packets"]] + [{"packet_type_id": pt["id"]}])
    with pytest.raises(InspectionUnavailable, match="DRAFT|draft"):               # a draft is never assignable
        p.inspection.assign_configuration(pid, vid, {"engine": "poc2", "revision": nr["revision"]}, "x")
    p.catalog.submit(pid, vid, nr["revision"])
    with pytest.raises(InspectionUnavailable, match="not compatible|mapping"):   # a packet the engine cannot see
        p.inspection.assign_configuration(pid, vid, {"engine": "poc2", "revision": nr["revision"]}, "x")
    with pytest.raises(InspectionUnavailable):                                     # platform: needs an approved model
        p.inspection.assign_configuration(pid, vid, {"engine": "platform", "revision": r["revision"]}, "x")
    assert p.catalog.get_variant(pid, vid)[1].get("inspection_assignment") is None


def test_broken_assignment_blocks_instead_of_falling_back(eng_ok):
    p = eng_ok
    r = _import(p)["5.4kW"]
    pid, vid = r["product_id"], r["variant_id"]
    p.inspection.assign_configuration(pid, vid, {"engine": "poc2", "revision": r["revision"]}, "ok")
    # the assigned recipe's packet loses its POC2 mapping (e.g. edited by someone) -> blocked, never replaced
    rev = p.catalog.get_revision(pid, vid, r["revision"])
    pt = p.catalog.packet_type_by_class(rev["packets"][0]["class_name"])
    p.catalog.set_packet_type_engine_class(pt["id"], "poc2", "NOT_A_POC2_CLASS", "test")
    res = p.inspection.resolve(pid, vid)
    assert not res["ready"] and res["source"] == "assigned"
    assert "can no longer be used" in res["message"]
    assert res["selection"]["engine"] == "poc2"                                    # no substitute engine / model


def test_operator_api_resolves_and_refuses_blocked_start(web, eng_ok):
    app, c, p = web
    r = _import(p)["10kW"]
    q = f"product_id={r['product_id']}&variant_id={r['variant_id']}"
    v = j(c.get(f"/api/inspection/resolve?{q}"))["data"]
    assert not v["ready"] and v["checks"]["ready"] is False
    resp = post(c, "/api/live/open", {"product_id": r["product_id"], "variant_id": r["variant_id"], "configuration": "auto"})
    assert resp.status_code == 409 and "No deployed model available" in j(resp)["error"]["message"]
    assert p.inspection.live is None                                               # nothing started
    resp = put(c, f"/api/products/{r['product_id']}/variants/{r['variant_id']}/inspection-assignment",
               {"engine": "poc2", "revision": r["revision"], "reason": "proven pipeline"})
    assert resp.status_code == 200, j(resp)
    v = j(resp)["data"]
    assert v["ready"] and v["checks"] == {"configuration_valid": True, "model_compatible": True, "ready": True}
    assert [x["slot"] for x in v["packets"]] == [f"P{i}" for i in range(1, len(v["packets"]) + 1)]
    lst = j(c.get("/api/inspection/variants"))["data"]
    assert any(x["product"]["id"] == r["product_id"] and x["ready"] for x in lst)
    resp = put(c, f"/api/products/{r['product_id']}/variants/{r['variant_id']}/inspection-assignment",
               {"engine": "platform", "model_id": "nope", "revision": r["revision"], "reason": "bad"})
    assert resp.status_code >= 400                                                  # refused, assignment unchanged
    assert j(c.get(f"/api/inspection/resolve?{q}"))["data"]["selection"]["engine"] == "poc2"


def test_rtc_signalling_refuses_what_it_cannot_serve(web):
    app, c, p = web
    resp = post(c, "/api/rtc/offer", {"sdp": "v=0", "type": "offer", "kind": "camera"})
    assert resp.status_code == 409 and "not loaded" in j(resp)["error"]["message"]  # no session -> no camera stream
    assert post(c, "/api/rtc/offer", {"type": "answer"}).status_code == 400
    assert c.post("/api/rtc/close", data="{}", content_type="application/json").status_code == 403   # header required
    d = j(post(c, "/api/rtc/close", {"reason": "page closed"}))["data"]
    assert d["active"] is False
    assert j(c.get("/api/live/state"))["data"]["rtc"]["active"] is False


def test_records_name_the_configuration_that_ran(platform):
    p = platform
    st = {"product": {"name": "Prod"}, "variant": {"name": "V"}, "model": {"id": "m", "version": 1, "md5": "x"},
          "revision": {"revision": 2, "status": "pending_verification", "rules": {"min_confidence": 0.5}},
          "demonstration": True, "engine": "poc2", "selection": {"source": "assigned"}}
    v = {"result": "FAIL", "reasons": ["MISSING: P1 x1"], "expected": {}, "detected": {}, "missing": {}, "duplicates": {},
         "unexpected": {}}
    row = p.inspection.append_record("live", st, v, "browser camera")
    assert row["Mode"] == "live DEMO [poc2]"
    assert row["Product"] == "Prod" and row["Model ID"] == "m" and row["Recipe Revision"] == "2 (pending_verification)"
