"""Deployment compatibility is checked for the SELECTED product variant only, with each problem labelled by its check.

Regression for "approved model v12 cannot deploy": the product's identity verification (MobileNet) was calibrated for
detector v8 and blocked the deployment outright, and the deploy dialog showed other products' missing recipes as if
they were required. Now: a verification calibrated for another detector is never used with the new one - deployment
runs detector-only with a warning, or is blocked when the product marks verification as REQUIRED; other products'
recipes / models are never checked or changed.

Run:  python -m pytest tests/test_deployment_checks.py -q
"""
import pytest

from test_product_deployment import _approved, _model, _product
from test_web_api import H, j, post, web  # noqa: F401  (fixture)
from vision_platform.services.inspection import InspectionUnavailable
from vision_platform.storage import write_json


@pytest.fixture(autouse=True)
def _loadable_models(platform):
    """These tests use placeholder weight files: a fake loader stands in for the real one (the deployment check
    "model file exists and loads" itself is covered with a missing file)."""
    from test_services import FakeCache, FakeModel
    platform.inspection.models = FakeCache(FakeModel(platform))


def _stale_verification(p, pid, vid, classes, detector_id="model_older_detector"):
    """An ACTIVE identity verification of this product calibrated for ANOTHER detector (as v1 for v8 on 0.1 kW)."""
    write_json(p.verification._cfg_path(pid, vid), {
        "product_id": pid, "variant_id": vid, "active": 1, "history": [],
        "versions": [{"version": 1, "enabled": True, "detection_model_id": detector_id, "classifier_id": "spec_old",
                      "groups": [{"name": " / ".join(classes[:2]), "classes": classes[:2]}],
                      "routing": {"strategy": "group", "max_detector_conf": 0.0, "overlap_iou": 0.5},
                      "fusion": {"w_det": 1.0, "w_spec": 0.5, "min_identity_conf": 0.6, "min_classifier_conf": 0.5},
                      "uncertain_policy": "uncertain", "calibration_id": "cal_old"}]})


def _checks(p, mid, pid, vid):
    out = p.inspection.deployment_checks(mid, pid, vid)
    return out, {c["check"]: c for c in out["checks"]}


def test_new_detector_deploys_to_its_product_without_other_products_recipes(platform, tmp_path):
    p = platform
    a = _product(p, "Kit 0.1", ["A1", "A2", "A3"])
    _product(p, "Kit 10", ["T1", "T2"], submit=False)                       # draft recipe only
    _product(p, "Kit PCB", ["X1"], submit=False)
    m = _approved(p, tmp_path, "v12-like", a[2])
    chk, by = _checks(p, m["id"], a[0], a[1])
    assert chk["ok"] and all(c["ok"] for c in chk["checks"]), chk
    p.inspection.deploy(m["id"], a[0], a[1])                                  # no other product is consulted
    assert p.inspection.deployed_for(a[0], a[1])[0]["id"] == m["id"]


def test_stale_verification_allows_detector_only_deployment(platform, tmp_path):
    p = platform
    a = _product(p, "Kit 0.1", ["A1", "A2", "A3"])
    m = _approved(p, tmp_path, "v12-like", a[2])
    _stale_verification(p, a[0], a[1], a[2])
    chk, by = _checks(p, m["id"], a[0], a[1])
    assert chk["ok"] and by["verification"]["ok"]
    assert any("calibrated for detection model model_older_detector" in w and "detector-only" in w
               for w in chk["warnings"]), chk["warnings"]
    p.inspection.deploy(m["id"], a[0], a[1])
    st = p.inspection.resolve(a[0], a[1])["status"]
    assert st["verification"]["mode"] == "YOLO only" and st["specialist"] is None    # the stale one is never used
    assert st["model"]["id"] == m["id"] and not st["blockers"]


def test_required_verification_blocks_a_detector_it_was_not_calibrated_for(platform, tmp_path):
    p = platform
    a = _product(p, "Kit 0.1", ["A1", "A2", "A3"])
    m = _approved(p, tmp_path, "v12-like", a[2])
    _stale_verification(p, a[0], a[1], a[2])
    p.verification.set_required(a[0], a[1], True, "P2/P3 identity must be verified")
    chk, by = _checks(p, m["id"], a[0], a[1])
    assert not chk["ok"] and not by["verification"]["ok"] and by["verification"]["optional"]
    assert "REQUIRED" in by["verification"]["messages"][0] and "re-calibrate" in by["verification"]["messages"][0]
    assert all(c["ok"] for c in chk["checks"] if c["check"] != "verification")       # nothing else is blamed
    with pytest.raises(InspectionUnavailable, match="identity verification"):
        p.inspection.deploy(m["id"], a[0], a[1])
    assert p.inspection.deployed_for(a[0], a[1])[0] is None
    p.verification.set_required(a[0], a[1], False, "detector-only accepted until re-calibration")
    p.inspection.deploy(m["id"], a[0], a[1])
    assert p.inspection.deployed_for(a[0], a[1])[0]["id"] == m["id"]


def test_missing_recipe_is_reported_only_for_the_selected_product(platform, tmp_path):
    p = platform
    a = _product(p, "Kit 0.1", ["A1", "A2"])
    b = _product(p, "Kit 10", ["T1", "T2"], submit=False)
    m = _approved(p, tmp_path, "m", a[2] + b[2])
    chk_b, by_b = _checks(p, m["id"], b[0], b[1])
    assert not by_b["recipe"]["ok"] and "no submitted recipe" in by_b["recipe"]["messages"][0]
    chk_a, _ = _checks(p, m["id"], a[0], a[1])
    assert chk_a["ok"] and "Kit 10" not in str(chk_a)                           # B's recipe never blocks A
    with pytest.raises(InspectionUnavailable, match="submitted recipe"):
        p.inspection.deploy(m["id"], b[0], b[1])


def test_artifact_and_class_checks_name_their_cause(platform, tmp_path):
    p = platform
    a = _product(p, "Kit 0.1", ["A1", "A2"])
    wrong = _approved(p, tmp_path, "wrong", ["OTHER"])
    _, by = _checks(p, wrong["id"], a[0], a[1])
    assert not by["classes"]["ok"] and "cannot output" in by["classes"]["messages"][0]
    gone = _approved(p, tmp_path, "gone", a[2])
    p.models.weights_path(gone["id"]).unlink()
    _, by = _checks(p, gone["id"], a[0], a[1])
    assert not by["artifact"]["ok"] and "missing" in by["artifact"]["messages"][0]


def test_deployments_are_independent_and_live_resolves_each_product(platform, tmp_path):
    p = platform
    a = _product(p, "Kit A", ["A1", "A2"])
    b = _product(p, "Kit B", ["B1", "B2"])
    ma1, mb = _approved(p, tmp_path, "a1", a[2]), _approved(p, tmp_path, "b1", b[2])
    p.inspection.deploy(ma1["id"], a[0], a[1])
    p.inspection.deploy(mb["id"], b[0], b[1])
    ma2 = _approved(p, tmp_path, "a2", a[2])
    rev_b = p.catalog.get_variant(b[0], b[1])[1]
    p.inspection.deploy(ma2["id"], a[0], a[1])                                # update A only
    assert p.catalog.get_variant(b[0], b[1])[1] == rev_b                      # B untouched (deployment + recipe)
    assert p.inspection.resolve(a[0], a[1])["status"]["model"]["id"] == ma2["id"]
    assert p.inspection.resolve(b[0], b[1])["status"]["model"]["id"] == mb["id"]


def test_api_targets_and_required_setting(web, tmp_path):
    app, c, p = web
    a = _product(p, "Kit 0.1", ["A1", "A2", "A3"])
    _product(p, "Kit 10", ["T1"], submit=False)
    m = _model(p, tmp_path, "api-v12", a[2])
    assert j(post(c, f"/api/models/{m['id']}/approve", {}))["data"]["status"] == "approved"
    _stale_verification(p, a[0], a[1], a[2])
    tg = {t["label"]: t for t in j(c.get(f"/api/models/{m['id']}/deploy-targets"))["data"]}
    assert tg["Kit 0.1"]["compatible"] and any("detector-only" in w for w in tg["Kit 0.1"]["warnings"])
    assert not tg["Kit 10"]["compatible"] and [x["check"] for x in tg["Kit 10"]["checks"] if not x["ok"]] == ["recipe"]
    r = post(c, f"/api/verification/{a[0]}/{a[1]}/required", {"required": True, "reason": "must verify"})
    assert r.status_code == 200 and j(r)["data"]["required"] is True
    r = post(c, f"/api/models/{m['id']}/deploy", {"product_id": a[0], "variant_id": a[1]})
    assert r.status_code == 400 and "identity verification" in j(r)["error"]["message"]
    post(c, f"/api/verification/{a[0]}/{a[1]}/required", {"required": False, "reason": "detector-only for now"})
    assert post(c, f"/api/models/{m['id']}/deploy", {"product_id": a[0], "variant_id": a[1]}).status_code == 200
