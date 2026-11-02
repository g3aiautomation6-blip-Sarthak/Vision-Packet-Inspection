"""Train -> Model Check -> Approve -> Deploy (per product) -> Live Inspection loads the product's deployed model.

  * approval is immediate (no Model Check needed) and never deploys;
  * Deploy targets ONE product variant (its deployment); live inspection of that variant resolves it automatically;
  * four or more products, each with its own model, resolve independently - nothing product-specific in the code;
  * no deployment -> "No deployed model available for this product", never another product's model;
  * several versions of one product: the explicitly deployed one is used (not the newest), history kept;
  * an incompatible model is refused; a Model Check changes nothing (status, deployment, product configuration);
  * a deployed product inspects with its ACTIVE recipe, else its newest SUBMITTED one (never a draft).

Run:  python -m pytest tests/test_product_deployment.py -q
"""
import json
from pathlib import Path

import pytest

from test_web_api import web  # noqa: F401  (fixture)
from vision_platform.services.inspection import InspectionUnavailable
from vision_platform.services.models import ModelError

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _loadable_models(platform):
    """These tests use placeholder weight files: a fake loader stands in for the real one (the deployment check
    "model file exists and loads" itself is covered with a missing file)."""
    from test_services import FakeCache, FakeModel
    platform.inspection.models = FakeCache(FakeModel(platform))


def _product(p, name, classes, submit=True):
    prod = p.catalog.add_product(name)
    pid, vid = prod["id"], prod["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, c) for c in classes]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    if submit:
        p.catalog.submit(pid, vid, 1)
    return pid, vid, [x["class_name"] for x in pts]


def _model(p, tmp_path, name, classes):
    w = tmp_path / f"{name}.pt"
    w.write_bytes(name.encode() * 16)
    return p.models.register(w, name, {"type": "trained"}, classes=list(classes))


def _approved(p, tmp_path, name, classes):
    m = _model(p, tmp_path, name, classes)
    return p.models.approve(m["id"])


def _running(p, pid, vid):
    """The model live / image inspection of this product would load (resolve -> selection -> task_status)."""
    r = p.inspection.resolve(pid, vid)
    st = r["status"]
    return (st["model"] or {}).get("id") if st else None, r


def test_four_products_each_load_their_own_deployed_model(platform, tmp_path):
    p = platform
    prods, models = [], []
    for k, name in enumerate(["Alpha kit", "Beta kit", "Gamma kit", "Delta kit"]):
        pid, vid, cls = _product(p, name, [f"PK{k}A", f"PK{k}B"])
        m = _approved(p, tmp_path, f"model-{k}", cls)
        p.inspection.deploy(m["id"], pid, vid)
        prods.append((pid, vid))
        models.append(m["id"])
    for (pid, vid), mid in zip(prods, models):
        got, r = _running(p, pid, vid)
        assert got == mid and r["source"] == "assigned"
        assert r["status"]["selection"]["model_id"] == mid and not r["status"]["blockers"]
        d = p.catalog.get_variant(pid, vid)[1]["inspection_assignment"]["deployment"]
        assert d["model_id"] == mid and d["model_version"] and d["weights"].endswith(".pt") and d["classes"]
    # a fifth product: configuration + a deployment, no code change
    pid, vid, cls = _product(p, "Epsilon kit", ["PK9A"])
    assert _running(p, pid, vid)[0] is None
    m = _approved(p, tmp_path, "model-9", cls)
    p.inspection.deploy(m["id"], pid, vid)
    assert _running(p, pid, vid)[0] == m["id"]
    # the deployment list the registry / live page shows
    regs = p.models.registry()["product_deployments"]
    assert {(x["product_id"], x["model_id"]) for x in regs} >= {(pp[0], mm) for pp, mm in zip(prods, models)}


def test_no_deployment_means_no_model_never_another_products(platform, tmp_path):
    p = platform
    a = _product(p, "Alpha kit", ["SHARED_1", "SHARED_2"])
    b = _product(p, "Beta kit", ["SHARED_1", "SHARED_2"])[:2]               # same classes as Alpha!
    m = _approved(p, tmp_path, "alpha-model", a[2])
    p.inspection.deploy(m["id"], a[0], a[1])
    p.deploy_model(m["id"], "legacy global pointer too")                   # even a global deployment ...
    got, r = _running(p, *b)
    assert got is None and not r["ready"]                                   # ... is not used for Beta
    assert r["message"].startswith("No deployed model available for")
    assert p.inspection.task_status(*b)["model"] is None                   # technical default: same rule
    assert any("No deployed model available" in x for x in p.inspection.task_status(*b)["blockers"])


def test_legacy_global_deployment_is_used_only_for_the_product_it_was_trained_for(platform, tmp_path):
    from test_services import write_images
    p = platform
    pid, vid, cls = _product(p, "Alpha kit", ["LA1", "LA2"])
    box = lambda c, x: (c, x, 10, x + 30, 50)                                # noqa: E731
    for split in ("train", "val", "test"):
        write_images(p, tmp_path, 2, lambda i: [box(c, 5 + 50 * k) for k, c in enumerate(cls)],
                     {"product_id": pid, "variant_id": vid, "group": split}, split)
    v = p.datasets.create_version(None, "alpha", scope=(pid, vid))
    w = tmp_path / "trained.pt"
    w.write_bytes(b"t" * 64)
    m = p.models.register(w, "trained-on-alpha", {"type": "trained", "dataset_version": v["version"]}, classes=cls,
                          lineage={"dataset_version": v["version"]})
    p.models.approve(m["id"])
    p.deploy_model(m["id"], "deployed before per-product deployment existed")
    got, r = _running(p, pid, vid)
    assert got == m["id"] and r["source"] == "production"
    other = _product(p, "Beta kit", ["LA1", "LA2"])[:2]
    assert _running(p, *other)[0] is None                                  # not trained for Beta -> not used


def test_several_versions_the_explicit_deployment_wins_and_history_is_kept(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, "Alpha kit", ["VA", "VB"])
    v1 = _approved(p, tmp_path, "alpha-v1", cls)
    v2 = _approved(p, tmp_path, "alpha-v2", cls)
    v3 = _model(p, tmp_path, "alpha-v3", cls)                               # newest, candidate
    p.inspection.deploy(v1["id"], pid, vid)
    assert _running(p, pid, vid)[0] == v1["id"]                            # not the newest model
    p.inspection.deploy(v2["id"], pid, vid, "better on new packaging")
    assert _running(p, pid, vid)[0] == v2["id"]
    p.inspection.deploy(v1["id"], pid, vid, "back to v1")                  # rollback = deploy the older one again
    assert _running(p, pid, vid)[0] == v1["id"]
    with pytest.raises(ModelError, match="only approved"):
        p.inspection.deploy(v3["id"], pid, vid)                             # candidates cannot be deployed
    hist = p.catalog.get_variant(pid, vid)[1]["inspection_assignment_history"]
    assert [h["to"]["model_id"] for h in hist] == [v1["id"], v2["id"], v1["id"]]
    assert p.models.get_model(v3["id"])["status"] == "candidate"


def test_approve_is_immediate_and_never_deploys(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, "Alpha kit", ["AA", "AB"])
    m = _model(p, tmp_path, "fresh", cls)
    assert p.policy.eligibility(m["id"])["eligible"]                       # no Model Check needed
    a = p.models.approve(m["id"])
    assert a["status"] == "approved" and a["decisions"][-1]["action"] == "approve"
    assert _running(p, pid, vid)[0] is None and p.models.deployed_ids() == {}
    assert p.policy.eligibility(m["id"])["state"] == "APPROVED"


def test_incompatible_model_is_refused_and_nothing_changes(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, "Alpha kit", ["CA", "CB"])
    ok = _approved(p, tmp_path, "ok", cls)
    p.inspection.deploy(ok["id"], pid, vid)
    wrong = _approved(p, tmp_path, "wrong", ["OTHER"])
    with pytest.raises(InspectionUnavailable, match="cannot deploy"):
        p.inspection.deploy(wrong["id"], pid, vid)
    assert _running(p, pid, vid)[0] == ok["id"]                           # the previous deployment stays


def test_draft_recipe_cannot_be_inspected_submitted_recipe_can(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, "Draft kit", ["DA"], submit=False)
    m = _approved(p, tmp_path, "draft-model", cls)
    with pytest.raises(InspectionUnavailable, match="no submitted recipe"):
        p.inspection.deploy(m["id"], pid, vid)
    p.catalog.submit(pid, vid, 1)
    p.inspection.deploy(m["id"], pid, vid)                                  # submitted (not yet verified) is enough
    st = p.inspection.resolve(pid, vid)["status"]
    assert st["revision"]["revision"] == 1 and not st["blockers"]
    assert any("not ACTIVE" in x for x in st["demonstration_reasons"])    # labelled honestly, not blocked


def test_model_check_changes_nothing(platform, tmp_path):
    from test_evaluation_gates import Model, _setup
    from test_services import FakeCache
    p = platform
    cat, pid, vid, v, train, ev, sha = _setup(p, tmp_path, n_eval=6, recipe=True)
    p.evaluation.models = FakeCache(Model(p))
    m = _approved(p, tmp_path, "checked", ["PK_A", "PK_B"])
    p.inspection.deploy(m["id"], pid, vid)
    before = (json.dumps(p.catalog.get_variant(pid, vid)[1], sort_keys=True), p.models.get_model(m["id"])["status"],
              p.models.get_model(m["id"])["md5"], json.dumps(p.models.registry(), sort_keys=True))
    rep = p.evaluation.run(m["id"], {"type": "dataset_version", "version": v["version"], "splits": ["val"]})
    assert rep["simple"]["check"] in ("GOOD", "NEEDS ATTENTION", "INSUFFICIENT DATA")
    after = (json.dumps(p.catalog.get_variant(pid, vid)[1], sort_keys=True), p.models.get_model(m["id"])["status"],
             p.models.get_model(m["id"])["md5"], json.dumps(p.models.registry(), sort_keys=True))
    assert before == after


def test_deployed_model_cannot_be_rejected_and_switching_products_is_safe(platform, tmp_path):
    p = platform
    pid, vid, cls = _product(p, "Alpha kit", ["SA", "SB"])
    m = _approved(p, tmp_path, "live", cls)
    p.inspection.deploy(m["id"], pid, vid)
    assert p.policy.deployed_to(m["id"])[0]["product_id"] == pid
    p.inspection.live = object()                                            # a running session
    with pytest.raises(InspectionUnavailable, match="already open"):
        p.inspection.open_live(pid, vid)                                    # never two at once / no silent swap
    p.inspection.live = None
    js = (ROOT / "vision_platform/web/static/js/inspection.js").read_text(encoding="utf-8")
    sel = js[js.index("async function selectVariant"):js.index("function renderConfig")]
    assert sel.index('stopAll("product changed")') < sel.index("/api/live/close") < sel.index("/api/inspection/resolve")
    assert "No deployed model available for this product" in js and 'id="op-model"' in js


def test_api_approve_deploy_and_deployments(web, tmp_path):
    from test_web_api import j, post
    app, c, p = web
    pid, vid, cls = _product(p, "Alpha kit", ["WA", "WB"])
    m = _model(p, tmp_path, "api-model", cls)
    assert post(c, f"/api/models/{m['id']}/deploy", {"product_id": pid, "variant_id": vid}).status_code == 400
    assert j(post(c, f"/api/models/{m['id']}/approve", {}))["data"]["status"] == "approved"
    tg = {x["product_id"]: x for x in j(c.get(f"/api/models/{m['id']}/deploy-targets"))["data"]}
    assert tg[pid]["compatible"] and tg[pid]["current"] is None
    assert post(c, f"/api/models/{m['id']}/deploy", {"product_id": pid, "variant_id": vid}).status_code == 200
    dep = {d["product_id"]: d for d in j(c.get("/api/models"))["data"]["deployments"]}
    assert dep[pid]["model"]["id"] == m["id"] and dep[pid]["source"] == "assigned"
    detail = j(c.get(f"/api/models/{m['id']}"))["data"]
    assert detail["deployed"] and detail["deployed_to"][0]["product_id"] == pid
    assert post(c, f"/api/models/{m['id']}/reject", {"reason": "x"}).status_code == 400   # deployed for a product
    v = j(c.get(f"/api/inspection/resolve?product_id={pid}&variant_id={vid}"))["data"]
    assert v["advanced"]["model"]["id"] == m["id"] and v["advanced"]["source"] == "assigned"


def test_trained_model_is_registered_automatically():
    src = (ROOT / "vision_platform/jobs/train_worker.py").read_text(encoding="utf-8")
    assert "reg.register(" in src and "lineage=" in src                   # a finished training job registers it
