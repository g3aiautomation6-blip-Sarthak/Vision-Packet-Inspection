"""Web API tests (Flask test client, temporary workspace, no ML model: the detector is a scripted FakeModel).

Covers: security (local host, CSRF header, origin, path traversal, upload types), JSON error envelopes, catalog and
recipe lifecycle, uploads + imports through background tasks, annotation persistence / conflicts / validation,
leakage-safe split planning + confirmation, readiness / versions, training pre-flight blocks, evaluation tasks,
approval gates, deploy / reject / rollback, image inspection (PASS / FAIL / UNCERTAIN, CSV, write failure),
live-engine refusal, settings validation, reports / backups / health, task-lane conflicts, all pages render.

Run:  python -m pytest tests/test_web_api.py -q
"""
import io
import json
import time

import cv2
import numpy as np
import pytest

from test_services import FakeCache, FakeModel, box_both, make_catalog, register_fake_model, write_images

H = {"X-VP-Request": "1"}


@pytest.fixture
def web(platform):
    from vision_platform.web import create_app
    app = create_app(platform, testing=True)
    return app, app.test_client(), platform


def j(resp):
    data = resp.get_json()
    assert data is not None, resp.data[:200]
    return data


def post(c, url, payload=None, **kw):
    return c.post(url, data=json.dumps(payload or {}), content_type="application/json", headers=H, **kw)


def put(c, url, payload):
    return c.put(url, data=json.dumps(payload), content_type="application/json", headers=H)


def wait_task(c, resp, timeout=60):
    d = j(resp)
    assert resp.status_code == 202, d
    tid = d["data"]["id"]
    end = time.time() + timeout
    while time.time() < end:
        t = j(c.get(f"/api/tasks/{tid}"))["data"]
        if t["status"] != "running":
            return t
        time.sleep(0.05)
    raise TimeoutError(tid)


def test_portal_shutdown_is_forwarded_with_the_csrf_header(web, monkeypatch):
    _, c, _ = web
    sent = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda r, timeout: sent.append(r) or Reply())
    r = post(c, "/api/portal/shutdown")
    assert r.status_code == 200 and j(r)["data"]["forwarded"] is True
    assert sent[0].full_url == "http://127.0.0.1:8000/api/packet/shutdown" and sent[0].get_method() == "POST"
    assert sent[0].get_header("X-vp-request") == "1"


def test_portal_shutdown_refuses_cross_site_requests(web, monkeypatch):
    _, c, _ = web
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("must not reach the portal"))
    assert c.post("/api/portal/shutdown").status_code == 403
    assert c.post("/api/portal/shutdown", headers={**H, "Origin": "http://evil.example"}).status_code == 403
    assert c.post("/portal-shutdown").status_code == 404                 # the unguarded route is gone


def test_portal_shutdown_reports_an_unreachable_portal(web, monkeypatch):
    _, c, _ = web

    def down(*a, **k):
        raise TimeoutError("timed out")
    monkeypatch.setattr("urllib.request.urlopen", down)
    r = post(c, "/api/portal/shutdown")
    assert r.status_code == 502 and j(r)["error"]["code"] == "portal_unavailable"


def test_leaving_the_dashboard_never_requests_a_shutdown():
    from pathlib import Path
    from vision_platform.web import __file__ as web_init
    js = (Path(web_init).parent / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")
    assert "pagehide" not in js and "beforeunload" not in js and "sendBeacon" not in js


def png_bytes(seed=0, size=(120, 160)):
    img = np.random.default_rng(seed).integers(0, 255, (*size, 3), dtype=np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def upload(c, kind, files):
    """files: [(relpath, bytes)] -> upload id"""
    uid = j(post(c, "/api/uploads", {"kind": kind}))["data"]["upload_id"]
    data = {"files": [(io.BytesIO(b), p.split("/")[-1]) for p, b in files], "paths": [p for p, _ in files]}
    r = c.post(f"/api/uploads/{uid}/files", data=data, content_type="multipart/form-data", headers=H)
    return uid, j(r)


# ==================================================================== security / envelopes / pages
def test_pages_render_and_security(web):
    app, c, p = web
    for path in ("/", "/inspection", "/products", "/datasets", "/annotation", "/training", "/evaluation", "/models",
                 "/reports", "/settings"):
        r = c.get(path)
        assert r.status_code == 200 and b"Vision Platform" in r.data, path
        assert "script-src 'self'" in r.headers["Content-Security-Policy"]
    assert j(c.get("/api/status"))["ok"]
    r = c.post("/api/products", data=json.dumps({"name": "x"}), content_type="application/json")
    assert r.status_code == 403 and j(r)["error"]["code"] == "csrf"                    # no custom header
    r = c.get("/api/status", headers={"Host": "evil.example.com"})
    assert r.status_code == 403                                                         # DNS rebinding guard
    r = c.post("/api/products", data="{}", content_type="application/json",
               headers={**H, "Origin": "http://evil.example.com"})
    assert r.status_code == 403
    r = c.get("/api/nope")
    assert r.status_code == 404 and j(r)["ok"] is False
    r = post(c, "/api/products", {})
    assert r.status_code == 400 and "name" in j(r)["error"]["message"]


def test_upload_path_safety_and_types(web):
    app, c, p = web
    uid = j(post(c, "/api/uploads", {"kind": "images"}))["data"]["upload_id"]
    r = c.post(f"/api/uploads/{uid}/files", data={"files": [(io.BytesIO(b"x"), "a.jpg")], "paths": ["../../evil.jpg"]},
               content_type="multipart/form-data", headers=H)
    assert r.status_code == 400 and j(r)["error"]["code"] == "unsafe_path"
    r = c.post(f"/api/uploads/{uid}/files", data={"files": [(io.BytesIO(b"x"), "a.jpg")], "paths": ["C:/Windows/a.jpg"]},
               content_type="multipart/form-data", headers=H)
    assert r.status_code == 400
    _, res = upload(c, "images", [("ok.png", png_bytes()), ("tool.exe", b"MZ"), ("empty.png", b"")])
    assert res["data"]["saved"] == 1 and len(res["data"]["rejected"]) == 2
    assert post(c, "/api/uploads", {"kind": "shell"}).status_code == 400
    assert c.get("/api/uploads/not-a-uuid").status_code == 400
    assert c.get("/api/reports/reports/..%2F..%2Fsecret.md").status_code in (400, 404)
    assert c.get("/api/records/export?day=../../x").status_code == 400
    assert c.get("/api/datasets/images/..%2Fmeta/file").status_code in (400, 404)


# ==================================================================== catalog + recipes
def test_catalog_recipe_lifecycle_api(web):
    app, c, p = web
    assert post(c, "/api/packet-types", {"code": "P1", "name": "Kit", "class_name": "PK_A"}).status_code == 400   # no owner
    prod = j(post(c, "/api/products", {"name": "Inverter Y", "code": "INVY"}))["data"]
    pid, vid = prod["id"], prod["variants"][0]["id"]
    assert post(c, "/api/packet-types", {"code": "P1", "name": "Kit", "class_name": "PK_A", "product_id": pid}).status_code == 201
    pt = j(c.get("/api/packet-types"))["data"][0]
    base = f"/api/products/{pid}/variants/{vid}/revisions"
    r = post(c, base, {"packets": [{"packet_type_id": pt["id"], "expected_qty": 2}], "change_type": "new_product"})
    assert r.status_code == 201 and j(r)["data"]["status"] == "draft"
    assert post(c, base, {"packets": [{"packet_type_id": pt["id"]}]}).status_code == 400          # one open draft
    assert put(c, f"{base}/1", {"packets": [{"packet_type_id": pt["id"], "expected_qty": 3}]}).status_code == 200
    assert post(c, f"{base}/1/submit").status_code == 200
    assert put(c, f"{base}/1", {"note": "x"}).status_code == 400                                 # immutable now
    assert post(c, f"{base}/1/release").status_code == 400                                        # not verified
    view = j(c.get(f"{base}/1"))["data"]
    assert view["packets"][0]["expected_qty"] == 3 and any(n["kind"] == "model" for n in view["needs"])
    prods = j(c.get("/api/products"))["data"]
    assert prods[0]["variants"][0]["status"]["level"] in ("error", "warning")
    r = post(c, f"/api/packet-types/{pt['id']}/appearances", {"description": "blue bag"})
    assert r.status_code == 201
    r = post(c, f"/api/packet-types/{pt['id']}/appearances/2/status", {"status": "verified", "reason": "x",
                                                                      "evaluation_id": "eval_missing"})
    assert r.status_code in (400, 404)
    assert post(c, "/api/classes", {"name": "DEFECT_TORN", "kind": "defect"}).status_code == 201
    assert post(c, "/api/classes", {"name": "bad name"}).status_code == 400


# ==================================================================== datasets, annotations, split
def test_import_annotate_conflict_and_validation(web):
    app, c, p = web
    make_catalog(p)
    uid, _ = upload(c, "images", [("a.png", png_bytes(1)), ("b.png", png_bytes(2))])
    t = wait_task(c, post(c, "/api/datasets/import/images", {"upload_id": uid, "split": "train",
                                                             "tags": {"group": "session-1"}}))
    assert t["status"] == "done" and t["result"]["imported"] == 2
    items = j(c.get("/api/datasets/images"))["data"]["items"]
    assert {i["group"] for i in items} == {"session-1"} and all(i["status"] == "unannotated" for i in items)
    iid = items[0]["id"]
    assert c.get(f"/api/datasets/images/{iid}/file").status_code == 200
    assert c.get(f"/api/datasets/images/{iid}/thumb").status_code == 200
    box = {"class_name": "PK_A", "x1": 10, "y1": 10, "x2": 60, "y2": 70}
    r = put(c, f"/api/annotations/{iid}", {"boxes": [box], "expected_revision": None})
    assert r.status_code == 200 and j(r)["data"]["annotation"]["revision"] == 1
    r = put(c, f"/api/annotations/{iid}", {"boxes": [box, {**box, "class_name": "PK_B"}], "expected_revision": None})
    assert r.status_code == 409 and j(r)["error"]["code"] == "conflict"                         # stale editor
    r = put(c, f"/api/annotations/{iid}", {"boxes": [{**box, "x2": 999}], "expected_revision": 1})
    assert r.status_code == 400                                                                  # outside image
    r = put(c, f"/api/annotations/{iid}", {"boxes": [{**box, "class_name": "NOPE"}], "expected_revision": 1})
    assert r.status_code == 400
    r = put(c, f"/api/annotations/{iid}", {"boxes": [box, {**box, "class_name": "PK_B", "x1": 70, "x2": 110}],
                                          "expected_revision": 1})
    assert j(r)["data"]["annotation"]["revision"] == 2 and j(r)["data"]["history"] == 1
    d = j(c.get(f"/api/datasets/images/{iid}"))["data"]
    assert [b["class_name"] for b in d["annotation"]["boxes"]] == ["PK_A", "PK_B"]
    # duplicates are skipped, not silently re-imported
    uid2, _ = upload(c, "images", [("a_again.png", png_bytes(1))])
    t = wait_task(c, post(c, "/api/datasets/import/images", {"upload_id": uid2}))
    assert t["result"]["imported"] == 0 and t["result"]["duplicates"] == 1


def test_yolo_folder_import_keeps_labels(web):
    app, c, p = web
    make_catalog(p)
    img = cv2.imencode(".jpg", np.zeros((100, 200, 3), np.uint8))[1].tobytes()
    files = [("ds/data.yaml", b"names: [PK_A, PK_B]\n"), ("ds/images/train/x.jpg", img),
             ("ds/labels/train/x.txt", b"0 0.5 0.5 0.2 0.4\n")]
    uid, res = upload(c, "yolo", files)
    assert res["data"]["saved"] == 3
    t = wait_task(c, post(c, "/api/datasets/import/yolo", {"upload_id": uid}))
    assert t["status"] == "done" and t["result"]["annotated"] == 1
    a = p.datasets.get_annotation(p.datasets.list_images()[0]["id"])
    assert a["boxes"][0]["class_name"] == "PK_A" and abs(a["boxes"][0]["x1"] - 80) < 0.6


def test_split_plan_groups_and_confirmation(web):
    app, c, p = web
    cat, a, b, pid, vid = make_catalog(p)
    for g in range(6):
        files = []
        for k in range(3):
            f = p.ws.root / f"g{g}_{k}.png"
            f.write_bytes(png_bytes(100 * g + k))
            files.append(f)
        ids = p.datasets.import_images(files, {"group": f"video_{g}", "product_id": pid, "variant_id": vid,
                                               "packet_type_ids": [a["id"], b["id"]]}, "train")["imported"]
        for i in ids:
            p.datasets.save_annotation(i, [{"class_name": "PK_A", "x1": 5, "y1": 5, "x2": 40, "y2": 40},
                                           {"class_name": "PK_B", "x1": 50, "y1": 50, "x2": 90, "y2": 90}],
                                       expected_revision=None)
    v = p.datasets.create_version(["PK_A", "PK_B"])
    t = wait_task(c, post(c, "/api/datasets/split/plan", {"ratios": {"train": 50, "val": 25, "test": 25}, "seed": 3}))
    plan = t["result"]
    assert plan["units"] == 6 and plan["summary"]["per_split"]["val"]["groups"] >= 1
    assert post(c, "/api/datasets/split/plan", {"ratios": {"train": 50, "val": 10, "test": 10}}).status_code == 202
    if plan["changed_in_versions"]:
        r = post(c, "/api/datasets/split/apply", {"plan_id": plan["id"]})
        assert r.status_code == 409 and j(r)["error"]["code"] == "confirm_required"
    r = post(c, "/api/datasets/split/apply", {"plan_id": plan["id"], "confirm_overwrite": True})
    assert r.status_code == 200
    by_group = {}
    for m in p.datasets.list_images():
        by_group.setdefault(m["group"], set()).add(m["split"])
    assert all(len(s) == 1 for s in by_group.values())                       # a recording never spans splits
    revs = j(c.get("/api/datasets/split/revisions"))["data"]
    assert [x["revision"] for x in revs] == [1, 0]                           # previous assignment preserved
    frozen = p.datasets.get_version(v["version"])
    assert all(x["split"] == "train" for x in frozen["images"])              # the frozen version kept its snapshot
    t = wait_task(c, post(c, "/api/datasets/readiness"))
    assert t["status"] == "done"
    assert j(c.get("/api/datasets/readiness/latest"))["data"]["checks"]


def test_training_preflight_blocks(web):
    app, c, p = web
    opts = j(c.get("/api/training/options"))["data"]
    base = opts["bases"][-1]["spec"] if opts["bases"] else {"type": "weights", "path": "x"}
    r = post(c, "/api/training/preflight", {"dataset_version": 1, "base": base})
    chk = {x["check"]: x for x in j(r)["data"]["checks"]}
    assert not j(r)["data"]["ready"] and not chk["dataset readiness"]["ok"]
    r = post(c, "/api/training/jobs", {"dataset_version": 1, "base": base})
    assert r.status_code == 400
    r = post(c, "/api/training/preflight", {"dataset_version": 1, "base": {"type": "weights", "path": "C:/Windows/notepad.exe"}})
    assert not {x["check"]: x for x in j(r)["data"]["checks"]}["start weights"]["ok"]       # only offered weights


# ==================================================================== evaluation, registry, inspection
def _eval_setup(p, tmp_path, drop=None):
    from test_services import setup_eval
    cat, pid, vid, v = setup_eval(p, tmp_path, drop)
    return cat, pid, vid, v


def test_evaluation_and_model_lifecycle_api(web, tmp_path):
    app, c, p = web
    cat, pid, vid, v = _eval_setup(p, tmp_path)
    good = register_fake_model(p, tmp_path, ["PK_A", "PK_B"], "good")
    t = wait_task(c, post(c, "/api/evaluations", {"model_id": good["id"], "scope": {"type": "dataset_version", "version": 1}}))
    assert t["status"] == "done" and t["result"]["status"] in ("PASS", "PASS_WITH_WARNINGS")
    rep = j(c.get(f"/api/evaluations/{t['result']['id']}"))["data"]
    assert rep["per_class_detector"] and rep["inputs"]["images"] == 5
    # a candidate whose Model Check NEEDS ATTENTION is still approved by a click; deploying needs approval
    p.evaluation.models = FakeCache(FakeModel(p, drop="PK_B"))
    bad = register_fake_model(p, tmp_path, ["PK_A", "PK_B"], "bad")
    tb = wait_task(c, post(c, "/api/evaluations", {"model_id": bad["id"], "scope": {"type": "dataset_version", "version": 1}}))
    assert tb["result"]["status"] == "FAIL"
    rb = j(c.get(f"/api/evaluations/{tb['result']['id']}"))["data"]
    assert rb["failures"] and "predictions" not in rb["failures"][0]
    assert c.get(f"/api/evaluations/{tb['result']['id']}/failures/0/image.jpg").status_code == 200
    assert post(c, f"/api/models/{bad['id']}/deploy", {"reason": "x"}).status_code == 400          # not approved
    assert post(c, f"/api/models/{good['id']}/approve", {}).status_code == 200                      # one click
    assert post(c, f"/api/models/{good['id']}/approve", {}).status_code == 400                      # already approved
    assert post(c, f"/api/models/{good['id']}/deploy", {"reason": "go"}).status_code == 200
    assert post(c, f"/api/models/{good['id']}/reject", {"reason": "x"}).status_code == 400          # deployed
    assert post(c, f"/api/models/{bad['id']}/reject", {"reason": "recall"}).status_code == 200
    p.evaluation.models = FakeCache(FakeModel(p))
    g2 = register_fake_model(p, tmp_path, ["PK_A", "PK_B"], "good2")
    t2 = wait_task(c, post(c, "/api/evaluations", {"model_id": g2["id"], "scope": {"type": "dataset_version", "version": 1}}))
    post(c, f"/api/models/{g2['id']}/approve", {"evaluation_id": t2["result"]["id"], "reason": "better", "acknowledge_warnings": True})
    assert post(c, f"/api/models/{g2['id']}/deploy", {"reason": "upgrade"}).status_code == 200
    r = post(c, f"/api/models/{good['id']}/deploy", {"reason": "field issue", "rollback": True})
    assert r.status_code == 200
    reg = j(c.get("/api/models"))["data"]
    assert reg["deployed_model_id"] == good["id"] and [h["action"] for h in reg["history"]][:1] == ["rollback"]
    detail = j(c.get(f"/api/models/{good['id']}"))["data"]
    assert detail["deployed"] and [d["action"] for d in detail["decisions"]][-1] == "rollback"
    assert all(d["by"] and d["at"] and d["reason"] for d in detail["decisions"])
    # recipe verification via the evaluation flow
    tr = wait_task(c, post(c, "/api/evaluations", {"model_id": good["id"], "scope": {"type": "recipe", "product_id": pid,
                                                                                     "variant_id": vid, "revision": 1}}))
    assert tr["result"]["status"] in ("PASS", "PASS_WITH_WARNINGS")
    base = f"/api/products/{pid}/variants/{vid}/revisions/1"
    assert post(c, f"{base}/verify", {"evaluation_id": tr["result"]["id"]}).status_code == 200
    assert post(c, f"{base}/release").status_code == 200
    # Deploy to this product (Model Registry); Live / image inspection of it then loads the model automatically
    p.inspection.models = FakeCache(FakeModel(p))                # placeholder weights: the fake loader stands in
    tg = j(c.get(f"/api/models/{good['id']}/deploy-targets"))["data"]
    assert [x for x in tg if (x["product_id"], x["variant_id"]) == (pid, vid)][0]["compatible"]
    r = post(c, f"/api/models/{good['id']}/deploy", {"product_id": pid, "variant_id": vid})
    assert r.status_code == 200
    dep = j(c.get("/api/models"))["data"]["deployments"]
    assert [d for d in dep if d["product_id"] == pid][0]["model"]["id"] == good["id"]
    # image inspection: PASS, FAIL, UNCERTAIN, recorded in CSV
    p.inspection.models = FakeCache(FakeModel(p))
    meta = [m for m in p.datasets.list_images() if m["split"] == "val"][0]
    raw = p.datasets.image_path(meta["id"]).read_bytes()
    r = c.post("/api/inspection/image", data={"image": (io.BytesIO(raw), "box.png"), "product_id": pid, "variant_id": vid},
               content_type="multipart/form-data", headers=H)
    res = j(r)["data"]
    assert res["result"] == "PASS" and res["annotated_jpeg"].startswith("data:image/jpeg;base64,") and not res["record_error"]
    p.inspection.models = FakeCache(FakeModel(p, drop="PK_B"))
    res = j(c.post("/api/inspection/image", data={"image": (io.BytesIO(raw), "box.png"), "product_id": pid, "variant_id": vid},
                   content_type="multipart/form-data", headers=H))["data"]
    assert res["result"] == "FAIL" and res["missing"] == {"PK_B": 1}

    class WeakB(FakeModel):                             # PK_B seen only just below the recipe confidence
        def predict(self, img, conf=None):
            out = FakeModel.predict(self, img, conf)
            return [{**d, "conf": 0.42} if d["class_name"] == "PK_B" else d for d in out] + \
                [{"class_name": "PK_A", "conf": 0.40, "box": [0, 0, 5, 5]}]
    p.inspection.models = FakeCache(WeakB(p))
    res = j(c.post("/api/inspection/image", data={"image": (io.BytesIO(raw), "box.png"), "product_id": pid, "variant_id": vid},
                   content_type="multipart/form-data", headers=H))["data"]
    assert res["result"] == "UNCERTAIN" and not res["missing"] and any("UNCERTAIN" in x for x in res["reasons"])
    rows = j(c.get("/api/records"))["data"]["rows"]
    assert [r_["Result"] for r_ in rows][:3] == ["UNCERTAIN", "FAIL", "PASS"] and rows[0]["Model ID"] == good["id"]
    assert rows[0]["Recipe Revision"] == "1"
    exp = c.get("/api/records/export")
    assert exp.status_code == 200 and b"Model ID" in exp.data
    # storage failure is reported on the result, never hidden
    p.inspection.models = FakeCache(FakeModel(p))
    real = p.inspection.records_dir
    blocked = tmp_path / "blocked"
    blocked.write_text("file in the way")
    p.inspection.records_dir = blocked
    res = j(c.post("/api/inspection/image", data={"image": (io.BytesIO(raw), "box.png"), "product_id": pid, "variant_id": vid},
                   content_type="multipart/form-data", headers=H))["data"]
    assert res["record_error"] and "NOT saved" in res["record_error"]
    p.inspection.records_dir = real
    # bad uploads
    r = c.post("/api/inspection/image", data={"image": (io.BytesIO(b"garbage"), "x.png"), "product_id": pid, "variant_id": vid},
               content_type="multipart/form-data", headers=H)
    assert r.status_code == 422


def test_inspection_and_live_blocked_states(web):
    app, c, p = web
    cat, a, b, pid, vid = make_catalog(p)
    st = j(c.get(f"/api/inspection/task-status?product_id={pid}&variant_id={vid}"))["data"]
    assert not st["image_ready"] and len(st["blockers"]) == 2 and not st["live_ready"]
    r = c.post("/api/inspection/image", data={"image": (io.BytesIO(png_bytes()), "x.png"), "product_id": pid, "variant_id": vid},
               content_type="multipart/form-data", headers=H)
    assert r.status_code == 409 and "no submitted recipe" in j(r)["error"]["message"]
    t = wait_task(c, post(c, "/api/live/open", {"product_id": pid, "variant_id": vid}))
    assert t["status"] == "failed" and "No deployed model available" in t["error"]
    assert j(c.get("/api/live/state"))["data"]["open"] is False
    assert c.get("/api/live/stream").status_code == 409
    assert post(c, "/api/live/start").status_code == 409


# ==================================================================== settings, reports, backups, health, tasks
def test_settings_validation(web, tmp_path):
    app, c, p = web
    s = j(c.get("/api/settings"))["data"]
    assert {g["section"] for g in s["governed"]} >= {"acceptance", "evidence"}
    r = put(c, "/api/settings", {"changes": {"training.epochs": 10, "acceptance.min_class_recall": 0.1}})
    assert r.status_code == 400 and "not an editable" in j(r)["error"]["message"]
    assert p.cfg["training"]["epochs"] != 10                                 # nothing applied when one is invalid
    assert put(c, "/api/settings", {"changes": {"training.batch": 999}}).status_code == 400
    assert put(c, "/api/settings", {"changes": {"backup.dir": "relative/path"}}).status_code == 400
    assert put(c, "/api/settings", {"changes": {"backup.dir": str(p.ws.root / "x")}}).status_code == 400
    r = put(c, "/api/settings", {"changes": {"training.epochs": 10, "backup.dir": str(tmp_path / "bk")}})
    assert r.status_code == 200 and p.cfg["training"]["epochs"] == 10
    from vision_platform.core import Platform
    assert Platform(p.cfg).cfg["training"]["epochs"] == 10                  # persisted + re-applied at start-up


def test_reports_backups_health_and_lanes(web, tmp_path):
    app, c, p = web
    put(c, "/api/settings", {"changes": {"backup.dir": str(tmp_path / "bk")}})
    p.catalog.add_product("Backed up")
    t = wait_task(c, post(c, "/api/backups"))
    assert t["status"] == "done" and t["result"]["verified"]
    name = j(c.get("/api/backups"))["data"]["backups"][0]["name"]
    assert j(post(c, f"/api/backups/{name}/verify"))["data"]["ok"]
    assert post(c, "/api/backups/..%2Fx.zip/verify").status_code in (400, 404)
    t = wait_task(c, post(c, f"/api/backups/{name}/restore"))
    assert t["status"] == "done" and t["result"]["verified"]
    (p.ws / "catalog" / "products" / "broken.json").write_text("{", encoding="utf-8")
    issues = j(c.get("/api/health"))["data"]["issues"]
    assert any("unreadable JSON" in i["message"] for i in issues)
    assert j(c.get("/api/dashboard"))["data"]["attention"][0]["text"].startswith("Storage")
    assert c.get("/api/reports/reports/x.md").status_code == 404
    assert c.get("/api/reports/nope/x.md").status_code == 400
    # one task per lane: a second dataset task is refused while the first runs
    tasks = app.config["VP_TASKS"]
    import threading
    ev = threading.Event()
    tasks.start("import", "slow import", lambda: ev.wait(5))
    r = post(c, "/api/datasets/versions", {"note": "x"})
    assert r.status_code == 409 and j(r)["error"]["code"] == "busy"
    ev.set()
    assert j(c.get("/api/audit"))["data"]
    assert isinstance(j(c.get("/api/logs/app"))["data"], list)
