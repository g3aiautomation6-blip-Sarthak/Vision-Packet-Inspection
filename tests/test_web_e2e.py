"""End-to-end workflows A-E through the WEB application on REAL data (POC2 detector, P2/P3 ONNX specialist, the
1,380-image POC2 dataset, POC2 production videos), with a real Flask server and a real headless Edge browser.

Run:  python -m pytest tests/test_web_e2e.py -q -s        (~10-15 min, CPU; skipped without POC2 assets / Edge)

Two servers share one temporary workspace:
  * DEFAULT - the production criteria of platform_config.yaml (nothing relaxed);
  * MECHANISM - an explicitly labelled test configuration (relaxed thresholds, no duplicate-case requirement), used
    ONLY to exercise approve / deploy / rollback / release / live inspection with real artifacts, because the POC2
    model honestly fails the production criteria. It proves the controls work, not model quality.
Hardware: no physical packets are placed in front of a camera; camera capture itself is exercised by the benchmark.
"""
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import pytest

from browser import Browser, find_browser, free_port

pytestmark = pytest.mark.slow
ENGINE = Path(os.environ.get("POC2_DATA_ROOT") or Path(__file__).resolve().parents[1] / "engine" / "poc2")
POC2_MODEL = ENGINE / "models" / "yolo_v2" / "best.pt"
POC2_SPEC = ENGINE / "models" / "p2_p3_specialist_v2" / "model.onnx"
if not POC2_MODEL.exists() or not (ENGINE / "Packet _ Dataset" / "yolo_dataset_v2" / "data.yaml").exists():
    pytest.skip("POC2 assets not available", allow_module_level=True)
if find_browser() is None:
    pytest.skip("no Edge / Chrome for the browser tests", allow_module_level=True)

MECHANISM = {"acceptance": {"min_class_precision": 0.60, "min_class_recall": 0.60, "min_eval_instances_per_class": 3},
             "evidence": {"require_duplicate_case": False, "min_heldout_instances_per_class": 5,
                          "min_heldout_instances_high_risk": 10}}
S = {}
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()


class Http:
    def __init__(self, base):
        self.base = base

    def call(self, method, path, payload=None, expect=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json", "X-VP-Request": "1"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                status, body = r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            status, body = e.code, json.loads(e.read())
        if expect is not None:
            assert status == expect, (path, status, body)
        return status, body

    def get(self, path):
        return self.call("GET", path, expect=200)[1]["data"]

    def post(self, path, payload=None, expect=None):
        return self.call("POST", path, payload or {}, expect)

    def task(self, path, payload=None, timeout=1500):
        st, body = self.post(path, payload)
        assert st == 202, body
        tid = body["data"]["id"]
        end = time.time() + timeout
        while time.time() < end:
            t = self.get(f"/api/tasks/{tid}")
            if t["status"] != "running":
                return t
            time.sleep(1)
        raise TimeoutError(path)


def serve(platform):
    from werkzeug.serving import make_server

    from vision_platform.web import create_app
    app = create_app(platform)
    port = free_port()
    srv = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}", app


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from vision_platform.bootstrap import bootstrap
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    ws = tmp_path_factory.mktemp("web_e2e_ws")
    os.environ["POC_PLATFORM_WORKSPACE"] = str(ws)
    pd = Platform(load_config())
    out = bootstrap(pd, with_dataset=True)
    assert out["dataset"]["imported"] == 1380 and out["videos"] == 8
    srv, url, app = serve(pd)
    pm = Platform(load_config(**MECHANISM))
    srv_m, url_m, app_m = serve(pm)
    b = Browser(1500, 950)
    S["poc2_md5"], S["spec_md5"] = md5(POC2_MODEL), md5(POC2_SPEC)
    yield {"url": url, "http": Http(url), "p": pd, "url_m": url_m, "http_m": Http(url_m), "pm": pm, "b": b,
           "tmp": tmp_path_factory.mktemp("web_e2e_files")}
    b.close()
    from vision_platform.web import shutdown
    shutdown(app)
    shutdown(app_m)
    srv.shutdown()
    srv_m.shutdown()


def page(env, path, ready, url_key="url", timeout=60):
    b = env["b"]
    b.goto("about:blank")                             # same URL + #fragment would not reload the page
    b.errors.clear()
    b.goto(env[url_key] + path)
    b.wait(ready, timeout)
    return b


def no_js_errors(b):
    errs = [e for e in b.errors if "favicon" not in e and "Failed to load resource" not in e]
    assert not errs, errs


def modal_yes(b, timeout=20):
    b.wait("document.querySelector('.modal-backdrop [data-yes]') && !document.querySelector('.modal-backdrop [data-yes]').disabled", timeout)
    b.click(".modal-backdrop [data-yes]")


# ==================================================================== Workflow A: existing product
def test_A1_pages_show_real_data(env):
    b = page(env, "/", "document.querySelectorAll('#tasks .dash-product').length === 3")
    assert "Inverter 3.6 kW" in b.eval("document.querySelector('#tasks').innerText")
    b = page(env, "/products", "document.querySelectorAll('#tree .ti[data-v]').length === 3")   # one view, no toggle
    assert not b.eval("!!document.querySelector('[data-view]')")
    b = page(env, "/datasets", "document.querySelectorAll('#grid .thumb').length > 0")
    b.wait("[...document.querySelectorAll('#grid .thumb img')].some(i => i.complete && i.naturalWidth > 0)", 60)
    # the header context (set by the Products page) filters the dataset; switch it to "All products"
    b.eval("const s=document.querySelector('#ctx-product'); s.value=''; s.dispatchEvent(new Event('change')); true")
    b.wait("document.querySelector('#kpis').innerText.includes('whole dataset') && document.querySelector('#kpis').innerText.includes('1380')", 60)
    no_js_errors(b)


def test_A2_readiness_split_version_via_ui_and_api(env):
    h = env["http"]
    p36 = next(p for p in h.get("/api/products") if p["code"] == "3.6kw")
    sc = {"product_id": p36["id"], "variant_id": p36["variants"][0]["id"]}            # ONE product's dataset
    S["scope36"] = sc
    b = env["b"]
    b.goto(env["url"] + "/")
    b.eval(f"localStorage.setItem('vp.context', JSON.stringify({{product_id:'{sc['product_id']}', variant_id:'{sc['variant_id']}'}})); true")
    b = page(env, "/datasets#tab=readiness", "document.querySelector('#run-ready')")
    assert p36["name"] in b.eval("document.querySelector('[data-tabbody] .small.muted').innerText")
    b.click("#run-ready")
    b.wait("document.querySelector('#ready') && document.querySelector('#ready').innerText.includes('Ready to train')", 300)
    # without a product: refused (3 products have data)
    st, body = h.post("/api/datasets/split/plan", {"ratios": {"train": 70, "val": 15, "test": 15}})
    tid = body["data"]["id"]
    while (tk := h.get(f"/api/tasks/{tid}"))["status"] == "running":
        time.sleep(0.3)
    assert tk["status"] == "failed" and "product variants have data" in tk["error"]
    t = h.task("/api/datasets/versions", {"note": "POC2 split (before re-split)", **sc})  # frozen BEFORE the re-split
    S["v_orig"] = t["result"]["version"]
    assert t["result"]["scope"]["product_id"] == sc["product_id"]
    t = h.task("/api/datasets/split/plan", {"ratios": {"train": 70, "val": 15, "test": 15}, "seed": 7, **sc})
    plan = t["result"]
    n36 = h.get(f"/api/datasets/images?limit=1&product_id={sc['product_id']}&variant_id={sc['variant_id']}")["total"]
    assert plan["scope"]["product_id"] == sc["product_id"] and sum(x["images"] for x in plan["summary"]["per_split"].values()) == n36
    assert plan["units"] < n36 and plan["units_merged_by_near_duplicates"] > 0        # leakage clusters merged
    assert plan["leakage"]["groups_spanning_splits"] == 0 and plan["leakage"]["near_duplicate_pairs_across_splits"] == 0
    st, body = h.post("/api/datasets/split/apply", {"plan_id": plan["id"], "confirm_overwrite": True})
    assert st == 200, body
    groups = {}
    for it in h.get(f"/api/datasets/images?limit=1000&product_id={sc['product_id']}&variant_id={sc['variant_id']}")["items"]:
        groups.setdefault(it["group"] or it["id"], set()).add(it["split"])
    assert all(len(s) == 1 for s in groups.values())                                  # no recording spans splits
    t = h.task("/api/datasets/readiness", sc)
    checks = {c["check"]: c for c in t["result"]["checks"]}
    assert checks["split integrity"]["level"] == "ok" and checks["near duplicates"]["level"] == "ok", checks
    t = h.task("/api/datasets/versions", {"note": "web e2e", **sc})
    assert t["result"]["trainable"]
    S["version"] = t["result"]["version"]


def test_A3_training_ui_monitor_refresh_cancel(env):
    # the manual training form was removed (Augment & Train is the workflow); a job started through the API is
    # shown, followed, re-attached after a refresh and cancelled on the Training page of ITS product
    h, v = env["http"], S["version"]
    n_models = len(h.get("/api/models")["models"])
    base = [x["spec"] for x in h.get("/api/training/options")["bases"] if x["spec"]["type"] == "weights"][0]
    st, body = h.post("/api/training/jobs", {"dataset_version": v, "base": base, "epochs": 5, "imgsz": 320, "batch": 16}, expect=201)
    job = body["data"]
    assert job["params"]["epochs"] == 5 and job["dataset_version_ref"]["product_version"] >= 1
    assert job["name"] == f"Candidate from {job['dataset_version_ref']['label']}"     # product-scoped version label
    b = page(env, "/training", "document.querySelector('#job') && document.querySelector('#job').innerText.includes('RUNNING')", timeout=60)
    assert not b.eval("!!document.querySelector('#t-start')")                         # no manual form any more
    b.wait("/epoch [1-9]/.test(document.querySelector('#job').innerText) || document.querySelector('#job').innerText.includes('phase training')", 300)
    assert "/5" in b.eval("document.querySelector('#jobs').innerText")                # the epochs the worker got
    # Workflow E1: browser refresh during training -> the page re-attaches to the running job
    b = page(env, "/training", "document.querySelector('#job #cancel')", timeout=60)
    assert "RUNNING" in b.eval("document.querySelector('#job').innerText")
    b.click("#job #cancel")
    modal_yes(b)
    b.wait("document.querySelector('#job').innerText.includes('CANCELLED')", 120)
    assert h.get(f"/api/training/jobs/{job['id']}")["status"] == "cancelled"
    assert len(h.get("/api/models")["models"]) == n_models                            # nothing registered
    no_js_errors(b)


def test_A4_small_real_training_candidate_checked_not_deployed(env):
    h = env["http"]
    base = [x["spec"] for x in h.get("/api/training/options")["bases"] if x["spec"]["type"] == "weights"][0]
    st, body = h.post("/api/training/jobs", {"dataset_version": S["version"], "base": base, "epochs": 1, "imgsz": 320,
                                             "batch": 16, "name": "web e2e 1-epoch"}, expect=201)
    jid = body["data"]["id"]
    end = time.time() + 900
    while time.time() < end:
        j = h.get(f"/api/training/jobs/{jid}")
        if j["status"] not in ("queued", "running"):
            break
        time.sleep(3)
    assert j["status"] == "completed", j.get("log", "")[-800:]
    assert h.get(f"/api/training/jobs/{jid}/metrics")                                 # real per-epoch results.csv
    cand = j["result_model_id"]
    S["candidate"] = cand
    t = h.task("/api/evaluations", {"model_id": cand, "scope": {"type": "dataset_version", "version": S["version"]},
                                    "include_videos": False})
    assert t["result"]["status"] in ("FAIL", "INSUFFICIENT_EVIDENCE", "NOT_EVALUATED")   # a 1-epoch model
    full = h.get(f"/api/evaluations/{t['result']['id']}")
    assert full["simple"]["check"] in ("NEEDS ATTENTION", "INSUFFICIENT DATA")         # Model Check: informational
    b = page(env, f"/models#{cand}", "document.querySelector('#mdetail #approve')")
    assert b.eval("document.querySelector('#mdetail #approve').disabled") is False     # approval is the user's choice
    assert h.get(f"/api/models/{cand}")["status"] == "candidate"                        # nothing changed by the check
    assert h.get("/api/models")["deployed_model_id"] is None and not h.get(f"/api/models/{cand}")["deployed"]
    assert md5(POC2_MODEL) == S["poc2_md5"] and md5(POC2_SPEC) == S["spec_md5"]       # POC2 artifacts untouched


# ==================================================================== Workflow B: annotation in the browser
def test_B_annotation_canvas_real_mouse(env):
    src = next((ENGINE / "Packet _ Dataset" / "3.6kw").rglob("*.jpg"))
    img = cv2.imread(str(src))
    img = cv2.resize(img, (int(img.shape[1] * 0.9), int(img.shape[0] * 0.9)))       # a real photo, new file content
    f = env["tmp"] / "web_annot_real.jpg"
    cv2.imwrite(str(f), img)
    b = page(env, "/datasets#tab=import", "document.querySelector('#dz-images input[type=file]')")
    b.set_files("#dz-images input[type=file]", [f])
    modal_yes(b)                                                                      # tags dialog -> Continue
    b.wait("document.querySelector('#import-result').innerText.includes('added')", 120)
    h = env["http"]
    it = h.get("/api/datasets/images?q=web_annot_real")["items"][0]
    iid, W, H = it["id"], it["width"], it["height"]
    b = page(env, f"/annotation#id={iid}", f"window.__annot && window.__annot.state().id === '{iid}' && document.querySelector('#stage-msg').hidden")
    time.sleep(0.5)
    scr = lambda x, y: b.eval(f"window.__annot.toScreen({x}, {y})")
    b.click('#classes .cls[data-c="P5_SHARED"]')
    (x1, y1), (x2, y2) = scr(0.2 * W, 0.2 * H), scr(0.45 * W, 0.5 * H)
    b.drag(x1, y1, x2, y2)                                                            # draw
    st = b.eval("window.__annot.state()")
    assert len(st["boxes"]) == 1 and st["boxes"][0]["class_name"] == "P5_SHARED" and st["dirty"]
    b0 = st["boxes"][0]
    cx, cy = scr((b0["x1"] + b0["x2"]) / 2, (b0["y1"] + b0["y2"]) / 2)
    tx, ty = scr((b0["x1"] + b0["x2"]) / 2 + 0.05 * W, (b0["y1"] + b0["y2"]) / 2 + 0.05 * H)
    b.drag(cx, cy, tx, ty)                                                            # move
    b1 = b.eval("window.__annot.state()")["boxes"][0]
    assert abs((b1["x1"] - b0["x1"]) - 0.05 * W) < 3 and abs((b1["y1"] - b0["y1"]) - 0.05 * H) < 3
    sx, sy = scr(b1["x2"], b1["y2"])
    ex, ey = scr(b1["x2"] + 0.05 * W, b1["y2"] + 0.04 * H)
    b.drag(sx, sy, ex, ey)                                                            # resize (south-east handle)
    b2 = b.eval("window.__annot.state()")["boxes"][0]
    assert abs((b2["x2"] - b1["x2"]) - 0.05 * W) < 3 and abs(b2["x1"] - b1["x1"]) < 1
    (p1, q1), (p2, q2) = scr(0.7 * W, 0.6 * H), scr(0.85 * W, 0.8 * H)
    b.drag(p1, q1, p2, q2)                                                            # second box ...
    assert len(b.eval("window.__annot.state()")["boxes"]) == 2
    b.key("Delete", "Delete", 46)                                                     # ... deleted (selected)
    assert len(b.eval("window.__annot.state()")["boxes"]) == 1
    cx, cy = scr((b2["x1"] + b2["x2"]) / 2, (b2["y1"] + b2["y2"]) / 2)
    b.mouse("mouseMoved", cx, cy, buttons=0)
    b.call("Input.dispatchMouseEvent", type="mousePressed", x=cx, y=cy, button="left", buttons=1, clickCount=1)
    b.call("Input.dispatchMouseEvent", type="mouseReleased", x=cx, y=cy, button="left", buttons=0, clickCount=1)
    b.click('#classes .cls[data-c="P2_36_54KW"]')                                     # change label of selection
    assert b.eval("window.__annot.state()")["boxes"][0]["class_name"] == "P2_36_54KW"
    b.key("z", "KeyZ", 90, modifiers=2)                                               # undo -> P5_SHARED
    assert b.eval("window.__annot.state()")["boxes"][0]["class_name"] == "P5_SHARED"
    b.key("y", "KeyY", 89, modifiers=2)                                               # redo -> P2_36_54KW
    assert b.eval("window.__annot.state()")["boxes"][0]["class_name"] == "P2_36_54KW"
    assert "Unsaved" in b.eval("document.querySelector('#save-state').innerText")
    b.key("s", "KeyS", 83, modifiers=2)                                               # Ctrl+S
    b.wait("!window.__annot.state().dirty && window.__annot.state().revision === 1", 30)
    assert "Saved" in b.eval("document.querySelector('#save-state').innerText")
    saved = b.eval("window.__annot.state()")["boxes"]
    b = page(env, f"/annotation#id={iid}", f"window.__annot && window.__annot.state().id === '{iid}' && window.__annot.state().revision === 1")
    assert b.eval("window.__annot.state()")["boxes"] == saved                          # persisted across reload
    no_js_errors(b)
    a = h.get(f"/api/datasets/images/{iid}")["annotation"]
    assert a["revision"] == 1 and [x["class_name"] for x in a["boxes"]] == ["P2_36_54KW"]
    # YOLO export keeps the class index mapping and normalised coordinates
    v = env["p"].datasets.create_version(None, "annotation check", scope=tuple(S["scope36"].values()))
    out, _ = env["p"].datasets.export_yolo(v["version"], env["tmp"] / "yolo_check", splits=("train", "val", "test"))
    split = env["p"].datasets.get_meta(iid)["split"]
    line = (env["tmp"] / "yolo_check" / "labels" / split / f"{iid}.txt").read_text().split()
    bx = a["boxes"][0]
    assert int(line[0]) == v["classes"].index("P2_36_54KW")
    assert abs(float(line[1]) - (bx["x1"] + bx["x2"]) / 2 / W) < 1e-3 and abs(float(line[4]) - (bx["y2"] - bx["y1"]) / H) < 1e-3
    # unsaved-change guard when navigating to another image
    b.drag(*scr(0.1 * W, 0.7 * H), *scr(0.2 * W, 0.85 * H))
    assert b.eval("window.__annot.state()")["dirty"] is True
    b.click("#prev")                                     # the newest import is the last image: go back one
    b.wait("document.querySelector('.modal-backdrop') && document.querySelector('.modal-backdrop').innerText.includes('Unsaved')", 10)
    b.click('.modal-backdrop [data-a="cancel"]')
    assert b.eval("window.__annot.state()")["dirty"] is True


# ==================================================================== Workflow C: model lifecycle (mechanism config)
def _deploy_via_ui(env, model_id, pid, vid):
    """Model Registry of the product (selected in the header) -> Deploy to product… -> choose it -> Deploy."""
    b = page(env, "/", "!!document.querySelector('#content')", "url_m")
    b.eval(f"localStorage.setItem('vp.context', JSON.stringify({{product_id:'{pid}', variant_id:'{vid}'}})); true")
    b = page(env, f"/models#{model_id}", "document.querySelector('#mdetail #deploy') && !document.querySelector('#mdetail #deploy').disabled", "url_m")
    b.click("#mdetail #deploy")
    b.wait("document.querySelector('.modal-backdrop select')", 30)
    b.eval(f"var s=document.querySelector('.modal-backdrop select'); s.value='{pid}|{vid}'; s.dispatchEvent(new Event('change')); true")
    modal_yes(b)
    return b


def test_C_approve_deploy_rollback_via_ui(env):
    hm, pm = env["http_m"], env["pm"]
    pm.datasets.reload()
    p36 = {p["code"]: p for p in hm.get("/api/products")}["3.6kw"]
    pid, vid = p36["id"], p36["variants"][0]["id"]
    poc2 = [m for m in hm.get("/api/models")["models"] if m["name"].startswith("YOLOv8n V2")][0]
    # Model Check: informational (runs the real model, changes nothing)
    t = hm.task("/api/evaluations", {"model_id": poc2["id"], "scope": {"type": "dataset_version", "version": S["v_orig"]},
                                     "include_videos": False})
    assert t["result"]["status"] in ("PASS", "PASS_WITH_WARNINGS"), t
    assert hm.get(f"/api/models/{poc2['id']}")["status"] == "candidate"
    # Approve: one click, immediate
    b = page(env, f"/models#{poc2['id']}", "document.querySelector('#mdetail #approve') && !document.querySelector('#mdetail #approve').disabled", "url_m")
    b.click("#mdetail #approve")
    b.wait("document.querySelector('#mdetail') && document.querySelector('#mdetail').innerText.includes('APPROVED')", 30)
    assert not [d for d in hm.get("/api/models")["deployments"] if d["model"]]           # approval never deploys
    # Deploy to the 3.6 kW product
    b = _deploy_via_ui(env, poc2["id"], pid, vid)
    b.wait("document.querySelector('#deployed').innerText.includes('YOLOv8n V2')", 30)
    dep = {d["product_id"]: d for d in hm.get("/api/models")["deployments"]}
    assert dep[pid]["model"]["id"] == poc2["id"] and dep[pid]["source"] == "assigned"
    assert all(d["model"] is None or d["product_id"] == pid for d in dep.values())        # other products unchanged
    # a second approved release deployed to the product, then back to the first one through the UI
    m2 = pm.models.register(pm.models.weights_path(poc2["id"]), "YOLOv8n V2 re-release", {"type": "imported"},
                            training_image_sha1=pm.models.training_image_sha1(poc2["id"]))
    hm.post(f"/api/models/{m2['id']}/approve", {}, expect=200)
    hm.post(f"/api/models/{m2['id']}/deploy", {"product_id": pid, "variant_id": vid}, expect=200)
    assert {d["product_id"]: d for d in hm.get("/api/models")["deployments"]}[pid]["model"]["id"] == m2["id"]
    b = _deploy_via_ui(env, poc2["id"], pid, vid)
    b.wait(f"document.querySelector('#deployed').innerText.includes('v{poc2['version']}')", 30)
    reg = hm.get("/api/models")
    assert {d["product_id"]: d for d in reg["deployments"]}[pid]["model"]["id"] == poc2["id"]
    assert [x["model_id"] for x in reg["product_deployments"]][:3] == [poc2["id"], m2["id"], poc2["id"]]
    assert pm.models.get_model(poc2["id"])["md5"] == S["poc2_md5"] == md5(pm.models.weights_path(poc2["id"]))
    assert md5(POC2_MODEL) == S["poc2_md5"]
    no_js_errors(b)


# ==================================================================== Workflow D: inspection (mechanism config)
def test_D_image_and_video_inspection_via_ui(env):
    ie = env["pm"].inspection.cfg.setdefault("inspection_engine", {})
    ie["variants"] = {}                                            # the still image runs on the default engine (v2)
    hm, pm = env["http_m"], env["pm"]
    prods = {p["code"]: p for p in hm.get("/api/products")}
    p36 = prods["3.6kw"]
    pid, vid = p36["id"], p36["variants"][0]["id"]
    from test_e2e_real import missing_case_ids
    # still-image cases: P6 is evaluated as VISIBLE (a still image cannot show a placed-then-hidden packet; with
    # the hidden rule those cases are UNCERTAIN by design) - an explicit configuration, restored below for the video
    p6 = next(x for x in hm.get("/api/packet-types") if x["code"] == "P6")
    miss = missing_case_ids(pm, pid, vid)                          # label the missing-packet inspection cases (API)
    hm.post("/api/datasets/images/tags", {"ids": miss, "changes": {"scenario": "missing"}}, expect=200)
    deployed = {d["product_id"]: d for d in hm.get("/api/models")["deployments"]}[pid]["model"]["id"]
    t = hm.task("/api/evaluations", {"model_id": deployed,
                                     "scope": {"type": "recipe", "product_id": pid, "variant_id": vid, "revision": 1}})
    assert t["result"]["status"] in ("PASS", "PASS_WITH_WARNINGS"), t
    hm.post(f"/api/products/{pid}/variants/{vid}/revisions/1/verify", {"evaluation_id": t["result"]["id"]}, expect=200)
    hm.post(f"/api/products/{pid}/variants/{vid}/revisions/1/release", expect=200)
    # still image through the UI (real held-out photo)
    img = [m for m in env["p"].datasets.list_images(product_id=pid) if m["split"] != "train"][0]
    b = env["b"]
    b.goto(env["url_m"] + "/inspection")
    b.eval(f"localStorage.setItem('vp.context', JSON.stringify({{product_id:'{pid}', variant_id:'{vid}'}})); true")
    # operator page: the production configuration (deployed model + ACTIVE r1) is resolved, not chosen
    b = page(env, "/inspection", "document.querySelector('#op-config-status') && document.querySelector('#op-config-status').innerText.includes('Ready to inspect')", "url_m")
    assert not b.eval("!!document.querySelector('#sel-engine, #sel-model, #sel-rev, #ovr-on')")   # no engine / recipe choice
    n0 = len(hm.get("/api/records")["rows"])
    b.set_files("#img-dz input[type=file]", [pm.datasets.image_path(img["id"])])           # Advanced: still image check
    b.wait("['PASS','FAIL','UNCERTAIN'].some(v => document.querySelector('#verdict').className.includes(v))", 120)
    assert b.eval("document.querySelector('#stage-img').naturalWidth > 0")
    rows = hm.get("/api/records")["rows"]
    assert len(rows) == n0 + 1 and rows[0]["Mode"] == "image" and rows[0]["Recipe Revision"] == "1"
    assert rows[0]["Model ID"] == deployed and rows[0]["Specialist MD5"] == S["spec_md5"]
    ie["default_engine"] = "legacy"                                # from here on: the legacy operator UI under test
    b = page(env, "/inspection", "document.querySelector('#op-config-status') && document.querySelector('#op-config-status').innerText.includes('Ready to inspect')", "url_m")
    # recorded production cycle: P6 is placed inside the product and then hidden - the configured hidden rule
    st_p6 = hm.call("PUT", f"/api/packet-types/{p6['id']}/placement", {"placement": "hidden_after_placement",
                                                                      "reason": "e2e: production behaviour of P6"})
    assert st_p6[0] == 200, st_p6
    # recorded production cycle through the live engine, driven from the operator UI (WebRTC video)
    b.click("[data-src=video]")
    b.wait("document.querySelector('#op-vid')", 30)
    v03 = [v for v in hm.get("/api/datasets/videos") if v["original_name"] == "3.6kw_03.mp4"][0]
    b.eval(f"const s=document.querySelector('#op-vid'); s.value = '{v03['id']}'; s.dispatchEvent(new Event('change')); true")
    b.wait("document.querySelector('#op-start') && !document.querySelector('#op-start').disabled", 30)
    b.click("#op-start")
    b.wait("document.querySelector('#cam-state').textContent === 'Inspecting'", 240)
    end = time.time() + 120
    while time.time() < end and hm.get("/api/live/state")["source_running"]:
        time.sleep(1)
    if hm.get("/api/live/state")["cycle"]["state"] not in ("PASS", "FAIL"):
        b.wait("document.querySelector('#op-finish') && !document.querySelector('#op-finish').disabled", 10)
        b.click("#op-finish")
    b.wait("document.querySelector('#verdict').className.includes('PASS') || document.querySelector('#verdict').className.includes('FAIL')", 30)
    ls = hm.get("/api/live/state")                       # evidence for the failure classification (not a relaxation)
    print("live 3.6kw_03 (UI):", (ls.get("verdict") or {}).get("result"), (ls.get("verdict") or {}).get("reasons"),
          ls.get("stats"))
    assert "PASS" in b.eval("document.querySelector('#verdict').className"), (ls.get("verdict"), ls.get("stats"))
    # the expected-packets panel agrees with the PASS: every required packet OK, confirmed = required
    b.wait("Array.from(document.querySelectorAll('#packets [data-pk]')).every(e => e.textContent === 'OK')", 10)
    req = b.eval("JSON.stringify(Array.from(document.querySelectorAll('#packets tbody tr')).map(tr => [tr.cells[1].textContent.trim(), tr.cells[2].textContent.trim()]))")
    assert all(a == c for a, c in json.loads(req)), req
    live_rows = [r for r in hm.get("/api/records")["rows"] if r["Mode"] == "live"]
    assert live_rows and "-PL-" in live_rows[0]["Engine Cycle ID"] and live_rows[0]["Result"] == "PASS"
    # detection review of the finished cycle: tracked packets, automatic corrections, the operator's decision
    b.wait("!document.querySelector('#review-card').hidden && document.querySelectorAll('#review [data-act]').length > 0", 30)
    assert b.eval("document.querySelectorAll('#detections tbody tr').length") > 0
    rv = hm.get("/api/live/review")
    assert rv["model_result"]["result"] == "PASS" and rv["rows"] and all(r["track_id"] is not None for r in rv["rows"])
    b.click("#rv-apply")                                                   # no change: the operator agrees
    b.wait("document.querySelector('#rv-result') && document.querySelector('#rv-result').innerText.includes('Reviewed result: PASS')", 30)
    assert env["pm"].inspection.records_dir.rglob("inspection_reviews.jsonl")
    hm.post("/api/live/close", expect=200)
    no_js_errors(b)
    # blocked states never produce a PASS: 10 kW has no model deployed for it (never another product's model)
    p10 = prods["10kw"]
    st = hm.get(f"/api/inspection/task-status?product_id={p10['id']}&variant_id={p10['variants'][0]['id']}")
    assert not st["image_ready"] and any("No deployed model available" in x for x in st["blockers"]), st["blockers"]
    t = hm.task("/api/live/open", {"product_id": p10["id"], "variant_id": p10["variants"][0]["id"]})
    assert t["status"] == "failed"


# ==================================================================== Workflow E: recovery
def test_E_invalid_inputs_corrupt_artifacts_and_offline(env):
    h, p = env["http"], env["p"]
    assert h.call("POST", "/api/products", {"name": ""})[0] == 400
    assert h.call("PUT", "/api/annotations/img_doesnotexist", {"boxes": []})[0] == 400
    assert h.call("POST", "/api/evaluations", {"model_id": "../../etc", "scope": {"type": "x"}})[0] == 400
    assert h.call("GET", "/api/datasets/images/nope")[0] == 400
    dep_before = env["http_m"].get("/api/models")["deployed_model_id"]
    bad = p.ws / "models" / "model_corrupt_test"
    bad.mkdir()
    (bad / "model.json").write_text("{ truncated", encoding="utf-8")
    cand = S["candidate"]
    (p.ws / "models" / cand / "weights.pt").rename(p.ws / "models" / cand / "weights.pt.moved")
    models = h.get("/api/models")["models"]
    assert all(m["id"] != "model_corrupt_test" for m in models) and len(models) >= 2
    issues = [i["message"] for i in h.get("/api/health")["issues"]]
    assert any("unreadable JSON" in x for x in issues) and "model weights missing" in issues
    st, body = h.post("/api/evaluations", {"model_id": cand, "scope": {"type": "dataset_version", "version": S["version"]},
                                           "include_videos": False})
    tid = body["data"]["id"]
    while (t := h.get(f"/api/tasks/{tid}"))["status"] == "running":
        time.sleep(0.5)
    # recorded as NOT_EVALUATED (technical) - reported, not a crash and never a model-performance FAIL
    assert t["status"] == "done" and t["result"]["status"] == "NOT_EVALUATED" and "weights" in t["result"]["summary"]
    assert env["http_m"].get("/api/models")["deployed_model_id"] == dep_before       # production untouched
    b = page(env, "/reports#tab=health", "document.querySelector('#hr') && document.querySelector('#hr').innerText.includes('unreadable JSON')")
    no_js_errors(b)
    (p.ws / "models" / cand / "weights.pt.moved").rename(p.ws / "models" / cand / "weights.pt")
    # backend gone -> the page says so instead of showing stale success
    srv, url, app = serve(p)
    b.goto(url + "/")
    b.wait("document.querySelector('#engine-status').innerText.includes('connected')", 20)
    srv.shutdown()
    srv.server_close()
    b.wait("document.querySelector('#engine-status').innerText.includes('offline')", 20)
