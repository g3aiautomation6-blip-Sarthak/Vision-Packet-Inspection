"""Annotation is user-controlled; dataset readiness is where quality is judged.

Saving an annotation checks STRUCTURE only (known class, box inside the image, sensible size): classes the recipe
expects but the image does not show are never required, and an image without any box can be saved. Deleting an
image removes all of its records (or, if a frozen dataset version needs it, it can only be removed from the
dataset). Classes and variants can be added, renamed and deleted with every reference kept consistent.

The six packet classes below are TEST DATA created through the API (no product is hard-coded in the platform).
Run:  python -m pytest tests/test_annotation_control.py -q
"""
import json
import threading

import pytest

from conftest import own

from test_services import write_images
from test_web_api import j, post, put, upload, wait_task, web  # noqa: F401  (fixture)

H = {"X-VP-Request": "1"}


def _six(p):
    """A product whose recipe offers six classes."""
    cat = p.catalog
    prod = cat.add_product("Six-pack kit")
    pid, vid = prod["id"], prod["variants"][0]["id"]
    pts = [cat.add_packet_type(f"P{i}", f"packet {i}", f"P{i}_TEST", product_id=pid) for i in range(1, 7)]
    cat.create_revision(pid, vid, [{"packet_type_id": pt["id"]} for pt in pts])
    return pts, pid, vid


def _imgs(p, tmp_path, pts, pid, vid, n=1, split="train", group="g1", tagged=True):
    tags = {"product_id": pid, "variant_id": vid, "group": group,
            "packet_type_ids": [pt["id"] for pt in pts] if tagged else []}
    return write_images(p, tmp_path, n, lambda i: [], tags, split)          # saved as "no objects" (revision 1)


B = lambda c, x: {"class_name": c, "x1": x, "y1": 10, "x2": x + 20, "y2": 50}    # noqa: E731


# ==================================================================== 1-6 saving
def test_save_partial_single_and_empty_annotations(web, tmp_path):
    app, c, p = web
    pts, pid, vid = _six(p)
    a, b, z = _imgs(p, tmp_path, pts, pid, vid, n=3)
    # 1) P1, P2, P3 visible; P4-P6 absent -> saved (only a NON-blocking note)
    r = put(c, f"/api/annotations/{a}", {"boxes": [B("P1_TEST", 5), B("P2_TEST", 40), B("P3_TEST", 80)],
                                        "expected_revision": 1})
    assert r.status_code == 200, j(r)
    d = j(r)["data"]
    assert d["annotation"]["revision"] == 2 and len(d["annotation"]["boxes"]) == 3
    assert d["incomplete"]                                    # 4) the warning is returned, the save happened
    # 2) one object only
    r = put(c, f"/api/annotations/{b}", {"boxes": [B("P5_TEST", 5)], "expected_revision": 1})
    assert r.status_code == 200 and j(r)["data"]["annotation"]["status"] == "annotated"
    # 3) zero boxes, without pressing "mark negative" -> saved as reviewed, no objects
    r = put(c, f"/api/annotations/{z}", {"boxes": [], "expected_revision": 1})
    assert r.status_code == 200
    assert j(r)["data"]["annotation"]["status"] == "negative"     # identical content: revision 1 kept
    r = put(c, f"/api/annotations/{a}", {"boxes": [], "expected_revision": 2})
    assert r.status_code == 200 and j(r)["data"]["annotation"]["boxes"] == [] and \
        j(r)["data"]["annotation"]["revision"] == 3
    # 5) invalid geometry / unknown class are still refused - nothing written
    for bad in ([{**B("P1_TEST", 5), "x2": 9999}], [{**B("P1_TEST", 5), "x2": 6}], [B("NOPE", 5)]):
        r = put(c, f"/api/annotations/{a}", {"boxes": bad, "expected_revision": 3})
        assert r.status_code == 400
    assert p.datasets.get_annotation(a)["revision"] == 3
    # 6) revisions + conflict guard unchanged
    assert len(j(c.get(f"/api/annotations/{a}/history"))["data"]) == 2
    assert put(c, f"/api/annotations/{a}", {"boxes": [B("P1_TEST", 5)], "expected_revision": 1}).status_code == 409


# ==================================================================== 10 readiness still judges quality
def test_readiness_warns_on_absent_tags_but_blocks_genuine_issues(platform, tmp_path):
    p = platform
    pts, pid, vid = _six(p)
    ids = []
    for g, sp in (("s1", "train"), ("s2", "train"), ("s3", "val"), ("s4", "test")):
        ids += _imgs(p, tmp_path, pts, pid, vid, n=3, split=sp, group=g)
    for i in ids:                                            # every image shows P1-P5 only; P6 never visible
        p.datasets.save_annotation(i, [B(f"P{k}_TEST", 5 + 25 * (k - 1)) for k in range(1, 6)], expected_revision=1)
    classes = p.workflow.training_classes()
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    lv = {c["check"]: c for c in rep["checks"]}
    assert lv["label completeness"]["level"] == "warning"    # P6 tagged but absent: not a bad annotation
    # genuine gap, reported honestly: P6 has no training instance -> the model cannot learn it (warning by default)
    assert lv["missing class"]["level"] == "warning" and "P6_TEST" in lv["missing class"]["message"]
    assert "CANNOT learn" in lv["missing class"]["message"] and rep["training_status"]["status"] == "EXPERIMENTAL_ONLY"     # P6 has no data: no honest test of it
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context())
    assert len(v["images"]) == len(ids) and v["trainable"]              # partial images are usable data
    checks, _ = p.training.preflight(v["version"], p.training.base_options()[-1][1], "ultralytics_detect")
    assert any(c["check"] == "class without training data" and "P6_TEST" in c["message"] and c["level"] == "warning"
               for c in checks)
    # configured to block: the exact reason reaches the training preflight
    p.cfg["readiness"]["block_class_without_train_data"] = True
    v = p.datasets.create_version(classes, "", *p.workflow.readiness_context())
    assert not v["trainable"]
    checks, _ = p.training.preflight(v["version"], p.training.base_options()[-1][1], "ultralytics_detect")
    blk = [c for c in checks if c["level"] == "blocker"]
    assert any(c["check"] == "dataset readiness" and "P6_TEST" in c["message"] for c in blk)   # exact reason
    p.cfg["readiness"]["block_class_without_train_data"] = False
    # an invalid box written outside the editor is still caught
    f = p.datasets.root / "annotations" / f"{ids[0]}.json"
    a = json.loads(f.read_text(encoding="utf-8"))
    a["boxes"][0]["x2"] = 99999
    f.write_text(json.dumps(a), encoding="utf-8")
    p.datasets.reload()
    rep = p.datasets.readiness(classes, *p.workflow.readiness_context())
    val = next(c for c in rep["checks"] if c["check"] == "label validity")
    assert val["level"] == "blocker" and val["images"] == [ids[0]]


# ==================================================================== 7-8 deletion
def test_delete_image_removes_every_record_and_nothing_else(web, tmp_path):
    app, c, p = web
    pts, pid, vid = _six(p)
    keep, gone = _imgs(p, tmp_path, pts, pid, vid, n=2)
    p.datasets.save_annotation(gone, [B("P1_TEST", 5)], expected_revision=1)
    p.datasets.save_annotation(gone, [B("P2_TEST", 5)], expected_revision=2)
    p.datasets.save_label(gone, "P2_TEST")
    p.datasets.save_label(gone, "P3_TEST", expected_revision=1)
    p.datasets.thumbnail(gone)
    m = p.datasets.get_meta(gone)
    root = p.datasets.root
    files = [root / "images" / m["file"], root / "meta" / f"{gone}.json", root / "annotations" / f"{gone}.json",
             root / "labels" / f"{gone}.json", root / "thumbs" / f"{gone}.jpg"]
    dirs = [root / "annotations" / "history" / gone, root / "labels" / "history" / gone]
    assert all(x.exists() for x in files + dirs)
    u = j(c.get(f"/api/datasets/images/{gone}/usage"))["data"]
    assert u["can_delete"] and u["versions"] == [] and u["annotation_revision"] == 3
    r = post(c, "/api/datasets/images/delete", {"ids": [gone]})
    assert r.status_code == 200 and j(r)["data"]["deleted"] == 1
    assert not any(x.exists() for x in files + dirs)                     # no orphaned record
    lst = j(c.get("/api/datasets/images"))["data"]
    assert [x["id"] for x in lst["items"]] == [keep] and lst["total"] == 1
    assert c.get(f"/api/datasets/images/{gone}").status_code in (400, 404)
    assert p.datasets.get_annotation(keep)["revision"] == 1 and (root / "images" /
                                                                 p.datasets.get_meta(keep)["file"]).exists()
    assert p.datasets.state_fingerprint()                                 # dataset still consistent


def test_image_in_version_or_model_lineage_is_protected(web, tmp_path):
    app, c, p = web
    pts, pid, vid = _six(p)
    ids = []
    for g, sp in (("s1", "train"), ("s2", "val")):
        ids += _imgs(p, tmp_path, pts, pid, vid, n=2, split=sp, group=g)
    for i in ids:
        p.datasets.save_annotation(i, [B("P1_TEST", 5)], expected_revision=1)
    v = p.datasets.create_version(["P1_TEST"], "", *p.workflow.readiness_context())
    frozen = ids[0]
    u = j(c.get(f"/api/datasets/images/{frozen}/usage"))["data"]
    assert not u["can_delete"] and u["versions"] == [v["version"]] and "remove it from the dataset" in u["explanation"]
    r = post(c, "/api/datasets/images/delete", {"ids": [frozen]})
    assert r.status_code == 400 and "frozen dataset version" in j(r)["error"]["message"]
    # the alternative: remove it from the working dataset; the version stays reproducible
    assert post(c, "/api/datasets/images/archive", {"ids": [frozen], "reason": ""}).status_code == 400
    assert post(c, "/api/datasets/images/archive", {"ids": [frozen], "reason": "blurred"}).status_code == 200
    assert frozen not in [x["id"] for x in j(c.get("/api/datasets/images"))["data"]["items"]]
    item = next(x for x in v["images"] if x["id"] == frozen)
    assert p.datasets.version_annotation(item)["boxes"][0]["class_name"] == "P1_TEST"
    assert post(c, "/api/datasets/images/archive", {"ids": [frozen], "archived": False}).status_code == 200
    assert frozen in [x["id"] for x in j(c.get("/api/datasets/images"))["data"]["items"]]
    # an image a model was trained on: deletion needs an explicit confirmation
    extra = _imgs(p, tmp_path, pts, pid, vid, n=1, group="g9")[0]
    w = tmp_path / "w.pt"
    w.write_bytes(b"x")
    p.models.register(w, "m", {"type": "trained"}, classes=["P1_TEST"],
                      training_image_sha1=[p.datasets.get_meta(extra)["sha1"]])
    u = j(c.get(f"/api/datasets/images/{extra}/usage"))["data"]
    assert u["can_delete"] and u["trained_models"]
    r = post(c, "/api/datasets/images/delete", {"ids": [extra]})
    assert r.status_code == 400 and "confirm" in j(r)["error"]["message"]
    assert post(c, "/api/datasets/images/delete", {"ids": [extra], "confirm_lineage": True}).status_code == 200


# ==================================================================== 9 classes and variants
def test_class_rename_updates_every_reference(web, tmp_path):
    app, c, p = web
    pts, pid, vid = _six(p)
    i1, i2 = _imgs(p, tmp_path, pts, pid, vid, n=2)
    p.datasets.save_annotation(i1, [B("P4_TEST", 5), B("P1_TEST", 40)], expected_revision=1)
    p.datasets.save_label(i2, "P4_TEST")
    p.catalog.save_requirement_set({"product_id": pid, "task_type": "detection",
                                    "class_overrides": {"P4_TEST": {"minimum": {"train": 9}}}}, "t",
                                   p.requirements.validate_set)
    f = tmp_path / "m.json"
    f.write_text("x")
    w = tmp_path / "m.pt"
    w.write_bytes(b"x")
    model = p.models.register(w, "m", {"type": "trained"}, classes=[f"P{k}_TEST" for k in range(1, 7)])
    u = j(post(c, "/api/classes/usage", {"name": "P4_TEST"}))["data"]
    assert u["boxes"] == 1 and u["labelled_images"] == 1 and len(u["recipes"]) == 1 and u["models"]
    r = post(c, "/api/classes/rename", {"name": "P4_TEST", "new_name": "SCREW_BAG", "reason": "supplier name"})
    assert r.status_code == 200, j(r)
    names = p.catalog.class_names()
    assert "SCREW_BAG" in names and "P4_TEST" not in names
    assert p.catalog.packet_type_by_class("SCREW_BAG")["id"] == pts[3]["id"]            # same packet type
    assert "SCREW_BAG" in p.catalog.required_classes(p.catalog.list_revisions(pid, vid)[-1])
    a = p.datasets.get_annotation(i1)
    assert [b["class_name"] for b in a["boxes"]] == ["SCREW_BAG", "P1_TEST"] and a["revision"] == 3
    assert p.datasets.annotation_history(i1)[-1]["boxes"][0]["class_name"] == "P4_TEST"   # history kept
    assert p.datasets.get_label(i2)["label"] == "SCREW_BAG"
    assert "SCREW_BAG" in p.catalog.list_requirement_sets()[0]["class_overrides"]
    m = p.models.get_model(model["id"])
    assert m["classes"][3] == "SCREW_BAG" and m["weights_classes"][3] == "P4_TEST"       # outputs mapped by index
    assert post(c, "/api/classes/rename", {"name": "P1_TEST", "new_name": "SCREW_BAG", "reason": "x"}).status_code == 400
    assert post(c, "/api/classes/rename", {"name": "P1_TEST", "new_name": "two words", "reason": "x"}).status_code == 400
    rep = p.datasets.readiness(p.workflow.training_classes(), *p.workflow.readiness_context())
    assert not any(c_["check"] == "class mapping" and c_["level"] != "ok" for c_ in rep["checks"])


def test_class_delete_requires_explicit_choice_and_variant_lifecycle(web, tmp_path):
    app, c, p = web
    pts, pid, vid = _six(p)
    i1 = _imgs(p, tmp_path, pts, pid, vid, n=1)[0]
    p.datasets.save_annotation(i1, [B("P6_TEST", 5), B("P1_TEST", 40)], expected_revision=1)
    # used by the current recipe -> refused with the reason
    r = post(c, "/api/classes/delete", {"name": "P6_TEST", "reason": "obsolete"})
    assert r.status_code == 400 and "current recipe" in j(r)["error"]["message"]
    p.catalog.update_draft(pid, vid, 1, packets=[{"packet_type_id": pt["id"]} for pt in pts[:5]])
    # annotations exist -> the user must choose remap or remove
    r = post(c, "/api/classes/delete", {"name": "P6_TEST", "reason": "obsolete"})
    assert r.status_code == 400 and "REMAP" in j(r)["error"]["message"]
    assert p.datasets.get_annotation(i1)["revision"] == 2                               # nothing changed
    r = post(c, "/api/classes/delete", {"name": "P6_TEST", "reason": "obsolete", "mode": "remove"})
    assert r.status_code == 200 and j(r)["data"]["packet_type_deleted"]
    a = p.datasets.get_annotation(i1)
    assert [b["class_name"] for b in a["boxes"]] == ["P1_TEST"] and a["revision"] == 3
    assert "P6_TEST" not in p.catalog.class_names() and p.catalog.packet_type_by_class("P6_TEST") is None
    assert "P6_TEST" in [x["name"] for x in json.loads((p.catalog.dir / "deleted.json").read_text())["classes"]]
    # remap mode
    p.datasets.save_annotation(i1, [B("P1_TEST", 40), B("P5_TEST", 5)], expected_revision=3)  # P5 still in recipe
    p.catalog.update_draft(pid, vid, 1, packets=[{"packet_type_id": pt["id"]} for pt in pts[:4]])
    r = post(c, "/api/classes/delete", {"name": "P5_TEST", "reason": "merged", "mode": "remap"})
    assert r.status_code == 400                                                         # remap needs a target
    r = post(c, "/api/classes/delete", {"name": "P5_TEST", "reason": "merged", "mode": "remap", "target": "P1_TEST"})
    assert r.status_code == 200
    assert [b["class_name"] for b in p.datasets.get_annotation(i1)["boxes"]] == ["P1_TEST", "P1_TEST"]
    # unused class: deleted directly
    p.catalog.add_class("SPARE", "defect")
    assert post(c, "/api/classes/delete", {"name": "SPARE", "reason": "unused"}).status_code == 200
    # variants: add, rename, see usage, delete (only variant / ACTIVE recipe are protected)
    assert j(c.get(f"/api/products/{pid}/variants/{vid}/usage"))["data"]["only_variant"]
    assert c.delete(f"/api/products/{pid}/variants/{vid}", data=json.dumps({"reason": "x"}),
                    content_type="application/json", headers=H).status_code == 400
    j(post(c, f"/api/products/{pid}/variants", {"name": "Export"}))
    vid2 = next(v["id"] for v in p.catalog.get_product(pid)["variants"] if v["name"] == "Export")
    assert c.put(f"/api/products/{pid}/variants/{vid2}", data=json.dumps({"name": "Export EU"}),
                 content_type="application/json", headers=H).status_code == 200
    p.catalog.create_revision(pid, vid2, [{"packet_type_id": pts[0]["id"]}])
    tagged = _imgs(p, tmp_path, pts[:1], pid, vid2, n=1, group="exp")[0]          # Export EU's own packet only
    u = j(c.get(f"/api/products/{pid}/variants/{vid2}/usage"))["data"]
    assert u["can_delete"] and u["images"] == 1 and len(u["revisions"]) == 1
    r = c.delete(f"/api/products/{pid}/variants/{vid2}", data=json.dumps({"reason": "not produced"}),
                 content_type="application/json", headers=H)
    assert r.status_code == 200 and j(r)["data"]["images_removed"] == 1
    assert vid2 not in [v["id"] for v in p.catalog.get_product(pid)["variants"]]
    assert tagged not in {m["id"] for m in p.datasets.list_images(include_archived=True)}  # its OWN image is gone
    arch = p.ws.root / j(r)["data"]["archive"]
    assert (arch / "manifest.json").exists() and (arch / "catalog" / "recipes" / pid / vid2).exists()  # recoverable
    assert i1 in {m["id"] for m in p.datasets.list_images()}                              # sibling variant untouched


# ==================================================================== UI: save without boxes + delete from the editor
def test_annotation_ui_save_empty_and_delete_image(platform, tmp_path):
    from browser import Browser, find_browser, free_port
    if find_browser() is None:
        pytest.skip("no Edge / Chrome")
    from werkzeug.serving import make_server

    from vision_platform.web import create_app, shutdown
    p = platform
    pts, pid, vid = _six(p)
    ids = _imgs(p, tmp_path, pts, pid, vid, n=3, tagged=True)
    app = create_app(p)
    port = free_port()
    srv = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = Browser(1400, 900)
    try:
        b.goto(f"http://127.0.0.1:{port}/annotation#id={ids[0]}")
        b.wait("window.__annot && window.__annot.state().id", 60)
        # draw ONE box of a class (P2) while five other classes are absent, save
        b.eval("(() => { const s = document.querySelector('#classes .cls[data-c=\"P2_TEST\"]'); s && s.click(); })()")
        x1, y1 = b.eval("window.__annot.toScreen(20, 20)")
        x2, y2 = b.eval("window.__annot.toScreen(70, 70)")
        b.drag(x1, y1, x2, y2)
        b.wait("window.__annot.state().boxes.length === 1", 10)
        b.click("#save")
        b.wait("window.__annot.state().revision === 2", 20)
        assert [x["class_name"] for x in p.datasets.get_annotation(ids[0])["boxes"]] == ["P2_TEST"]
        # next image: save with NO box at all - no blocking message, a real save
        b.eval("document.querySelector('#next').click()")
        b.wait(f"window.__annot.state().id === '{ids[1]}'", 20)
        b.click("#save")
        time.sleep(0.8)
        assert p.datasets.get_annotation(ids[1])["status"] == "negative"
        # delete the current image from the editor
        b.click("#del-image")
        b.wait("document.querySelector('.modal-backdrop [data-a=\"delete\"]')", 20)
        b.click(".modal-backdrop [data-a=\"delete\"]")
        b.wait(f"window.__annot.state().id === '{ids[2]}'", 20)
        assert b.eval("document.querySelector('#list-count').textContent") == "2"
        assert ids[1] not in [m["id"] for m in p.datasets.list_images()]
        errs = [e for e in b.errors if "favicon" not in e and "Failed to load resource" not in e]
        assert not errs, errs
    finally:
        b.close()
        shutdown(app)
        srv.shutdown()


import time  # noqa: E402
