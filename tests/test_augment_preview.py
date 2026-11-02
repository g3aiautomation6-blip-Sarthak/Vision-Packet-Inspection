"""Augmentation preview and quality validation (read-only) + epoch-setting consistency of Augment & Train.

The preview draws the boxes of the label files training actually consumes; every generated variant is validated
(Valid / Warning / Invalid with reasons) and invalid image / annotation pairs are never exported to training.

Run:  python -m pytest tests/test_augment_preview.py -q
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_augment_train import _no_subprocess
from test_split_grouping import _add, _product
from test_web_api import j, post, web  # noqa: F401  (fixture)
from vision_platform.storage import write_json


@pytest.fixture
def aug(platform, tmp_path):
    """A product with 12 sessions x 2 annotated images, split, frozen and augmented (x2)."""
    p = platform
    pid, vid, cls = _product(p, ["K1", "K2"])
    for g in range(12):
        for k in range(2):
            _add(p, tmp_path, pid, vid, f"s{g}_{k}.png", cls, group=f"session{g}")
    p.augment.set_settings(pid, vid, {"min_original_images": 20, "multiplier": 2}, "test product")
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, seed=0, scope=(pid, vid))
    p.datasets.apply_split(plan["id"], confirm_overwrite=True)
    v = p.datasets.create_version(None, "preview test", scope=(pid, vid))
    man = p.augment.generate(v["version"], pid, vid)
    return p, pid, vid, cls, v, man


def _lbl(p, man, o):
    return p.augment.root / man["id"] / "labels" / f"{Path(o['file']).stem}.txt"


def test_label_files_are_what_preview_and_training_use(aug):
    p, pid, vid, cls, v, man = aug
    assert man["validation"]["summary"]["invalid"] == 0 and man["validation"]["summary"]["valid"] > 0
    o = man["outputs"][0]
    it = p.augment.item(man["id"], o["file"])
    parsed = p.augment.parse_labels(_lbl(p, man, o).read_text(encoding="utf-8"))
    assert len(it["boxes"]) == len(parsed) == len(o["boxes"])
    for b, (cid, cx, cy, bw, bh), mb in zip(it["boxes"], parsed, o["boxes"]):
        assert b["class_name"] == man["label_classes"][cid] == mb["class_name"]
        assert b["normalized"] == [round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)]
        assert abs(b["pixels"][0] - mb["x1"]) <= 0.6 and abs(b["pixels"][3] - mb["y2"]) <= 0.6   # transformed coords
    # the rendered image draws the LABEL FILE's boxes: change the file -> the drawing moves (no preview-only boxes)
    W, H = o["width"], o["height"]
    _lbl(p, man, o).write_text(f"0 0.5 0.5 {40 / W:.6f} {40 / H:.6f}\n", encoding="utf-8")
    img = cv2.imdecode(np.frombuffer(p.augment.render(man["id"], o["file"]), np.uint8), cv2.IMREAD_COLOR)
    x1, y1 = int(round(W / 2 - 20)), int(round(H / 2 - 20))
    assert img[y1, x1 + 10, 1] > 150 and img[y1, x1 + 10, 0] < 120                           # green box edge there
    # scaled display: the whole picture (with its boxes) is resized - the box lands at the scaled position
    small = cv2.imdecode(np.frombuffer(p.augment.render(man["id"], o["file"], max_w=W // 2), np.uint8), cv2.IMREAD_COLOR)
    assert small.shape[1] == W // 2 and small[y1 // 2, (x1 + 10) // 2, 1] > 120


def _tamper(p, man, i, text):
    o = man["outputs"][i]
    _lbl(p, man, o).write_text(text, encoding="utf-8")
    return o["file"]


def test_invalid_annotations_and_files_are_detected(aug):
    p, pid, vid, cls, v, man = aug
    reasons = {}
    reasons["cls"] = _tamper(p, man, 0, "7 0.5 0.5 0.2 0.2\n" * len(man["outputs"][0]["boxes"]))
    reasons["out"] = _tamper(p, man, 1, "0 0.95 0.5 0.3 0.2\n1 0.3 0.3 0.1 0.1\n")
    reasons["zero"] = _tamper(p, man, 2, "0 0.5 0.5 0 0.2\n1 0.3 0.3 0.1 0.1\n")
    reasons["count"] = _tamper(p, man, 3, "0 0.5 0.5 0.2 0.2\n")
    reasons["empty"] = _tamper(p, man, 4, "")
    reasons["parse"] = _tamper(p, man, 5, "0 0.5 abc\n")
    _lbl(p, man, man["outputs"][6]).unlink()
    reasons["missing"] = man["outputs"][6]["file"]
    (p.augment.root / man["id"] / "images" / man["outputs"][7]["file"]).write_bytes(b"not an image")
    reasons["corrupt"] = man["outputs"][7]["file"]
    shutil.copy(p.augment.root / man["id"] / "images" / man["outputs"][8]["file"],
                p.augment.root / man["id"] / "images" / man["outputs"][9]["file"])
    reasons["dup"] = man["outputs"][9]["file"]
    rep = p.augment.validate(man)["items"]
    want = {"cls": "class id 7", "out": "outside the image", "zero": "zero or negative size", "count": "differ from the source",
            "empty": "annotation empty although the source has boxes", "parse": "cannot be parsed",
            "missing": "annotation file missing", "corrupt": "cannot be read", "dup": "duplicate of"}
    for k, f in reasons.items():
        assert rep[f]["status"] == "invalid" and any(want[k] in r for r in rep[f]["reasons"]), (k, rep[f])
    untouched = man["outputs"][10]["file"]
    assert rep[untouched]["status"] in ("valid", "warning")


def test_truncation_warning_lineage_and_negative_sources(aug, tmp_path):
    p, pid, vid, cls, v, man = aug
    man["outputs"][0]["boxes"][0]["visible"] = 0.9                        # partly cut at the border
    man["outputs"][1]["source_image_id"] = next(it["id"] for it in v["images"] if it["split"] == "val")
    rep = p.augment.validate(man)["items"]
    f0, f1 = man["outputs"][0]["file"], man["outputs"][1]["file"]
    assert rep[f0]["status"] == "warning" and "90 % visible" in " ".join(rep[f0]["reasons"])
    assert rep[f1]["status"] == "invalid" and any("not a TRAIN image" in r for r in rep[f1]["reasons"])


def test_training_export_skips_invalid_pairs(aug, monkeypatch, tmp_path):
    p, pid, vid, cls, v, man = aug
    _no_subprocess(monkeypatch, p)
    _tamper(p, man, 0, "9 0.5 0.5 0.2 0.2\n")
    m = p.augment.get_set(man["id"])
    m["validation"] = p.augment.validate(m)
    write_json(p.augment.root / man["id"] / "manifest.json", m)
    job = p.training.start(v["version"], {"type": "weights", "path": __file__}, epochs=3, augmentation=man["id"])
    a = job["augmentation"]
    assert a["skipped_invalid"] == 1 and a["augmented_train"] == man["generated"] - 1
    data = Path(job["data_yaml"]).parent
    assert not (data / "images" / "train" / man["outputs"][0]["file"]).exists()
    o = man["outputs"][1]                                                    # the exact label file was copied
    assert (data / "labels" / "train" / f"{Path(o['file']).stem}.txt").read_bytes() == _lbl(p, man, o).read_bytes()


def test_product_isolation_of_sets(aug):
    p, pid, vid, cls, v, man = aug
    from test_product_deployment import _product as named
    q = named(p, "Other kit", ["Q1"])
    assert [s["id"] for s in p.augment.sets(pid, vid)] == [man["id"]] and p.augment.sets(q[0], q[1]) == []
    m = p.augment.get_set(man["id"])
    m["product_id"], m["variant_id"] = q[0], q[1]                            # lineage pointing to another product
    rep = p.augment.validate(m)["items"]
    assert all(x["status"] == "invalid" and any("another product" in r for r in x["reasons"]) for x in rep.values())


def test_pagination_and_filters(aug):
    p, pid, vid, cls, v, man = aug
    n = man["generated"]
    page1 = p.augment.items(man["id"], page=1, per_page=5)
    assert page1["total"] == n and page1["pages"] == -(-n // 5) and len(page1["items"]) == 5
    last = p.augment.items(man["id"], page=page1["pages"], per_page=5)
    assert len(last["items"]) == n - 5 * (page1["pages"] - 1)
    seen = [x["file"] for pg in range(1, page1["pages"] + 1) for x in p.augment.items(man["id"], pg, 5)["items"]]
    assert sorted(seen) == sorted(o["file"] for o in man["outputs"])                       # every variant, once
    src = man["outputs"][0]["source_image_id"]
    by_src = p.augment.items(man["id"], per_page=100, source=src)
    mine = [o for o in man["outputs"] if o["source_image_id"] == src]                   # full-frame (2) + its crops
    assert by_src["total"] == len(mine) and {x["source_image_id"] for x in by_src["items"]} == {src}
    assert sum(1 for o in mine if o["kind"] == "full") == 2
    full = p.augment.items(man["id"], per_page=100, kind="full")
    crops = p.augment.items(man["id"], per_page=100, kind="crop")
    assert full["total"] == man["generated_full"] and crops["total"] == man["generated_crops"]
    assert all(x["kind"] == "crop" and x["packet"] for x in crops["items"])
    _tamper(p, man, 0, "8 0.5 0.5 0.1 0.1\n")
    m = p.augment.get_set(man["id"])
    m["validation"] = p.augment.validate(m)
    write_json(p.augment.root / man["id"] / "manifest.json", m)
    bad = p.augment.items(man["id"], status="invalid")
    assert bad["total"] == 1 and bad["items"][0]["file"] == man["outputs"][0]["file"]
    assert p.augment.items(man["id"], cls="NOT_A_CLASS")["total"] == 0


def test_sample_before_training_writes_nothing(aug):
    p, pid, vid, cls, v, man = aug
    before = sorted(str(x) for x in p.augment.root.rglob("*"))
    s = p.augment.sample(pid, vid, n_sources=2, per_source=2)
    assert len(s["sources"]) == 2 and all(len(x["variants"]) == 2 for x in s["sources"])
    assert all(x["original"].startswith("data:image/jpeg;base64,") for x in s["sources"])
    assert sorted(str(x) for x in p.augment.root.rglob("*")) == before


def test_preview_api_is_read_only_and_safe(web, tmp_path):
    app, c, p = web
    pid, vid, cls = _product(p, ["K1", "K2"])
    for g in range(12):
        for k in range(2):
            _add(p, tmp_path, pid, vid, f"s{g}_{k}.png", cls, group=f"session{g}")
    p.augment.set_settings(pid, vid, {"min_original_images": 20, "multiplier": 1}, "api test")
    plan = p.datasets.plan_split({"train": 70, "val": 15, "test": 15}, seed=0, scope=(pid, vid))
    p.datasets.apply_split(plan["id"], confirm_overwrite=True)
    v = p.datasets.create_version(None, "api", scope=(pid, vid))
    man = p.augment.generate(v["version"], pid, vid)
    d = j(c.get(f"/api/augment/sets/{man['id']}/items?per_page=3&page=1"))["data"]
    assert d["per_page"] == 3 and len(d["items"]) == 3
    f = d["items"][0]["file"]
    r = c.get(f"/api/augment/sets/{man['id']}/image/{f}?w=200")
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    assert c.get(f"/api/augment/sets/{man['id']}/image/{f}?which=source").status_code == 200
    assert c.get(f"/api/augment/sets/{man['id']}/image/..").status_code == 400                # not a set output
    assert c.get("/api/augment/sets/../items").status_code in (400, 404)
    assert j(c.get(f"/api/augment/sets/{man['id']}/items/{f}"))["data"]["lineage"]["product_id"] == pid


def test_epoch_setting_flows_from_request_to_job(web, tmp_path, monkeypatch):
    app, c, p = web
    pid, vid, cls = _product(p, ["K1", "K2"])
    for g in range(12):
        for k in range(2):
            _add(p, tmp_path, pid, vid, f"s{g}_{k}.png", cls, group=f"session{g}")
    p.augment.set_settings(pid, vid, {"min_original_images": 20, "multiplier": 1}, "epochs test")
    _no_subprocess(monkeypatch, p)
    r = p.augment_runs.create(pid, vid, {"type": "weights", "path": __file__}, {"epochs": 37, "patience": 5})
    r = p.augment_runs.run(r["id"])
    job = p.training.get_job(r["job_id"])
    tr = r["stages"]["train"]
    assert job["params"]["epochs"] == 37 == tr["params"]["epochs"] == int(tr["requested_params"]["epochs"])
    assert job["params"]["patience"] == 5
    # the worker trains with job["params"] and reports epochs from them
    worker = (Path(__file__).resolve().parent.parent / "vision_platform/adapters/ultralytics_yolo.py").read_text(encoding="utf-8")
    assert 'p = job["params"]' in worker and 'model.train(data=data, epochs=p["epochs"]' in worker
    assert 'epochs=p["epochs"], metrics=m' in worker                     # progress "epoch x / N" uses the same N
    js = (Path(__file__).resolve().parent.parent / "vision_platform/web/static/js/training.js").read_text(encoding="utf-8")
    assert "tr.params.epochs" in js and "requested_params" in js
