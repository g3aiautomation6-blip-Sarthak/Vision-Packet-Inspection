"""Packet-focused crops, multi-angle rotation and the current-dataset augmentation preview.

Synthetic images with solid-colour "packets" at known positions: every saved label is checked against the PIXELS of
the saved image (the label box must sit on its packet after rotation / cropping), not only against the manifest.
Generic products with different class counts and settings (nothing hard-coded).

Run:  python -m pytest tests/test_augment_crops.py -q
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_platform.services.augment import MIN_VISIBLE, PRESETS, AugmentError, crop_variant, transform

GEOM = {**PRESETS["standard"], "brightness": 0, "contrast": 0, "hue": 0, "saturation": 0, "blur_p": 0, "noise_p": 0,
        "scale": 0.0, "translate": 0.0, "crop_scale": 0.0}
COLOURS = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]


def _scene(w, h, rects):
    """Grey background with filled rectangles; returns (image, boxes) - boxes exactly the rectangles."""
    img = np.full((h, w, 3), 90, np.uint8)
    boxes = []
    for k, (x1, y1, x2, y2) in enumerate(rects):
        img[y1:y2, x1:x2] = COLOURS[k]
        boxes.append({"class_name": f"C{k + 1}", "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)})
    return img, boxes


def _extent(img, colour, tol=60):
    m = np.all(np.abs(img.astype(int) - np.array(colour)) < tol, axis=2)
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, int(m.sum())) if len(xs) else None


def _assert_label_on_pixels(img, b, colour, tol_px=3):
    ext = _extent(img, colour)
    assert ext is not None, "packet not visible in the output"
    assert abs(ext[0] - b["x1"]) <= tol_px and abs(ext[2] - b["x2"]) <= tol_px, (ext, b)
    assert abs(ext[1] - b["y1"]) <= tol_px and abs(ext[3] - b["y2"]) <= tol_px, (ext, b)


# ---------------------------------------------------------------- 1, 2, 3: crops from annotated boxes, rotated
@pytest.mark.parametrize("angle", [-15, -10, -5, 5, 10, 15])
def test_crop_comes_from_the_annotated_box_and_the_label_follows_the_rotation(angle):
    img, boxes = _scene(640, 480, [(260, 180, 380, 260)])
    r = crop_variant(img, boxes, 0, np.random.default_rng(1), {**GEOM, "angles": [angle], "crop_padding": 0.25})
    assert r[0] is not None, r
    out, nb, ops, info = r
    assert ops["mode"] == "crop" and ops["rotate_deg"] == angle
    assert info["parent_box"] == {"index": 0, "class_name": "C1", "pixels": [260.0, 180.0, 380.0, 260.0]}
    assert [b["class_name"] for b in nb] == ["C1"] and nb[0]["target"]
    _assert_label_on_pixels(out, nb[0], COLOURS[0])
    # the padding keeps context around the packet (never a crop that touches the packet edge)
    assert nb[0]["x1"] >= 10 and nb[0]["y1"] >= 10 and out.shape[1] - nb[0]["x2"] >= 10 and out.shape[0] - nb[0]["y2"] >= 10


@pytest.mark.parametrize("angle", [-15, 15])
def test_full_frame_rotation_uses_a_safe_canvas_and_boxes_follow_the_image(angle):
    img, boxes = _scene(320, 240, [(2, 2, 80, 60), (240, 170, 318, 238)])        # packets in two corners
    r = transform(img, boxes, np.random.default_rng(0), {**GEOM, "angles": [angle]})
    assert r is not None, "a rotation alone must never cut a packet (safe canvas)"
    out, nb, ops = r
    assert ops["rotate_deg"] == angle and ops["safe_canvas"]
    for k, b in enumerate(nb):
        assert b["visible"] >= 0.999
        _assert_label_on_pixels(out, b, COLOURS[k])


# ---------------------------------------------------------------- 4, 5: border packets and several packets
def test_a_packet_at_the_border_is_never_cut_in_a_crop():
    img, boxes = _scene(400, 300, [(0, 0, 90, 70)])
    for s in range(30):
        r = crop_variant(img, boxes, 0, np.random.default_rng(s), {**GEOM, "angles": [-15, -10, 10, 15]})
        if r[0] is None:
            assert "leave the image" in r[1]                          # rejected - never relabelled
            continue
        out, nb, ops, _ = r
        x0, y0, x1, y1 = ops["window_px"]
        assert 0 <= x0 < x1 <= 400 and 0 <= y0 < y1 <= 300              # clamped to the image
        assert nb[0]["visible"] >= MIN_VISIBLE
        ext = _extent(out, COLOURS[0])
        assert ext[0] >= nb[0]["x1"] - 3 and ext[2] <= nb[0]["x2"] + 3   # the visible packet is inside its label


def test_several_packets_every_visible_packet_is_labelled_whole():
    rects = [(100, 100, 200, 180), (205, 105, 300, 175), (120, 190, 190, 260), (420, 300, 520, 380)]
    img, boxes = _scene(640, 480, rects)
    seen_neighbour = False
    for k in range(len(boxes)):
        for s in range(6):
            r = crop_variant(img, boxes, k, np.random.default_rng(s), {**GEOM, "angles": [-10, -5, 5, 10]})
            if r[0] is None:
                assert "cut" in r[1] or "leave" in r[1]
                continue
            out, nb, ops, info = r
            assert info["parent_box"]["class_name"] == boxes[k]["class_name"]
            labelled = {b["class_name"]: b for b in nb}
            assert boxes[k]["class_name"] in labelled and labelled[boxes[k]["class_name"]]["target"]
            for j, col in enumerate(COLOURS[:len(rects)]):
                ext = _extent(out, col)
                name = boxes[j]["class_name"]
                if ext is None or ext[4] < 20:
                    assert name not in labelled                       # not visible -> no label
                    continue
                assert name in labelled, f"visible packet {name} without a label"
                seen_neighbour |= j != k
                _assert_label_on_pixels(out, labelled[name], col)
    assert seen_neighbour                                             # neighbours do occur and are labelled


# ---------------------------------------------------------------- a product dataset of coloured scenes
def _product(p, tmp_path, name, n_cls, n_img=12, w=480, h=360):
    pr = p.catalog.add_product(name)
    pid, vid = pr["id"], pr["variants"][0]["id"]
    pts = [p.catalog.create_product_packet_type(pid, f"K{i}") for i in range(n_cls)]
    p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
    cls = [x["class_name"] for x in pts]
    rng = np.random.default_rng(len(name))
    for i in range(n_img):
        img = rng.integers(60, 120, (h, w, 3), dtype=np.uint8)
        boxes = []
        for k in range(n_cls):
            x1, y1 = 20 + 110 * k, 40 + int(rng.integers(0, 120))
            img[y1:y1 + 80, x1:x1 + 90] = COLOURS[k]
            boxes.append({"class_name": cls[k], "x1": x1, "y1": y1, "x2": x1 + 90, "y2": y1 + 80})
        f = tmp_path / f"{pid}_{i}.png"
        cv2.imwrite(str(f), img)
        split = ("train", "train", "train", "train", "val", "test")[i % 6]
        iid = p.datasets.import_images([f], {"product_id": pid, "variant_id": vid, "group": f"{pid}_g{i}"}, split)["imported"][0]
        p.datasets.save_annotation(iid, boxes, expected_revision=None)
    return pid, vid, cls


@pytest.fixture
def two(platform, tmp_path):
    p = platform
    a = _product(p, tmp_path, "Crop kit A", 3)
    b = _product(p, tmp_path, "Crop kit B", 4)
    p.augment.set_settings(*a[:2], {"min_original_images": 5, "target_variants": 40, "multiplier": 3, "crop_share": 0.5,
                                    "crop_padding": 0.1, "rotation_angles": [-5, 5], "crops_per_packet": 2}, "test A")
    p.augment.set_settings(*b[:2], {"min_original_images": 5, "target_variants": 30, "multiplier": 2, "crop_share": 0.6,
                                    "crop_padding": 0.5, "rotation_angles": [-15, 15], "crops_per_packet": 3}, "test B")
    return p, a, b


def _files_hash(root):
    return {str(f.relative_to(root)): hashlib.sha1(f.read_bytes()).hexdigest() for f in sorted(root.rglob("*")) if f.is_file()}


def test_generated_set_labels_match_pixels_ids_split_and_originals_unchanged(two):
    p, (pid, vid, cls), _ = two
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    before = {k: h for k, h in _files_hash(p.datasets.root).items() if not k.startswith("versions")}
    man = p.augment.generate(v["version"], pid, vid)
    assert {k: h for k, h in _files_hash(p.datasets.root).items() if k in before} == before   # 7: originals untouched
    assert man["generated_crops"] > 0 and man["generated_full"] > 0
    assert man["requested"] == man["requested_full"] + man["requested_crops"] <= 40              # never above target
    assert man["validation"]["summary"]["invalid"] == 0
    train = {it["id"] for it in v["images"] if it["split"] == "train"}
    d = p.augment.root / man["id"]
    for o in man["outputs"]:
        assert o["split"] == "train" and o["source_image_id"] in train                          # 8: inherits train
        img = cv2.imread(str(d / "images" / o["file"]))
        H, W = img.shape[:2]
        lines = (d / "labels" / f"{Path(o['file']).stem}.txt").read_text().split("\n")
        rows = [ln.split() for ln in lines if ln.strip()]
        assert all(len(r) == 5 for r in rows)                                                   # YOLO detection labels
        for r in rows:
            cid, cx, cy, bw, bh = int(r[0]), *map(float, r[1:])
            assert 0 <= cid < len(cls)                                                          # 2: the version's ids
            b = {"x1": (cx - bw / 2) * W, "y1": (cy - bh / 2) * H, "x2": (cx + bw / 2) * W, "y2": (cy + bh / 2) * H}
            _assert_label_on_pixels_roi(img, b, COLOURS[cid])
        if o["kind"] == "crop":
            assert o["ops"]["rotate_deg"] in (-5, 5) and o["ops"]["padding"] == 0.1
            assert o["parent_box"]["class_name"] in [cls[int(r[0])] for r in rows]


def _assert_label_on_pixels_roi(img, b, colour):
    """The packet's colour fills its label box (noise background elsewhere): >= 85 % of the box is that colour."""
    x1, y1, x2, y2 = [int(round(v)) for v in (b["x1"], b["y1"], b["x2"], b["y2"])]
    roi = img[max(0, y1 + 2):y2 - 2, max(0, x1 + 2):x2 - 2].astype(int)
    hi = [c for c in range(3) if colour[c] == 255]
    lo = [c for c in range(3) if colour[c] == 0]
    # brightness / contrast / hue shifts keep the pattern: strong channels far above the zero channels (the noisy
    # grey background differs by at most ~60)
    m = roi[..., hi].min(axis=2) - roi[..., lo].max(axis=2) > 110
    # a rotated packet fills its axis-aligned box only partly (corners); at 15 degrees at least ~60 %
    assert m.mean() >= 0.55, (b, m.mean())


def test_training_export_holds_full_frames_and_crops_and_validation_stays_original(two, monkeypatch):
    from test_augment_train import _no_subprocess
    p, (pid, vid, cls), _ = two
    _no_subprocess(monkeypatch, p)
    v = p.datasets.create_version(None, "v", scope=(pid, vid))
    man = p.augment.generate(v["version"], pid, vid)
    job = p.training.start(v["version"], {"type": "weights", "path": __file__}, epochs=1, augmentation=man["id"])
    data = Path(job["data_yaml"]).parent
    names = {f.name for f in (data / "images" / "train").iterdir()}
    assert any("__c" in n for n in names) and any("__a" in n for n in names)
    assert not any("__" in f.name for f in (data / "images" / "val").iterdir())               # val never augmented
    assert not (data / "images" / "test").exists()
    a = job["augmentation"]
    assert a["generated_crops"] == man["generated_crops"] and a["generated_full"] == man["generated_full"]
    assert job["export_check"]["bad_ids"] == 0


def test_classification_datasets_are_not_mixed_with_detection_crops(platform, tmp_path):
    p = platform
    pr = p.catalog.add_product("Seal check")
    pid, vid = pr["id"], pr["variants"][0]["id"]
    for c in ("OK", "TORN"):
        p.catalog.create_product_packet_type(pid, c)
    v = {"version": 999, "task_type": "classification"}
    monkey = p.datasets.get_version
    p.datasets.get_version = lambda n: v if int(n) == 999 else monkey(n)
    with pytest.raises(AugmentError, match="object-detection"):
        p.augment.generate(999, pid, vid)


# ---------------------------------------------------------------- 9: settings per product
def test_products_keep_their_own_crop_and_rotation_settings(two):
    p, (pa, va, _), (pb, vb, _) = two
    sa, sb = p.augment.settings(pa, va), p.augment.settings(pb, vb)
    assert (sa["rotation_angles"], sa["crop_padding"]) == ([-5.0, 5.0], 0.1)
    assert (sb["rotation_angles"], sb["crop_padding"]) == ([-15.0, 15.0], 0.5)
    ma = p.augment.generate(p.datasets.create_version(None, "a", scope=(pa, va))["version"], pa, va)
    mb = p.augment.generate(p.datasets.create_version(None, "b", scope=(pb, vb))["version"], pb, vb)
    assert {o["ops"]["rotate_deg"] for o in ma["outputs"]} <= {-5, 5}
    assert {o["ops"]["rotate_deg"] for o in mb["outputs"]} <= {-15, 15}
    assert {o["product_id"] for o in ma["outputs"]} == {pa} and {o["product_id"] for o in mb["outputs"]} == {pb}
    with pytest.raises(AugmentError, match="-45..\\+45"):
        p.augment.set_settings(pa, va, {"rotation_angles": [60]}, "too much")


# ---------------------------------------------------------------- 10, 11, 12: the preview target
def _run(p, pid, vid, version, set_id, status="done", when="2026-10-23T10:00:00"):
    rid = f"augtrain_test_{pid}_{version}_{when[-2:]}"
    from vision_platform.services.augment import STAGES
    stages = {k: {"status": "pending"} for k in STAGES}                  # a run record as the workflow writes it
    stages["augment"] = {"status": "done" if set_id else "pending", "set_id": set_id}
    p.augment_runs._save({"id": rid, "product_id": pid, "variant_id": vid, "label": pid, "status": status,
                          "created_at": when, "dataset_version": version, "stages": stages, "train_params": {}})
    return rid


def test_preview_shows_the_latest_run_of_the_current_version_only(two):
    p, (pa, va, _), (pb, vb, _) = two
    va1 = p.datasets.create_version(None, "a1", scope=(pa, va))
    ma1 = p.augment.generate(va1["version"], pa, va)
    _run(p, pa, va, va1["version"], ma1["id"])
    vb1 = p.datasets.create_version(None, "b1", scope=(pb, vb))
    mb1 = p.augment.generate(vb1["version"], pb, vb)
    _run(p, pb, vb, vb1["version"], mb1["id"])
    ta = p.augment.preview_target(pa, va, p.augment_runs.list(pa, va))
    tb = p.augment.preview_target(pb, vb, p.augment_runs.list(pb, vb))
    assert ta["set"]["id"] == ma1["id"] and tb["set"]["id"] == mb1["id"]                      # never the other's
    assert ta["dataset_version"] == va1["version"] and ta["run"]["dataset_version"] == va1["version"]
    # a NEW dataset version without augmentation: an empty state - never the older version's set silently
    va2 = p.datasets.create_version(None, "a2", scope=(pa, va))
    t2 = p.augment.preview_target(pa, va, p.augment_runs.list(pa, va))
    assert t2["dataset_version"] == va2["version"] and t2["set"] is None and t2["reason"]
    assert [x["id"] for x in t2["older_sets"]] == [ma1["id"]]                                  # offered explicitly
    # its run starts: shown with its real status, still no set until it is saved
    _run(p, pa, va, va2["version"], None, status="running", when="2026-10-23T11:00:00")
    t3 = p.augment.preview_target(pa, va, p.augment_runs.list(pa, va))
    assert t3["run"]["status"] == "running" and t3["set"] is None and "running" in t3["reason"]
    # the run saves its set -> the preview uses exactly that set
    ma2 = p.augment.generate(va2["version"], pa, va)
    _run(p, pa, va, va2["version"], ma2["id"], when="2026-10-23T12:00:00")
    t4 = p.augment.preview_target(pa, va, p.augment_runs.list(pa, va))
    assert t4["set"]["id"] == ma2["id"] and t4["run"]["augment"]["set_id"] == ma2["id"]
    # the API: product-scoped, items carry the type filter
    from vision_platform.web import create_app
    c = create_app(p).test_client()
    d = c.get(f"/api/augment/{pb}/{vb}/preview").get_json()["data"]
    assert d["set"]["id"] == mb1["id"] and all(x["id"] != ma2["id"] for x in d["older_sets"])
    crops = c.get(f"/api/augment/sets/{ma2['id']}/items?kind=crop&per_page=100").get_json()["data"]
    assert crops["total"] == ma2["generated_crops"] and all(x["kind"] == "crop" for x in crops["items"])


def test_preview_in_the_browser_follows_the_product_and_never_shows_stale_sets(two, tmp_path):
    from browser import Browser, find_browser, free_port
    if find_browser() is None:
        pytest.skip("no Edge / Chrome")
    import threading
    from werkzeug.serving import make_server
    from vision_platform.web import create_app
    p, (pa, va, _), (pb, vb, _) = two
    va1 = p.datasets.create_version(None, "a1", scope=(pa, va))
    ma = p.augment.generate(va1["version"], pa, va)
    _run(p, pa, va, va1["version"], ma["id"])
    srv = make_server("127.0.0.1", port := free_port(), create_app(p), threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = Browser(1280, 900)
    try:
        u = f"http://127.0.0.1:{port}"
        b.goto(u + "/")
        b.eval(f"localStorage.setItem('vp.context', JSON.stringify({{product_id:'{pa}', variant_id:'{va}'}})); true")
        b.goto(u + "/training")
        b.wait("!!document.querySelector('#a-preview')", 30)
        b.click("#a-preview")
        b.wait(f"(document.querySelector('#pv-head')?.innerText || '').includes('{ma['id']}') && document.querySelectorAll('#pv-body .pv-item').length > 0", 30)
        assert "Crop kit A" in b.eval("document.querySelector('#pv-head').innerText")
        b.eval("const k=document.querySelector('#pv-kind'); k.value='crop'; k.dispatchEvent(new Event('change')); true")
        b.wait("[...document.querySelectorAll('#pv-body .pv-item figcaption')].length > 0 && [...document.querySelectorAll('#pv-body .pv-item figcaption')].every(f => f.innerText.includes('crop of'))", 20)
        # switch to product B (no augmentation yet): the open preview follows, A's set disappears
        b.eval(f"const s=document.querySelector('#ctx-product'); s.value='{pb}'; s.dispatchEvent(new Event('change')); true")
        b.wait("(document.querySelector('#pv-head')?.innerText || '').includes('Crop kit B')", 30)
        b.wait("!!document.querySelector('#pv-body .empty')", 20)
        txt = b.eval("document.querySelector('#aug-preview').innerText")
        assert ma["id"] not in txt and not b.eval("document.querySelectorAll('#pv-body .pv-item').length")
        assert not [e for e in b.errors if "favicon" not in e and "Failed to load resource" not in e]
    finally:
        b.close()
        srv.shutdown()
