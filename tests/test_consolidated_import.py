"""Consolidated-dataset import into ONE product (3.6KW_FINAL_DATASET, 2026-10-31):

  * a YOLO dataset's root manifest carries per-image provenance (group, original_name, meta_<key>) and the
    'in hand' condition (held=1 -> every box held); re-importing adds nothing (duplicates per product);
  * an image already owned by another product becomes a separate record - the other record is untouched;
  * extracted video frames record source video, frame index, timestamp and fps;
  * annotation.held_not_allowed refuses classes boxed 'in hand' for that product only (placed boxes stay valid).

Run:  python -m pytest tests/test_consolidated_import.py -q
"""
import csv
import json

import cv2
import numpy as np
import pytest

from vision_platform.services.datasets import DatasetError
from test_product_scoped_import import _box, _files, _import, _product
from test_web_api import web  # noqa: F401  (fixture)


def _yolo(tmp_path, files, names, rows):
    root = tmp_path / "yolo"
    (root / "images/train").mkdir(parents=True)
    (root / "labels/train").mkdir(parents=True)
    (root / "data.yaml").write_text("train: images/train\nval: images/train\nnames:\n"
                                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    with open(root / "import_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["image_path", "group", "original_name", "held", "meta_context", "meta_source_image_id"])
        w.writeheader()
        for f, (label, row) in zip(files, rows):
            dst = root / "images/train" / f.name
            dst.write_bytes(f.read_bytes())
            (root / "labels/train" / f"{f.stem}.txt").write_text(label)
            w.writerow({"image_path": f"images/train/{f.name}", **row})
    return root


def test_manifest_provenance_held_and_reimport(platform, tmp_path):
    p = platform
    a = _product(p, "Kit A", ["A1", "A2"])
    files = _files(tmp_path, 3)
    root = _yolo(tmp_path, files, a["classes"], [
        ("0 0.5 0.5 0.4 0.4\n", {"group": "burst:s1", "original_name": "orig_0.jpg", "held": "1",
                                 "meta_context": "in_hand", "meta_source_image_id": "img_src0"}),
        ("1 0.5 0.5 0.4 0.4\n", {"group": "burst:s2", "meta_context": "above_inverter"}),
        ("", {"group": "bg:s3", "meta_context": "background"})])
    tags = {"product_id": a["pid"], "variant_id": a["vid"]}
    r = p.datasets.import_yolo_dataset(root, tags)
    assert len(r["imported"]) == 3 and r["annotated"] == 2 and r["negative"] == 1 and not r["errors"]
    m0, m1, m2 = (p.datasets.get_meta(i) for i in r["imported"])
    assert (m0["original_name"], m0["group"], m0["recording_session_id"]) == ("orig_0.jpg", "burst:s1", "burst:s1")
    assert m0["context"] == "in_hand" and m0["source_image_id"] == "img_src0"
    assert m1["original_name"] == files[1].name and "source_image_id" not in m1     # empty cells are not stored
    assert m0["split"] == "train" and m0["source"] == "yolo_import"                  # platform fields untouched
    assert [b.get("held") for b in p.datasets.get_annotation(m0["id"])["boxes"]] == [True]
    assert "held" not in p.datasets.get_annotation(m1["id"])["boxes"][0]
    again = p.datasets.import_yolo_dataset(root, tags)
    assert not again["imported"] and len(again["duplicates"]) == 3


def test_image_of_another_product_becomes_a_separate_record(platform, tmp_path):
    p = platform
    a, kw = _product(p, "Kit A", ["A1", "A2"]), _product(p, "Kit KW", ["K1", "K2"])
    files = _files(tmp_path, 1)
    src = _import(p, kw, files)["imported"][0]
    p.datasets.save_annotation(src, _box(kw["classes"][0]))
    before = (dict(p.datasets.get_meta(src)), dict(p.datasets.get_annotation(src)))
    root = _yolo(tmp_path, files, a["classes"], [("0 0.5 0.5 0.4 0.4\n", {"group": "g", "held": "1"})])
    r = p.datasets.import_yolo_dataset(root, {"product_id": a["pid"], "variant_id": a["vid"]})
    new = r["imported"][0]
    assert new != src and p.datasets.image_path(new) == p.datasets.image_path(src)          # one stored file
    assert (p.datasets.get_meta(src), p.datasets.get_annotation(src)) == before             # source untouched
    assert p.datasets.get_annotation(new)["boxes"][0]["class_name"] == a["classes"][0]


def test_held_not_allowed_is_per_product_and_only_for_held_boxes(platform, tmp_path):
    p = platform
    a, b = _product(p, "Kit A", ["A1", "A2"]), _product(p, "Kit B", ["B1", "B2"])
    p.datasets.cfg["annotation"] = {"held_not_allowed": {f"{a['pid']}/{a['vid']}": [a["classes"][1]]}}
    ia = _import(p, a, _files(tmp_path, 1, "a"))["imported"][0]
    ib = _import(p, b, _files(tmp_path, 1, "b"))["imported"][0]
    held = lambda c: [{**_box(c)[0], "held": True}]                    # noqa: E731
    with pytest.raises(DatasetError, match="must not be annotated in hand"):
        p.datasets.save_annotation(ia, held(a["classes"][1]))
    assert p.datasets.get_annotation(ia) is None
    r1 = p.datasets.save_annotation(ia, _box(a["classes"][1]))         # placed (above the inverter): valid
    p.datasets.save_annotation(ia, held(a["classes"][0]), expected_revision=r1["revision"])   # allowed class in hand
    p.datasets.save_annotation(ib, held(b["classes"][1]))              # another product: no rule


def test_web_save_keeps_in_hand_flag_and_refuses_held_p2(web, tmp_path):
    from test_annotation_control import B, H, _imgs, _six
    app, c, p = web
    pts, pid, vid = _six(p)
    p.datasets.cfg["annotation"] = {"held_not_allowed": {f"{pid}/{vid}": ["P2_TEST"]}}
    (a,) = _imgs(p, tmp_path, pts, pid, vid)
    r = c.put(f"/api/annotations/{a}", json={"boxes": [{**B("P1_TEST", 5), "held": True}, B("P2_TEST", 40)],
                                             "expected_revision": 1}, headers=H)
    assert r.status_code == 200, r.get_json()
    assert [b.get("held") for b in p.datasets.get_annotation(a)["boxes"]] == [True, None]   # held survives the API
    r = c.put(f"/api/annotations/{a}", json={"boxes": [{**B("P2_TEST", 40), "held": True}], "expected_revision": 2},
              headers=H)
    assert r.status_code >= 400 and "must not be annotated in hand" in json.dumps(r.get_json())
    assert p.datasets.get_annotation(a)["revision"] == 2                                     # nothing written


def test_video_frames_record_source_frame_and_timestamp(platform, tmp_path):
    p = platform
    a = _product(p, "Kit A", ["A1"])
    path = tmp_path / "prod-1.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for i in range(30):
        f = np.full((120, 160, 3), i * 8, np.uint8)
        cv2.putText(f, str(i), (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        w.write(f)
    w.release()
    r = p.datasets.import_video_frames(path, every_n=10, tags={"product_id": a["pid"], "variant_id": a["vid"]})
    ms = sorted((p.datasets.get_meta(i) for i in r["imported"]), key=lambda m: m["frame_index"])
    assert [m["frame_index"] for m in ms] == [0, 10, 20]
    assert [m["timestamp_s"] for m in ms] == [0.0, 1.0, 2.0] and ms[0]["video_fps"] == 10.0
    assert {m["source_video"] for m in ms} == {"prod-1.avi"} and len({m["source_video_sha256"] for m in ms}) == 1
    assert {m["group"] for m in ms} == {r["group"]} and {m["split"] for m in ms} == {ms[0]["split"]}
