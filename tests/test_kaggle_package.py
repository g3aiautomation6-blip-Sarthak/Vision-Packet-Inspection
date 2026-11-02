"""Class replacement and Kaggle package workflow: archive old class images (never delete, manifest, restorable), box
suggestions (box from a detector, class ONLY from the import tag, never saved by themselves), the package gate (no
unannotated image, no archived image can leak in), YOLO labels in the version's class order, crops in their source
split, manifests, and the import of externally trained weights with their provenance.

Run:  python -m pytest tests/test_kaggle_package.py -q
"""
import csv
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_evaluation_gates import Model
from test_services import FakeCache, register_fake_model
from test_verification import BLUE, GREEN, RED, product, scene

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))


def _import(p, tmp_path, pid, vid, pt_id, n, colour, tag="t"):
    files = []
    for i in range(n):
        f = tmp_path / f"{tag}_{i}_{np.random.randint(1e9)}.png"
        cv2.imwrite(str(f), scene(i, [(colour, (40, 30, 90, 80))]))
        files.append(f)
    return p.datasets.import_images(files, {"product_id": pid, "variant_id": vid, "packet_type_ids": [pt_id]},
                                    "auto")["imported"]


@pytest.fixture
def kit(platform, tmp_path, monkeypatch):
    p = platform
    monkeypatch.setattr(p.ws, "root", p.ws.root)
    pid, vid, (A, B, C) = product(p, "Replace kit", ["RA", "RB", "RC"])
    pts = {x["class_name"]: x["id"] for x in p.catalog.variant_packet_types(pid, vid)}
    old = {c: _import(p, tmp_path, pid, vid, pts[c], 6, col, f"old{c}") for c, col in ((A, RED), (B, BLUE), (C, GREEN))}
    for c, ids in old.items():
        for i in ids:
            p.datasets.save_annotation(i, [{"class_name": c, "x1": 40, "y1": 30, "x2": 90, "y2": 80}])
    return p, pid, vid, (A, B, C), pts, old


def test_archive_excludes_old_class_images_with_a_manifest_and_is_restorable(kit, tmp_path):
    import archive_classes
    p, pid, vid, (A, B, C), pts, old = kit
    rows = archive_classes.main([pid, vid, B, "replaced by a new capture"], p)           # dry run
    assert len(rows) == 6 and all(not p.datasets.get_meta(i).get("archived") for i in old[B])
    archive_classes.main([pid, vid, B, "replaced by a new capture", "--apply"], p)
    assert all(p.datasets.get_meta(i)["archived"] for i in old[B])
    assert all(not p.datasets.get_meta(i).get("archived") for i in old[A] + old[C])     # other classes untouched
    man = json.loads(sorted((p.ws.root / "reports").glob(f"archive_{pid}_*.json"))[-1].read_text(encoding="utf-8"))
    assert man["archived_images"] == 6 and {r["image_id"] for r in man["images"]} == set(old[B])
    assert Path(man["backup"], "BACKUP_MANIFEST.json").exists()
    assert (p.datasets.root / "annotations" / f"{old[B][0]}.json").exists()           # nothing deleted
    v = p.datasets.create_version(None, "after archive", scope=(pid, vid))
    assert not set(old[B]) & {it["id"] for it in v["images"]}
    p.datasets.archive_images(old[B], "restore test", archived=False)                 # restorable
    assert not p.datasets.get_meta(old[B][0]).get("archived")


def test_suggestions_take_the_class_from_the_import_tag_never_from_the_model(kit, tmp_path):
    from vision_platform.services import box_suggestions as BS
    p, pid, vid, (A, B, C), pts, old = kit
    new = _import(p, tmp_path, pid, vid, pts[B], 3, BLUE, "newB")
    det = register_fake_model(p, tmp_path, [A, B, C], "sugg")
    # the detector calls the packet A - the suggestion's class must still be the tag B
    class CallsItA:                                   # the detector names every packet A
        def predict(self, img, conf=None):
            return [{"class_name": A, "conf": 0.8, "box": [41.0, 31.0, 89.0, 79.0]}]
    p.model_cache = type("C", (), {"get": lambda self, mid: CallsItA()})()
    r = BS.suggest(p, new + old[A][:1], det["id"])
    assert r["suggested"] == 3 and r["skipped_annotated"] == 1
    s = BS.get(p.datasets, new[0])
    assert s["class_name"] == B and s["class_source"] == "import tag" and s["detector_class_ignored"] == A
    assert p.datasets.status_of(new[0]) == "unannotated"                               # a suggestion is no annotation
    from vision_platform.web import create_app
    c = create_app(p, testing=True).test_client()
    assert c.get(f"/api/datasets/images/{new[0]}").get_json()["data"]["suggestion"]["class_name"] == B
    p.datasets.save_annotation(new[0], [{"class_name": B, "x1": 40, "y1": 30, "x2": 90, "y2": 80}])
    assert c.get(f"/api/datasets/images/{new[0]}").get_json()["data"]["suggestion"] is None
    js = (ROOT / "vision_platform/web/static/js/annotation.js").read_text(encoding="utf-8")
    assert "S.suggested" in js and "S.saved = JSON.stringify(S.boxes)" in js           # pre-filled UNSAVED


def test_package_gate_refuses_unannotated_images_and_archived_leaks(kit, tmp_path):
    import archive_classes
    import build_kaggle_package as K
    p, pid, vid, (A, B, C), pts, old = kit
    archive_classes.main([pid, vid, B, "replaced", "--apply"], p)
    new = _import(p, tmp_path, pid, vid, pts[B], 4, BLUE, "newB")
    g = K.gate(p, pid, vid)
    assert not g["ok"] and "not annotated" in g["problems"][0] and len(g["unannotated"]) == 4
    for i in new:
        p.datasets.save_annotation(i, [{"class_name": B, "x1": 40, "y1": 30, "x2": 90, "y2": 80}])
    assert K.gate(p, pid, vid)["ok"]
    p.datasets.archive_images(old[B][:1], "x", archived=False)                         # an old label comes back
    g = K.gate(p, pid, vid)
    assert not g["ok"] and any("archived image" in x for x in g["problems"])


def test_package_contents_class_order_splits_crops_and_no_leak(kit, tmp_path, monkeypatch):
    import archive_classes
    import build_kaggle_package as K
    p, pid, vid, (A, B, C), pts, old = kit
    archive_classes.main([pid, vid, B, "replaced", "--apply"], p)
    new = _import(p, tmp_path, pid, vid, pts[B], 6, BLUE, "newB")
    for i in new:
        p.datasets.save_annotation(i, [{"class_name": B, "x1": 40, "y1": 30, "x2": 90, "y2": 80}])
    r = K.main([pid, vid, str(tmp_path / "out"), "--create-version", "--pad", "0.15"], p)
    z = zipfile.ZipFile(r["zip"])
    names = z.namelist()
    root = names[0].split("/")[0]
    y = z.read(f"{root}/detection/data.yaml").decode()
    assert f"0: {A}" in y and f"1: {B}" in y and f"2: {C}" in y
    rows = list(csv.DictReader(z.read(f"{root}/manifests/images.csv").decode().splitlines()))
    arch_sha = {p.datasets.get_meta(i)["sha1"] for i in old[B]}
    assert rows and not {r_["sha1"] for r_ in rows} & arch_sha                          # no old B image / label
    excl = {r_["image_id"] for r_ in csv.DictReader(z.read(f"{root}/manifests/excluded_near_duplicates.csv")
                                                    .decode().splitlines())}
    assert {r_["image_id"] for r_ in rows if B in r_["classes"]} | (excl & set(new)) == set(new)   # packaged, or
    assert not {r_["image_id"] for r_ in rows} & excl                     # left out as near-identical to a train image
    for r_ in rows:                                                                     # labels: class index + normalised
        lab = z.read(f"{root}/detection/labels/{r_['split']}/{r_['image_id']}.txt").decode().split()
        assert lab[0] == str([A, B, C].index(r_["classes"])) and all(0 <= float(v) <= 1 for v in lab[1:])
    crops = list(csv.DictReader(z.read(f"{root}/manifests/crops.csv").decode().splitlines()))
    by_img = {r_["image_id"]: r_["split"] for r_ in rows}
    assert crops and all(c["split"] == by_img[c["image_id"]] for c in crops)            # crop stays in its split
    assert all(f"{root}/{c['crop_file']}" in names for c in crops)
    tr = json.loads(z.read(f"{root}/manifests/training_images.json"))
    assert set(tr) == {r_["sha1"] for r_ in rows if r_["split"] == "train"}
    pkg = json.loads(z.read(f"{root}/platform_package.json"))
    assert pkg["dataset_version"] == r["package"]["dataset_version"] and pkg["classes"] == [A, B, C]
    assert json.loads(z.read(f"{root}/reports/label_audit.json"))["errors"] == []
    for f in ("train_detector.py", "train_classifier.py", "kaggle_train.ipynb", "recommended_config.yaml", "README.md"):
        assert f"{root}/{f}" in names


def test_externally_trained_weights_carry_their_package_provenance(tmp_path):
    from vision_platform.web.api_models import _package_files
    (tmp_path / "platform_package.json").write_text(json.dumps({"package_id": "pk", "dataset_version": 7,
                                                                 "experimental": "shared sessions"}))
    (tmp_path / "training_images.json").write_text(json.dumps(["a" * 40, "b" * 40]))
    pkg, sha = _package_files([tmp_path / "platform_package.json", tmp_path / "training_images.json"])
    assert pkg["dataset_version"] == 7 and pkg["experimental"] and sha == ["a" * 40, "b" * 40]
    assert _package_files([]) == (None, None)


def test_kaggle_classifier_preprocessing_is_identical_to_the_platforms():
    """The thresholds calibrated in the platform rely on the same pixels: a PIL resize differed by up to 0.06 in
    probability (2026-10-29) - the Kaggle script must reproduce adapters/onnx_classifier.to_tensor exactly."""
    sys.path.insert(0, str(ROOT / "tools" / "kaggle_templates"))
    import train_classifier as TC
    from PIL import Image
    from vision_platform.adapters.onnx_classifier import DEFAULT_PRE, to_tensor
    rng = np.random.default_rng(0)
    for h, w, size in ((300, 180, 320), (90, 140, 320), (500, 500, 224)):        # shrink, enlarge, square
        bgr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        k = TC.to_tensor(Image.fromarray(bgr[:, :, ::-1]), size).numpy()
        ref = to_tensor(bgr, size, {**DEFAULT_PRE, "imgsz": size})
        assert k.shape == ref.shape and float(np.abs(k - ref).max()) < 1e-5
