"""Six-class training package: dataset audit (read-only, critical vs review), class-weighted augmentation (P3-style
oversampling of presentations), station lighting / glare that never erases the packet's detail, the package's
augmentation manifest (train only, valid labels, source mapping), near-duplicate exclusion, frozen qualification
criteria, and smoke tests of the Kaggle pipeline (dataset check, 2-step classifier run exported to ONNX and loaded by
the platform adapter, evaluation scoring / qualification logic). Nothing here is a training job.

Run:  python -m pytest tests/test_training_package.py -q
"""
import csv
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_kaggle_package import _import, kit  # noqa: F401  (fixture)
from test_verification import BLUE, GREEN, RED, scene

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "kaggle_templates"))


def test_class_weights_give_the_weighted_class_more_presentations():
    from vision_platform.services.augment import class_balanced_counts
    train = {f"a{i}": ["A"] for i in range(40)} | {f"b{i}": ["B"] for i in range(20)} | \
        {f"c{i}": ["C"] for i in range(20)}
    want = class_balanced_counts(train, {"C": 1.75}, 400, 50, 0)
    pres = {c: sum(1 + want[i] for i, cs in train.items() if cs == [c]) for c in "ABC"}
    assert abs(sum(want.values()) - 400) <= 3
    assert abs(pres["A"] - pres["B"]) <= 3                      # unequal originals, equal presentations
    assert 1.65 <= pres["C"] / pres["B"] <= 1.85                # the weighted class ~1.75x
    assert all(v <= 50 for v in want.values())


def test_station_glare_keeps_the_packets_detail_and_older_presets_are_unchanged():
    from vision_platform.services import augment as A
    rng0 = np.random.default_rng(1)
    img = np.full((200, 300, 3), 90, np.uint8)
    for k in range(10):                                          # a textured "packet"
        cv2.line(img, (60 + 15 * k, 50), (60 + 15 * k, 150), (20, 20, 20), 2)
    box = {"class_name": "X", "x1": 50.0, "y1": 40.0, "x2": 220.0, "y2": 160.0}
    p = dict(A.PRESETS["station"], glare_p=1.0, glare_max=2)
    e0 = A._edge_energy(img[40:160, 50:220])
    glared = 0
    for s in range(30):
        out, ops = A.lighting(img.copy(), np.random.default_rng(s), {"glare_p": 1.0, "glare_max": 2}, [box])
        if "glare" in ops:
            glared += 1
            assert A._edge_energy(out[40:160, 50:220]) >= A.GLARE_DETAIL_KEEP * e0 - 1e-6
    assert glared >= 20
    _, ops = A.photometric(img.copy(), rng0, p, [box])
    assert "colour_temp" in ops
    _, ops = A.photometric(img.copy(), np.random.default_rng(1), A.PRESETS["standard"], [box])
    assert not {"colour_temp", "glare", "shade"} & set(ops)     # existing presets: same random stream as before


def test_audit_is_read_only_and_separates_critical_from_review(kit, tmp_path):
    import audit_dataset
    p, pid, vid, (A, B, C), pts, old = kit
    before = {i: json.dumps(p.datasets.get_annotation(i), sort_keys=True) for ids in old.values() for i in ids}
    r = audit_dataset.main([pid, vid, str(tmp_path / "audit"), "--pairs", f"{A}:{B}"], p)
    assert r["critical"] == [] and r["counts"][A]["images"] == 6
    out = Path(r["out"])
    assert (out / "audit.md").exists() and list((out / "pair_sheets").glob(f"{A}_vs_{B}_*.jpg"))
    assert {f.name for f in (out / "contact_sheets").glob("*.jpg")} >= {f"{A}_01.jpg", f"{B}_01.jpg"}
    assert before == {i: json.dumps(p.datasets.get_annotation(i), sort_keys=True) for i in before}   # untouched
    # a box outside the image is critical (saving refuses it; a damaged / legacy file on disk can still contain it)
    bad = old[A][0]
    p.datasets.get_annotation(bad)["boxes"][0].update(x1=150, x2=260)       # the loaded record, as if read from disk
    r = audit_dataset.main([pid, vid, str(tmp_path / "audit2"), "--no-sheets"], p)
    assert any(x["check"] == "outside_image" and x["image_id"] == bad for x in r["critical"])


def test_backup_then_rebox_audit_reports_progress_before_after_and_human_flags(kit, tmp_path):
    import audit_dataset
    import backup_annotations
    p, pid, vid, (A, B, C), pts, old = kit
    man = backup_annotations.main([pid, vid, "before re-boxing"], p)
    assert man["images"] == 18 and not man["image_checksum_mismatches"]
    bdir = sorted((p.ws.root / "backups").glob(f"annotations_{pid}_*"))[-1]
    assert (bdir / "annotations" / f"{old[A][0]}.json").exists()
    i = old[A][0]                                                    # one image re-boxed by hand
    p.datasets.save_annotation(i, [{"class_name": A, "x1": 45, "y1": 35, "x2": 85, "y2": 75}],
                               expected_revision=p.datasets.get_annotation(i)["revision"])
    assert list((p.datasets.root / "annotations" / "history" / i).glob("*.json"))      # old box kept in history
    rl = tmp_path / "review.csv"
    rl.write_text(f"image_id,class,reason\n{old[C][0]},{C},P6 hardware: loose bolts outside the bracket\n"
                  f"{old[B][1]},{B},identity not visible (hand covers the ring)\n", encoding="utf-8")
    r = audit_dataset.main([pid, vid, str(tmp_path / "a"), "--baseline", str(bdir / "BACKUP_MANIFEST.json"),
                            "--review-list", str(rl)], p)
    assert r["rebox_progress"][A] == {"reboxed": 1, "unchanged": 5}
    checks = {(x["image_id"], x["check"]) for x in r["review"]}
    assert (old[C][0], "p6_hardware_decision") in checks and (old[B][1], "identity_not_visible") in checks
    assert (old[A][1], "not_reboxed") in checks and (i, "not_reboxed") not in checks
    assert list((Path(r["out"]) / "before_after").glob(f"{A}_*.jpg"))
    assert all(not p.datasets.get_meta(x).get("archived") for x in (old[C][0], old[B][1]))  # flags never remove


@pytest.fixture
def package(kit, tmp_path):
    import build_kaggle_package as K
    p, pid, vid, (A, B, C), pts, old = kit
    rng = np.random.default_rng(3)
    for c, col in ((A, RED), (B, BLUE), (C, GREEN)):
        for n in range(10):                       # distinct views (not near-duplicates): position, size, background
            x1, y1 = int(rng.integers(5, 110)), int(rng.integers(5, 50))
            x2, y2 = x1 + int(rng.integers(35, 80)), y1 + int(rng.integers(30, 60))
            img = scene(n, [(col, (x1, y1, x2, y2))])
            img[60:, :] = rng.integers(0, 255, 3)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
            f = tmp_path / f"v{c}_{n}.png"
            cv2.imwrite(str(f), img)
            iid = p.datasets.import_images([f], {"product_id": pid, "variant_id": vid,
                                                 "packet_type_ids": [pts[c]]}, "auto")["imported"][0]
            p.datasets.save_annotation(iid, [{"class_name": c, "x1": x1, "y1": y1, "x2": x2, "y2": y2}])
    r = K.main([pid, vid, str(tmp_path / "out"), "--create-version", "--augment", "60", "--class-weights",
                f"{C}=1.75", "--max-per-image", "8"], p)
    z = zipfile.ZipFile(r["zip"])
    dst = tmp_path / "unz"
    z.extractall(dst)
    return p, (A, B, C), r, next(dst.iterdir())


def test_package_augments_train_only_with_valid_labels_and_a_source_map(package):
    p, (A, B, C), r, root = package
    imgs = {x["image_id"]: x for x in csv.DictReader((root / "manifests/images.csv").open(encoding="utf-8"))}
    aug = list(csv.DictReader((root / "manifests/augmentation.csv").open(encoding="utf-8")))
    assert aug and all(imgs[a["source_image_id"]]["split"] == "train" for a in aug)       # train sources only
    assert all((root / a["variant_file"]).exists() for a in aug)
    assert not any(a["validation"] == "invalid" for a in aug)
    for sp in ("val", "test"):                                                             # never augmented
        assert not [f for f in (root / "detection/images" / sp).glob("*__*")]
    for a in aug:
        lab = (root / "detection/labels/train" / (Path(a["variant_file"]).stem + ".txt")).read_text().split()
        assert int(lab[0]) in range(3) and all(0 <= float(v) <= 1 for v in lab[1:5])
    rep = json.loads((root / "reports/augmentation_report.json").read_text())
    pres = rep["train_presentations_per_class"]
    assert pres[C]["total"] > pres[A]["total"] and rep["val_test_augmented"] == 0
    assert list((root / "reports/augmented_contact_sheets").glob("*.jpg"))
    assert (root / "manifests/excluded_near_duplicates.csv").exists()
    pkg = json.loads((root / "platform_package.json").read_text())
    import hashlib
    assert pkg["qualification_criteria_sha256"] == hashlib.sha256((root / "qualification_criteria.yaml").read_bytes()).hexdigest()
    for f in ("evaluate.py", "kaggle_train.ipynb", "requirements.txt", "INTEGRATION.md", "GLARE_AND_HARDWARE.md",
              "augmentation/augment_reference.py", "augmentation/settings.json"):
        assert (root / f).exists(), f
    nb = json.loads((root / "kaggle_train.ipynb").read_text(encoding="utf-8"))
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "/kaggle/input" in src and "Users" not in src and "--sanity" in src                # no local paths


def test_pipeline_smoke_dataset_check_and_classifier_export(package, tmp_path):
    import train_classifier as TC
    import train_detector as TD
    p, (A, B, C), r, root = package
    counts = TD.main(["--data", str(root / "detection"), "--out", str(tmp_path / "det"), "--check"])
    assert counts["train"]["images"] > counts["train"]["label_files"] - 1 and counts["val"]["images"] > 0
    res = TC.main(["--data", str(root / "classification"), "--out", str(tmp_path / "cls"), "--smoke"])
    assert res["smoke"] and set(res["reject"]["class_thresholds"]) == {A, B, C}
    cfg = json.loads((tmp_path / "cls/config.json").read_text())
    assert cfg["classes"] == [A, B, C] and cfg["reject"]["fixed_on"] == "validation"
    from vision_platform.adapters.onnx_classifier import OnnxClassifierPredictor
    pr = OnnxClassifierPredictor({"classes": [A, B, C]}, tmp_path / "cls/model.onnx", {})
    out = pr.classify_crops(scene(0, [(RED, (40, 30, 90, 80))]), [[40, 30, 90, 80]])
    assert len(out) == 1


def test_detector_is_yolo11s_and_other_families_are_refused(tmp_path):
    """The package trains Ultralytics YOLO11s (user requirement 2026-10-29): config, requirements pin and the
    architecture guard (checked on model configs only - nothing is downloaded or trained)."""
    import yaml
    import train_detector as TD
    from ultralytics import YOLO
    T = ROOT / "tools" / "kaggle_templates"
    det = yaml.safe_load((T / "recommended_config.yaml").read_text())["detector"]
    assert det["model"] == "yolo11s.pt" and det["required_family"] == "yolo11"
    assert "ultralytics>=8.3.0,<8.4" in (T / "requirements.txt").read_text()
    assert "yolo11" in TD.architecture(YOLO("yolo11s.yaml"))
    assert "yolo11" not in TD.architecture(YOLO("yolov8s.yaml"))
    data = tmp_path / "d"
    (data / "labels" / "train").mkdir(parents=True)
    (data / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: A\n")
    with pytest.raises(SystemExit, match="must be yolo11"):
        TD.main(["--data", str(data), "--out", str(tmp_path / "o"), "--model", "yolo26s.pt"])


def test_evaluation_counts_uncertain_missed_and_background_and_refuses_experimental_qualification():
    import evaluate as E
    import yaml
    classes = ["P1", "P2", "P3"]
    items = [
        {"gt": [("P1", [0, 0, 10, 10])], "dets": [{"box": [0, 0, 10, 10], "conf": 0.9, "det_class": "P1",
                                                  "probs": [0.9, 0.05, 0.05]}], "unit": "s1"},
        {"gt": [("P3", [0, 0, 10, 10])], "dets": [{"box": [0, 0, 10, 10], "conf": 0.8, "det_class": "P2",
                                                  "probs": [0.1, 0.45, 0.45]}], "unit": "s1"},   # ambiguous
        {"gt": [("P2", [0, 0, 10, 10])], "dets": [], "unit": "s2"},                                # missed
        {"gt": [], "dets": [{"box": [5, 5, 9, 9], "conf": 0.7, "det_class": "P1", "probs": [0.95, 0.03, 0.02]}],
         "unit": "bg"},                                                                           # background FP
    ]
    rej = {"class_thresholds": {"P1": 0.5, "P2": 0.5, "P3": 0.5}, "margin": 0.15}
    d = E.score(items, "detector", classes, 0.25, rej, 0.5)
    c = E.score(items, "combined", classes, 0.25, rej, 0.5)
    assert d["confusion"]["P3"]["P2"] == 1 and d["confusion_rate"]("P3", "P2") == 1.0         # forced: wrong
    assert c["confusion"]["P3"]["UNCERTAIN"] == 1 and c["confusion"]["P3"]["P2"] == 0          # rejected instead
    assert c["missed_rate"] == round(1 / 3, 4) and c["background_false_positives"] == 1
    # one packet, two boxes (e.g. a loose part detected on its own) -> a duplicate the live cycle would count twice
    two = [{"gt": [("P1", [0, 0, 20, 20])], "unit": "s", "dets": [
        {"box": [0, 0, 20, 20], "conf": 0.9, "det_class": "P1", "probs": [0.9, 0.05, 0.05]},
        {"box": [14, 14, 19, 19], "conf": 0.6, "det_class": "P1", "probs": [0.9, 0.05, 0.05]}]}]
    assert E.score(two, "detector", classes, 0.25, rej, 0.5)["duplicate_detections_on_packets"] == 1
    crit = yaml.safe_load((ROOT / "tools/kaggle_templates/qualification_criteria.yaml").read_text())
    q = E.qualify(c, crit, classes, {"experimental": "same-session test"}, {"gpu_p95_ms": 10})
    assert q["status"] == "FAILED" and "independent test sessions" in q["failed"]
