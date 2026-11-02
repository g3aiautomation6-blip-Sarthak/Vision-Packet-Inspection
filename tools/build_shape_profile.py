"""Build an OpenCV SHAPE PROFILE (vision_platform/services/shape_verifier.py) from the ORIGINAL training images of a
Kaggle training package - augmented variants, validation and test images are never used.

    python tools/build_shape_profile.py --package workspace/exports/<package> --classes A B C --profile-id <id> \
        [--notes notes.json] [--sheet out.jpg]

Writes workspace/verification/shape_profiles/<id>.json (refuses to overwrite) and, with --sheet, a mask sheet for
visual review of what the measurements see. Read-only on the package."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def gt_boxes(pkg, split, image_file, classes_all):
    import cv2
    img = cv2.imread(str(pkg / image_file))
    H, W = img.shape[:2]
    lab = pkg / "detection" / "labels" / split / (Path(image_file).stem + ".txt")
    out = []
    for ln in lab.read_text().splitlines():
        if ln.strip():
            c, x, y, w, h = map(float, ln.split())
            out.append((classes_all[int(c)], [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]))
    return img, out


def mask_sheet(rows, out, per_class=6):
    import cv2
    import numpy as np
    from vision_platform.services.shape_verifier import crop_quality, dark_mask
    tiles = []
    for cls in sorted({r[0] for r in rows}):
        for c, img, box in [r for r in rows if r[0] == cls][:per_class]:
            n, _, _ = crop_quality(img, box)
            if n is None:
                continue
            m, _, _ = dark_mask(n)
            ov = n.copy()
            ov[m > 0] = (0.5 * ov[m > 0] + [0, 0, 127]).astype(np.uint8)
            t = np.hstack([n, ov])
            t = cv2.copyMakeBorder(t, 22, 4, 4, 4, cv2.BORDER_CONSTANT)
            cv2.putText(t, c, (6, 16), 0, 0.5, (255, 255, 0), 1)
            tiles.append(cv2.resize(t, (520, int(t.shape[0] * 520 / t.shape[1]))))
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    rows_img = [np.hstack(tiles[i:i + 3] + [np.zeros_like(tiles[0])] * (3 - len(tiles[i:i + 3])))
                for i in range(0, len(tiles), 3)]
    cv2.imwrite(str(out), np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main(argv=None):
    from vision_platform.services.shape_verifier import VALID, build_profile, measure
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--package", required=True)
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--profile-id", required=True)
    ap.add_argument("--notes", help="JSON {class: expected evidence text} stored with the profile (documentation)")
    ap.add_argument("--sheet")
    ap.add_argument("--out-dir", default=str(ROOT / "workspace" / "verification" / "shape_profiles"))
    a = ap.parse_args(argv)
    pkg = Path(a.package)
    out = Path(a.out_dir) / f"{a.profile_id}.json"
    if out.exists():
        sys.exit(f"{out} exists - choose a new profile id (profiles are never overwritten)")
    meta = json.loads((pkg / "platform_package.json").read_text(encoding="utf-8"))
    classes_all = meta["classes"]
    bad = [c for c in a.classes if c not in classes_all]
    if bad:
        sys.exit(f"not classes of the package: {bad}")
    samples, invalid, sheet_rows = [], {}, []
    with open(pkg / "manifests" / "images.csv", encoding="utf-8") as f:
        originals = [r for r in csv.DictReader(f) if r["split"] == "train"]
    for r in originals:
        if not any(c in r["classes"] for c in a.classes):
            continue
        img, gts = gt_boxes(pkg, "train", r["file"], classes_all)
        for cls, box in gts:
            if cls not in a.classes:
                continue
            m = measure(img, box)
            if m["status"] == VALID:
                samples.append({"class_name": cls, "features": m["features"], "image_id": r["image_id"]})
                if a.sheet and len(sheet_rows) < 400:
                    sheet_rows.append((cls, img, box))
            else:
                invalid.setdefault(cls, []).append({"image_id": r["image_id"], "reasons": m["reasons"]})
    notes = json.loads(Path(a.notes).read_text(encoding="utf-8")) if a.notes else {}
    prof = build_profile(samples, a.classes, a.profile_id,
                         {"package": pkg.name, "dataset_version": meta.get("dataset_version"),
                          "split": "train originals (no augmented variants, no val / test)",
                          "boxes": "annotated packet boxes", "image_ids": sorted({s["image_id"] for s in samples})},
                         notes=notes)
    prof["invalid_train_crops"] = {c: len(v) for c, v in invalid.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prof, indent=1), encoding="utf-8")
    print(json.dumps({"profile": str(out), "train_crops": prof["train_crops"],
                      "invalid": prof["invalid_train_crops"]}, indent=1))
    for c in a.classes:
        print(c, {f: s["median"] for f, s in prof["stats"][c].items()})
    if a.sheet:
        mask_sheet(sheet_rows, a.sheet)
        print("sheet", a.sheet)


if __name__ == "__main__":
    main()
