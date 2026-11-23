"""Add exact 90 / 180 / 270 degree rotated copies of the TRAIN images of a YOLO training package (packets lie any way
round in the box). The boxes stay exact (axis-aligned rectangles rotate into axis-aligned rectangles: only centre and
width / height swap) - unlike free-angle rotation, which makes YOLO boxes loose. Validation / test are never touched.

    python tools/add_rot90_augmentation.py <package folder> [--copies 1] [--seed 0] [--zip]

Each train image gets --copies rotated copies (distinct angles, chosen per image from a seeded random generator);
manifests (images.csv, train.txt, training_images.json, augmentation_rot90.csv) and platform_package.json are updated.
"""
import argparse
import csv
import hashlib
import json
import random
import zipfile
from pathlib import Path

import cv2

ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rot_label(line, angle):
    """YOLO normalised 'k cx cy w h' rotated clockwise by angle."""
    k, cx, cy, w, h = line.split()
    cx, cy, w, h = float(cx), float(cy), float(w), float(h)
    if angle == 90:
        cx, cy, w, h = 1 - cy, cx, h, w
    elif angle == 180:
        cx, cy = 1 - cx, 1 - cy
    elif angle == 270:
        cx, cy, w, h = cy, 1 - cx, h, w
    return f"{k} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--copies", type=int, default=1, choices=(1, 2, 3))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zip", action="store_true", help="re-zip the package next to its folder")
    a = ap.parse_args()
    root = Path(a.package)
    img_dir, lab_dir = root / "detection/images/train", root / "detection/labels/train"
    rows = list(csv.DictReader(open(root / "manifests/images.csv", encoding="utf-8")))
    fields = list(rows[0].keys())
    if any(r.get("source", "").startswith("rot") for r in rows):
        raise SystemExit("rotated copies are already in this package")
    rng = random.Random(a.seed)
    train_sha = json.loads((root / "manifests/training_images.json").read_text(encoding="utf-8"))
    aug, new_rows = [], []
    for r in [r for r in rows if r["split"] == "train"]:
        src = root / r["file"]
        img = cv2.imread(str(src))
        lines = [ln for ln in (lab_dir / f"{src.stem}.txt").read_text(encoding="utf-8").split("\n") if ln.strip()]
        for angle in rng.sample([90, 180, 270], a.copies):
            stem = f"{src.stem}_rot{angle}"
            out = img_dir / f"{stem}.jpg"
            cv2.imwrite(str(out), cv2.rotate(img, ROT[angle]), [cv2.IMWRITE_JPEG_QUALITY, 95])
            (lab_dir / f"{stem}.txt").write_text("".join(rot_label(ln, angle) + "\n" for ln in lines), encoding="utf-8")
            sha = hashlib.sha1(out.read_bytes()).hexdigest()
            train_sha.append(sha)
            new_rows.append({**r, "image_id": stem, "file": f"detection/images/train/{stem}.jpg", "sha1": sha,
                             "source": f"rot{angle}_of_{r['source']}"})
            aug.append({"augmented": f"detection/images/train/{stem}.jpg", "source_image": r["file"], "rotation_cw": angle})
    rows += new_rows
    with open(root / "manifests/images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (root / "manifests/train.txt").write_text("\n".join(r["file"] for r in rows if r["split"] == "train") + "\n",
                                              encoding="utf-8")
    (root / "manifests/training_images.json").write_text(json.dumps(sorted(train_sha)), encoding="utf-8")
    with open(root / "manifests/augmentation_rot90.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["augmented", "source_image", "rotation_cw"])
        w.writeheader()
        w.writerows(aug)
    pk = json.loads((root / "platform_package.json").read_text(encoding="utf-8"))
    pk["augmentation_rot90"] = {"train_copies_per_image": a.copies, "added_images": len(new_rows),
                                "angles": sorted({x["rotation_cw"] for x in aug}), "val_test": "untouched"}
    pk.setdefault("images", {})["train"] = sum(1 for r in rows if r["split"] == "train")
    (root / "platform_package.json").write_text(json.dumps(pk, indent=1), encoding="utf-8")
    print(f"added {len(new_rows)} rotated train images; train now {pk['images']['train']}")
    if a.zip:
        zp = root.parent / f"{root.name}.zip"
        zp.unlink(missing_ok=True)
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(root.parent))
        print("zip:", zp, round(zp.stat().st_size / 2 ** 20), "MB")


if __name__ == "__main__":
    main()
