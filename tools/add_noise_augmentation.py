"""Add camera-noise copies of the ORIGINAL train images of a YOLO training package: sensor noise, strong JPEG
compression, slight blur, dark + noisy (what the station camera really delivers in poor light / over the video link).
Only pixels change - the boxes are copied unchanged. Validation / test are never touched.

    python tools/add_noise_augmentation.py <package folder> [--share 1.0] [--seed 0] [--zip]
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np


def sensor_noise(img, rng, nprng):
    sigma = rng.uniform(6, 16)
    return np.clip(img.astype(np.float32) + nprng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8), f"sensor_noise sigma={sigma:.0f}"


def jpeg(img, rng, nprng):
    q = rng.randint(18, 40)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), f"jpeg quality={q}"


def blur(img, rng, nprng):
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        return cv2.GaussianBlur(img, (k, k), 0), f"gaussian_blur k={k}"
    k = rng.choice([5, 7, 9])
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    ang = rng.uniform(0, 180)
    ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1.0), (k, k))
    ker /= max(ker.sum(), 1e-6)
    return cv2.filter2D(img, -1, ker), f"motion_blur k={k} angle={ang:.0f}"


def dark_noisy(img, rng, nprng):
    g = rng.uniform(0.45, 0.7)
    out = img.astype(np.float32) * g
    out += nprng.normal(0, rng.uniform(5, 12), img.shape)
    return np.clip(out, 0, 255).astype(np.uint8), f"dark gain={g:.2f} + noise"


EFFECTS = [sensor_noise, jpeg, blur, dark_noisy]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--share", type=float, default=1.0, help="share of the original train images that get a noisy copy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()
    root = Path(a.package)
    img_dir, lab_dir = root / "detection/images/train", root / "detection/labels/train"
    rows = list(csv.DictReader(open(root / "manifests/images.csv", encoding="utf-8")))
    fields = list(rows[0].keys())
    if any(r.get("source", "").startswith("noise") for r in rows):
        raise SystemExit("noise copies are already in this package")
    rng, nprng = random.Random(a.seed), np.random.default_rng(a.seed)
    train_sha = json.loads((root / "manifests/training_images.json").read_text(encoding="utf-8"))
    originals = [r for r in rows if r["split"] == "train" and not r.get("source", "").startswith(("rot", "noise"))]
    aug, new_rows = [], []
    for r in originals:
        if rng.random() > a.share:
            continue
        src = root / r["file"]
        img = cv2.imread(str(src))
        fx = rng.choice(EFFECTS)
        out_img, what = fx(img, rng, nprng)
        stem = f"{src.stem}_noise"
        out = img_dir / f"{stem}.jpg"
        cv2.imwrite(str(out), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        shutil.copy2(lab_dir / f"{src.stem}.txt", lab_dir / f"{stem}.txt")
        sha = hashlib.sha1(out.read_bytes()).hexdigest()
        train_sha.append(sha)
        new_rows.append({**r, "image_id": stem, "file": f"detection/images/train/{stem}.jpg", "sha1": sha,
                         "source": f"noise_of_{r['source']}"})
        aug.append({"augmented": f"detection/images/train/{stem}.jpg", "source_image": r["file"], "effect": what})
    rows += new_rows
    with open(root / "manifests/images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (root / "manifests/train.txt").write_text("\n".join(r["file"] for r in rows if r["split"] == "train") + "\n",
                                              encoding="utf-8")
    (root / "manifests/training_images.json").write_text(json.dumps(sorted(train_sha)), encoding="utf-8")
    with open(root / "manifests/augmentation_noise.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["augmented", "source_image", "effect"])
        w.writeheader()
        w.writerows(aug)
    pk = json.loads((root / "platform_package.json").read_text(encoding="utf-8"))
    pk["augmentation_noise"] = {"added_images": len(new_rows), "effects": [f.__name__ for f in EFFECTS],
                                "val_test": "untouched"}
    pk.setdefault("images", {})["train"] = sum(1 for r in rows if r["split"] == "train")
    (root / "platform_package.json").write_text(json.dumps(pk, indent=1), encoding="utf-8")
    print(f"added {len(new_rows)} noisy train images; train now {pk['images']['train']}")
    # a preview sheet: original | noisy, to look at
    sheet = []
    for x in aug[:8]:
        o = cv2.resize(cv2.imread(str(root / x["source_image"])), (480, 270))
        n = cv2.resize(cv2.imread(str(root / x["augmented"])), (480, 270))
        cv2.putText(n, x["effect"], (8, 24), 0, 0.7, (0, 255, 255), 2)
        sheet.append(np.hstack([o, n]))
    (root / "reports").mkdir(exist_ok=True)
    cv2.imwrite(str(root / "reports/noise_preview.jpg"), np.vstack(sheet))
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
