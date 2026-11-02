"""Build the P2 / P3 / OTHER_UNKNOWN crop dataset for the 3.6 kW look-alike specialist (inventory + crops + manifest).

Sources (read-only):
  * 3.6KW_FINAL_DATASET  - ground-truth YOLO boxes, session-based splits (manifest.csv)
  * platform store        - production frames excluded from the detector dataset ONLY because another packet (P5 in the
                            top foam) was unboxed: their P2 / P3 / P4 boxes are correct ground truth
                            (3.6KW_FINAL_DATASET_tools/production_frame_review.csv category INCOMPLETE_LABELS)
Classes:
  P2, P3          - ground-truth P2 / P3 boxes ABOVE THE INVERTER only (no in-hand P2/P3 exist)
  OTHER_UNKNOWN   - ground-truth P1 / P4 / P5 / P6 boxes (any context)
                  - packet-sized crops of verified empty / hand-only background frames
                  - "partial": a strip of <= 40 % of a ground-truth box of ANY class (packet not identifiable)
                  - "heavy_blur": a ground-truth crop of ANY class with strong motion blur (not identifiable)
                  (partial / heavy_blur labels follow from how the crop is made - no identity is guessed)
Splits: inherited from the source session / video (test-1 video -> val, test-2 video -> test); never mixed.

  python tools/p2p3_specialist/prepare_dataset.py --final ../3.6KW_FINAL_DATASET --out workspace/p2p3_specialist/dataset
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]                 # POC_Platform
STORE = ROOT / "workspace/datasets/main"
REVIEW = ROOT.parent / "3.6KW_FINAL_DATASET_tools/production_frame_review.csv"
VIDEO_SPLIT = {"test-1.mp4": "val", "test-2.mp4": "test"}
LOOKALIKE = {"P2_3.6kw": "P2", "P3_3.6kw": "P3"}
PAD, SIZE = 0.15, 256


def letterbox(crop, size=SIZE):
    h, w = crop.shape[:2]
    k = size / max(h, w)
    r = cv2.resize(crop, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 114, np.uint8)
    y, x = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def padded(img, box, pad=PAD):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    c = (int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh)), int(min(W, x2 + pad * bw)), int(min(H, y2 + pad * bh)))
    return img[c[1]:c[3], c[0]:c[2]], c


def blur_score(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = 256 / max(g.shape)
    g = cv2.resize(g, (max(1, int(g.shape[1] * k)), max(1, int(g.shape[0] * k))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def heavy_blur(img, rng):
    k = int(max(25, 0.22 * max(img.shape[:2]))) | 1
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2, k / 2), float(rng.uniform(0, 180)), 1.0), (k, k))
    return cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))


def partial(img, box, rng):
    """<= 40 % of the box along its long axis, from a random end (identity not visible)."""
    x1, y1, x2, y2 = box
    f = rng.uniform(0.25, 0.4)
    if (x2 - x1) >= (y2 - y1):
        if rng.random() < 0.5:
            x2 = x1 + f * (x2 - x1)
        else:
            x1 = x2 - f * (x2 - x1)
    else:
        if rng.random() < 0.5:
            y2 = y1 + f * (y2 - y1)
        else:
            y1 = y2 - f * (y2 - y1)
    return padded(img, (x1, y1, x2, y2), 0.05)


def yolo_boxes(path, w, h):
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            c, x, y, bw, bh = line.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            out.append((int(c), (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=str(ROOT.parent / "3.6KW_FINAL_DATASET"))
    ap.add_argument("--out", default=str(ROOT / "workspace/p2p3_specialist/dataset"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-side", type=int, default=24)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    final, out = Path(a.final), Path(a.out)
    names = [l.split(": ")[1].strip() for l in (final / "data.yaml").read_text().splitlines() if l.startswith("  ") and ": " in l]
    rows, inv = [], {}

    def save(img_crop, cls, kind, split, src, group, coords, src_class, extra=None):
        if img_crop is None or img_crop.size == 0 or min(img_crop.shape[:2]) < a.min_side:
            inv.setdefault("too_small_skipped", 0)
            inv["too_small_skipped"] += 1
            return
        d = out / split / cls
        d.mkdir(parents=True, exist_ok=True)
        n = f"{len(rows):05d}_{kind}_{Path(src).stem[:40]}.jpg"
        cv2.imwrite(str(d / n), letterbox(img_crop), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"crop": f"{split}/{cls}/{n}", "class": cls, "kind": kind, "source_class": src_class, "split": split,
                     "source_image": str(src), "group": group, "crop_xyxy": ",".join(str(int(v)) for v in coords),
                     "blur_score": round(blur_score(img_crop), 1), **(extra or {})})

    # 1) final dataset ground truth
    man = list(csv.DictReader(open(final / "metadata/manifest.csv", encoding="utf-8")))
    for r in man:
        img = cv2.imread(str(final / r["image"]))
        H, W = img.shape[:2]
        boxes = yolo_boxes(final / r["label"], W, H)
        if r["context"] == "background":
            if r["split"] == "train" or rng.random() < 0.5:   # packet-sized crops of verified empty / hand frames
                for _ in range(2 if r["split"] == "train" else 1):
                    s = int(rng.uniform(0.12, 0.3) * min(W, H))
                    x, y = int(rng.uniform(0, W - s)), int(rng.uniform(0, H - s))
                    save(img[y:y + s, x:x + s], "OTHER_UNKNOWN", "background", r["split"], r["image"], r["group"],
                         (x, y, x + s, y + s), "none", {"context": "background"})
            continue
        for c, box in boxes:
            cn = names[c]
            crop, coords = padded(img, box)
            if cn in LOOKALIKE:
                if r["context"] not in ("above_inverter", "production_video"):
                    continue                                  # never: P2/P3 identity in the hand
                save(crop, LOOKALIKE[cn], "gt", r["split"], r["image"], r["group"], coords, cn, {"context": r["context"]})
            else:
                save(crop, "OTHER_UNKNOWN", "gt_other_packet", r["split"], r["image"], r["group"], coords, cn,
                     {"context": r["context"]})
            if rng.random() < (0.35 if cn in LOOKALIKE else 0.12):
                pc, pco = partial(img, box, rng)
                save(pc, "OTHER_UNKNOWN", "partial", r["split"], r["image"], r["group"], pco, cn, {"context": r["context"]})
            if rng.random() < (0.25 if cn in LOOKALIKE else 0.08):
                save(heavy_blur(crop, rng), "OTHER_UNKNOWN", "heavy_blur", r["split"], r["image"], r["group"], coords, cn,
                     {"context": r["context"]})

    # 2) production frames excluded only for an unboxed P5: their P2 / P3 / P4 boxes are valid ground truth
    review = [x for x in csv.DictReader(open(REVIEW, encoding="utf-8")) if x["category"] == "INCOMPLETE_LABELS"]
    for x in review:
        m = json.loads((STORE / "meta" / f"{x['image_id']}.json").read_text())
        ann = json.loads((STORE / "annotations" / f"{x['image_id']}.json").read_text())
        img = cv2.imread(str(STORE / "images" / m["file"]))
        split = VIDEO_SPLIT[m["source_video"]]
        src = f"{m['source_video']}@{m['timestamp_s']:.2f}s"
        for b in ann["boxes"]:
            box = (b["x1"], b["y1"], b["x2"], b["y2"])
            crop, coords = padded(img, box)
            cn = b["class_name"]
            cls = LOOKALIKE.get(cn, "OTHER_UNKNOWN")
            save(crop, cls, "gt_production" if cls != "OTHER_UNKNOWN" else "gt_other_packet", split, src,
                 f"video:{m['source_video']}", coords, cn, {"context": "production_video", "timestamp_s": m["timestamp_s"]})

    cols = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, restval="")
        w.writeheader()
        w.writerows(rows)
    units = {}
    for r in rows:
        units.setdefault(r["group"], set()).add(r["split"])
    leak = {g: sorted(s) for g, s in units.items() if len(s) > 1}
    counts = {s: {c: sum(1 for r in rows if r["split"] == s and r["class"] == c) for c in ("P2", "P3", "OTHER_UNKNOWN")}
              for s in ("train", "val", "test")}
    kinds = {s: {} for s in ("train", "val", "test")}
    for r in rows:
        k = f"{r['class']}:{r['kind']}" + (f":{r['source_class'].split('_')[0]}" if r["kind"].startswith("gt_other") else "")
        kinds[r["split"]][k] = kinds[r["split"]].get(k, 0) + 1
    srcs = {}
    for r in rows:
        if r["class"] in ("P2", "P3"):
            key = f"{r['split']} {r['class']} {r['group']}"
            srcs[key] = srcs.get(key, 0) + 1
    rep = {"counts": counts, "by_kind": kinds, "p2_p3_by_source_recording": dict(sorted(srcs.items())),
           "session_leakage": leak, **inv,
           "not_available": ["hand-held P2/P3 (never annotated - by design they are not classified in the hand)",
                             "occlusion / partial-visibility frames with boxes (production PARTIAL frames have no box)"]}
    (out / "inventory.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("counts", "by_kind", "session_leakage")}, indent=1))


if __name__ == "__main__":
    main()
