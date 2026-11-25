"""Build the 4-class specialist dataset (P1 / P2 / P3 / OTHER_UNKNOWN) from dataset_v2 + newly annotated P1 images.

Why: YOLO v019 reads 30 of 62 new P1 photos as P2 / P3 (2026-11-19). The 3-class specialist can only say "not P2/P3";
with P1 as its own class it can say "this is P1" and the engine corrects the detector.

  * dataset_v2 rows whose source is a ground-truth P1 box (gt_other_packet / gt_recorded_live) -> class P1
    (partial / heavy_blur crops stay OTHER_UNKNOWN: not identifiable by construction)
  * every annotated P1 box of the given import batch(es) -> P1 crop, split inherited from the platform image
    (never mixed between train / val / test), same padding + letterbox as prepare_dataset.py

  python tools/p2p3_specialist/add_p1_class.py --base workspace/p2p3_specialist/dataset_v2 \
      --out workspace/p2p3_specialist/dataset_v3 --batch batch_8d253524e30445799f55dcaef25e92aa
"""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2

from prepare_dataset import letterbox, padded

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "workspace/datasets/main"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="workspace/p2p3_specialist/dataset_v2")
    ap.add_argument("--out", default="workspace/p2p3_specialist/dataset_v3")
    ap.add_argument("--batch", nargs="+", required=True, help="platform import batch id(s) with annotated P1 images")
    ap.add_argument("--p1", default="P1_3.6kw")
    a = ap.parse_args()
    base, out = Path(a.base), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(base, out)
    rows = list(csv.DictReader(open(base / "manifest.csv", encoding="utf-8")))
    fields = list(rows[0].keys())
    for r in rows:
        r["crop"] = f"{rel}/{r['crop']}"
        if r["source_class"] == a.p1 and r["kind"] in ("gt_other_packet", "gt_recorded_live"):
            r["class"] = "P1"
    added = 0
    for f in sorted((STORE / "meta").glob("*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        if m.get("import_batch_id") not in a.batch:
            continue
        ann = STORE / "annotations" / f"{m['id']}.json"
        if not ann.exists():
            continue
        img = cv2.imread(str(STORE / "images" / m["file"]))
        for i, b in enumerate(json.loads(ann.read_text(encoding="utf-8")).get("boxes", [])):
            if b["class_name"] != a.p1:
                continue
            box = (b["x1"], b["y1"], b["x2"], b["y2"])
            crop, xyxy = padded(img, box)
            name = f"{m['split']}/P1/new_{m['id']}_{i}.jpg"
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / name), letterbox(crop), [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({**{k: "" for k in fields}, "crop": name, "class": "P1", "kind": "gt_new_annotation",
                         "source_class": a.p1, "split": m["split"], "source_image": m["file"],
                         "group": m.get("import_batch_id") or "", "crop_xyxy": ",".join(str(int(v)) for v in xyxy),
                         "context": "placed"})
            added += 1
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print("added new P1 crops:", added)
    print(dict(sorted(Counter((r["split"], r["class"]) for r in rows).items())))


if __name__ == "__main__":
    main()
