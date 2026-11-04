"""Add hand-labelled crops from recorded live cycles to a copy of the P2 / P3 / OTHER_UNKNOWN dataset.

  python tools/p2p3_specialist/add_recordings.py --labels <labels.json> --data workspace/p2p3_specialist/dataset \
      --out workspace/p2p3_specialist/dataset_v2

labels.json: {"recordings": [folder, ...], "split_of_cycle": {cycle: split}, "slots": [{"cycle", "day", "label",
"obs": [{"frame", "box"}]}]}. A whole cycle goes to one split, so a held-out cycle shares no frame with training.
Crops use the same padding and letterbox as prepare_dataset.py. Training keeps a few frames per placement (the frames of
one still packet are nearly identical); evaluation keeps them all.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from prepare_dataset import PAD, blur_score, letterbox, padded

MAX_TRAIN_FRAMES = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} already exists")
    shutil.copytree(data, out)
    spec = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    with open(out / "manifest.csv", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields, rows = reader.fieldnames, list(reader)
    added = {}
    for s in spec["slots"]:
        split = spec["split_of_cycle"].get(s["cycle"], "train")
        video = next(Path(r) / s["day"] / f"{s['cycle']}.mp4" for r in spec["recordings"]
                     if (Path(r) / s["day"] / f"{s['cycle']}.mp4").exists())
        obs = s["obs"]
        if split == "train" and len(obs) > MAX_TRAIN_FRAMES:
            obs = [obs[int(i)] for i in np.linspace(0, len(obs) - 1, MAX_TRAIN_FRAMES)]
        cap = cv2.VideoCapture(str(video))
        for o in obs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, o["frame"])
            ok, frame = cap.read()
            if not ok:
                continue
            crop, c = padded(frame, o["box"], PAD)
            rel = f"{split}/{s['label']}/rec_{s['cycle']}_{s['id']}_{o['frame']}.jpg"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / rel), letterbox(crop), [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"crop": rel, "class": s["label"], "kind": "gt_recorded_live", "source_class": s["source"],
                         "split": split, "source_image": video.name, "group": f"cycle:{s['cycle']}",
                         "crop_xyxy": ",".join(map(str, c)), "blur_score": f"{blur_score(crop):.1f}",
                         "context": "live_recording", "timestamp_s": ""})
            added[(split, s["label"])] = added.get((split, s["label"]), 0) + 1
        cap.release()
    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("added:", sorted(added.items()))


if __name__ == "__main__":
    main()
