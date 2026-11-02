"""Per class of a training package: capture sessions (date / hour from the camera file name), image resolution and
annotated box size as a share of the frame, per split - to see whether a class is confounded with one capture session,
framing or distance (a detector can then learn the scene instead of the packet). Read-only.
    python tools/class_capture_profile.py --package workspace/exports/<package> [--live-trace ct_*.jsonl]"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--live-trace", help="candidate-test jsonl: compare live box sizes with the training boxes")
    a = ap.parse_args(argv)
    pkg = Path(a.package)
    rows = list(csv.DictReader(open(pkg / "manifests" / "images.csv", encoding="utf-8")))
    classes = json.loads((pkg / "platform_package.json").read_text(encoding="utf-8"))["classes"]
    stat = defaultdict(lambda: {"sessions": Counter(), "area": [], "res": Counter(), "n": 0})
    for r in rows:
        m = re.search(r"WIN_(\d{8})_(\d{2})_(\d{2})", r["original_name"])
        sess = f"{m.group(1)[4:6]}-{m.group(1)[6:]} {m.group(2)}h" if m else r["capture_unit"].split(":")[0]
        lab = pkg / "detection" / "labels" / r["split"] / (Path(r["file"]).stem + ".txt")
        import cv2
        h, w = cv2.imread(str(pkg / r["file"]), cv2.IMREAD_REDUCED_GRAYSCALE_8).shape[:2]
        for ln in lab.read_text().splitlines():
            if not ln.strip():
                continue
            c, _, _, bw, bh = ln.split()
            s = stat[(classes[int(c)], r["split"])]
            s["n"] += 1
            s["sessions"][sess] += 1
            s["area"].append(float(bw) * float(bh))
            s["res"][f"{w * 8}x{h * 8}"] += 1
    print(f"{'class':7} {'split':5} {'n':>4}  box%frame p10/p50/p90   resolution   capture sessions (date hour: boxes)")
    for c in classes:
        for sp in ("train", "val", "test"):
            s = stat.get((c, sp))
            if not s:
                continue
            ar = 100 * np.array(s["area"])
            print(f"{c:7} {sp:5} {s['n']:4d}  {np.percentile(ar, 10):5.1f}/{np.median(ar):5.1f}/{np.percentile(ar, 90):5.1f}"
                  f"   {dict(s['res'])}  {dict(sorted(s['sessions'].items()))}")
    if a.live_trace:
        live = defaultdict(list)
        for x in open(a.live_trace, encoding="utf-8"):
            r = json.loads(x)
            for d in r.get("detections") or []:
                b = d["box"]
                live[d["class_name"]].append(100 * (b[2] - b[0]) * (b[3] - b[1]) / (1280 * 720))
        print("live trace box % of a 1280x720 frame (p50):", {c: round(float(np.median(v)), 1) for c, v in sorted(live.items())})


if __name__ == "__main__":
    main()
