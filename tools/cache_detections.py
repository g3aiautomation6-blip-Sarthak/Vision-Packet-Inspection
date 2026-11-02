"""Run a detector ONCE over the val / test images of a Kaggle training package and cache every raw detection
(conf >= --conf, class-aware NMS as Ultralytics does by default), so offline evaluations (tools/eval_shape_pipeline.py)
compare pipelines on exactly the same detections without re-running the network.

    python tools/cache_detections.py --package workspace/exports/kw_standard_v33_kaggle_20261029_160814 \
        --detector workspace/imports/kaggle_outputs_20261030/detector/best.pt --out workspace/reports/<dir>/detections.json

Read-only on the package and the weights; nothing is downloaded (a missing file is an error)."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--package", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=1024)
    a = ap.parse_args(argv)
    pkg, det = Path(a.package), Path(a.detector)
    for p in (pkg / "detection", det):
        if not p.exists():
            sys.exit(f"not found: {p} (nothing is downloaded)")
    from ultralytics import YOLO
    model = YOLO(str(det))
    names = [model.names[i] for i in sorted(model.names)]
    out = {"detector": str(det), "detector_sha256": sha256(det), "classes": names, "conf": a.conf, "imgsz": a.imgsz,
           "package": pkg.name, "images": {}}
    t_all = []
    for split in a.splits:
        for img in sorted((pkg / "detection" / "images" / split).iterdir()):
            t0 = time.perf_counter()
            r = model.predict(str(img), conf=a.conf, imgsz=a.imgsz, verbose=False, device="cpu")[0]
            t_all.append((time.perf_counter() - t0) * 1000)
            out["images"][f"{split}/{img.name}"] = {
                "split": split, "size": [int(r.orig_shape[1]), int(r.orig_shape[0])],
                "detections": [{"class_name": names[int(c)], "conf": round(float(s), 4),
                                "box": [round(float(v), 1) for v in b]}
                               for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]}
            print(f"{len(out['images'])} {split}/{img.name} {len(r.boxes)}", flush=True)
    t_all.sort()
    out["cpu_ms"] = {"p50": round(t_all[len(t_all) // 2], 1), "p95": round(t_all[int(len(t_all) * 0.95)], 1),
                     "n": len(t_all)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=0), encoding="utf-8")
    print("cpu ms", out["cpu_ms"], "->", a.out)


if __name__ == "__main__":
    main()
