"""Export a registered YOLO detector to ONNX Runtime for faster CPU live inspection - only used after a parity check.

  python tools/export_onnx_runtime.py --model model_v019_882cd6 --imgsz 544 960 \
      --video workspace/acceptance_videos/test-1.mp4 --video workspace/acceptance_videos/test-2.mp4

The registered weights.pt is never modified. Writes weights_<h>x<w>.onnx + onnx_runtime.json next to it. The sidecar
records the source checksum and the parity result (PyTorch vs ONNX on real frames: every detection >= 0.5 must be
matched with IoU > 0.9, the same class and |conf diff| <= 0.02). The adapter loads the ONNX file only when the
sidecar says passed and the checksum still matches (inference.prefer_onnx in platform_config.yaml).
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def iou(p, q):
    x1, y1, x2, y2 = max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / max(1e-9, (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="registry id, e.g. model_v019_882cd6")
    ap.add_argument("--imgsz", nargs=2, type=int, required=True, metavar=("H", "W"), help="fixed input (camera aspect)")
    ap.add_argument("--video", action="append", required=True, help="real recordings for the parity check")
    ap.add_argument("--format", choices=["onnx", "openvino"], default="onnx")
    ap.add_argument("--device", default=None, help="openvino: intel:gpu | intel:cpu (default intel:cpu)")
    ap.add_argument("--every", type=int, default=40, help="parity frame step")
    ap.add_argument("--workspace", default=str(ROOT / "workspace"))
    a = ap.parse_args()
    from ultralytics import YOLO
    d = Path(a.workspace) / "models" / a.model
    src = d / "weights.pt"
    rec = json.loads((d / "model.json").read_text(encoding="utf-8"))
    h, w = a.imgsz
    with tempfile.TemporaryDirectory() as td:
        shutil.copy(src, Path(td) / "weights.pt")
        if a.format == "onnx":
            out = d / f"weights_{h}x{w}.onnx"
            f = YOLO(str(Path(td) / "weights.pt")).export(format="onnx", imgsz=(h, w), simplify=True, dynamic=False,
                                                          verbose=False)
            shutil.copy(f, out)
        else:
            out = d / f"weights_{h}x{w}_openvino_model"
            f = YOLO(str(Path(td) / "weights.pt")).export(format="openvino", imgsz=(h, w), half=False, dynamic=False,
                                                          verbose=False)
            shutil.rmtree(out, ignore_errors=True)
            shutil.copytree(f, out)
    device = a.device or ("intel:cpu" if a.format == "openvino" else "cpu")
    pt_imgsz = int((rec.get("preprocessing") or {}).get("imgsz") or max(h, w))
    pt, ox = YOLO(str(src)), YOLO(str(out), task="detect")
    frames = []
    for v in a.video:
        c = cv2.VideoCapture(v)
        for i in range(0, int(c.get(cv2.CAP_PROP_FRAME_COUNT)), a.every):
            c.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = c.read()
            if ok:
                frames.append(fr)

    def run(m, imgsz, dev="cpu"):
        res, lat = [], []
        m.predict(frames[0], imgsz=imgsz, device=dev, verbose=False)
        for fr in frames:
            t = time.perf_counter()
            r = m.predict(fr, imgsz=imgsz, conf=0.25, iou=0.5, agnostic_nms=True, device=dev, verbose=False)[0]
            lat.append((time.perf_counter() - t) * 1000)
            res.append(list(zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())))
        return res, lat
    ra, la = run(pt, pt_imgsz)
    rb, lb = run(ox, (h, w), device)
    total = ok = 0
    worst = 0.0
    for x, y in zip(ra, rb):
        for bx, c, s in x:
            if s < 0.5:
                continue
            total += 1
            best = max(y, key=lambda z: iou(z[0], bx), default=None)
            if best and iou(best[0], bx) > 0.9 and int(best[1]) == int(c) and abs(best[2] - s) <= 0.02:
                ok += 1
                worst = max(worst, abs(best[2] - s))
    passed = total > 0 and ok == total
    side = {"format": a.format, "file": out.name, "device": device, "imgsz": [h, w], "source_sha256": sha256(src),
            **({"onnx_sha256": sha256(out)} if a.format == "onnx" else {}),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "passed": passed,
            "parity": {"frames": len(frames), "videos": a.video, "detections_ge_0_5": total, "matched": ok,
                       "max_conf_diff": round(worst, 4)},
            "latency_ms": {"pytorch_mean": round(float(np.mean(la)), 1), f"{a.format}_mean": round(float(np.mean(lb)), 1)}}
    (d / f"{a.format}_runtime.json").write_text(json.dumps(side, indent=1), encoding="utf-8")
    print(json.dumps(side, indent=1))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
