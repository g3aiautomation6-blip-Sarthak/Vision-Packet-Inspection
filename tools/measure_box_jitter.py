"""Measure REAL detector bounding-box jitter of packets that lie still (input for the placement stability thresholds).

Runs a registered model (read-only) on every frame of given video intervals in which the packets are known to lie
still with no hand in view, tracks them with the engine's TrackingService and reports, per track and overall, the
deviation of each box from the track's median box: centre shift / box diagonal and relative area change.

  python tools/measure_box_jitter.py --weights workspace/models/model_v009_f9231d/weights.pt --imgsz 640 \
      --video workspace/acceptance_videos/test-1.mp4 --interval 4.6 7.6 --interval 44.3 48.4 --out workspace/reports/box_jitter.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vision_platform.inspection_engine.config import engine_config  # noqa: E402
from vision_platform.inspection_engine.contracts import Det  # noqa: E402
from vision_platform.inspection_engine.tracking import TrackingService, center, diag  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--video", required=True)
    ap.add_argument("--interval", nargs=2, type=float, action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    per_track, shifts, sizes = [], [], []
    for t0, t1 in a.interval:
        trk = TrackingService(engine_config())
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
        n = 0
        while True:
            t = cap.get(cv2.CAP_PROP_POS_FRAMES) / fps
            ok, frame = cap.read()
            if not ok or t > t1:
                break
            r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, iou=0.5, agnostic_nms=True, verbose=False)[0]
            dets = [Det(tuple(map(float, b)), model.names[int(c)], float(s)) for b, c, s in
                    zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
            trk.update(dets, t)
            n += 1
        for tr in trk.tracks.values():
            if len(tr.history) < 0.5 * n:
                continue                                   # short / spurious tracks are not "a still packet"
            boxes = np.array([h[1] for h in tr.history])
            med = np.median(boxes, 0)
            d = max(diag(med), 1.0)
            area = (med[2] - med[0]) * (med[3] - med[1])
            mc = center(med)
            sh = [((center(b)[0] - mc[0]) ** 2 + (center(b)[1] - mc[1]) ** 2) ** 0.5 / d for b in boxes]
            sz = [abs((b[2] - b[0]) * (b[3] - b[1]) - area) / area for b in boxes]
            cls = max(set(h[2] for h in tr.history), key=[h[2] for h in tr.history].count)
            per_track.append({"interval": [t0, t1], "track": tr.track_id, "class": cls, "frames": len(boxes),
                              "box_diag_px": round(d, 1), "shift_frac_p95": round(float(np.percentile(sh, 95)), 4),
                              "shift_frac_max": round(float(np.max(sh)), 4),
                              "size_frac_p95": round(float(np.percentile(sz, 95)), 4),
                              "size_frac_max": round(float(np.max(sz)), 4)})
            shifts += sh
            sizes += sz
    rep = {"video": a.video, "fps": fps, "weights": a.weights, "imgsz": a.imgsz, "intervals": a.interval,
           "tracks": per_track,
           "overall": {"observations": len(shifts),
                       "shift_frac_p50": round(float(np.percentile(shifts, 50)), 4) if shifts else None,
                       "shift_frac_p95": round(float(np.percentile(shifts, 95)), 4) if shifts else None,
                       "shift_frac_max": round(float(np.max(shifts)), 4) if shifts else None,
                       "size_frac_p50": round(float(np.percentile(sizes, 50)), 4) if sizes else None,
                       "size_frac_p95": round(float(np.percentile(sizes, 95)), 4) if sizes else None,
                       "size_frac_max": round(float(np.max(sizes)), 4) if sizes else None}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
