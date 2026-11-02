"""Run a REGISTERED detector (loaded exactly as the platform loads it) over a video once and cache, per processed
frame (every --stride-th, media time kept): raw detections down to --diag-conf (class-aware NMS 0.7 = Ultralytics'
default, i.e. before the platform's filtering and class-agnostic NMS), and for every box >= --crop-conf after
class-agnostic NMS the crop classifier's probabilities and the OpenCV shape measurements. Optionally saves a review
JPEG per processed frame. Everything later (A/B/C, failure types, tracking emulation) works on this cache, so all
pipelines see identical frames and predictions. Read-only on the video and the models.

    python tools/cache_video_predictions.py --model-id model_v018_ac125b --video V.mp4 \
        --classifier workspace/imports/kaggle_outputs_20261030/classifier --out cache.json [--frames-dir dir]"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def main(argv=None):
    import cv2
    from diagnose_candidate import iou, load, predict, sha256
    from vision_platform.services.shape_verifier import measure
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--classifier")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-dir")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--diag-conf", type=float, default=0.01)
    ap.add_argument("--crop-conf", type=float, default=0.05)
    a = ap.parse_args(argv)
    m, clf, info = load(a.model_id, a.classifier)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = {"video": str(a.video), "video_sha256": sha256(a.video), "fps": fps, "stride": a.stride,
           "diag_conf": a.diag_conf, "crop_conf": a.crop_conf, "loaded": info, "frames": []}
    if a.frames_dir:
        Path(a.frames_dir).mkdir(parents=True, exist_ok=True)
    i, t0, ms = 0, time.time(), []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % a.stride == 0:
            ta = time.perf_counter()
            raw = predict(m, img, a.diag_conf, False, 0.7)
            ms.append((time.perf_counter() - ta) * 1000)
            cand = []
            for d in sorted([d for d in raw if d["conf"] >= a.crop_conf], key=lambda d: -d["conf"]):
                if all(iou(d["box"], o["box"]) < float(m.cfg["nms_iou"]) for o in cand):
                    cand.append(d)
            for d in cand:
                d["kept_agnostic"] = True
                if clf is not None:
                    p = clf.classify_crops(img, [d["box"]])[0]
                    d["probs"] = None if p is None else [round(float(x), 5) for x in p]
                sm = measure(img, d["box"])
                d["shape"] = {"status": sm["status"], "features": sm["features"], "reasons": sm["reasons"]}
            rec = {"i": i, "t": round(i / fps, 3), "raw": raw, "ms": round(ms[-1], 1)}
            if a.frames_dir:
                small = cv2.resize(img, (960, int(img.shape[0] * 960 / img.shape[1])), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(Path(a.frames_dir) / f"f{i:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            out["frames"].append(rec)
            if len(out["frames"]) % 50 == 0:
                print(f"{len(out['frames'])} frames, t={i / fps:.1f}s, {time.time() - t0:.0f}s elapsed", flush=True)
        i += 1
    out["size"] = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    out["n_video_frames"] = i
    ms.sort()
    out["detector_cpu_ms"] = {"p50": ms[len(ms) // 2], "p95": ms[int(len(ms) * 0.95)]}
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    print("done", len(out["frames"]), "frames ->", a.out, out["detector_cpu_ms"])


if __name__ == "__main__":
    main()
