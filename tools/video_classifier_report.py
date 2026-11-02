"""Classifier-only view of production-video packet crops: for every presentation in the manual ground truth, every box
reaching the tracker (conf >= --conf, class-agnostic NMS) in its frames -> the classifier's top class (forced) and its
reject decision (per-class threshold + margin from config.json); plus a review sheet of example crops with the exact
classifier input (letterbox) and all six probabilities. Uses the cached probabilities (tools/cache_video_predictions.py)
and re-reads the video only for the example crops.
  python tools/video_classifier_report.py --gt gt.json --cache test-01.mp4=c1.json ... --videos-dir workspace/acceptance_videos
      --classifier <dir> --out-dir <dir>"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def main(argv=None):
    import cv2
    from eval_shape_pipeline import classifier_identity
    from vision_platform.adapters.onnx_classifier import _resize, crop_box, read_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--examples", type=int, default=2)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    cfgj = json.loads((Path(a.classifier) / "config.json").read_text(encoding="utf-8"))
    pre = read_config(Path(a.classifier) / "model.onnx")
    classes, reject = cfgj["classes"], cfgj["reject"]
    report, tiles = {}, []
    for spec in a.cache:
        vname, cpath = spec.split("=", 1)
        cache = json.loads(Path(cpath).read_text(encoding="utf-8"))
        cap = cv2.VideoCapture(str(Path(a.videos_dir) / vname))
        for cyc in gt["videos"][vname]["cycles"]:
            for pk in cyc["packets"]:
                true = pk["packet"]
                forced, decided, ptrue, ex = Counter(), Counter(), [], []
                for fr in cache["frames"]:
                    if not pk["first_s"] <= fr["t"] <= pk["last_s"]:
                        continue
                    for d in fr["raw"]:
                        if not (d.get("kept_agnostic") and d["conf"] >= a.conf and d.get("probs")):
                            continue
                        pr = d["probs"]
                        forced[classes[int(np.argmax(pr))]] += 1
                        decided[classifier_identity(pr, classes, reject)] += 1
                        ptrue.append(pr[classes.index(true)])
                        if len(ex) < a.examples and len(ex) * 1.0 <= (fr["t"] - pk["first_s"]):
                            ex.append((fr["i"], d))
                key = f"{vname} {true} {pk['first_s']}-{pk['last_s']}s"
                report[key] = {"boxes": sum(forced.values()), "forced_top": dict(forced), "decision": dict(decided),
                               "p_true_p50": round(float(np.median(ptrue)), 3) if ptrue else None}
                for i, d in ex:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ok, img = cap.read()
                    c = crop_box(img, d["box"], pre["crop_pad"])
                    inp = _resize(c, pre["imgsz"], pre)
                    c2 = cv2.resize(c, (int(c.shape[1] * 240 / c.shape[0]), 240))[:, :320]
                    c2 = cv2.copyMakeBorder(c2, 0, 0, 0, 320 - c2.shape[1], cv2.BORDER_CONSTANT)
                    t = np.hstack([c2, cv2.resize(inp, (240, 240))])
                    t = cv2.copyMakeBorder(t, 70, 0, 0, 0, cv2.BORDER_CONSTANT)
                    cv2.putText(t, f"{vname[:7]} t={i / cache['fps']:.1f}s TRUE {true} | det {d['class_name']} "
                                   f"{d['conf']:.2f}", (4, 16), 0, 0.45, (0, 255, 255), 1)
                    cv2.putText(t, " ".join(f"{c[:2]}:{p:.2f}" for c, p in zip(classes, d["probs"])), (4, 38), 0,
                                0.45, (255, 255, 255), 1)
                    cv2.putText(t, f"classifier -> {classifier_identity(d['probs'], classes, reject)}", (4, 60), 0,
                                0.45, (0, 255, 0), 1)
                    tiles.append(t)
        cap.release()
    if tiles:
        rows = [np.hstack(tiles[i:i + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[i:i + 4])))
                for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(out / "classifier_video_crops.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (out / "classifier_video_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for k, v in report.items():
        print(k, v)


if __name__ == "__main__":
    main()
