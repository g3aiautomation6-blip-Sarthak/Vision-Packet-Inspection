"""Draw cached video predictions (tools/cache_video_predictions.py) on their saved review frames: boxes reaching the
tracker (conf >= --conf, class-agnostic NMS) in red with class / confidence and the classifier's top class, weaker
raw boxes (>= --raw-conf) in orange. Contact sheet at the given media times.
  python tools/draw_video_predictions.py --cache c.json --frames-dir dir --times 12 21 45 --out sheet.jpg"""
import argparse
import json

import cv2
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--times", nargs="+", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--raw-conf", type=float, default=0.1)
    ap.add_argument("--cols", type=int, default=3)
    a = ap.parse_args(argv)
    c = json.load(open(a.cache, encoding="utf-8"))
    classes = [c["loaded"]["classes"][str(i)] for i in range(len(c["loaded"]["classes"]))]
    tiles = []
    for t in a.times:
        fr = min(c["frames"], key=lambda f: abs(f["t"] - t))
        img = cv2.imread(f"{a.frames_dir}/f{fr['i']:05d}.jpg")
        s = img.shape[1] / c["size"][0]
        for d in sorted(fr["raw"], key=lambda d: d["conf"]):
            if d["conf"] < a.raw_conf:
                continue
            strong = d.get("kept_agnostic") and d["conf"] >= a.conf
            col = (0, 0, 255) if strong else (0, 165, 255)
            b = [int(v * s) for v in d["box"]]
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 2 if strong else 1)
            lab = f"{d['class_name'][:2]} {d['conf']:.2f}"
            if strong and d.get("probs"):
                k = int(np.argmax(d["probs"]))
                lab += f" | clf {classes[k][:2]} {d['probs'][k]:.2f}"
            cv2.putText(img, lab, (b[0] + 2, max(12, b[1] + 14) if strong else b[3] - 4), 0, 0.45, col, 1)
        cv2.rectangle(img, (0, 0), (110, 22), (0, 0, 0), -1)
        cv2.putText(img, f"{fr['t']:.1f}s", (4, 16), 0, 0.55, (0, 255, 255), 1)
        tiles.append(img)
    rows = [np.hstack(tiles[i:i + a.cols] + [np.zeros_like(tiles[0])] * (a.cols - len(tiles[i:i + a.cols])))
            for i in range(0, len(tiles), a.cols)]
    cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
