"""Timestamped contact sheet of a video (frame order and media time preserved): every --every-s seconds, or the given
--times. Read-only on the video.
    python tools/video_contact_sheet.py VIDEO OUT.jpg [--every-s 1.5] [--times 12.3 12.6 ...] [--cols 6] [--width 320]"""
import argparse

import cv2
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--every-s", type=float, default=1.5)
    ap.add_argument("--times", nargs="*", type=float)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--width", type=int, default=320)
    a = ap.parse_args(argv)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = sorted({int(round(t * fps)) for t in a.times}) if a.times else \
        [int(round(t * fps)) for t in np.arange(a.start, min(a.end, n / fps), a.every_s)]
    tiles, i, k = [], 0, 0
    while k < len(want):
        ok, f = cap.read()
        if not ok:
            break
        if i == want[k]:
            t = cv2.resize(f, (a.width, int(f.shape[0] * a.width / f.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.rectangle(t, (0, 0), (150, 20), (0, 0, 0), -1)
            cv2.putText(t, f"{i / fps:6.2f}s #{i}", (3, 15), 0, 0.45, (0, 255, 255), 1)
            tiles.append(t)
            k += 1
        i += 1
    rows = [np.hstack(tiles[j:j + a.cols] + [np.zeros_like(tiles[0])] * (a.cols - len(tiles[j:j + a.cols])))
            for j in range(0, len(tiles), a.cols)]
    cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(len(tiles), "frames ->", a.out)


if __name__ == "__main__":
    main()
