"""Prepare production-video frames for annotation (nothing is written to the dataset):
  * frame selection on the cached frames (tools/cache_video_predictions.py): every --packet-step s inside each packet's
    manual ground-truth window (+-0.5 s), every --bg-step s elsewhere (background candidates);
  * a box PROPOSAL per packet frame, measured on that frame: the strongest detector box of any class (the class comes
    from the manual ground truth, never from the model), excluding boxes on --exclude regions (known fixed false
    positives) and full-height edge strips; for packets lying in the empty carton (--segment CLASS) a bright,
    unsaturated object segmentation inside the carton floor;
  * full-resolution frames (name: <video>_f<frame>_t<seconds>s.jpg - frame index and time preserved) + review sheets.
A person (or the reviewing assistant) accepts / rejects each proposal on the sheets; only accepted ones are imported.
  python tools/prepare_video_frames.py --gt gt.json --video workspace/acceptance_videos/test-01.mp4 --cache c.json --out dir
      [--segment P6_kw] [--exclude 293,13,399,171]"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def segment_bright(img):
    """Bright, near-neutral object (bare metal / clear bag) on the brown carton floor -> box or None."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # strict: the carton floor itself is nearly colourless, only the metal / bag highlights are this bright and grey
    # (thresholds chosen on mask review sheets of the placed bracket, 2026-10-30)
    m = ((hsv[..., 1] < 25) & (hsv[..., 2] > 190)).astype(np.uint8)
    roi = np.zeros_like(m)
    roi[int(0.08 * H):int(0.92 * H), int(0.25 * W):int(0.72 * W)] = 1        # carton floor, away from the walls
    m = cv2.morphologyEx(m * roi, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))     # join the thin outline first
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))              # then drop isolated specks
    k, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if k < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 0.002 * H * W:
        return None
    x, y, w, h = st[i, :4]
    p = 0.03 * max(w, h)
    return [float(max(0, x - p)), float(max(0, y - p)), float(min(W, x + w + p)), float(min(H, y + h + p))]


def segment_difference(img, ref):
    """Object placed in a static scene: the changed region against an earlier frame of the same, empty scene (camera
    fixed) -> box or None."""
    H, W = img.shape[:2]
    d = cv2.absdiff(cv2.GaussianBlur(img, (5, 5), 0), cv2.GaussianBlur(ref, (5, 5), 0)).max(axis=2)
    m = (d > 30).astype(np.uint8)
    roi = np.zeros_like(m)
    roi[int(0.05 * H):int(0.95 * H), int(0.2 * W):int(0.75 * W)] = 1
    m = cv2.morphologyEx(m * roi, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if k < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 0.002 * H * W:
        return None
    x, y, w, h = st[i, :4]
    return [float(x), float(y), float(x + w), float(y + h)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--packet-step", type=float, default=0.5)
    ap.add_argument("--bg-step", type=float, default=2.0)
    ap.add_argument("--segment", nargs="*", default=[])
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--min-conf", type=float, default=0.10)
    ap.add_argument("--empty-ref-s", type=float, help="time of an empty-scene frame: --segment classes then use the "
                                                         "difference against it instead of brightness")
    a = ap.parse_args(argv)
    vname = Path(a.video).name
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))["videos"][vname]
    cache = json.loads(Path(a.cache).read_text(encoding="utf-8"))
    fps, stride = cache["fps"], cache["stride"]
    by_i = {f["i"]: f for f in cache["frames"]}
    excl = [[float(v) for v in e.split(",")] for e in a.exclude]
    packets = [p for c in gt["cycles"] for p in c["packets"]]
    end = max(c["end_s"] for c in gt["cycles"])
    snap = lambda t: int(round(t * fps / stride)) * stride                     # noqa: E731 - nearest cached frame
    picks = {}
    for p in packets:
        for t in np.arange(p["first_s"] - 0.5, p["last_s"] + 0.5 + 1e-6, a.packet_step):
            if t >= 0:
                picks[snap(t)] = ("packet", p["packet"])
    for t in np.arange(0, end + 1e-6, a.bg_step):
        i = snap(t)
        if i not in picks and not any(p["first_s"] - 0.6 <= i / fps <= p["last_s"] + 0.6 for p in packets):
            picks[i] = ("background", None)
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    ref = None
    if a.empty_ref_s is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(a.empty_ref_s * fps)))
        ref = cap.read()[1]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    rows, i, want = [], 0, sorted(k for k in picks if k in by_i)
    k = 0
    while k < len(want):
        ok, img = cap.read()
        if not ok:
            break
        if i == want[k]:
            role, cls = picks[i]
            t = i / fps
            name = f"{Path(a.video).stem}_f{i:06d}_t{t:06.2f}s.jpg"
            cv2.imwrite(str(out / "frames" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            box, src = None, None
            if role == "packet" and cls in a.segment and ref is not None:
                box, src = segment_difference(img, ref), f"difference to the empty scene at {a.empty_ref_s} s"
            elif role == "packet" and cls in a.segment:
                box, src = segment_bright(img), "segmentation (bright object on carton floor)"
            elif role == "packet":
                H, W = img.shape[:2]
                cand = [d for d in by_i[i]["raw"] if d["conf"] >= a.min_conf
                        and not any(iou(d["box"], e) > 0.3 for e in excl)
                        and not ((d["box"][3] - d["box"][1]) > 0.9 * H and (d["box"][0] < 5 or d["box"][2] > W - 5))]
                if cand:
                    d = max(cand, key=lambda d: d["conf"])
                    box, src = list(d["box"]), f"detector box ({d['class_name']} {d['conf']:.2f}; class from GT)"
            rows.append({"file": name, "video": vname, "frame": i, "t": round(t, 3), "role": role, "class": cls,
                         "box": box, "box_source": src})
            k += 1
        i += 1
    (out / "proposals.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    tiles = []
    for r in rows:
        img = cv2.imread(str(out / "frames" / r["file"]))
        s = 400 / img.shape[1]
        sm = cv2.resize(img, (400, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        if r["box"]:
            b = [int(v * s) for v in r["box"]]
            cv2.rectangle(sm, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
        lab = f"#{len(tiles)} {r['t']:.1f}s " + (r["class"] or "BG") + ("" if r["box"] or r["role"] != "packet" else " NO BOX")
        cv2.rectangle(sm, (0, 0), (230, 18), (0, 0, 0), -1)
        cv2.putText(sm, lab, (3, 13), 0, 0.42, (0, 255, 255), 1)
        tiles.append(sm)
    for s0 in range(0, len(tiles), 30):
        part = tiles[s0:s0 + 30]
        grid = [np.hstack(part[j:j + 6] + [np.zeros_like(part[0])] * (6 - len(part[j:j + 6])))
                for j in range(0, len(part), 6)]
        cv2.imwrite(str(out / f"review_{s0 // 30:02d}.jpg"), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(vname, len(rows), "frames:", sum(r["role"] == "packet" for r in rows), "packet,",
          sum(r["role"] == "background" for r in rows), "background,",
          sum(1 for r in rows if r["role"] == "packet" and not r["box"]), "packet frames without a proposal")


if __name__ == "__main__":
    main()
