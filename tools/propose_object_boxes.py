"""PROPOSED internal-object boxes for an annotation-convention review. Read-only: nothing is saved - the proposals
are drawn next to the current boxes (before / after sheets) so a person can approve a convention first.

    python tools/propose_object_boxes.py <pid> <vid> <out_dir> --dark P1_kw,P2_kw,P3_kw [--sample 16]

Method (only where it is measurable): DARK objects inside transparent plastic (black connectors) - pixels darker
than the plastic, hand and background (max channel < DARK_V and low saturation) inside the current box widened by
25 %, closed morphologically; the proposal is the union of the dark components near the largest one. Light or
wrapped objects (metal parts, white brackets, bubble-wrapped items) get NO automatic proposal - they must be drawn by
a person. Every proposal is a review aid, never an annotation: loose LIGHT parts (e.g. a silver pin) are not found by
this method and are flagged for the reviewer.
Outputs: proposals.json (per image: current box, proposed box, IoU, flags), auto_proposals_<class>.jpg, summary.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DARK_V = 70            # max(R, G, B) below this = black plastic part (hands, cardboard, foam are brighter)
MAX_SAT = 110          # dark AND not strongly coloured (excludes the shadowed skin of the hand)
WIDEN = 0.25
MIN_PART = 0.002       # a component must cover >= 0.2 % of the search window
NEAR = 0.15            # components within 15 % of the window size of the main part belong to the object


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def propose_dark(img, box):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    X1, Y1 = int(max(0, x1 - WIDEN * bw)), int(max(0, y1 - WIDEN * bh))
    X2, Y2 = int(min(W, x2 + WIDEN * bw)), int(min(H, y2 + WIDEN * bh))
    win = img[Y1:Y2, X1:X2]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    m = ((win.max(axis=2) < DARK_V) & (hsv[..., 1] < MAX_SAT)).astype(np.uint8)
    k = max(3, int(0.02 * max(win.shape[:2])) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= MIN_PART * win.shape[0] * win.shape[1]]
    if not comps:
        return None, ["no dark object found"]
    main = max(comps, key=lambda i: st[i, cv2.CC_STAT_AREA])
    mx, my, mw, mh = st[main, :4]
    gap = NEAR * max(win.shape[:2])
    keep = [i for i in comps if not (st[i, 0] > mx + mw + gap or st[i, 0] + st[i, 2] < mx - gap or
                                     st[i, 1] > my + mh + gap or st[i, 1] + st[i, 3] < my - gap)]
    xs = [st[i, 0] for i in keep] + [st[i, 0] + st[i, 2] for i in keep]
    ys = [st[i, 1] for i in keep] + [st[i, 1] + st[i, 3] for i in keep]
    pb = [float(X1 + min(xs)), float(Y1 + min(ys)), float(X1 + max(xs)), float(Y1 + max(ys))]
    flags = []
    if pb[0] <= X1 + 1 or pb[1] <= Y1 + 1 or pb[2] >= X2 - 1 or pb[3] >= Y2 - 1:
        flags.append("dark region reaches the search window edge (shadow / hand / box?)")
    if len(keep) > 1:
        flags.append(f"{len(keep)} separate dark parts joined")
    return pb, flags


def tile(img, cur, prop, label, size=300):
    xs = [cur[0], cur[2]] + ([prop[0], prop[2]] if prop else [])
    ys = [cur[1], cur[3]] + ([prop[1], prop[3]] if prop else [])
    H, W = img.shape[:2]
    pw, ph = 0.3 * (max(xs) - min(xs)), 0.3 * (max(ys) - min(ys))
    X1, Y1, X2, Y2 = int(max(0, min(xs) - pw)), int(max(0, min(ys) - ph)), int(min(W, max(xs) + pw)), int(min(H, max(ys) + ph))
    c = img[Y1:Y2, X1:X2].copy()
    t = max(2, int(max(c.shape[:2]) / size * 2))
    cv2.rectangle(c, (int(cur[0] - X1), int(cur[1] - Y1)), (int(cur[2] - X1), int(cur[3] - Y1)), (0, 255, 0), t)
    if prop:
        cv2.rectangle(c, (int(prop[0] - X1), int(prop[1] - Y1)), (int(prop[2] - X1), int(prop[3] - Y1)), (255, 0, 255), t)
    s = size / max(c.shape[:2])
    c = cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 40, np.uint8)
    out[(size - c.shape[0]) // 2:(size - c.shape[0]) // 2 + c.shape[0], (size - c.shape[1]) // 2:(size - c.shape[1]) // 2 + c.shape[1]] = c
    cv2.rectangle(out, (0, 0), (size, 14), (0, 0, 0), -1)
    cv2.putText(out, label[:52], (2, 11), 0, 0.36, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def main(argv=None, p=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pid"), ap.add_argument("vid"), ap.add_argument("out")
    ap.add_argument("--dark", default="")
    ap.add_argument("--sample", type=int, default=16)
    a = ap.parse_args(argv)
    import os
    os.chdir(ROOT)
    if p is None:
        from vision_platform.core import Platform
        p = Platform()
    ds = p.datasets
    dark = set(x for x in a.dark.split(",") if x)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, by = [], {}
    for m in ds.scope_images((a.pid, a.vid), owned_only=True):
        ann = ds.get_annotation(m["id"]) or {}
        for b in ann.get("boxes") or []:
            by.setdefault(b["class_name"], []).append((m, b))
    summary = {}
    random.seed(0)
    for c, items in sorted(by.items()):
        res = []
        for m, b in items:
            cur = [b["x1"], b["y1"], b["x2"], b["y2"]]
            prop, flags = (None, ["no automatic proposal for this class - draw by hand"])
            if c in dark:
                img = cv2.imread(str(ds.root / "images" / m["file"]))
                prop, flags = propose_dark(img, cur)
            r = {"image_id": m["id"], "original_name": m.get("original_name"), "class_name": c, "current": cur,
                 "proposed": prop, "iou_current_vs_proposed": round(iou(cur, prop), 3) if prop else None,
                 "area_ratio": round((prop[2] - prop[0]) * (prop[3] - prop[1]) /
                                     ((cur[2] - cur[0]) * (cur[3] - cur[1])), 3) if prop else None, "flags": flags}
            res.append(r)
        rows += res
        ious = [r["iou_current_vs_proposed"] for r in res if r["iou_current_vs_proposed"] is not None]
        ar = [r["area_ratio"] for r in res if r["area_ratio"] is not None]
        summary[c] = {"images": len(res), "proposed": len(ious),
                      "median_iou_current_vs_proposed": float(np.median(ious)) if ious else None,
                      "share_iou_ge_0_7": round(float(np.mean([x >= 0.7 for x in ious])), 3) if ious else None,
                      "median_area_ratio_proposed_over_current": float(np.median(ar)) if ar else None,
                      "flagged": sum(1 for r in res if r["flags"] and r["proposed"])}
        pick = random.sample(res, min(a.sample, len(res)))
        tiles = []
        for r in pick:
            img = cv2.imread(str(ds.root / "images" / ds.get_meta(r["image_id"])["file"]))
            lab = f"{c} IoU {r['iou_current_vs_proposed']}" if r["proposed"] else f"{c} manual"
            tiles.append(tile(img, r["current"], r["proposed"], f"{lab} {r['original_name'] or ''}"))
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 40))
        cv2.imwrite(str(out / f"auto_proposals_{c}.jpg"),
                    np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "proposals.json").write_text(json.dumps({"summary": summary, "items": rows,
                                                    "legend": "green = current annotation, magenta = proposal (NOT saved)"},
                                                   indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
