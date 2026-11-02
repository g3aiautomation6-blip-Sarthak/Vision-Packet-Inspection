"""Detector diagnosis on a frozen dataset version, through the SAME predict path as Live Inspection (ModelCache).
Read-only: writes diagnosis.json and contact sheets to <out_dir>.

    python tools/diagnose_detector.py <model_id> <version> <out_dir> [splits=val,test]

Per class: precision / recall / F1 over a confidence sweep, class-agnostic localisation recall (found with any
class), confusion at the operating point, and contact sheets of misses, wrong classes and false detections.
"""
import collections
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv):
    from vision_platform.core import Platform
    from vision_platform.services.evaluation import diagnose_image, iou
    from vision_platform.services.inference import read_image
    mid, ver, out = argv[0], int(argv[1]), Path(argv[2])
    splits = (argv[3] if len(argv) > 3 else "val,test").split(",")
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    p = Platform()
    model, loaded = p.models.get_model(mid), p.model_cache.get(mid)
    classes = list(model["classes"])
    v = p.datasets.get_version(ver)
    OP, IOU = float(p.cfg["acceptance"]["conf"]), float(p.cfg["acceptance"]["iou"])
    items = [(p.datasets.get_meta(it["id"]), p.datasets.version_annotation(it), it["split"])
             for it in v["images"] if it["split"] in splits]
    preds = {m["id"]: loaded.predict(read_image(p.datasets.root / "images" / m["file"]), conf=0.01)
             for m, _, _ in items}

    def score(thr, aware=True, split=None):
        per = {c: [0, 0, 0] for c in classes}                     # gt, tp, fp
        for m, a, sp in items:
            if split and sp != split:
                continue
            ps = sorted([d for d in preds[m["id"]] if d["conf"] >= thr], key=lambda d: -d["conf"])
            used = set()
            for b in a["boxes"]:
                per[b["class_name"]][0] += 1
            for d in ps:
                cand = [(iou(d["box"], [b["x1"], b["y1"], b["x2"], b["y2"]]), j) for j, b in enumerate(a["boxes"])
                        if j not in used and (not aware or b["class_name"] == d["class_name"])]
                best = max(cand, default=(0, None))
                if best[0] >= IOU:
                    used.add(best[1])
                    per[a["boxes"][best[1]]["class_name"]][1] += 1
                else:
                    per[d["class_name"]][2] += 1
        res = {}
        for c, (g, t, f) in per.items():
            P = t / (t + f) if t + f else None
            R = t / g if g else None
            res[c] = {"gt": g, "tp": t, "fp": f, "fn": g - t, "precision": P and round(P, 3), "recall": R and round(R, 3),
                      "f1": round(2 * P * R / (P + R), 3) if P and R else 0.0}
        return res

    sweep = {str(t): score(t) for t in (0.1, 0.25, 0.4, 0.5, 0.6)}
    per_split = {sp: score(OP, split=sp) for sp in splits}
    agnostic = {str(t): {c: x["recall"] for c, x in score(t, aware=False).items()} for t in (0.25, OP)}
    conf = collections.defaultdict(collections.Counter)
    errs = collections.defaultdict(list)
    for m, a, sp in items:
        ps = [d for d in preds[m["id"]] if d["conf"] >= OP]
        for o in diagnose_image(a["boxes"], ps, IOU):
            conf[o["gt"]][o["pred"]] += 1
            if o["outcome"] != "correct":
                errs[o["outcome"]].append((m, o))
    sheets = {}
    for kind, rows in errs.items():
        tiles = []
        for m, o in rows[:64]:
            img = read_image(p.datasets.root / "images" / m["file"])
            box = o["gt_box"] or o["pred_box"]
            x1, y1, x2, y2 = [int(t) for t in box]
            pad = int(0.4 * max(x2 - x1, y2 - y1))
            H, W = img.shape[:2]
            X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
            cr = img[Y1:Y2, X1:X2].copy()
            for bx, col in ((o["gt_box"], (0, 200, 0)), (o["pred_box"], (0, 0, 255))):
                if bx:
                    a1, b1, a2, b2 = [int(t) for t in bx]
                    cv2.rectangle(cr, (a1 - X1, b1 - Y1), (a2 - X1, b2 - Y1), col, 3)
            cr = cv2.resize(cr, (200, 200))
            cv2.rectangle(cr, (0, 0), (200, 16), (0, 0, 0), -1)
            cv2.putText(cr, f"gt {o['gt'][:2]} pr {o['pred'][:2]} {o['conf'] or 0:.2f}", (2, 12), 0, 0.4,
                        (255, 255, 255), 1)
            cv2.putText(cr, (m.get("original_name") or "")[13:27], (2, 196), 0, 0.35, (255, 255, 0), 1)
            tiles.append(cr)
        if tiles:
            while len(tiles) % 8:
                tiles.append(np.zeros_like(tiles[0]))
            f = out / f"{kind}.jpg"
            cv2.imwrite(str(f), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
            sheets[kind] = f.name
    rep = {"model": mid, "md5": model.get("md5"), "version": ver, "splits": splits, "images": len(items),
           "operating_conf": OP, "iou": IOU, "provenance": (v.get("split_manifest") or {}).get("experimental_validation"),
           "per_split_at_operating_point": per_split, "sweep": sweep, "class_agnostic_recall": agnostic,
           "confusion_at_operating_point": {g: dict(r) for g, r in conf.items()},
           "errors": {k: len(v_) for k, v_ in errs.items()}, "sheets": sheets}
    (out / "diagnosis.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


if __name__ == "__main__":
    r = main(sys.argv[1:])
    print(json.dumps({k: r[k] for k in ("images", "provenance", "errors", "class_agnostic_recall",
                                         "confusion_at_operating_point")}, indent=1))
    for sp, x in r["per_split_at_operating_point"].items():
        print(sp, {c: (v["precision"], v["recall"], v["fn"], v["fp"]) for c, v in x.items()})
    for t, x in r["sweep"].items():
        print("conf", t, {c: (v["precision"], v["recall"]) for c, v in x.items()})
