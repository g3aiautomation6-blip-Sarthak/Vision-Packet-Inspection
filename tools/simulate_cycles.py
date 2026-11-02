"""Cycle-level SIMULATION from held-out still frames (no recorded cycles exist for the product): a simulated box takes
one held-out frame per packet; the per-frame identity (detector alone, or detector + identity classifier) is judged
with the platform's count rules (services.rules.evaluate_counts). Scenarios: complete box (NG = false NG), one packet
missing and one packet duplicated (OK = false OK). Read-only.

    python tools/simulate_cycles.py <model_id> <version> <split> <out.json> [--classifier ID --calibration CAL]

It is NOT a substitute for recorded cycles: no tracking, no temporal evidence, frames of the same sessions.
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def frame_identity(dets, gt, op, iou_thr, iou):
    """The class this frame contributes: the best detection overlapping the packet (>= op), None when it is missed;
    a detection flagged identity_uncertain contributes 'UNCERTAIN'. Extra detections elsewhere are returned too."""
    gb = [gt["x1"], gt["y1"], gt["x2"], gt["y2"]]
    over = [d for d in dets if d["conf"] >= op and iou(d["box"], gb) >= iou_thr]
    extra = [d["class_name"] for d in dets if d["conf"] >= op and iou(d["box"], gb) < iou_thr]
    if not over:
        return None, extra
    d = max(over, key=lambda x: x["conf"])
    return ("UNCERTAIN" if d.get("identity_uncertain") else d["class_name"]), extra


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model"), ap.add_argument("version", type=int), ap.add_argument("split"), ap.add_argument("out")
    ap.add_argument("--classifier"), ap.add_argument("--calibration")
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args(argv)
    import os
    os.chdir(ROOT)
    from vision_platform.core import Platform
    from vision_platform.services.evaluation import iou
    from vision_platform.services.inference import read_image
    from vision_platform.services.rules import PASS, evaluate_counts
    p = Platform()
    L = p.model_cache.get(a.model)
    v = p.datasets.get_version(a.version)
    op, it = float(p.cfg["acceptance"]["conf"]), float(p.cfg["acceptance"]["iou"])
    handle = None
    if a.classifier:
        from vision_platform.services.verification import ProductVerifierHandle
        prop = p.verification.proposal_from_calibration(a.calibration)
        rec = p.specialists.get(a.classifier)
        handle = ProductVerifierHandle(p.cfg, prop, rec, p.specialists.weights_path(rec["id"]))
    trained = p.models.training_image_sha1(a.model) if hasattr(p.models, "training_image_sha1") else set()
    frames = collections.defaultdict(list)                       # true class -> [(identity, extra classes)]
    for x in v["images"]:
        if x["split"] != a.split:
            continue
        m = p.datasets.get_meta(x["id"])
        if m["sha1"] in trained:
            continue
        boxes = (p.datasets.version_annotation(x) or {}).get("boxes") or []
        if len(boxes) != 1:
            continue
        img = read_image(p.datasets.root / "images" / m["file"])
        dets = L.predict(img, conf=min(op, float(p.cfg["inference"]["min_conf"])))
        if handle is not None:
            dets, _, _, _ = handle.apply(p.cfg, img, dets)
        frames[boxes[0]["class_name"]].append(frame_identity(dets, boxes[0], op, it, iou))
    classes = sorted(frames)
    expected = {c: 1 for c in classes}
    rng = random.Random(0)

    def judge(packets):
        counts, unc = collections.Counter(), collections.Counter()
        for c in packets:
            ident, extra = rng.choice(frames[c])
            if ident == "UNCERTAIN":
                unc[c] += 1
            elif ident is not None:
                counts[ident] += 1
            for e in extra:
                counts[e] += 1
        return evaluate_counts(expected, dict(counts), False, None, dict(unc))["result"] == PASS

    res = {"complete_box": {"cycles": a.n, "ok": 0}, "one_missing": {"cycles": 0, "ok": 0},
           "one_duplicated": {"cycles": 0, "ok": 0}, "per_class_missing_false_ok": {}}
    res["complete_box"]["ok"] = sum(judge(classes) for _ in range(a.n))
    for c in classes:
        k = max(1, a.n // len(classes))
        fo = sum(judge([x for x in classes if x != c]) for _ in range(k))
        res["one_missing"]["cycles"] += k
        res["one_missing"]["ok"] += fo
        res["per_class_missing_false_ok"][c] = fo / k
        res["one_duplicated"]["cycles"] += k
        res["one_duplicated"]["ok"] += sum(judge(classes + [c]) for _ in range(k))
    out = {"model": a.model, "classifier": a.classifier, "version": a.version, "split": a.split,
           "frames_per_class": {c: len(f) for c, f in frames.items()},
           "false_NG_rate_complete_box": round(1 - res["complete_box"]["ok"] / a.n, 4),
           "false_OK_rate_one_missing": round(res["one_missing"]["ok"] / max(1, res["one_missing"]["cycles"]), 4),
           "false_OK_rate_one_duplicated": round(res["one_duplicated"]["ok"] / max(1, res["one_duplicated"]["cycles"]), 4),
           "detail": res, "note": "SIMULATION from held-out still frames of the same capture sessions (no tracking, no "
                                  "temporal evidence) - not a recorded-cycle evaluation"}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("frames_per_class", "false_NG_rate_complete_box", "false_OK_rate_one_missing",
                                          "false_OK_rate_one_duplicated")}))
    return out


if __name__ == "__main__":
    main()
