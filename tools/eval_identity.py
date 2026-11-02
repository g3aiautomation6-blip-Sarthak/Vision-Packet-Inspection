"""Packet IDENTITY evaluation on fixed image sets - every candidate on the SAME images, same conditions. Read-only.

    python tools/eval_identity.py <detector_id> <out.json> [--classifier ID --calibration CAL] [--sets kw_test,video]

Sets (ground truth = verified annotations):
  kw_test   dataset v32 test split of kW (same-session temporal hold-out - NOT independent)
  kw_val    dataset v32 validation split
  video     the annotated frames of the two workflow recordings video01 / video02 (26 Oct, another capture day and
            method); their 2 kW class names map to kW by packet number (P1_2kw -> P1_kw ...) - the packets were
            compared visually as the same physical types; the mapping is used for EVALUATION only
Per set and pipeline (detector alone / detector + identity classifier as configured / classifier alone on the
true box): per-class precision / recall, confusion (incl. missed), accuracy, macro F1, confidence of correct vs wrong
identities, latency.
"""
import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CLASSES = [f"P{k}_kw" for k in range(1, 7)]


def items(p, name):
    out = []
    if name in ("kw_test", "kw_val"):
        v = p.datasets.get_version(32)
        for it in v["images"]:
            if it["split"] == name.split("_")[1]:
                m = p.datasets.get_meta(it["id"])
                out.append((m, (p.datasets.version_annotation(it) or {}).get("boxes") or []))
    elif name == "video":
        for m in sorted(p.datasets.scope_images(("2kw", "packets")), key=lambda m: m.get("original_name") or ""):
            if "video0" in (m.get("original_name") or ""):
                bs = (p.datasets.get_annotation(m["id"]) or {}).get("boxes") or []
                out.append((m, [{**b, "class_name": b["class_name"].replace("_2kw", "_kw")} for b in bs]))
    return out


def metrics(pairs):
    """pairs: [(truth, predicted|'(missed)'|'UNCERTAIN', conf)]"""
    conf = {t: collections.Counter() for t in CLASSES}
    for t, pr, _ in pairs:
        conf.setdefault(t, collections.Counter())[pr] += 1
    per, f1s = {}, []
    for c in CLASSES:
        tp = conf[c][c]
        n = sum(conf[c].values())
        pred = sum(conf[t][c] for t in conf)
        P = tp / pred if pred else None
        R = tp / n if n else None
        f = 2 * P * R / (P + R) if P and R else 0.0
        if n:
            f1s.append(f)
        per[c] = {"n": n, "precision": P and round(P, 3), "recall": R and round(R, 3), "f1": round(f, 3),
                  "predicted_as_this": pred}
    n = len(pairs)
    good = [cf for t, pr, cf in pairs if pr == t and cf is not None]
    bad = [cf for t, pr, cf in pairs if pr not in (t, "(missed)", "UNCERTAIN") and cf is not None]
    q = lambda xs: {"n": len(xs), "median": round(statistics.median(xs), 3) if xs else None,   # noqa: E731
                    "p10": round(sorted(xs)[len(xs) // 10], 3) if xs else None}
    return {"instances": n, "accuracy": round(sum(1 for t, pr, _ in pairs if pr == t) / n, 4) if n else None,
            "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None, "per_class": per,
            "confusion": {t: dict(c) for t, c in conf.items() if sum(c.values())},
            "uncertain": sum(1 for _, pr, _ in pairs if pr == "UNCERTAIN"),
            "missed": sum(1 for _, pr, _ in pairs if pr == "(missed)"),
            "conf_correct": q(good), "conf_wrong": q(bad),
            "p1_overprediction": {"predicted_P1": per["P1_kw"]["predicted_as_this"], "true_P1": per["P1_kw"]["n"]}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("detector"), ap.add_argument("out")
    ap.add_argument("--classifier"), ap.add_argument("--calibration")
    ap.add_argument("--sets", default="kw_test,video")
    a = ap.parse_args(argv)
    import os
    os.chdir(ROOT)
    from vision_platform.core import Platform
    from vision_platform.services.evaluation import iou
    from vision_platform.services.inference import read_image
    p = Platform()
    L = p.model_cache.get(a.detector)
    op, it = float(p.cfg["acceptance"]["conf"]), float(p.cfg["acceptance"]["iou"])
    h = None
    if a.classifier:
        from vision_platform.services.verification import ProductVerifierHandle
        prop = p.verification.proposal_from_calibration(a.calibration)
        rec = p.specialists.get(a.classifier)
        h = ProductVerifierHandle(p.cfg, prop, rec, p.specialists.weights_path(rec["id"]))
        assert h.available, h.status
    res = {"detector": a.detector, "classifier": a.classifier, "calibration": a.calibration, "sets": {}}
    for s in a.sets.split(","):
        det_pairs, fused_pairs, clf_pairs, lat_det, lat_clf = [], [], [], [], []
        for m, gts in items(p, s):
            img = read_image(p.datasets.root / "images" / m["file"])
            t0 = time.perf_counter()
            ds = L.predict(img, conf=min(op, float(p.cfg["inference"]["min_conf"])))
            lat_det.append((time.perf_counter() - t0) * 1000)
            fin = ds
            if h is not None:
                t1 = time.perf_counter()
                fin, _, _, _ = h.apply(p.cfg, img, ds)
                lat_clf.append((time.perf_counter() - t1) * 1000)
            for g in gts:
                gb = [g["x1"], g["y1"], g["x2"], g["y2"]]
                for dets, out in ((ds, det_pairs), (fin, fused_pairs)):
                    cand = [(iou(d["box"], gb), d) for d in dets if d["conf"] >= op]
                    best = max(cand, default=(0.0, None), key=lambda x: x[0])
                    if best[1] is None or best[0] < it:
                        out.append((g["class_name"], "(missed)", None))
                    else:
                        d = best[1]
                        out.append((g["class_name"], "UNCERTAIN" if d.get("identity_uncertain") else d["class_name"],
                                    float(d["conf"])))
                if h is not None:                                      # the classifier alone on the TRUE packet crop
                    lab, probs = h.classify_box(img, gb)
                    clf_pairs.append((g["class_name"], lab or "(missed)", probs.get(lab) if lab else None))
        r = {"images": len(set(id(x) for x in det_pairs)), "detector": metrics(det_pairs),
             "latency_ms": {"detector_median": round(statistics.median(lat_det), 1) if lat_det else None}}
        if h is not None:
            r["detector_plus_classifier"] = metrics(fused_pairs)
            r["classifier_on_true_box"] = metrics(clf_pairs)
            r["latency_ms"]["classifier_median"] = round(statistics.median(lat_clf), 1) if lat_clf else None
        res["sets"][s] = r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for s, r in res["sets"].items():
        for k in ("detector", "detector_plus_classifier", "classifier_on_true_box"):
            if k in r:
                x = r[k]
                print(f"{s:8s} {k:26s} acc {x['accuracy']} macroF1 {x['macro_f1']} missed {x['missed']} "
                      f"uncertain {x['uncertain']} P1 predicted/true {x['p1_overprediction']}")
                print("          " + " ".join(f"{c[:2]} P{v['precision']}/R{v['recall']}" for c, v in x["per_class"].items()))
                print("          P1-P3 confusion", {t: v for t, v in x["confusion"].items() if t[:2] in ("P1", "P2", "P3")})
    return res


if __name__ == "__main__":
    main()
