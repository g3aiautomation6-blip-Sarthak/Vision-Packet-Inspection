"""Controlled offline comparison of three identity pipelines on EXACTLY the same detections (tools/cache_detections.py):

    A  YOLO detector only                      (class = detector class)
    B  YOLO + crop classifier                  (class = classifier, reject rule of its config.json -> UNCERTAIN)
    C  YOLO + crop classifier + OpenCV shape   (B, then the shape profile may withdraw a P-class identity:
                                                services/shape_verifier.fuse -> CONFIRMED_x / UNCERTAIN / INVALID_CROP)

Common to all: class-agnostic NMS at --nms-iou (the live engine's default: one physical packet -> one box), then an
EXISTENCE threshold. Matching to the annotated packets is class-agnostic at IoU >= 0.5 (a wrong class is a confusion,
not a false positive plus a miss), same as the Kaggle evaluate.py.

Protocol (enforced): 1. measure everything once (classifier probabilities, shape measurements, timings);
2. choose every setting on VALIDATION only (rules below, written to selection.json with its sha256 BEFORE the test
split is scored); 3. score the test split ONCE with the frozen settings. The output directory must not exist.

    python tools/eval_shape_pipeline.py --package <pkg> --detections <cache.json> --classifier <dir with model.onnx>
        --profile <shape profile id> --out <new dir>
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXIST_GRID = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55)
VETO_GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3)
RULES = {
    "existence": "per pipeline: highest validation macro F1 over EXIST_GRID (ties -> the higher threshold)",
    "shape": "veto_below x require_support on validation: highest macro F1 of C; ties -> fewer wrong identities, then "
             "fewer UNCERTAIN, then the smaller veto",
    "adopt_C": "C is recommended over B only if on validation: wrong identities strictly fewer, OR macro F1 >= +0.01, "
               "AND missed + uncertain + invalid rate <= +0.03",
}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def agnostic_nms(dets, thr):
    out = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        if all(iou(d["box"], o["box"]) < thr for o in out):
            out.append(d)
    return out


def ground_truth(pkg, key, size, classes):
    split, name = key.split("/")
    W, H = size
    rows = []
    for ln in (pkg / "detection" / "labels" / split / (Path(name).stem + ".txt")).read_text().splitlines():
        if ln.strip():
            c, x, y, w, h = map(float, ln.split())
            rows.append((classes[int(c)], [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]))
    return rows


# ==================================================================== stage 1: measure once
def measure_all(pkg, cache, classifier_dir, profile_id, nms_iou, floor):
    import cv2
    from vision_platform.adapters.onnx_classifier import OnnxClassifierPredictor
    from vision_platform.services.shape_verifier import measure
    clf = OnnxClassifierPredictor({"id": "eval"}, Path(classifier_dir) / "model.onnx", {"onnx_threads": 2})
    classes = cache["classes"]
    if clf.names != classes:
        sys.exit(f"classifier classes {clf.names} != detector classes {classes}")
    items, t_cls, t_shape = [], [], []
    for key, it in cache["images"].items():
        img = cv2.imread(str(pkg / "detection" / "images" / key))
        dets = agnostic_nms([d for d in it["detections"] if d["conf"] >= floor], nms_iou)
        for d in dets:
            t0 = time.perf_counter()
            p = clf.classify_crops(img, [d["box"]])[0]
            t_cls.append((time.perf_counter() - t0) * 1000)
            d["probs"] = None if p is None else [round(float(x), 5) for x in p]
            m = measure(img, d["box"])
            t_shape.append(m["ms"])
            d["shape"] = m
        items.append({"key": key, "split": it["split"], "gt": ground_truth(pkg, key, it["size"], classes),
                      "dets": dets})
    pct = lambda v, q: round(float(np.percentile(v, q)), 2) if v else None          # noqa: E731
    lat = {"classifier_ms_per_crop": {"p50": pct(t_cls, 50), "p95": pct(t_cls, 95)},
           "shape_ms_per_crop": {"p50": pct(t_shape, 50), "p95": pct(t_shape, 95)},
           "detector_ms_per_image": cache.get("cpu_ms"), "crops": len(t_cls)}
    return items, clf.pre, lat


# ==================================================================== identities
def classifier_identity(probs, classes, reject):
    if not probs:
        return "UNCERTAIN"
    k = int(np.argmax(probs))
    thr = (reject.get("class_thresholds") or {}).get(classes[k])
    s = sorted(probs)
    if thr is None or probs[k] < thr or s[-1] - s[-2] < float(reject.get("margin", 0.15)):
        return "UNCERTAIN"
    return classes[k]


def identity(d, pipeline, classes, reject, verifier=None, require_support=False):
    if pipeline == "A":
        return d["class_name"], None
    b = classifier_identity(d.get("probs"), classes, reject)
    if pipeline == "B" or b == "UNCERTAIN" or verifier is None or b not in verifier.classes:
        return b, None
    from vision_platform.services.shape_verifier import fuse
    sh = verifier.evaluate(d["shape"], b)
    out, why = fuse("VERIFIED", b, sh, require_support)
    return (b if out.startswith("CONFIRMED") else out), {"shape": sh["status"], "looks_like": sh["looks_like"],
                                                          "outcome": out, "reason": why}


# ==================================================================== scoring (same rules as Kaggle evaluate.py)
def score(items, split, pipeline, classes, exist_thr, reject, verifier=None, require_support=False, keep_rows=False):
    cols = classes + ["UNCERTAIN", "INVALID_CROP", "MISSED"]
    conf = {t: {c: 0 for c in cols} for t in classes + ["BACKGROUND"]}
    dup, fp, rows, near_miss = 0, 0, [], 0
    for it in items:
        if it["split"] != split:
            continue
        dets = [d for d in it["dets"] if d["conf"] >= exist_thr]
        ids = [identity(d, pipeline, classes, reject, verifier, require_support) for d in dets]
        used = set()
        for gc, gb in it["gt"]:
            best, bj = 0.0, None
            for j, d in enumerate(dets):
                v = iou(gb, d["box"])
                if j not in used and v >= max(best, 0.5):
                    best, bj = v, j
            if bj is None:
                conf[gc]["MISSED"] += 1
                near_miss += any(iou(gb, d["box"]) >= 0.3 for d in dets)
                pred, extra = "MISSED", None
            else:
                used.add(bj)
                pred, extra = ids[bj]
                conf[gc][pred] += 1
            if keep_rows:
                rows.append({"image": it["key"], "truth": gc, "pred": pred, "shape": extra,
                             "det_class": dets[bj]["class_name"] if bj is not None else None,
                             "det_conf": dets[bj]["conf"] if bj is not None else None})
        for j, d in enumerate(dets):
            if j in used:
                continue
            p = ids[j][0]
            conf["BACKGROUND"][p if p in conf["BACKGROUND"] else "UNCERTAIN"] += 1
            on = any(iou(gb, d["box"]) > 0.05 for _, gb in it["gt"])
            dup += on
            fp += not on
    per = {}
    for c in classes:
        n = sum(conf[c].values())
        tp = conf[c][c]
        pp = sum(conf[t][c] for t in conf)
        P, R = (tp / pp if pp else 0.0), (tp / n if n else 0.0)
        per[c] = {"n": n, "precision": round(P, 4), "recall": round(R, 4),
                  "f1": round(2 * P * R / (P + R), 4) if P + R else 0.0, "uncertain": conf[c]["UNCERTAIN"],
                  "invalid_crop": conf[c]["INVALID_CROP"], "missed": conf[c]["MISSED"],
                  "wrong": sum(conf[c][o] for o in classes if o != c)}
    n_all = sum(per[c]["n"] for c in classes)
    wrong = sum(per[c]["wrong"] for c in classes)
    r = lambda x: round(x / max(1, n_all), 4)                                           # noqa: E731
    return {"pipeline": pipeline, "existence_threshold": exist_thr, "packets": n_all, "per_class": per,
            "macro_f1": round(float(np.mean([per[c]["f1"] for c in classes if per[c]["n"]])), 4),
            "wrong_identities": wrong, "wrong_identity_rate": r(wrong),
            "uncertain_rate": r(sum(conf[c]["UNCERTAIN"] for c in classes)),
            "invalid_crop_rate": r(sum(conf[c]["INVALID_CROP"] for c in classes)),
            "missed_rate": r(sum(conf[c]["MISSED"] for c in classes)),
            "missed_but_box_on_packet_iou_0.3": near_miss,
            "duplicate_detections_on_packets": dup, "duplicate_rate": r(dup), "false_positives_off_packet": fp,
            "confusion": conf, **({"rows": rows} if keep_rows else {})}


def _key(s):
    return (s["macro_f1"], -s["wrong_identities"], -s["uncertain_rate"])


def main(argv=None):
    from vision_platform.services.shape_verifier import ShapeVerifier, load_profile
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--package", required=True)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--profiles-dir", default=str(ROOT / "workspace" / "verification" / "shape_profiles"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--val-only", action="store_true", help="dry run: stop after the validation selection (test untouched)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists - the test split is scored once per evaluation; use a new directory")
    pkg = Path(a.package)
    cache = json.loads(Path(a.detections).read_text(encoding="utf-8"))
    classes = cache["classes"]
    reject = json.loads((Path(a.classifier) / "config.json").read_text(encoding="utf-8"))["reject"]
    profile = load_profile(Path(a.profiles_dir) / f"{a.profile}.json")
    print("1/3 measuring classifier + shape on every detection (val + test) ...", flush=True)
    items, pre, lat = measure_all(pkg, cache, a.classifier, a.profile, a.nms_iou, min(EXIST_GRID))
    out.mkdir(parents=True)

    print("2/3 choosing settings on VALIDATION ...", flush=True)
    val = {}
    for p in ("A", "B"):
        cand = [score(items, "val", p, classes, t, reject) for t in EXIST_GRID]
        val[p] = max(cand, key=lambda s: (_key(s), s["existence_threshold"]))
        val[p]["grid"] = {s["existence_threshold"]: s["macro_f1"] for s in cand}
    shape_grid = []
    for t in EXIST_GRID:
        for veto in VETO_GRID:
            for req in (False, True):
                v = ShapeVerifier(profile, veto_below=veto, require_support=req)
                s = score(items, "val", "C", classes, t, reject, v, req)
                s.update(veto_below=veto, require_support=req)
                shape_grid.append(s)
    val["C"] = max(shape_grid, key=lambda s: (_key(s), s["existence_threshold"], -s["veto_below"]))
    b, c = val["B"], val["C"]
    lost = lambda s: s["missed_rate"] + s["uncertain_rate"] + s["invalid_crop_rate"]    # noqa: E731
    adopt = (c["wrong_identities"] < b["wrong_identities"] or c["macro_f1"] >= b["macro_f1"] + 0.01) and \
        lost(c) <= lost(b) + 0.03
    selection = {"rules": RULES, "existence": {p: val[p]["existence_threshold"] for p in val},
                 "shape": {"profile": a.profile, "veto_below": c["veto_below"], "require_support": c["require_support"]},
                 "recommended": "C" if adopt else "B", "nms": {"agnostic": True, "iou": a.nms_iou},
                 "classifier_reject": reject, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    sel_txt = json.dumps(selection, indent=1, sort_keys=True)
    (out / "selection.json").write_text(sel_txt, encoding="utf-8")
    sha = hashlib.sha256(sel_txt.encode()).hexdigest()
    print("   frozen", json.dumps(selection["existence"]), selection["shape"], "recommended", selection["recommended"],
          "sha256", sha[:12], flush=True)
    if a.val_only:
        for p, s in val.items():
            print(f"  val {p} exist>={s['existence_threshold']} macroF1 {s['macro_f1']} wrong {s['wrong_identities']} "
                  f"unc {s['uncertain_rate']} inval {s['invalid_crop_rate']} missed {s['missed_rate']} "
                  f"dup {s['duplicate_rate']} per-class F1 {({k: x['f1'] for k, x in s['per_class'].items()})}")
        print("   B grid", val["B"]["grid"], "| latency", json.dumps(lat))
        (out / "validation_dry_run.json").write_text(json.dumps({p: {k: v for k, v in s.items() if k != "rows"}
                                                                 for p, s in val.items()}, indent=1), encoding="utf-8")
        return

    print("3/3 scoring TEST once with the frozen settings ...", flush=True)
    vfin = ShapeVerifier(profile, veto_below=c["veto_below"], require_support=c["require_support"])
    test = {p: score(items, "test", p, classes, selection["existence"][p], reject,
                     vfin if p == "C" else None, c["require_support"], keep_rows=True) for p in ("A", "B", "C")}
    # the Kaggle report's setting for reference (detector only, existence 0.55) - measured on the same cache
    ref = {s: score(items, s, "A", classes, 0.55, reject) for s in ("val", "test")}
    val_rows = score(items, "val", "C", classes, selection["existence"]["C"], reject, vfin, c["require_support"],
                     keep_rows=True)["rows"]
    res = {"package": pkg.name, "detections": cache.get("detector"), "detector_sha256": cache.get("detector_sha256"),
           "classes": classes, "selection_sha256": sha, "selection": selection,
           "validation": {p: {k: v for k, v in s.items() if k != "rows"} for p, s in val.items()},
           "test": {p: {k: v for k, v in s.items() if k != "rows"} for p, s in test.items()},
           "reference_detector_0.55": ref, "latency_cpu_this_pc": lat, "classifier_preprocessing": pre,
           "test_note": "same-session split: validation / test are NOT independent of training sessions - "
                        "no production accuracy can be claimed from these numbers"}
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "test_rows.json").write_text(json.dumps({p: s["rows"] for p, s in test.items()}, indent=0), encoding="utf-8")
    (out / "val_rows_C.json").write_text(json.dumps(val_rows, indent=0), encoding="utf-8")
    for split, d in (("validation", res["validation"]), ("test", res["test"])):
        print(f"== {split}")
        for p, s in d.items():
            print(f"  {p} exist>={s['existence_threshold']} macroF1 {s['macro_f1']} wrong {s['wrong_identities']} "
                  f"unc {s['uncertain_rate']} inval {s['invalid_crop_rate']} missed {s['missed_rate']} "
                  f"(box on packet {s['missed_but_box_on_packet_iou_0.3']}) dup {s['duplicate_rate']} "
                  f"fp {s['false_positives_off_packet']}")
    print("latency", json.dumps(lat))
    print("->", out)


if __name__ == "__main__":
    main()
