"""Compare detector-only and detector + crop classifier on the SAME held-out images, choose on VALIDATION, score the
TEST split once against qualification_criteria.yaml.

    python evaluate.py --package /kaggle/input/<package> --detector outputs/detector/best.pt \
        --classifier outputs/classifier --out outputs/evaluation

Order (nothing is chosen with test data):
  1. validation: detector confidence threshold = best macro identity F1 of detector-only; the classifier's reject
     thresholds come from its own validation run (config.json); pipeline choice = detector + classifier only if its
     validation macro F1 is >= 0.01 better AND its missed + uncertain rate is at most 0.03 higher.
  2. test: both pipelines scored with the fixed settings; qualification checks on the CHOSEN pipeline.
Identity per detection: detector-only = the detector's class; combined = the classifier's class when it passes its
class threshold and the top-1 / top-2 margin, else UNCERTAIN (never forced into a class). Matching is class-agnostic
(IoU >= match_iou), so a wrong class is a confusion, not a false positive plus a miss. Outputs: evaluation.json,
confusion_<split>_<pipeline>.csv, report.md. Full-cycle accuracy needs the station videos: it is measured in the
platform after import (tools/replay_cycles.py) and reported there.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def crop_box(img, box, pad):
    """= the platform's adapters/onnx_classifier.crop_box."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in np.asarray(box, np.float32)]
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1, x2, y2 = int(max(0, x1 - pw)), int(max(0, y1 - ph)), int(min(W, x2 + pw)), int(min(H, y2 + ph))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return img[y1:y2, x1:x2]


def tensor(bgr, size):
    """= the platform's adapters/onnx_classifier.to_tensor (letterbox 114, RGB, ImageNet normalisation)."""
    import cv2
    rgb = bgr[:, :, ::-1]
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    out = np.full((size, size, 3), 114, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(np.ascontiguousarray(rgb), (nw, nh),
                                             interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return (((out.astype(np.float32) / 255.0) - MEAN) / STD).transpose(2, 0, 1)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def load_gt(pkg, split, names):
    import cv2
    out = []
    for f in sorted((pkg / "detection" / "images" / split).glob("*")):
        lab = pkg / "detection" / "labels" / split / f"{f.stem}.txt"
        h, w = cv2.imread(str(f)).shape[:2]
        boxes = []
        for ln in (lab.read_text().split("\n") if lab.exists() else []):
            if ln.strip():
                k, cx, cy, bw, bh = ln.split()
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                boxes.append((names[int(k)], [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
        out.append({"file": f, "id": f.stem, "gt": boxes})
    return out


def run_models(items, det, cls, cfg, imgsz):
    """Raw detections (conf >= 0.05) + classifier probabilities per detection, with timings."""
    import cv2
    t_det, t_cls = [], []
    for it in items:
        img = cv2.imread(str(it["file"]))
        t0 = time.perf_counter()
        r = det.predict(img, imgsz=imgsz, conf=0.05, verbose=False)[0]
        t_det.append((time.perf_counter() - t0) * 1000)
        dets = []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            d = {"box": [float(x) for x in b], "conf": float(c), "det_class": det.names[int(k)], "probs": None}
            if cls is not None:
                # probs: the platform's crop (box + pad); probs_tight: the box only - diagnostic of how much the
                # identity depends on what surrounds the object (bag, hand, background)
                for key, pad in (("probs", cfg["pad"]), ("probs_tight", 0.0)):
                    cr = crop_box(img, b, pad)
                    if cr is None:
                        d[key] = None
                        continue
                    t1 = time.perf_counter()
                    lg = cls.run(None, {cls.get_inputs()[0].name: tensor(cr, cfg["imgsz"])[None]})[0][0]
                    if key == "probs":
                        t_cls.append((time.perf_counter() - t1) * 1000)
                    e = np.exp(lg - lg.max())
                    d[key] = (e / e.sum()).tolist()
            dets.append(d)
        it["dets"] = dets
    return {"detector_ms": t_det, "classifier_ms_per_crop": t_cls}


def identity(d, pipeline, classes, reject):
    if pipeline == "detector":
        return d["det_class"]
    probs = d.get("probs_tight") if pipeline == "combined_tight" else d["probs"]
    if probs is None:
        return "UNCERTAIN"
    p = np.asarray(probs)
    k = int(np.argmax(p))
    s = np.sort(p)
    thr = (reject.get("class_thresholds") or {}).get(classes[k])
    if thr is None or p[k] < thr or s[-1] - s[-2] < float(reject.get("margin", 0.15)):
        return "UNCERTAIN"
    return classes[k]


def score(items, pipeline, classes, conf_thr, reject, match_iou):
    cols = classes + ["UNCERTAIN", "MISSED"]
    conf = {t: {c: 0 for c in cols} for t in classes + ["BACKGROUND"]}
    dist = {"correct": [], "wrong": [], "uncertain": []}
    bg_images, bg_fp, dup, per_unit = 0, 0, 0, {}
    for it in items:
        dets = sorted([d for d in it["dets"] if d["conf"] >= conf_thr], key=lambda d: -d["conf"])
        used = set()
        if not it["gt"]:
            bg_images += 1
        for gc, gb in it["gt"]:
            best, bj = 0.0, None
            for j, d in enumerate(dets):
                if j not in used and iou(gb, d["box"]) >= max(best, match_iou):
                    best, bj = iou(gb, d["box"]), j
            if bj is None:
                conf[gc]["MISSED"] += 1
                pred = "MISSED"
            else:
                used.add(bj)
                pred = identity(dets[bj], pipeline, classes, reject)
                conf[gc][pred] += 1
                c = dets[bj]["conf"] if pipeline == "detector" else \
                    max(dets[bj].get("probs_tight" if pipeline == "combined_tight" else "probs") or [0])
                dist["correct" if pred == gc else "uncertain" if pred == "UNCERTAIN" else "wrong"].append(round(c, 3))
            u = it.get("unit", "?")
            per_unit.setdefault(u, [0, 0])
            per_unit[u][0] += pred == gc
            per_unit[u][1] += 1
        for j, d in enumerate(dets):
            if j not in used:
                pred = identity(d, pipeline, classes, reject)
                conf["BACKGROUND"][pred if pred in conf["BACKGROUND"] else "UNCERTAIN"] += 1
                bg_fp += not it["gt"]
                # an extra detection ON an annotated packet (e.g. one box per loose part): the live cycle would count
                # the packet twice -> duplicate NG
                dup += any(iou(gb, d["box"]) > 0.05 or (gb[0] <= (d["box"][0] + d["box"][2]) / 2 <= gb[2] and
                                                         gb[1] <= (d["box"][1] + d["box"][3]) / 2 <= gb[3])
                           for _, gb in it["gt"])
    per = {}
    for c in classes:
        n = sum(conf[c].values())
        tp = conf[c][c]
        pp = sum(conf[t][c] for t in conf)
        P, R = (tp / pp if pp else 0.0), (tp / n if n else 0.0)
        per[c] = {"n": n, "precision": round(P, 4), "recall": round(R, 4),
                  "f1": round(2 * P * R / (P + R), 4) if P + R else 0.0, "false_positives": pp - tp,
                  "false_negatives": n - tp, "uncertain": conf[c]["UNCERTAIN"], "missed": conf[c]["MISSED"]}
    n_all = sum(per[c]["n"] for c in classes)
    wrong = sum(conf[t][c] for t in classes for c in classes if c != t)
    f1s = [per[c]["f1"] for c in classes if per[c]["n"]]
    rate = lambda t, p: round(conf[t][p] / max(1, sum(conf[t].values())), 4)
    return {"pipeline": pipeline, "packets": n_all, "per_class": per,
            "macro_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
            "wrong_identity_rate": round(wrong / max(1, n_all), 4),
            "uncertain_rate": round(sum(conf[c]["UNCERTAIN"] for c in classes) / max(1, n_all), 4),
            "missed_rate": round(sum(conf[c]["MISSED"] for c in classes) / max(1, n_all), 4),
            "confusion": conf, "confusion_rate": rate,
            "false_positive_detections": sum(conf["BACKGROUND"].values()),
            "duplicate_detections_on_packets": dup, "duplicate_detection_rate": round(dup / max(1, n_all), 4),
            "background_images": bg_images, "background_false_positives": bg_fp,
            "confidence_distribution": {k: {"n": len(v), "median": float(np.median(v)) if v else None,
                                            "p10": float(np.percentile(v, 10)) if v else None} for k, v in dist.items()},
            "per_capture_unit": {u: {"packets": t, "correct": c, "accuracy": round(c / t, 4)}
                                 for u, (c, t) in sorted(per_unit.items())}}


def pct(v, q):
    return round(float(np.percentile(v, q)), 1) if v else None


def qualify(res, crit, classes, pkg, latency):
    checks = []

    def add(name, ok, value, need):
        checks.append({"check": name, "status": "PASS" if ok is True else "FAIL" if ok is False else "NOT EVALUABLE",
                       "value": value, "required": need})
    indep = not pkg.get("experimental")
    add("independent test sessions", indep if crit.get("independent_test_required") else True,
        "independent" if indep else pkg.get("experimental"), "test from sessions not used in training")
    pc = crit["per_class"]
    for c in classes:
        x = res["per_class"][c]
        if x["n"] < pc["min_test_packets"]:
            add(f"{c} evaluable", None, x["n"], f">= {pc['min_test_packets']} test packets")
            continue
        add(f"{c} precision", x["precision"] >= pc["min_precision"], x["precision"], pc["min_precision"])
        add(f"{c} recall", x["recall"] >= pc["min_recall"], x["recall"], pc["min_recall"])
    for r in crit.get("max_confusion_rate") or []:
        if r["actual"] in classes and r["predicted"] in classes:
            v = res["confusion_rate"](r["actual"], r["predicted"])
            add(f"{r['true']} -> {r['predicted']}", v <= r["max"], v, f"<= {r['max']}")
    add("wrong identity rate", res["wrong_identity_rate"] <= crit["max_wrong_identity_rate"],
        res["wrong_identity_rate"], crit["max_wrong_identity_rate"])
    add("uncertain rate", res["uncertain_rate"] <= crit["max_uncertain_rate"], res["uncertain_rate"],
        crit["max_uncertain_rate"])
    add("missed rate", res["missed_rate"] <= crit["max_missed_rate"], res["missed_rate"], crit["max_missed_rate"])
    if "max_duplicate_detection_rate" in crit:
        add("duplicate detections on one packet", res["duplicate_detection_rate"] <= crit["max_duplicate_detection_rate"],
            res["duplicate_detection_rate"], crit["max_duplicate_detection_rate"])
    bg = crit["background"]
    if res["background_images"] < bg["min_images"]:
        add("background false positives", None, f"{res['background_images']} background images",
            f">= {bg['min_images']} background-only test images")
    else:
        v = 100 * res["background_false_positives"] / res["background_images"]
        add("background false positives / 100 images", v <= bg["max_false_positives_per_100_images"], round(v, 2),
            bg["max_false_positives_per_100_images"])
    if latency.get("gpu_p95_ms") is not None:
        add("p95 latency GPU (ms)", latency["gpu_p95_ms"] <= crit["latency"]["max_p95_ms_gpu"], latency["gpu_p95_ms"],
            crit["latency"]["max_p95_ms_gpu"])
    add("full-cycle accuracy", None, "measured in the platform (tools/replay_cycles.py)",
        f"false OK {crit['cycle']['max_false_ok']}, false NG <= {crit['cycle']['max_false_ng_rate']}")
    add("no regression of production classes", None, "platform Model Check against the production model",
        crit["must_not_regress"])
    failed = [c for c in checks if c["status"] == "FAIL"]
    open_ = [c for c in checks if c["status"] == "NOT EVALUABLE"]
    status = ("FAILED" if failed else "INDEPENDENT TEST PASSED - platform checks pending" if not open_ or all(
        c["check"] in ("full-cycle accuracy", "no regression of production classes") for c in open_)
              else "NOT QUALIFIED - checks not evaluable")
    return {"status": status, "checks": checks, "failed": [c["check"] for c in failed],
            "not_evaluable": [c["check"] for c in open_],
            "production_qualification": "NOT GRANTED here - only the platform's qualification + approval can deploy"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--classifier")
    ap.add_argument("--out", default="outputs/evaluation")
    ap.add_argument("--criteria")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--allow-changed-criteria", action="store_true")
    a = ap.parse_args(argv)
    from ultralytics import YOLO
    pkg_dir, out = Path(a.package), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pkg = json.loads((pkg_dir / "platform_package.json").read_text())
    classes = pkg["classes"]
    crit_f = Path(a.criteria) if a.criteria else pkg_dir / "qualification_criteria.yaml"
    crit_sha = hashlib.sha256(crit_f.read_bytes()).hexdigest()
    changed = pkg.get("qualification_criteria_sha256") not in (None, crit_sha)
    if changed and not a.allow_changed_criteria:
        raise SystemExit("qualification_criteria.yaml differs from the one frozen in the package - refused")
    crit = yaml.safe_load(crit_f.read_text())
    cfg_all = yaml.safe_load((pkg_dir / "recommended_config.yaml").read_text())
    imgsz = a.imgsz or cfg_all["detector"]["imgsz"]
    det = YOLO(a.detector)
    assert [det.names[i] for i in sorted(det.names)] == classes, "detector class order differs from the package"
    family = cfg_all["detector"].get("required_family")
    from train_detector import architecture
    arch = architecture(det)
    if family and family not in arch:
        raise SystemExit(f"detector {a.detector} is '{arch}', not {family} - refused")
    cls, ccfg, reject = None, None, {}
    if a.classifier:
        import onnxruntime as ort
        ccfg = json.loads((Path(a.classifier) / "config.json").read_text())
        assert ccfg["classes"] == classes, "classifier class order differs from the package"
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        cls = ort.InferenceSession(str(Path(a.classifier) / "model.onnx"), providers=prov)
        reject = ccfg.get("reject") or {}
    units = {}
    mf = pkg_dir / "manifests" / "images.csv"
    if mf.exists():
        units = {r["image_id"]: r["capture_unit"] for r in csv.DictReader(mf.open(encoding="utf-8"))}
    data = {}
    timing = {}
    for split in ("val", "test"):
        data[split] = load_gt(pkg_dir, split, classes)
        for it in data[split]:
            it["unit"] = units.get(it["id"], "?")
        timing[split] = run_models(data[split], det, cls, ccfg, imgsz)
    # combined_tight = diagnostic only (object box without margin), never selectable
    pipelines = ["detector"] + (["combined", "combined_tight"] if cls is not None else [])
    # ---- 1. validation: detector confidence + pipeline choice
    grid = [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)]
    vals = {t: score(data["val"], "detector", classes, t, reject, crit["match_iou"]) for t in grid}
    conf_thr = max(grid, key=lambda t: (vals[t]["macro_f1"], -vals[t]["missed_rate"]))
    val = {p: score(data["val"], p, classes, conf_thr, reject, crit["match_iou"]) for p in pipelines}
    chosen = "detector"
    if "combined" in val:
        d, c = val["detector"], val["combined"]
        if c["macro_f1"] >= d["macro_f1"] + 0.01 and \
                (c["missed_rate"] + c["uncertain_rate"]) <= (d["missed_rate"] + d["uncertain_rate"]) + 0.03:
            chosen = "combined"
    # ---- 2. test, once, fixed settings
    test = {p: score(data["test"], p, classes, conf_thr, reject, crit["match_iou"]) for p in pipelines} \
        if data["test"] else {}
    import torch
    lat = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "detector_p50_ms": pct(timing["test"]["detector_ms"] or timing["val"]["detector_ms"], 50),
           "detector_p95_ms": pct(timing["test"]["detector_ms"] or timing["val"]["detector_ms"], 95),
           "classifier_p95_ms_per_crop": pct(timing["test"]["classifier_ms_per_crop"]
                                             or timing["val"]["classifier_ms_per_crop"], 95)}
    if torch.cuda.is_available():
        lat["gpu_p95_ms"] = round((lat["detector_p95_ms"] or 0) + ((lat["classifier_p95_ms_per_crop"] or 0)
                                                                   if chosen == "combined" else 0), 1)
    import cv2
    cpu = []                                            # CPU latency of the detector (station-like), 20 images
    det_cpu = YOLO(a.detector)
    for it in (data["test"] or data["val"])[:20]:
        img = cv2.imread(str(it["file"]))
        t0 = time.perf_counter()
        det_cpu.predict(img, imgsz=imgsz, conf=conf_thr, device="cpu", verbose=False)
        cpu.append((time.perf_counter() - t0) * 1000)
    lat["detector_cpu_p50_ms"], lat["detector_cpu_p95_ms"] = pct(cpu[2:], 50), pct(cpu[2:], 95)
    qual = qualify(test[chosen], crit, classes, pkg, lat) if test else {"status": "NOT QUALIFIED - no test split"}
    strip = lambda r: {k: v for k, v in r.items() if k != "confusion_rate"}
    rep = {"package": pkg["package_id"], "dataset_version": pkg["dataset_version"], "classes": classes,
           "detector_architecture": arch,
           "criteria_sha256": crit_sha, "criteria_changed_after_packaging": changed,
           "validation_choices": {"detector_conf": conf_thr, "pipeline": chosen,
                                  "classifier_reject": reject, "rule": "combined only if validation macro F1 >= "
                                  "+0.01 and missed+uncertain <= +0.03"},
           "validation": {p: strip(r) for p, r in val.items()}, "test": {p: strip(r) for p, r in test.items()},
           "test_note": pkg.get("experimental") or "independent capture sessions", "latency": lat,
           "qualification": qual,
           "status": {"training_completed": True, "validation": "see validation (selection only - no pass mark)",
                      "independent_testing": qual["status"],
                      "production_qualification": "pending - platform Model Check, cycle replay and approval"}}
    (out / "evaluation.json").write_text(json.dumps(rep, indent=1))
    for split, rs in (("val", val), ("test", test)):
        for p, r in rs.items():
            with open(out / f"confusion_{split}_{p}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                cols = classes + ["UNCERTAIN", "MISSED"]
                w.writerow(["true \\ predicted"] + cols)
                for t, row in r["confusion"].items():
                    w.writerow([t] + [row[c] for c in cols])
    pairs = [(x["actual"], x["predicted"]) for x in crit.get("max_confusion_rate") or []
             if x["actual"] in classes and x["predicted"] in classes]
    lines = [f"# Evaluation {pkg['package_id']}", "", f"Chosen on validation: **{chosen}** (detector conf "
             f"{conf_thr}). Test: {rep['test_note']}.", "", f"**Independent testing: {qual['status']}**", "",
             "| split | pipeline | macro F1 | wrong id | uncertain | missed | " +
             " | ".join(f"{x[0]}â†’{x[1]}" for x in pairs) + " | bg FP |",
             "|---|---|---|---|---|---|" + "---|" * len(pairs) + "---|"]
    for split, rs in (("val", val), ("test", test)):
        for p, r in rs.items():
            lines.append(f"| {split} | {p} | {r['macro_f1']} | {r['wrong_identity_rate']} | {r['uncertain_rate']} | "
                         f"{r['missed_rate']} | " + " | ".join(str(r["confusion_rate"](*x)) for x in pairs) +
                         f" | {r['background_false_positives']}/{r['background_images']} |")
    lines += ["", "| check | status | value | required |", "|---|---|---|---|"]
    lines += [f"| {c['check']} | {c['status']} | {c['value']} | {c['required']} |" for c in qual.get("checks", [])]
    lines += ["", f"Latency: {json.dumps(lat)}"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rep


if __name__ == "__main__":
    main()
