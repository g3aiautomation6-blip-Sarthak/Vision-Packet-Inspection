"""Diagnose a registered detector (+ optional crop classifier) on real frames - what was loaded, and what happens to
each packet between the raw network output and the live engine's input.

STEP 1  the model exactly as the platform loads it (services.inference.LoadedModel with the platform's inference
        config + the model record's preprocessing): weights path + SHA-256, architecture read from the network,
        class names / indices, image size, thresholds, NMS, device, precision; the classifier's file, SHA-256,
        classes, input size and normalisation.
STEP 2  per frame, DIAGNOSTIC predictions at --diag-conf (default 0.01, observation only - never a setting):
          raw      class-aware NMS (Ultralytics default 0.7), conf >= diag-conf
          filtered + the model's min_conf
          final    + the model's NMS (class-agnostic / IoU as configured) = what the tracker receives
        With --expect CLASS (frames known to show that packet) each frame is classified:
          A not detected at all (no box >= diag-conf) | B detected only below min_conf (expected class the best)
          C detected under another class (a wrong class wins)  | D expected class >= min_conf but removed by NMS
          OK expected class reaches the tracker
STEP 3  every final box: the classifier's six probabilities, top class, the crop and the exact classifier input
        (letterboxed) saved for review.
--zoom S1 S2 ...  additionally re-runs each frame shrunk to these scales on a blurred copy of itself (synthetic
                  'packet further from the camera' - a scale-sensitivity probe, clearly marked synthetic).

    python tools/diagnose_candidate.py --model-id model_v018_ac125b --frames <dir or files> [--expect P1_kw]
        [--classifier <dir with model.onnx>] [--zoom 0.6 0.4] --out <new dir>
Read-only on models and data; writes only --out."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def load(model_id, classifier_dir):
    from vision_platform.config import load_config
    from vision_platform.services.inference import LoadedModel
    from vision_platform.adapters.ultralytics_yolo import checkpoint_info
    cfg = load_config()
    mdir = Path(cfg["workspace"]) / "models" / model_id
    rec = json.loads((mdir / "model.json").read_text(encoding="utf-8"))
    w = mdir / rec["weights"]
    m = LoadedModel(rec, w, cfg["inference"])
    yolo = m.model.model
    info = {"model_id": rec["id"], "version": rec["version"], "name": rec["name"], "status": rec["status"],
            "weights": str(w), "sha256": sha256(w), "md5_registry": rec["md5"],
            "architecture_record": rec.get("architecture"),
            "architecture_network": (checkpoint_info(w) or {}).get("architecture"),
            "classes": dict(enumerate(m.names)), "imgsz": m.cfg["imgsz"], "min_conf": m.cfg["min_conf"],
            "nms_iou": m.cfg["nms_iou"], "agnostic_nms": m.cfg["agnostic_nms"], "device": m.cfg["device"],
            "precision": str(next(yolo.parameters()).dtype), "record_preprocessing": rec.get("preprocessing")}
    clf = None
    if classifier_dir:
        from vision_platform.adapters.onnx_classifier import OnnxClassifierPredictor
        cw = Path(classifier_dir) / "model.onnx"
        clf = OnnxClassifierPredictor({"id": "diag"}, cw, cfg["inference"])
        info["classifier"] = {"weights": str(cw), "sha256": sha256(cw),
                              "external_data_sha256": sha256(cw.with_name("model.onnx.data"))
                              if cw.with_name("model.onnx.data").exists() else None,
                              "classes": dict(enumerate(clf.names)), "input": clf.pre["imgsz"],
                              "crop_pad": clf.pad, **{k: clf.pre[k] for k in ("resize", "pad_value", "channels",
                                                                               "mean", "std", "output")}}
    return m, clf, info


def predict(m, img, conf, agnostic, iou_thr):
    r = m.model.predict(img, imgsz=int(m.cfg["imgsz"]), conf=conf, iou=iou_thr, agnostic_nms=agnostic,
                        device=str(m.cfg["device"]), verbose=False)[0]
    return [{"class_name": m.names[int(c)], "conf": round(float(s), 4), "box": [round(float(v), 1) for v in b]}
            for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]


def stage(m, img, diag_conf):
    raw = predict(m, img, diag_conf, False, 0.7)
    filt = [d for d in raw if d["conf"] >= float(m.cfg["min_conf"])]
    final = predict(m, img, float(m.cfg["min_conf"]), bool(m.cfg["agnostic_nms"]), float(m.cfg["nms_iou"]))
    return raw, filt, final


def outcome(expect, raw, filt, final):
    if not raw:
        return "A"
    if any(d["class_name"] == expect for d in final):
        return "OK"
    if any(d["class_name"] == expect for d in filt):
        return "D"
    best = max(raw, key=lambda d: d["conf"])
    if best["class_name"] != expect and any(d["class_name"] != expect and d["conf"] >= 0.25 for d in raw):
        return "C"
    return "B" if any(d["class_name"] == expect for d in raw) else "C"


def zoom(img, s):
    import cv2
    h, w = img.shape[:2]
    bg = cv2.GaussianBlur(img, (0, 0), 25)
    sm = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    y, x = (h - sm.shape[0]) // 2, (w - sm.shape[1]) // 2
    bg[y:y + sm.shape[0], x:x + sm.shape[1]] = sm
    return bg


def main(argv=None):
    import cv2
    from vision_platform.adapters.onnx_classifier import _resize, crop_box
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--frames", nargs="+", default=[])
    ap.add_argument("--expect")
    ap.add_argument("--trace", help="candidate-test ct_*.jsonl recorded with 'Save frames for diagnosis'")
    ap.add_argument("--scenario", nargs="*", default=[],
                    help="CYCLE_ID=CLASS | CYCLE_ID=EMPTY | CYCLE_ID=HAND | CYCLE_ID=MIXED (with --trace): what was "
                         "in front of the camera during that cycle")
    ap.add_argument("--classifier")
    ap.add_argument("--diag-conf", type=float, default=0.01)
    ap.add_argument("--zoom", nargs="*", type=float, default=[])
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--save-crops", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    m, clf, info = load(a.model_id, a.classifier)
    (out / "loaded_models.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("STEP 1", json.dumps(info, indent=1))
    files, expect_of = [], {}
    for f in a.frames:
        p = Path(f)
        files += sorted(x for x in p.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png")) if p.is_dir() else [p]
    if a.trace:
        scen = dict(s.split("=", 1) for s in a.scenario)
        tr = Path(a.trace)
        fdir = tr.with_name(tr.stem + "_frames")
        for x in open(tr, encoding="utf-8"):
            e = json.loads(x)
            if e.get("event") == "frame" and e.get("image") and str(e.get("cycle_id")) in scen:
                files.append(fdir / e["image"])
                expect_of[e["image"]] = scen[str(e["cycle_id"])]
    files = files[::max(1, len(files) // a.max_frames)][:a.max_frames]
    rows, outcomes, saved = [], Counter(), 0
    (out / "crops").mkdir()
    for f in files:
        img0 = cv2.imread(str(f))
        if img0 is None:
            continue
        expect = expect_of.get(f.name, a.expect)
        for s in [1.0] + list(a.zoom):
            img = img0 if s == 1.0 else zoom(img0, s)
            raw, filt, final = stage(m, img, a.diag_conf)
            rec = {"frame": f.name, "scale": s, "size": [img.shape[1], img.shape[0]], "raw": raw[:15],
                   "n_raw": len(raw), "filtered": filt, "final": final, "expect": expect}
            if expect in ("EMPTY", "HAND"):                  # nothing to detect: every box reaching the tracker is false
                rec["outcome"] = "FALSE_DETECTION" if final else "OK"
            elif expect and expect != "MIXED":
                rec["outcome"] = outcome(expect, raw, filt, final)
                ex = [d["conf"] for d in raw if d["class_name"] == expect]
                rec["expected_best_conf"] = max(ex) if ex else None
            if rec.get("outcome"):
                outcomes[(s, expect, rec["outcome"])] += 1
            if clf is not None:
                for d in final:
                    p = clf.classify_crops(img, [d["box"]])[0]
                    if p is None:
                        d["classifier"] = None
                        continue
                    d["classifier"] = {n: round(float(v), 4) for n, v in zip(clf.names, p)}
                    d["classifier_top"] = clf.names[int(np.argmax(p))]
                    if saved < a.save_crops:
                        c = crop_box(img, d["box"], clf.pad)
                        inp = _resize(c, clf.pre["imgsz"], clf.pre)
                        stem = f"{Path(f.name).stem}_s{s}_{d['class_name']}_{d['conf']:.2f}"
                        cv2.imwrite(str(out / "crops" / f"{stem}_crop.jpg"), c)
                        cv2.imwrite(str(out / "crops" / f"{stem}_classifier_input.jpg"), inp)
                        saved += 1
            rows.append(rec)
    (out / "frames.json").write_text(json.dumps(rows, indent=0), encoding="utf-8")
    summ = {}
    for s in [1.0] + list(a.zoom):
        for e in sorted({str(r["expect"]) for r in rows}):
            rs = [r for r in rows if r["scale"] == s and str(r["expect"]) == e]
            if not rs:
                continue
            fin = Counter(d["class_name"] for r in rs for d in r["final"])
            top = Counter(d.get("classifier_top") for r in rs for d in r["final"] if d.get("classifier_top"))
            ex = [r["expected_best_conf"] for r in rs if r.get("expected_best_conf") is not None]
            summ[f"{s} {e}"] = {"frames": len(rs), "outcomes": {k[2]: v for k, v in outcomes.items()
                                                                if k[0] == s and str(k[1]) == e},
                                "final_boxes_by_class": dict(fin), "classifier_top_on_final_boxes": dict(top),
                                "expected_class_best_raw_conf_p50": round(float(np.median(ex)), 3) if ex else None,
                                "frames_without_any_final_box": sum(1 for r in rs if not r["final"])}
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print("SUMMARY", json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
