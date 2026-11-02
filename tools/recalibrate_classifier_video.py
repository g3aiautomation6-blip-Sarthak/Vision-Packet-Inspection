"""Recalibrate a crop classifier's reject thresholds on PRODUCTION-domain crops (no retraining): calibration crops
= detector boxes matching (IoU >= 0.5) the reviewed packet boxes of the calibration video's frames; thresholds by the
platform rule (services.verification.class_thresholds: lowest confidence with >= --precision correct predictions;
a class that never reaches it gets no threshold -> always UNCERTAIN). Evaluation on the OTHER video's reviewed boxes
with the original and the recalibrated rule. Writes a NEW classifier folder (weights copied, config.json with the new
reject rule + provenance); the original folder is never changed.
  python tools/recalibrate_classifier_video.py --classifier <dir> --import-log import_log.json
     --cache test-01.mp4=c1.json test-02.mp4=c2.json --calibrate test-01.mp4 --evaluate test-02.mp4 --out <new dir>"""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def samples(log, video, cache, classes):
    by_i = {f["i"]: f for f in cache["frames"]}
    out, unmatched = [], 0
    for s in log["videos"][video]["saved"]:
        if s["label"] != "packet":
            continue
        i = int(s["file"].split("_f")[1][:6])
        best, bi = None, 0.0
        for d in by_i[i]["raw"]:
            if d.get("probs") and d.get("kept_agnostic"):
                from diagnose_candidate import iou
                v = iou(d["box"], s["box"])
                if v >= max(bi, 0.5):
                    best, bi = d, v
        if best is None:
            unmatched += 1
            continue
        out.append({"truth": s["class"], "probs": dict(zip(classes, best["probs"])), "t": s["t"]})
    return out, unmatched


def decide(probs, classes, reject):
    from eval_shape_pipeline import classifier_identity
    return classifier_identity([probs[c] for c in classes], classes, reject)


def main(argv=None):
    from vision_platform.services.verification import class_thresholds
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--import-log", required=True)
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--calibrate", required=True)
    ap.add_argument("--evaluate", required=True)
    ap.add_argument("--precision", type=float, default=0.95)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists - a recalibration is written to a new folder")
    log = json.loads(Path(a.import_log).read_text(encoding="utf-8"))
    caches = {k: json.loads(Path(v).read_text(encoding="utf-8")) for k, v in (x.split("=", 1) for x in a.cache)}
    cfg = json.loads((Path(a.classifier) / "config.json").read_text(encoding="utf-8"))
    classes = cfg["classes"]
    cal, cal_un = samples(log, a.calibrate, caches[a.calibrate], classes)
    ev, ev_un = samples(log, a.evaluate, caches[a.evaluate], classes)
    th = class_thresholds(cal, classes, a.precision)
    new_reject = {"class_thresholds": th["thresholds"], "margin": cfg["reject"].get("margin", 0.15),
                  "fixed_on": f"production video {a.calibrate} (reviewed boxes)", "detail": th["detail"],
                  "previous": cfg["reject"]}
    res = {"calibration_video": a.calibrate, "calibration_crops": len(cal), "calibration_unmatched": cal_un,
           "evaluation_video": a.evaluate, "evaluation_crops": len(ev), "evaluation_unmatched": ev_un,
           "thresholds_old": cfg["reject"]["class_thresholds"], "thresholds_new": th["thresholds"],
           "detail": th["detail"]}
    for name, rej in (("original", cfg["reject"]), ("recalibrated", new_reject)):
        conf = {c: Counter() for c in classes}
        for s in ev:
            conf[s["truth"]][decide(s["probs"], classes, rej)] += 1
        res[f"evaluation_{name}"] = {c: dict(v) for c, v in conf.items() if v}
        n = len(ev)
        res[f"summary_{name}"] = {
            "correct": sum(v[c] for c, v in conf.items()), "uncertain": sum(v["UNCERTAIN"] for v in conf.values()),
            "wrong": n - sum(v[c] for c, v in conf.items()) - sum(v["UNCERTAIN"] for v in conf.values()), "n": n}
    out.mkdir(parents=True)
    for f in Path(a.classifier).iterdir():
        if f.name.startswith("model.onnx"):
            shutil.copy2(f, out / f.name)
    (out / "config.json").write_text(json.dumps({**cfg, "reject": new_reject}, indent=1), encoding="utf-8")
    (out / "recalibration.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "detail"}, indent=1))


if __name__ == "__main__":
    main()
