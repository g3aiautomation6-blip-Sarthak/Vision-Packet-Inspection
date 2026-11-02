"""Frame-level evaluation of video predictions (tools/cache_video_predictions.py) against MANUAL packet ground truth
(first / last visible time per packet, ground_truth.json) for three identity pipelines on identical frames:
  A  detector only (box class)        B  + crop classifier (its reject rule -> UNCERTAIN)
  C  B + OpenCV shape check for the profile's classes (may only withdraw: CONFIRMED / UNCERTAIN / INVALID_CROP)
Stage of the detector output: conf >= --conf, class-agnostic NMS (cached 'kept_agnostic' boxes) - what the live
tracker receives. Per presentation (frames inside [first, last]): frames where the pipeline shows the true class /
another class / UNCERTAIN / nothing, and the raw-output failure type of the true class (A not detected at all,
B only below --conf, C another class wins, D removed by NMS). Frames with NO packet visible: every box there is a
false detection (by class and box position). Read-only.
  python tools/eval_video_frames.py --gt ground_truth.json --cache test-01.mp4=cache01.json test-02.mp4=cache02.json
      --classifier-config <dir>/config.json --profile <shape profile id> --out results.json"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
GUARD_S = 0.5                    # around a presentation: neither 'packet' nor 'empty' (hand entering / leaving)


def gt_at(packets, t):
    for p in packets:
        if p["first_s"] <= t <= p["last_s"]:
            return p
    return None


def near_any(packets, t):
    return any(p["first_s"] - GUARD_S <= t <= p["last_s"] + GUARD_S for p in packets)


def main(argv=None):
    from eval_shape_pipeline import classifier_identity
    from vision_platform.services.shape_verifier import ShapeVerifier, fuse, load_profile
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gt", required=True)
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--classifier-config", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--veto", type=float, default=0.02)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    reject = json.loads(Path(a.classifier_config).read_text(encoding="utf-8"))["reject"]
    prof = load_profile(ROOT / "workspace" / "verification" / "shape_profiles" / f"{a.profile}.json")
    shape = ShapeVerifier(prof, veto_below=a.veto)
    res = {"conf": a.conf, "profile": a.profile, "veto": a.veto, "videos": {}}
    for spec in a.cache:
        vname, cpath = spec.split("=", 1)
        cache = json.loads(Path(cpath).read_text(encoding="utf-8"))
        classes = [cache["loaded"]["classes"][str(i)] for i in range(len(cache["loaded"]["classes"]))]
        W, H = cache["size"]
        packets = [dict(p, cycle=c["cycle"]) for c in gt["videos"][vname]["cycles"] for p in c["packets"]]
        per = {p["packet"] + f"@{p['first_s']}": {"packet": p["packet"], "first_s": p["first_s"],
                                                   "last_s": p["last_s"], "frames": 0,
                                                   **{k: Counter() for k in "ABC"}, "raw_failure": Counter(),
                                                   "best_true_conf": [], "classifier_true_prob": [],
                                                   "multi_box_frames": 0, "clf_examples": []} for p in packets}
        fp = {k: Counter() for k in "ABC"}
        fp_boxes, empty_frames = [], 0
        for fr in cache["frames"]:
            t = fr["t"]
            final = [d for d in fr["raw"] if d.get("kept_agnostic") and d["conf"] >= a.conf]
            ids = {}
            for k in "ABC":
                out = []
                for d in final:
                    if k == "A":
                        out.append(d["class_name"])
                        continue
                    b = classifier_identity(d.get("probs"), classes, reject)
                    if k == "C" and b in shape.classes:
                        sres = shape.evaluate({"status": d["shape"]["status"], "features": d["shape"]["features"],
                                               "reasons": d["shape"]["reasons"]}, b)
                        o, _ = fuse("VERIFIED", b, sres)
                        b = b if o.startswith("CONFIRMED") else ("INVALID_CROP" if o == "INVALID_CROP" else "UNCERTAIN")
                    out.append(b)
                ids[k] = out
            p = gt_at(packets, t)
            if p is not None:
                r = per[p["packet"] + f"@{p['first_s']}"]
                r["frames"] += 1
                true = p["packet"]
                for k in "ABC":
                    o = ids[k]
                    r[k]["correct" if true in o else "wrong" if any(x in classes and x != true for x in o)
                         else "uncertain" if o else "nothing"] += 1
                raw_true = [d["conf"] for d in fr["raw"] if d["class_name"] == true]
                r["best_true_conf"].append(max(raw_true) if raw_true else 0.0)
                if any(d["class_name"] == true for d in final):
                    r["raw_failure"]["OK"] += 1
                elif any(d["class_name"] == true and d["conf"] >= a.conf for d in fr["raw"]):
                    r["raw_failure"]["D_removed_by_nms"] += 1
                elif not fr["raw"]:
                    r["raw_failure"]["A_nothing"] += 1
                elif any(d["class_name"] != true and d["conf"] >= a.conf for d in fr["raw"]):
                    r["raw_failure"]["C_other_class"] += 1
                elif raw_true:
                    r["raw_failure"]["B_low_conf"] += 1
                else:
                    r["raw_failure"]["A_nothing_of_this_class"] += 1
                r["multi_box_frames"] += len(final) >= 2
                pr = [d.get("probs") for d in final if d.get("probs")]
                if pr:
                    best = max(pr, key=lambda q: q[classes.index(true)])
                    r["classifier_true_prob"].append(best[classes.index(true)])
                    if len(r["clf_examples"]) < 3:
                        r["clf_examples"].append({"t": t, "probs": dict(zip(classes, best))})
            elif not near_any(packets, t):
                empty_frames += 1
                for k in "ABC":
                    for x in ids[k]:
                        fp[k][x] += 1
                for d in final:
                    b = d["box"]
                    fp_boxes.append({"t": t, "class": d["class_name"], "conf": d["conf"], "box": b,
                                     "edge": b[0] < 5 or b[1] < 5 or b[2] > W - 5 or b[3] > H - 5,
                                     "area_pct": round(100 * (b[2] - b[0]) * (b[3] - b[1]) / (W * H), 1)})
        out = []
        for r in per.values():
            bc, cp = r.pop("best_true_conf"), r.pop("classifier_true_prob")
            out.append({**{k: (dict(v) if isinstance(v, Counter) else v) for k, v in r.items()},
                        "best_true_raw_conf_p50": round(float(np.median(bc)), 3) if bc else None,
                        "best_true_raw_conf_max": round(float(max(bc)), 3) if bc else None,
                        "classifier_true_prob_p50": round(float(np.median(cp)), 3) if cp else None})
        res["videos"][vname] = {"presentations": out, "no_packet_frames": empty_frames,
                                "false_identities_on_no_packet_frames": {k: dict(v) for k, v in fp.items()},
                                "false_boxes": fp_boxes, "detector_cpu_ms": cache.get("detector_cpu_ms")}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for v, d in res["videos"].items():
        print(f"== {v}  (no-packet frames {d['no_packet_frames']}, false boxes {len(d['false_boxes'])}, "
              f"edge {sum(b['edge'] for b in d['false_boxes'])}: {dict(Counter(b['class'] for b in d['false_boxes']))})")
        for r in d["presentations"]:
            print(f"  {r['packet']} {r['first_s']:5.1f}-{r['last_s']:5.1f}s n={r['frames']:3d} | A {r['A']} | B {r['B']} | "
                  f"C {r['C']} | raw {r['raw_failure']} | true conf p50/max {r['best_true_raw_conf_p50']}/"
                  f"{r['best_true_raw_conf_max']} | clf P(true) p50 {r['classifier_true_prob_p50']} | multi {r['multi_box_frames']}")


if __name__ == "__main__":
    main()
