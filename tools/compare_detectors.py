"""Side-by-side detector comparison - e.g. the YOLOv8n, YOLO11n and YOLO11s models trained for one product - on the
SAME held-out images and videos with the SAME inference settings. Read-only for the platform: writes comparison.json + COMPARISON.md to <out>.

    python tools/compare_detectors.py --product kw --variant standard
        [--models <model_id> <model_id> ...]   default: per architecture, the best registered model of this product
        [--version N] [--splits test]          default: the product's newest frozen dataset version, test split
        [--imgsz 640 1024] [--conf 0.25] [--iou 0.5] [--match-iou 0.5]
        [--videos a.mp4 ...] [--no-product-videos] [--stride N] [--cycle-set <set_id>]
        [--pairs P4_kw:P3_kw,P3_kw:P2_kw] [--limit N] [--out DIR]

* Models are measured ONE AT A TIME (loaded, run on every image size, released) - never two in memory together.
* Images any compared model was trained on (its training_images.json) are excluded for ALL models.
* Image metrics use the platform's own matching (services/evaluation.match_image / diagnose_image): per-class
  precision / recall / F1, class-agnostic confusion matrix, missed and false detections. False detections are split
  into background, localisation / duplicate box, and boxes INSIDE an annotated packet (a loose component counted as an
  extra packet). Packet counts per image give duplicate / missing packets.
* Videos run through the live engine (cycle state, tracking, temporal confirmation, duplicate / missing detection,
  PASS / FAIL / UNCERTAIN) detector-only, so both models are judged by the same pipeline.
* This report is evidence, not a decision: approval still goes through Model Check / qualification.
"""
import argparse
import gc
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

INSIDE = 0.7                     # a false box with >= 70 % of its area inside an annotated packet = part of that packet
NEAR_IOU = 0.1                   # a false box overlapping a packet at least this much = localisation / duplicate box


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:                                       # pragma: no cover
        return None


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def score(items, preds, classes, match_iou, pairs):
    """Image-level metrics of one model at one setting. items: [(image_id, gt_boxes)], preds: {image_id: [pred]}."""
    from vision_platform.services.evaluation import BACKGROUND, diagnose_image, iou, match_image
    per = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for c in classes}
    labels = list(classes) + [BACKGROUND]
    cm = {g: {p: 0 for p in labels} for g in labels}
    fp_kind = Counter()
    dup_packets = missing_packets = exact_images = 0
    worst = []
    for iid, gt in items:
        ps = preds[iid]
        for c, r in match_image(gt, ps, match_iou).items():
            x = per.setdefault(c, {"gt": 0, "tp": 0, "fp": 0, "fn": 0})
            x["tp"] += r["tp"]
            x["fp"] += r["fp"]
            x["fn"] += r["fn"]
            x["gt"] += r["tp"] + r["fn"]
        gboxes = [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in gt]
        for o in diagnose_image(gt, ps, match_iou):
            cm.setdefault(o["gt"], {p: 0 for p in labels}).setdefault(o["pred"], 0)
            cm[o["gt"]][o["pred"]] += 1
            if o["outcome"] == "false_positive":
                pb = o["pred_box"]
                inside = max([_inter(pb, g) / max(_area(pb), 1e-9) for g in gboxes] or [0])
                near = max([iou(pb, g) for g in gboxes] or [0])
                fp_kind["inside_packet" if inside >= INSIDE else "localisation_or_duplicate" if near >= NEAR_IOU
                        else "background"] += 1
        gc_, pc_ = Counter(b["class_name"] for b in gt), Counter(p["class_name"] for p in ps)
        extra = sum(max(0, pc_[c] - gc_[c]) for c in set(pc_) | set(gc_))
        miss = sum(max(0, gc_[c] - pc_[c]) for c in set(pc_) | set(gc_))
        dup_packets += extra
        missing_packets += miss
        exact_images += not extra and not miss
        if extra or miss:
            worst.append({"image": iid, "extra": extra, "missing": miss, "truth": dict(gc_), "predicted": dict(pc_)})
    for c, x in per.items():
        x["precision"] = round(x["tp"] / (x["tp"] + x["fp"]), 4) if x["tp"] + x["fp"] else None
        x["recall"] = round(x["tp"] / x["gt"], 4) if x["gt"] else None
        pr, rc = x["precision"], x["recall"]
        x["f1"] = round(2 * pr * rc / (pr + rc), 4) if pr and rc else (0.0 if pr is not None and rc is not None else None)
    focus = {f"{a}->{b}": {"count": cm.get(a, {}).get(b, 0), "of_gt": sum(cm.get(a, {}).values()),
                            "rate": round(cm.get(a, {}).get(b, 0) / max(1, sum(cm.get(a, {}).values())), 4)}
             for a, b in pairs}
    valid = [x for c, x in per.items() if c in classes and x["gt"]]
    macro = {k: round(statistics.mean([x[k] or 0.0 for x in valid]), 4) if valid else None
             for k in ("precision", "recall", "f1")}
    return {"per_class": per, "macro": macro, "confusion": cm, "focus_confusions": focus,
            "missed": sum(cm[g][BACKGROUND] for g in classes if g in cm),
            "false_detections": sum(fp_kind.values()), "false_detection_kinds": dict(fp_kind),
            "wrong_class": sum(cm[g][p] for g in classes for p in classes if g != p and g in cm),
            "duplicate_packets": dup_packets, "missing_packets": missing_packets,
            "images": len(items), "images_exact_count": exact_images,
            "count_errors": sorted(worst, key=lambda w: -(w["extra"] + w["missing"]))[:15]}


def run_images(p, loaded, items, files, imgsz, conf, iou_):
    """Predictions + per-image latency at one setting (the predictor's own settings are replaced, same for all)."""
    from vision_platform.services.inference import read_image
    loaded.cfg = {**loaded.cfg, "imgsz": int(imgsz), "min_conf": float(conf), "nms_iou": float(iou_)}
    imgs = {iid: read_image(files[iid]) for iid, _ in items}
    if items:
        loaded.predict(imgs[items[0][0]])                   # warm-up at this size (not timed)
    preds, ms, peak = {}, [], rss_mb()
    for iid, _ in items:
        t = time.perf_counter()
        preds[iid] = loaded.predict(imgs[iid])
        ms.append((time.perf_counter() - t) * 1000)
        r = rss_mb()
        peak = max(peak, r) if r is not None and peak is not None else peak
    lat = {"mean_ms": round(statistics.mean(ms), 1) if ms else None,
           "p50_ms": round(statistics.median(ms), 1) if ms else None,
           "p95_ms": round(sorted(ms)[max(0, int(round(0.95 * len(ms))) - 1)], 1) if ms else None}
    lat["fps"] = round(1000 / lat["mean_ms"], 2) if lat["mean_ms"] else None
    return preds, lat, peak


def run_videos(p, model, loaded, rev, videos, stride):
    """Each video = one inspection cycle through the live engine (detector-only), as tools/replay_cycles.py."""
    from vision_platform.services.live_engine import build_pipeline, recipe_verdict
    expected = p.catalog.expected_counts(rev)
    labels = {x["class_name"]: x["slot"] for x in rev["packets"]}
    rules = dict(rev["rules"])
    pipe, blockers, mode = build_pipeline(p.cfg, model, p.models.weights_path(model["id"]), loaded, expected, rules,
                                          None, require_start=False, aliases=p.catalog.specialist_aliases(),
                                          placement=p.catalog.placement_rules(rev, p.cfg))
    out, cur = [], {}

    def on_result(rec):
        v = recipe_verdict(pipe, expected, rules, labels, p.cfg["live"], blockers)
        det = {c: int(n) for c, n in (v.get("detected") or {}).items()}
        truth = cur.get("truth") or {}
        row = {"video": cur["name"], "result": v.get("result") or rec.get("result"), "reason_codes": v["reason_codes"],
               "detected": det, "truth": truth or None, "ai_frames": cur["ai"],
               "mean_ai_ms": round(1000 * cur["ai_s"] / max(1, cur["ai"]), 1)}
        if truth:
            row["duplicate_packets"] = sum(max(0, det.get(c, 0) - int(q)) for c, q in truth.items())
            row["missing_packets"] = sum(max(0, int(q) - det.get(c, 0)) for c, q in truth.items())
            want = "PASS" if all(int(truth.get(c, 0)) == q for c, q in expected.items()) else "FAIL"
            row["expected_result"] = want
            row["correct"] = row["result"] == want
        out.append(row)
    pipe.result_listeners.append(on_result)
    t_media = 0.0
    for k, (path, name, truth) in enumerate(videos):
        if k:
            pipe.next_cycle(t_media)
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cur.update(name=name, truth=truth, ai=0, ai_s=0.0)
        t0, i = t_media + 0.5, 0
        while True:
            okf, frame = cap.read()
            if not okf:
                break
            if i % stride == 0:
                ta = time.perf_counter()
                pipe.process(frame, t0 + i / fps)
                cur["ai_s"] += time.perf_counter() - ta
                cur["ai"] += 1
            i += 1
        cap.release()
        t_media = t0 + i / fps
        pipe.finish_inspection(t=t_media)
    res = Counter(r["result"] for r in out)
    return {"mode": mode, "blockers": blockers, "cycles": out, "results": dict(res),
            "correct": sum(1 for r in out if r.get("correct")), "with_truth": sum(1 for r in out if r.get("truth")),
            "duplicate_packets": sum(r.get("duplicate_packets", 0) for r in out),
            "missing_packets": sum(r.get("missing_packets", 0) for r in out)}


def expected_classes(p, pid, vid):
    """(classes in order, source): the newest frozen dataset version of this variant, else its recipe packet order."""
    vs = [v for v in p.datasets.list_versions() if v.get("classes") and
          ((p.datasets.version_scope(v) or {}).get("product_id"), (p.datasets.version_scope(v) or {}).get("variant_id"))
          == (pid, vid)]
    if vs:
        best = max(vs, key=lambda v: int(v["version"]))
        return list(best["classes"]), f"dataset version {best['version']}"
    rev = p.catalog.active_revision(pid, vid) or p.catalog.latest_revision(pid, vid)
    return ([x["class_name"] for x in rev["packets"]], f"recipe r{rev['revision']}") if rev else ([], "no recipe")


def default_models(p, pid, vid):
    """Per trainable architecture (Training -> Start from: YOLOv8n, YOLO11n, YOLO11s ...) the best registered model
    that can inspect this variant: the deployed one, else approved, else the newest. Rejected models never."""
    from vision_platform.architectures import pretty, start_weights
    rev = p.catalog.active_revision(pid, vid) or p.catalog.latest_revision(pid, vid)
    req = p.catalog.required_classes(rev) if rev else []
    dep = p.inspection.deployed_for(pid, vid)[0]
    out = []
    for sw in start_weights(p.cfg):
        arch = sw["architecture"]
        ms = [m for m in p.models.list_models() if m.get("task_type", "detection") == "detection"
              and m["status"] != "rejected" and p.architectures.of(m) == arch
              and not p.models.compatibility(m, req, "detection") and not p.inspection.model_provenance(m, pid, vid)]
        ms.sort(key=lambda m: (not (dep and dep["id"] == m["id"]), m["status"] != "approved", -m["version"]))
        m = ms[0] if ms else None
        out.append({"option": arch, "label": pretty(arch), "model_id": m and m["id"],
                    "why": m and ("deployed" if dep and dep["id"] == m["id"] else m["status"]),
                    "message": None if m else f"no registered {pretty(arch)} model for this product - train one "
                                              f"(Training -> Start from: {pretty(arch)})"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--product", required=True), ap.add_argument("--variant", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--version", type=int), ap.add_argument("--splits", default="test")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 1024])   # 1024 = the Kaggle training size
    ap.add_argument("--conf", type=float), ap.add_argument("--iou", type=float)
    ap.add_argument("--match-iou", type=float)
    ap.add_argument("--videos", nargs="*", default=[]), ap.add_argument("--no-product-videos", action="store_true")
    ap.add_argument("--stride", type=int, default=0), ap.add_argument("--cycle-set")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--limit", type=int, default=0), ap.add_argument("--out")
    a = ap.parse_args(argv)
    import os
    os.chdir(ROOT)
    try:
        sys.stdout.reconfigure(errors="replace")             # a cp1252 Windows console cannot print every label
    except Exception:
        pass
    from vision_platform.adapters import adapter_for
    from vision_platform.core import Platform
    p = Platform()
    pid, vid = a.product, a.variant
    inf = p.cfg["inference"]
    conf = a.conf if a.conf is not None else float(inf["min_conf"])
    iou_ = a.iou if a.iou is not None else float(inf["nms_iou"])
    match_iou = a.match_iou if a.match_iou is not None else float(p.cfg["acceptance"]["iou"])
    classes, class_source = expected_classes(p, pid, vid)
    pairs = [tuple(x.split(":", 1)) for x in a.pairs.split(",") if ":" in x] or \
        [(classes[i], classes[i - 1]) for i in (3, 2) if len(classes) > i]          # P4->P3, P3->P2 by slot order
    chosen = [{"option": None, "label": None, "model_id": m, "why": "given"} for m in a.models] if a.models \
        else default_models(p, pid, vid)
    models = [c for c in chosen if c["model_id"]]
    skipped = [{"option": c["option"], "label": c["label"], "reason": c.get("message")} for c in chosen
               if not c["model_id"]]
    for s in skipped:
        print(f"not compared: {s['label']} - {s['reason']}", flush=True)
    if not models:
        print(json.dumps({"error": "no model to compare", "options": chosen}, indent=1))
        return 2
    records = {c["model_id"]: p.models.get_model(c["model_id"]) for c in models}
    for mid, m in records.items():
        miss = [c for c in classes if c not in m["classes"]]
        if miss:
            raise SystemExit(f"{mid} cannot detect {miss} - not comparable on {pid}/{vid}")
    # ---- the SAME held-out images for every model
    vs = [v for v in p.datasets.list_versions()
          if (p.datasets.version_scope(v) or {}).get("product_id") == pid
          and (p.datasets.version_scope(v) or {}).get("variant_id") == vid]
    ver = p.datasets.get_version(a.version) if a.version else (max(vs, key=lambda v: v["version"]) if vs else None)
    trained = set().union(*[p.models.training_image_sha1(mid) for mid in records])
    items, files, excluded = [], {}, 0
    if ver is not None:
        for it in ver["images"]:
            if it["split"] not in a.splits.split(","):
                continue
            if it["sha1"] in trained:
                excluded += 1
                continue
            ann = p.datasets.version_annotation(it) or {"boxes": []}
            items.append((it["id"], [b for b in ann.get("boxes", []) if b["class_name"] in classes]))
            files[it["id"]] = p.datasets.root / "images" / p.datasets.get_meta(it["id"])["file"]
    if a.limit:
        items = items[:a.limit]
    rev = p.catalog.active_revision(pid, vid) or p.catalog.latest_revision(pid, vid)
    videos = [(Path(x), Path(x).name, None) for x in a.videos]
    if not a.no_product_videos:
        videos += [(p.datasets.video_path(v["id"]), v["original_name"], v.get("true_counts"))
                   for v in p.datasets.list_videos(pid, vid)]
    stride = a.stride or int(p.cfg["evidence"]["video_ai_stride"])
    out = Path(a.out) if a.out else p.ws.root / "reports" / f"detector_comparison_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} held-out images ({ver and 'dataset v' + str(ver['version'])}, splits {a.splits}, "
          f"{excluded} excluded as training images), {len(videos)} videos, models {list(records)}", flush=True)
    results = []
    for c in models:
        m = records[c["model_id"]]
        arch = p.architectures.of(m)
        print(f"-- {m['id']} ({arch}) {m['name']}", flush=True)
        gc.collect()
        r0 = rss_mb()
        t = time.perf_counter()
        loaded = adapter_for(m).load(m, p.models.weights_path(m["id"]), {**inf, "min_conf": conf, "nms_iou": iou_})
        load_s = time.perf_counter() - t
        r1 = rss_mb()
        entry = {**c, "model": {k: m.get(k) for k in ("id", "name", "version", "status", "md5")}, "architecture": arch,
                 "load_s": round(load_s, 2), "memory": {"rss_before_load_mb": r0 and round(r0),
                                                        "rss_after_load_mb": r1 and round(r1),
                                                        "model_rss_mb": r0 and r1 and round(r1 - r0)},
                 "settings": {}}
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            torch = None
        for s in a.imgsz:
            preds, lat, peak = run_images(p, loaded, items, files, s, conf, iou_)
            sc = score(items, preds, classes, match_iou, pairs)
            sc.update(latency=lat, peak_rss_mb=peak and round(peak))
            if torch is not None and torch.cuda.is_available():
                sc["cuda_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
            entry["settings"][str(s)] = sc
            print(f"   {s}px: macro F1 {sc['macro']['f1']} missed {sc['missed']} false {sc['false_detections']} "
                  f"dup {sc['duplicate_packets']} | {lat['mean_ms']} ms ({lat['fps']} fps)", flush=True)
        if videos and rev is not None:
            loaded.cfg = {**loaded.cfg, "imgsz": int(a.imgsz[0])}
            entry["videos"] = run_videos(p, m, loaded, rev, videos, stride)
            entry["videos"]["imgsz"] = int(a.imgsz[0])
        if a.cycle_set:
            rep = p.cycles.evaluate(a.cycle_set, m["id"])
            entry["cycle_set"] = {"report_id": rep["id"], "status": (rep.get("acceptance") or {}).get("status"),
                                  "outcomes": rep.get("outcomes"), "cycles": rep.get("cycles_total", rep.get("cycles"))
                                  if not isinstance(rep.get("cycles"), list) else len(rep["cycles"])}
        del loaded
        p.model_cache.release(m["id"])                       # never two models resident together
        gc.collect()
        results.append(entry)
    rep = {"product_id": pid, "variant_id": vid, "classes": classes, "class_source": class_source,
           "dataset_version": ver and ver["version"], "splits": a.splits, "images": len(items),
           "excluded_training_images": excluded, "videos": [v[1] for v in videos],
           "settings": {"imgsz": a.imgsz, "conf": conf, "nms_iou": iou_, "match_iou": match_iou,
                        "agnostic_nms": inf["agnostic_nms"], "device": inf["device"], "video_stride": stride},
           "focus_pairs": [f"{x}->{y}" for x, y in pairs], "models": results, "not_compared": skipped,
           "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "comparison.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    (out / "COMPARISON.md").write_text(markdown(rep), encoding="utf-8")
    print(f"report: {out / 'COMPARISON.md'}")
    return rep


def markdown(r):
    f = lambda v: "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    L = [f"# Detector comparison — {r['product_id']} / {r['variant_id']}", "",
         f"{r['images']} held-out images (dataset v{r['dataset_version']}, splits `{r['splits']}`; "
         f"{r['excluded_training_images']} excluded because a compared model trained on them), "
         f"{len(r['videos'])} videos. Same settings for every model: conf {r['settings']['conf']}, NMS IoU "
         f"{r['settings']['nms_iou']}, agnostic NMS {r['settings']['agnostic_nms']}, match IoU "
         f"{r['settings']['match_iou']}, device {r['settings']['device']}. Classes ({r['class_source']}): "
         f"{', '.join(r['classes'])}.", "",
         "> Evidence only. A better number here does not qualify a model: approval still requires Model Check / "
         "qualification on the platform. Too few images make every difference uncertain.", ""]
    L += [f"**Not compared:** {s['label']} — {s['reason']}" for s in r.get("not_compared") or []]
    L += ["", "## Summary", "",
         "| model | arch | imgsz | macro P | macro R | macro F1 | missed | false | inside packet | wrong class | "
         + " | ".join(r["focus_pairs"]) + " | dup. packets | mean ms | p95 ms | FPS | RSS MB |",
         "|" + "---|" * (14 + len(r["focus_pairs"]))]
    for m in r["models"]:
        for s, x in m["settings"].items():
            fc = " | ".join(f"{x['focus_confusions'][k]['count']}/{x['focus_confusions'][k]['of_gt']}"
                            for k in r["focus_pairs"])
            L.append(f"| {m['model']['name']} v{m['model']['version']} | {m['architecture']} | {s} | "
                     f"{f(x['macro']['precision'])} | {f(x['macro']['recall'])} | {f(x['macro']['f1'])} | {x['missed']} | "
                     f"{x['false_detections']} | {x['false_detection_kinds'].get('inside_packet', 0)} | {x['wrong_class']} | "
                     f"{fc} | {x['duplicate_packets']} | {f(x['latency']['mean_ms'])} | {f(x['latency']['p95_ms'])} | "
                     f"{f(x['latency']['fps'])} | {f(x.get('peak_rss_mb'))} |")
    for m in r["models"]:
        L += ["", f"## {m['model']['name']} v{m['model']['version']} — {m['architecture']} ({m['model']['id']})", "",
              f"Selected as: {m.get('label') or 'given'} — {m.get('why')}. Load {m['load_s']} s; process RSS "
              f"{f(m['memory']['rss_before_load_mb'])} → {f(m['memory']['rss_after_load_mb'])} MB after load.", ""]
        for s, x in m["settings"].items():
            L += [f"### {s} px", "", "| class | GT | TP | FP | FN | precision | recall | F1 |", "|---|---|---|---|---|---|---|---|"]
            for c in r["classes"]:
                pc = x["per_class"].get(c, {})
                L.append(f"| {c} | {pc.get('gt', 0)} | {pc.get('tp', 0)} | {pc.get('fp', 0)} | {pc.get('fn', 0)} | "
                         f"{f(pc.get('precision'))} | {f(pc.get('recall'))} | {f(pc.get('f1'))} |")
            labels = list(r["classes"]) + ["(none)"]
            L += ["", "Confusion (rows = ground truth, columns = prediction, class-agnostic matching):", "",
                  "| GT \\ pred | " + " | ".join(labels) + " |", "|" + "---|" * (len(labels) + 1)]
            for g in labels:
                L.append(f"| {g} | " + " | ".join(str(x["confusion"].get(g, {}).get(pp, 0)) for pp in labels) + " |")
            L += ["", f"False detections: {x['false_detection_kinds'] or 'none'}; packet-count errors in "
                      f"{x['images'] - x['images_exact_count']} of {x['images']} images "
                      f"(+{x['duplicate_packets']} extra, -{x['missing_packets']} missing).", ""]
        v = m.get("videos")
        if v:
            L += [f"### Full cycles ({len(v['cycles'])} videos at {v['imgsz']} px, {v['mode']})", "",
                  f"Results {v['results']}; correct {v['correct']} of {v['with_truth']} with known counts; duplicate "
                  f"packets {v['duplicate_packets']}, missing packets {v['missing_packets']}.", "",
                  "| video | result | expected | detected | reasons | ms/AI frame |", "|---|---|---|---|---|---|"]
            for c in v["cycles"]:
                L.append(f"| {c['video']} | {c['result']} | {c.get('expected_result', '—')} | {c['detected']} | "
                         f"{', '.join(c['reason_codes']) or '—'} | {c['mean_ai_ms']} |")
        if m.get("cycle_set"):
            L += ["", f"Labelled cycle set: {m['cycle_set']}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
