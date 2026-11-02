"""Model diagnostics - informational, never part of an acceptance decision and never changing a saved result.

threshold_sweep        per-class precision / recall / F1 (and the precision-recall balance result) of the DETECTOR at
                       several confidence thresholds, from the same matched predictions the mAP uses (greedy by
                       confidence, same class, IoU >= 0.5). The operating point of the report is marked; the saved
                       final evaluation is not modified.
f1_table               per-class F1 from saved counts (None when precision or recall is undefined).
training_diagnosis     training vs validation curves of a trained model -> overfitting / underfitting / unstable /
                       insufficient-evidence signals, each with the evidence that triggered it (thresholds: config
                       "diagnostics"; nothing product-specific).
"""
import csv
from pathlib import Path


def _f1(p, r):
    return None if p is None or r is None or (p + r) == 0 else 2 * p * r / (p + r)


def f1_table(per_class):
    out = {}
    for c, v in (per_class or {}).items():
        tp, fp, fn = v.get("tp", 0), v.get("fp", 0), v.get("fn", 0)
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        out[c] = {"precision": p, "recall": r, "f1": _f1(p, r), "tp": tp, "fp": fp, "fn": fn}
    return out


def threshold_sweep(map_store, classes, thresholds, operating_conf, max_pp=10.0):
    """{class: [{conf, tp, fp, fn, precision, recall, f1, balance}], "operating_conf": c} from map_accumulate's store
    (flags[0] = matched at IoU 0.50)."""
    from .. import acceptance_rules as AR
    out = {}
    ths = sorted(set([float(t) for t in thresholds] + [float(operating_conf)]))
    for c in sorted(classes or map_store):
        st = map_store.get(c) or {"n_gt": 0, "preds": []}
        rows = []
        for t in ths:
            kept = [f for conf, f in st["preds"] if conf >= t]
            tp = sum(1 for f in kept if f[0])
            fp = len(kept) - tp
            fn = st["n_gt"] - tp
            p = tp / (tp + fp) if tp + fp else None
            r = tp / st["n_gt"] if st["n_gt"] else None
            bal = AR.class_result(c, st["n_gt"], tp, fp, max_pp)
            rows.append({"conf": t, "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": _f1(p, r),
                         "balance": bal["status"], "difference_pp": bal["difference_pp"],
                         "operating_point": abs(t - operating_conf) < 1e-9})
        out[c] = rows
    return {"classes": out, "operating_conf": operating_conf, "iou": 0.5,
            "note": "detector only; informational - the saved evaluation and its operating point are unchanged"}


def threshold_recommendation(sweep, splits, min_instances=10):
    """Per class: the swept confidence with the best F1 (ties -> the higher, more conservative confidence). A
    RECOMMENDATION from validation data only - never applied automatically, never derived from the test split."""
    if list(splits or []) != ["val"]:
        return {"available": False, "reason": f"thresholds are tuned on the validation split only (this evaluation: "
                                              f"{'+'.join(splits or []) or '-'})"}
    out = {}
    for c, rows in (sweep.get("classes") or {}).items():
        n = (rows[0]["tp"] + rows[0]["fn"]) if rows else 0
        best = max((r for r in rows if r["f1"] is not None), key=lambda r: (r["f1"], r["conf"]), default=None)
        op = next((r for r in rows if r["operating_point"]), None)
        out[c] = {"instances": n, "conf": best and best["conf"], "f1": best and best["f1"],
                  "precision": best and best["precision"], "recall": best and best["recall"],
                  "operating_f1": op and op["f1"],
                  "sufficient": n >= min_instances,
                  "note": None if n >= min_instances else f"only {n} validation instance(s) - not a reliable tuning"}
    return {"available": True, "split": "val", "classes": out, "iou": sweep.get("iou"),
            "note": "best detector F1 per class on validation; a recommendation for review - recipe thresholds and the "
                    "operating point are NOT changed"}


def unit_weighted_recall(per_image):
    """Detector recall per class where every capture unit (session) counts ONCE - a long static scene of many
    near-identical frames does not outweigh short hand-held moments. Frame-weighted recall is reported next to it."""
    units = {}
    for x in per_image or []:
        for o in x.get("detector_outcomes") or []:
            if o.get("gt") in (None, "(none)"):
                continue
            u = units.setdefault(o["gt"], {}).setdefault(x.get("session") or x["image_id"], [0, 0])
            u[0] += o.get("outcome") == "correct"
            u[1] += 1
    out = {}
    for c, us in sorted(units.items()):
        tp, n = sum(v[0] for v in us.values()), sum(v[1] for v in us.values())
        out[c] = {"units": len(us), "instances": n, "frame_weighted_recall": round(tp / n, 4) if n else None,
                  "unit_weighted_recall": round(sum(v[0] / v[1] for v in us.values()) / len(us), 4),
                  "per_unit": {k: {"instances": v[1], "recall": round(v[0] / v[1], 4)} for k, v in us.items()}}
    return out


def box_convention(ratios, low=0.7, high=1.4, min_boxes=5):
    """ratios: {class: {capture unit: [detector box area / annotated box area]}} (same class, IoU >= the loose
    threshold). A unit whose median ratio is far from 1 while the class's other units are not suggests its boxes
    were drawn differently (e.g. around the whole bag instead of the packet) - listed for REVIEW, never relabelled."""
    import statistics
    out, suspects = {}, []
    for c, us in sorted(ratios.items()):
        rows = {u: {"boxes": len(v), "median_ratio": round(statistics.median(v), 3)} for u, v in us.items() if v}
        out[c] = rows
        for u, r in rows.items():
            if r["boxes"] >= min_boxes and not low <= r["median_ratio"] <= high:
                others = [x["median_ratio"] for k, x in rows.items() if k != u and x["boxes"] >= min_boxes]
                suspects.append({"class": c, "unit": u, **r, "other_units_median": round(statistics.median(others), 3)
                                 if others else None,
                                 "reading": "annotated boxes LARGER than the detector's" if r["median_ratio"] < low
                                 else "annotated boxes SMALLER than the detector's"})
    return {"per_class": out, "suspects": suspects, "range": [low, high],
            "note": "detector-relative box size per capture unit; a suspect unit is a candidate annotation-convention "
                    "difference to review (it also turns correct detections into a false positive + a miss)"}


def negative_image_report(per_image):
    """Images with NO annotated object (confirmed negatives): how many got a detection at the operating point."""
    neg = [x for x in per_image or [] if not any(o.get("gt") not in (None, "(none)")
                                                  for o in x.get("detector_outcomes") or [])]
    hit = [x for x in neg if any(o.get("outcome") == "false_positive" for o in x.get("detector_outcomes") or [])]
    per = {}
    for x in hit:
        for o in x["detector_outcomes"]:
            if o.get("outcome") == "false_positive":
                per[o["pred"]] = per.get(o["pred"], 0) + 1
    return {"negative_images": len(neg), "with_false_detection": len(hit),
            "rate": round(len(hit) / len(neg), 4) if neg else None, "false_detections_per_class": per,
            "examples": [x["image_id"] for x in hit[:20]],
            "note": None if neg else "no background-only (negative) images evaluated - false detections on background "
                                     "are NOT measured"}


# ==================================================================== training curves
def _num(row, *names):
    for n in names:
        for k, v in row.items():
            if k.strip() == n:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
    return None


def best_epoch_record(model):
    """The model's training-time best epoch as a dict ({epoch, mAP50, ...} for models trained here). Imported POC2
    models record only the epoch NUMBER (bootstrap) -> {"epoch": n}; nothing recorded -> {}."""
    be = ((model or {}).get("training_metrics") or {}).get("best_epoch")
    if isinstance(be, dict):
        return be
    return {"epoch": be} if isinstance(be, int) and not isinstance(be, bool) else {}


def read_curves(results_csv):
    """Ultralytics results.csv -> [{epoch, train_box, train_cls, val_box, val_cls, precision, recall, map50, map50_95}]"""
    p = Path(results_csv)
    if not p.exists():
        return []
    rows = []
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({"epoch": int(_num(r, "epoch") or 0), "train_box": _num(r, "train/box_loss"),
                         "train_cls": _num(r, "train/cls_loss"), "val_box": _num(r, "val/box_loss"),
                         "val_cls": _num(r, "val/cls_loss"), "precision": _num(r, "metrics/precision(B)"),
                         "recall": _num(r, "metrics/recall(B)"), "map50": _num(r, "metrics/mAP50(B)"),
                         "map50_95": _num(r, "metrics/mAP50-95(B)"),
                         "acc": _num(r, "metrics/accuracy_top1")})
    return rows


def training_diagnosis(curves, cfg, best_epoch=None):
    """Signals from training vs validation curves. Each signal: {signal, severity, evidence, meaning, next_step}."""
    d = cfg.get("diagnostics") or {}
    out = []
    if len(curves) < int(d.get("min_epochs_for_diagnosis", 5)):
        return {"signals": [{"signal": "insufficient evidence", "severity": "info",
                             "evidence": f"{len(curves)} recorded epoch(s)", "meaning": "too few epochs to judge the curves",
                             "next_step": ""}], "epochs": len(curves), "best_epoch": best_epoch}
    metric = "map50" if curves[0].get("map50") is not None else "acc"
    vals = [c[metric] for c in curves if c.get(metric) is not None]
    best_i = max(range(len(vals)), key=lambda i: vals[i]) if vals else None
    best_ep = best_epoch or (curves[best_i]["epoch"] if best_i is not None else None)
    last = curves[-1]
    # ---- underfitting: the best validation metric stays low
    lo = float(d.get("underfit_max_val_metric", 0.5))
    if vals and max(vals) < lo:
        out.append({"signal": "underfitting", "severity": "warning",
                    "evidence": f"best validation {metric} {max(vals):.3f} < {lo}",
                    "meaning": "the model never fits the validation data well (too little / too uniform data, too "
                               "few epochs, wrong labels or class mapping)",
                    "next_step": "check annotations and class mapping; add varied data; train longer"})
    tl = [c["train_cls"] for c in curves if c.get("train_cls") is not None]
    if len(tl) >= 4 and tl[-1] > 0.9 * tl[0]:
        out.append({"signal": "underfitting", "severity": "warning",
                    "evidence": f"training classification loss {tl[0]:.3f} -> {tl[-1]:.3f} (barely decreasing)",
                    "meaning": "the model is not learning the training data", "next_step": "check data / learning setup"})
    # ---- overfitting: validation loss rises after its minimum while the training loss keeps falling
    vl = [(c["epoch"], c["val_cls"]) for c in curves if c.get("val_cls") is not None]
    if len(vl) >= 4:
        e_min, v_min = min(vl, key=lambda x: x[1])
        rise = (vl[-1][1] - v_min) / v_min if v_min else 0.0
        after = vl[-1][0] - e_min
        t_after = [c["train_cls"] for c in curves if c["epoch"] >= e_min and c.get("train_cls") is not None]
        if rise > float(d.get("overfit_val_loss_rise", 0.10)) and after >= int(d.get("overfit_min_epochs_after_best", 10)) \
                and len(t_after) >= 2 and t_after[-1] < t_after[0]:
            out.append({"signal": "overfitting", "severity": "warning" if best_ep and best_ep <= e_min + 2 else "error",
                        "evidence": f"validation classification loss lowest at epoch {e_min} ({v_min:.3f}), "
                                    f"{100 * rise:.0f} % higher {after} epochs later while the training loss kept falling",
                        "meaning": "later epochs memorise the training data" + (
                            f"; the saved checkpoint (epoch {best_ep}) is from before the rise" if best_ep and
                            best_ep <= e_min + 2 else ""),
                        "next_step": "keep the early checkpoint; add varied data / augmentation rather than more epochs"})
    # ---- unstable validation metric
    w = int(d.get("unstable_window", 10))
    tail = vals[-w:] if len(vals) >= w else []
    if tail:
        mean = sum(tail) / len(tail)
        sd = (sum((x - mean) ** 2 for x in tail) / len(tail)) ** 0.5
        if sd > float(d.get("unstable_std", 0.03)):
            out.append({"signal": "unstable validation", "severity": "warning",
                        "evidence": f"validation {metric} over the last {len(tail)} epochs: mean {mean:.3f}, "
                                    f"std {sd:.3f} (range {min(tail):.3f}-{max(tail):.3f})",
                        "meaning": "the validation set is small or not representative - the best epoch is partly "
                                   "chance; final claims need the independent test split",
                        "next_step": "enlarge / diversify the validation data (capture sessions)"})
    if not out:
        out.append({"signal": "no training problem detected", "severity": "ok",
                    "evidence": f"best validation {metric} {max(vals):.3f} at epoch {best_ep}" if vals else "",
                    "meaning": "training-time validation only - the final claim is the test evaluation",
                    "next_step": ""})
    return {"signals": out, "epochs": len(curves), "best_epoch": best_ep, "metric": metric,
            "best_validation": max(vals) if vals else None, "last": last,
            "note": "training-time validation metrics (Ultralytics, the split used to select the checkpoint) - "
                    "development evidence, not the final test evaluation"}
