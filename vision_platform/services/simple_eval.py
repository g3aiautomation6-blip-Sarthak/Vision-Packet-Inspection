"""Simple model evaluation result: PASS / WARNING / FAIL computed from the metrics a saved evaluation report already
contains (no re-run, nothing estimated). Used by the Evaluation page, the Model Registry policy and approval.

    FAIL     only when the evaluation could not run or its metrics are invalid (NOT_EVALUATED: technical error,
             class mapping / compatibility problem, no evaluated images, a model that produced no detection at all
             so precision cannot be computed) - such a model cannot be approved
    WARNING  a metric is outside the preferred range or suspicious - the model can still be approved after the user
             confirms the warnings
    PASS     every available check is within range

Checks (config "simple_evaluation", defaults below):
    precision-recall difference  |precision % - recall %| per class and overall, in PERCENTAGE POINTS; WARNING above
                                 max_precision_recall_difference_pp (10)
    accuracy                     only where it is defined (classification: correct top-1 label / images); at or above
                                 accuracy_review_at (99.5 %) it is flagged for REVIEW (possible leakage / too easy
                                 data) - never called overfitting on its own
    training fit                 WARNING when the training curves (diagnostics.training_diagnosis) show overfitting /
                                 underfitting / instability, or when the training-time validation mAP50 is far above
                                 this evaluation's mAP50 (gap > fit_gap)
    missing metric               shown as N/A (never 0); a class the model never detects although it is present
                                 (precision undefined, recall 0) is a WARNING
mAP50 / mAP50-95 are shown when the report has them (detection), N/A otherwise. With a specialist / MobileNet in the
pipeline, the YOLO-only and the combined results are listed separately.
"""
PASS, WARNING, FAIL = "PASS", "WARNING", "FAIL"
# what the Model Check page shows (informational only - never an approval / deployment / inspection gate)
CHECK = {PASS: "GOOD", WARNING: "NEEDS ATTENTION", FAIL: "INSUFFICIENT DATA"}
DEFAULTS = {"max_precision_recall_difference_pp": 10.0, "accuracy_review_at": 0.995, "fit_gap": 0.15}


def _cfg(cfg):
    return {**DEFAULTS, **((cfg or {}).get("simple_evaluation") or {})}


def _pr(per):
    tp = sum(v.get("tp", 0) for v in per.values())
    fp = sum(v.get("fp", 0) for v in per.values())
    fn = sum(v.get("fn", 0) for v in per.values())
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    return p, r


def _diff(p, r):
    return None if p is None or r is None else abs(p * 100.0 - r * 100.0)


def _class_rows(per, max_pp, warnings, label):
    rows = []
    for c in sorted(per):
        v = per[c]
        gt, tp, fp = v.get("gt", 0), v.get("tp", 0), v.get("fp", 0)
        p = tp / (tp + fp) if tp + fp else None
        r = tp / gt if gt else None
        d = _diff(p, r)
        if not gt:
            res, note = "N/A", "no ground truth of this class in the evaluated data"
        elif p is None:
            res, note = WARNING, "never detected (recall 0 %, precision undefined)"
            warnings.append(f"{label} {c}: never detected in {gt} annotated instance(s)".lstrip())
        elif d > max_pp:
            res, note = WARNING, f"precision and recall {d:.1f} points apart (preferred <= {max_pp:g})"
            warnings.append(f"{label} {c}: precision {p * 100:.1f} % vs recall {r * 100:.1f} % - {d:.1f} points apart"
                            .lstrip())
        else:
            res, note = PASS, ""
        rows.append({"class": c, "gt": gt, "tp": tp, "fp": fp, "fn": v.get("fn", 0), "precision": p, "recall": r,
                     "difference_pp": d, "result": res, "note": note})
    return rows


def simple_result(rep, cfg, training_signals=None, training_val_map50=None, model_md5=None):
    """{status, reason, metrics: [{metric, value, threshold, result}], pipelines: [{name, classes}], warnings}"""
    sc = _cfg(cfg)
    max_pp = float(sc["max_precision_recall_difference_pp"])
    acc = rep.get("acceptance") or {}
    task = rep.get("task_type") or "detection"
    images = (rep.get("summary") or {}).get("images") or 0
    fail = None
    if acc.get("status") == "NOT_EVALUATED":
        fail = acc.get("reason") or "the evaluation could not run"
    elif not images:
        fail = "no image was evaluated"
    elif not rep.get("per_class"):
        fail = "the evaluation produced no per-class metrics"
    elif model_md5 and rep.get("model_md5") and rep["model_md5"] != model_md5:
        fail = "the evaluated model file differs from the registered one - evaluate the current model"
    warnings, metrics, pipes = [], [], []
    if fail:
        return {"status": FAIL, "check": CHECK[FAIL], "reason": fail, "metrics": [], "pipelines": [], "warnings": [],
                "max_difference_pp": max_pp}
    combined = bool(rep.get("specialist_id")) and task == "detection"
    sources = ([("YOLO only", rep.get("per_class_detector") or rep.get("per_class") or {})] if task == "detection"
               else []) + \
        ([(rep.get("pipeline") or "YOLO + verification", rep.get("per_class") or {})] if combined else []) + \
        ([("model", rep.get("per_class") or {})] if task != "detection" else [])
    for name, per in sources:
        if not per:
            continue
        p, r = _pr(per)
        d = _diff(p, r)
        pipes.append({"name": name, "precision": p, "recall": r, "difference_pp": d,
                      "classes": _class_rows(per, max_pp, warnings, name if combined else "")})
    if not pipes:
        return {"status": FAIL, "check": CHECK[FAIL], "reason": "the evaluation produced no per-class metrics",
                "metrics": [], "pipelines": [], "warnings": [], "max_difference_pp": max_pp}
    main = pipes[-1]
    if main["precision"] is None and main["recall"] is not None:     # objects present, not one detection at all
        return {"status": FAIL, "check": CHECK[FAIL], "reason": "the model produced no detection at all - precision "
                "cannot be computed (check the model / class mapping and run the check again)", "metrics": [],
                "pipelines": pipes, "warnings": [], "max_difference_pp": max_pp}
    dres = "N/A" if main["difference_pp"] is None else (PASS if main["difference_pp"] <= max_pp else WARNING)
    if dres == WARNING:
        warnings.insert(0, f"overall precision and recall {main['difference_pp']:.1f} points apart")
    metrics += [{"metric": "Precision (all classes)", "value": main["precision"], "unit": "%", "threshold": "—",
                 "result": "info" if main["precision"] is not None else "N/A"},
                {"metric": "Recall (all classes)", "value": main["recall"], "unit": "%", "threshold": "—",
                 "result": "info" if main["recall"] is not None else "N/A"},
                {"metric": "Precision-recall difference", "value": main["difference_pp"], "unit": "pp",
                 "threshold": f"<= {max_pp:g} points (each class and overall)", "result": dres}]
    if task == "detection":
        mp = rep.get("map") or {}
        metrics += [{"metric": "mAP50", "value": mp.get("map50"), "unit": "ratio", "threshold": "—",
                     "result": "info" if mp.get("map50") is not None else "N/A"},
                    {"metric": "mAP50-95", "value": mp.get("map50_95"), "unit": "ratio", "threshold": "—",
                     "result": "info" if mp.get("map50_95") is not None else "N/A"},
                    {"metric": "Accuracy", "value": None, "unit": "%", "threshold": "—", "result": "N/A",
                     "note": "not defined for object detection (precision / recall / mAP are used)"}]
    else:
        a = (rep.get("summary") or {}).get("count_agreement")
        ares = "N/A" if a is None else (WARNING if a >= float(sc["accuracy_review_at"]) else PASS)
        if ares == WARNING:
            warnings.append(f"accuracy {a * 100:.1f} % - review the evaluation data (possible leakage or too easy "
                            "images); not by itself a sign of overfitting")
        metrics.append({"metric": "Accuracy (top-1)", "value": a, "unit": "%",
                        "threshold": f"review at >= {float(sc['accuracy_review_at']) * 100:g} %", "result": ares})
    # training fit (only from training curves / training-time validation - never from accuracy alone)
    fit = [s for s in (training_signals or []) if s.get("signal") in ("overfitting", "underfitting", "unstable validation")]
    mp50 = (rep.get("map") or {}).get("map50")
    if training_val_map50 is not None and mp50 is not None and float(training_val_map50) - float(mp50) > float(sc["fit_gap"]):
        fit.append({"signal": "possible overfitting", "evidence": f"training-time validation mAP50 {float(training_val_map50):.3f} "
                                                                  f"vs this evaluation {float(mp50):.3f}"})
    for s in fit:
        warnings.append(f"{s['signal']}: {s.get('evidence', '')}")
    metrics.append({"metric": "Training fit", "value": None, "unit": "",
                    "threshold": "training curves / training-time validation",
                    "result": (WARNING if fit else (PASS if training_signals is not None or training_val_map50 is not None
                                                    else "N/A")),
                    "note": "; ".join(s["signal"] for s in fit) if fit else ("no training curves" if training_signals is None
                                                                             and training_val_map50 is None else "")})
    # integrity flags (services/eval_integrity.py): errors first - a class that was not evaluated, a class the model
    # cannot output or a defective base never hide behind good numbers of the other classes
    flags = rep.get("integrity_flags") or []
    have = " ".join(warnings)
    for f in sorted(flags, key=lambda f: f["level"] != "error"):
        if f["code"] == "never_detected" and f.get("class") and f"{f['class']}: never detected" in have:
            continue                                    # already listed per pipeline above
        (warnings.insert(0, f["message"]) if f["level"] == "error" else warnings.append(f["message"]))
    status = WARNING if warnings else PASS
    return {"status": status, "check": CHECK[status], "integrity_flags": flags,
            "reason": "; ".join(warnings[:3]) if warnings else ("all available checks are in range on this data - not "
                                                               "proof of production safety (confirm in live inspection)"),
            "metrics": metrics, "pipelines": pipes, "warnings": warnings, "max_difference_pp": max_pp,
            "split": "+".join((rep.get("scope") or {}).get("splits") or ["val", "test"]),
            "images": images}
