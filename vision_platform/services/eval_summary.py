"""Evaluation for operators: (1) automatic resolution of WHAT to evaluate for a product variant, (2) a plain-language
summary of a stored evaluation report that keeps four questions apart:

  validity     could the evaluation be computed correctly (model / data / class map compatible)?
  detection    how well does the detector find this product's packets (precision, recall, mAP50, per packet)?
  inspection   PASS / FAIL decisions on labelled inspection cycles - or "not measured" when none exist
  approval     do the configured acceptance gates allow approving the model?

Nothing here computes metrics: everything comes from the stored report (real inference + matching). Thresholds are
the configured ones; nothing is relaxed. Detection acceptance = acceptance_rules.precision_recall_balance_v1 as
stored in the report (acceptance.detection_acceptance); older reports keep the rule they were computed with.
"""

CYCLE_UNMEASURED = "Cycle-level performance not measured — no valid labelled inspection cycles available."


def _pct(x):
    return "—" if x is None else f"{round(100 * float(x))} %"


def resolve(platform, pid, vid):
    """The product variant's evaluation inputs, resolved from its records: its newest dataset version (scope =
    this variant), the splits available in it, and the compatible detection models (never another product's)."""
    p, ds = platform, platform.datasets
    prod, var = p.catalog.get_variant(pid, vid)
    label = p.catalog.variant_label(pid, vid)
    classes = ds.variant_classes(pid, vid)
    versions = [v for v in ds.versions_of((pid, vid)) if (v.get("task_type") or "detection") == "detection"]
    problems = []
    if not classes:
        problems.append(f"{label} has no packets configured yet (Products & Recipes).")
    if not versions:
        problems.append(f"{label} has no dataset version yet (Datasets → Readiness & versions → Create version).")
    v = versions[-1] if versions else None
    counts = v["split_counts"] if v else {"train": 0, "val": 0, "test": 0}
    vnums = {x["version"] for x in versions}
    dep = set(p.models.deployed_ids().values())
    models = []
    for m in (p.models.list_models() if v and classes else []):   # nothing to match against -> no model offered
        if m.get("task_type", "detection") != "detection" or m["status"] == "rejected":
            continue
        why = p.models.compatibility(m, v["classes"] if v else classes, "detection")
        if why:
            continue                                  # incompatible models are never offered
        own = (m.get("origin") or {}).get("dataset_version") in vnums
        models.append({"id": m["id"], "name": m["name"], "version": m["version"], "status": m["status"],
                       "deployed": m["id"] in dep, "trained_for_this_product": own})
    models.sort(key=lambda m: (not m["deployed"], not m["trained_for_this_product"], -m["version"]))
    if not models and v:
        problems.append(f"No trained model can detect all packets of {label} — train one on its dataset (Training).")
    split = "test" if counts.get("test") else ("val" if counts.get("val") else None)
    if v and not split:
        problems.append(f"Dataset {ds.version_ref(v)['label']} has no validation or test images — re-split the dataset.")
    return {"product": {"id": prod["id"], "name": prod["name"]}, "variant": {"id": var["id"], "name": var["name"]},
            "label": label, "classes": classes, "dataset_version": v and v["version"], "split_revision": v and v.get("split_revision"),
            "splits": {"test": counts.get("test", 0), "val": counts.get("val", 0)}, "default_split": split,
            "models": models, "model": models[0] if models else None, "ready": not problems, "problems": problems}


def headline(status, detection_status=None):
    """(headline, level) of a saved acceptance outcome - the same words everywhere (report, API, UI, registry):
    FAIL -> acceptance failed; PASS / PASS_WITH_WARNINGS -> acceptance passed; INSUFFICIENT_EVIDENCE -> insufficient
    evidence (also when every class with valid metrics passed the rule); NOT_EVALUATED is handled by the caller."""
    if status == "FAIL":
        return "Evaluation valid — acceptance failed", "improve"
    if status in ("PASS", "PASS_WITH_WARNINGS"):
        return ("Evaluation valid — acceptance passed" + (" with warnings" if status == "PASS_WITH_WARNINGS" else ""),
                "ok")
    if detection_status == "PASS":
        return "Insufficient evidence — the classes measured pass the rule, but required evidence is missing", \
            "insufficient"
    return "Insufficient evidence — not evaluated (valid metrics or required evidence unavailable)", "insufficient"


def _attention_new(da, rows, name):
    """The single most important detection problem under precision_recall_balance_v1: the class furthest out of
    balance (FAIL), else a class that could not be judged (NOT EVALUATED)."""
    res = da.get("classes") or []
    fails = sorted((x for x in res if x["status"] == "fail"), key=lambda x: -x["difference_pp"])
    if fails:
        w = fails[0]
        row = next((x for x in rows if x["class"] == w["class"]), {})
        txt = (f"{name(w['class'])}: precision {w['precision'] * 100:.1f} % vs recall {w['recall'] * 100:.1f} % — "
               f"{w['difference_pp']:.1f} points apart (max {da['max_difference_pp']:g}); "
               f"{row.get('false', w['fp'])} false detection(s), {row.get('missed', w['fn'])} missed.")
        if w["precision"] < w["recall"]:
            act = (f"Reduce false detections of {name(w['class'])}: open View details → Per image to see what is "
                   "mistaken for it, add annotated examples of those objects and retrain.")
        else:
            act = (f"Reduce missed {name(w['class'])} packets: add varied annotated images of it (positions, lighting, "
                   "capture sessions) and retrain.")
        return txt, act
    ne = [x for x in res if x["status"] == "not_evaluated"]
    if ne:
        w = ne[0]
        return (f"{name(w['class'])}: not evaluated — {w['reason']}.",
                f"Add held-out images containing {name(w['class'])} (or check why the model never reports it) and "
                "re-run the evaluation.")
    return None, None


def summarize(platform, r):
    """Plain-language view of a stored evaluation report (detection). Reports computed under an earlier rule (no
    `detection_acceptance` stored) are shown with their stored outcome and rule - never re-judged."""
    a = r.get("acceptance") or {}
    st = a.get("status")
    da = a.get("detection_acceptance")
    codes = {pt["class_name"]: pt["code"] for pt in platform.catalog.list_packet_types()}
    name = lambda c: codes.get(c, c)                                     # noqa: E731
    dsc = (r.get("versions") or {}).get("dataset_scope") or {}
    if st == "NOT_EVALUATED":
        ne = [g for g in a.get("gates") or [] if g.get("status") == "not_evaluated"]
        data_only = bool(ne) and all(g.get("category") == "data" for g in ne)
        return {"headline": "INSUFFICIENT DATA — the check could not run (" + ("no valid held-out data" if data_only
                else "data, model compatibility or configuration problem") + ")", "approval": "Model Check is informational - approval (Model Registry) and live inspection do not depend on it.",
                "level": "insufficient" if data_only else "invalid",
                "validity": a.get("reason") or "the evaluation could not be computed",
                "next_action": (ne or a.get("gates") or [{}])[0].get("next_step") or "Correct the configuration and re-run.",
                "product": dsc.get("label"), "packets": [], "limitations": []}
    per = r.get("per_class") or {}
    mp = (r.get("map") or {})
    bal = {x["class"]: x for x in (da or {}).get("classes") or []}
    rows = []
    for c, v in sorted(per.items(), key=lambda kv: name(kv[0])):
        b = bal.get(c) or {}
        rows.append({"packet": name(c), "class": c, "correct": v.get("tp", 0), "missed": v.get("fn", 0),
                     "false": v.get("fp", 0), "total": v.get("gt", 0), "precision": v.get("precision"),
                     "recall": v.get("recall"), "map50": (mp.get("per_class") or {}).get(c, {}).get("map50"),
                     "difference_pp": b.get("difference_pp"), "status": b.get("status"), "reason": b.get("reason"),
                     "required": c in bal})
    tp, fp, fn = (sum(x[k] for x in rows) for k in ("correct", "false", "missed"))
    overall = {"precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
               "map50": mp.get("map50"), "images": (r.get("summary") or {}).get("images")}
    m = platform.models.get_model(r["model_id"]) if r.get("model_id") else None
    if da is not None:                                   # rules_version 3: precision_recall_balance_v1
        attention, action = _attention_new(da, rows, name)
        failing = [x for x in da["classes"] if x["status"] == "fail"]
        # the headline is the SAVED outcome (the one the registry uses) - the per-class rule result is its part
        head, level = headline(st, da["status"])
        rule = {"profile": da["profile"], "max_difference_pp": da["max_difference_pp"], "historical": False,
                "text": f"Per packet: |precision % − recall %| ≤ {da['max_difference_pp']:g} points"}
    else:                                                # an earlier rule - shown as stored
        failing = [g for g in a.get("gates") or [] if g.get("status") == "fail" and g.get("category") == "model"
                   and g.get("class")]
        attention, action = None, None
        if failing:
            worst = min(failing, key=lambda g: (0 if "recall" in g.get("gate", "") else 1, float(g.get("observed") or 1)))
            row = next((x for x in rows if x["class"] == worst["class"]), None)
            if row and "recall" in worst.get("gate", ""):
                attention = f"{row['packet']}: {row['missed']} of {row['total']} packets missed (recall {_pct(row['recall'])})."
                action = f"Add more varied images of {row['packet']} (positions, lighting, sessions), annotate them and retrain."
            elif row:
                attention = f"{row['packet']}: {row['false']} false detections (precision {_pct(row['precision'])})."
                action = (f"Open View details → Per image to see what is mistaken for {row['packet']}; add examples of "
                          "those objects and retrain.")
        rv = a.get("rules_version") or 1
        head, level = (f"Earlier rule (evaluation rules v{rv}) — stored result {(st or '').replace('_', ' ')}",
                       "improve" if failing else "insufficient" if st == "INSUFFICIENT_EVIDENCE" else "ok")
        rule = {"profile": None, "historical": True, "rules_version": rv,
                "text": f"Computed under evaluation rules v{rv} (minimum precision / recall) — kept unchanged as "
                        "history. Re-run the evaluation to judge it with precision_recall_balance_v1."}
    from .diagnostics import best_epoch_record
    best = best_epoch_record(m)
    if best.get("mAP50") is not None and float(best["mAP50"]) < 0.2:
        ep = (m.get("training_metrics") or {}).get("epochs_trained")
        attention = (f"The model did not learn during training: its best validation mAP50 was {best['mAP50']:.3f} "
                     f"(epoch {best.get('epoch')} of {ep} trained).") + (f" {attention}" if attention else "")
        action = "Retrain with more epochs and a higher early-stopping patience (the run stopped early); check the annotations."
    cyc = (r.get("summary") or {}).get("cycle_metrics") or {}
    inspection = CYCLE_UNMEASURED if cyc and not cyc.get("available") else (
        f"{(r.get('summary') or {}).get('verdict_cases', 0)} inspection case(s) judged · verdict accuracy "
        f"{_pct((r.get('summary') or {}).get('verdict_accuracy'))}")
    splits = (r.get("scope") or {}).get("splits") or []
    lim = []
    if da is not None:
        lim.append(f"The acceptance rule checks that precision and recall are balanced (within "
                   f"{da['max_difference_pp']:g} points); it is not by itself proof that the detector is accurate "
                   "enough for production — read the values next to the result.")
        low = [x for x in da["classes"] if x["status"] == "pass" and min(x["precision"], x["recall"]) < 0.5]
        if low:
            lim.insert(0, "Caution: " + "; ".join(
                f"{name(x['class'])} passes the balance rule with precision {x['precision'] * 100:.1f} % and recall "
                f"{x['recall'] * 100:.1f} %" for x in low) + " — balanced, but low. The rule does not check accuracy.")
    origin = ((m or {}).get("origin") or {}).get("dataset_version")
    if "val" in splits and origin is not None and str(origin) == str((r.get("scope") or {}).get("version")):
        lim.append("Includes validation images that were used to pick the model's best training epoch — results are "
                   "optimistic. Use the test set for the final assessment.")
    if overall["images"] is not None and overall["images"] < 30:
        lim.append(f"Only {overall['images']} images were evaluated — the numbers have wide uncertainty.")
    if any("no recording group" in n for n in r.get("notes") or []):
        lim.append("The images have no capture-session grouping, so near-copies of training images may be in the "
                   "evaluation set (Datasets → Split → group by capture time).")
    if cyc and not cyc.get("available"):
        lim.append(CYCLE_UNMEASURED)
    # the headline is the SIMPLE evaluation result (services/simple_eval.py) - the same the Model Registry uses
    try:
        simple = platform.policy.simple_for(m, r) if m else None
    except Exception:
        simple = None
    if simple is None:
        from .simple_eval import simple_result
        simple = simple_result(r, platform.cfg)
    head, level = {"PASS": ("GOOD — metrics in range on this data (not proof of production safety)", "ok"),
                   "WARNING": ("NEEDS ATTENTION — " + "; ".join(simple["warnings"][:2]), "improve"),
                   "FAIL": ("INSUFFICIENT DATA — " + simple["reason"], "invalid")}[simple["status"]]
    approval = "Model Check is informational - approval (Model Registry) and live inspection do not depend on it."
    return {"headline": head, "level": level, "simple": simple,
            "validity": "Valid — model, data and packet classes match this product.",
            "detection_status": (da or {}).get("status"), "rule": rule,
            "product": dsc.get("label"), "split": "+".join(splits), "dataset_version": (r.get("scope") or {}).get("version"),
            "model": m and {"name": m["name"], "version": m["version"], "status": m["status"]},
            "overall": overall, "packets": rows, "attention": attention or "No packet out of balance.",
            "next_action": action or ("Confirm the model in live inspection on real cycles." if simple["status"] ==
                                      "PASS" else "Review the items above; more varied images improve the result."),
            "inspection": inspection, "approval": approval, "limitations": lim,
            "pipeline": r.get("pipeline")}
