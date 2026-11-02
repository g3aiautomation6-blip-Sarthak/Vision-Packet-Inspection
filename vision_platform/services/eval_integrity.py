"""Integrity flags of a detection evaluation: problems that numbers alone would hide.

Every flag is {code, level ("error" | "warning"), class (or None), message}. They are derived from the report itself,
the evaluated model's record and its lineage (base model, training dataset version) - nothing product-specific:

  model_missing_class   a class of the evaluated data that the model cannot output at all
  not_evaluated         a class of the model / data with no usable instance here (and WHY: none annotated in this
                        split, or every annotated one excluded because the model's lineage was trained on it)
  never_detected        annotated instances, none found by the detector
  base_other_classes    fine-tuned from a model trained for other classes (another product / class map)
  base_saw_validation   the start weights' lineage was trained on validation images of the training version: the
                        training-time validation (and the best-epoch choice) was not independent
  validation_gap        training-time validation mAP50 far above this evaluation
  suspicious_perfect    every class perfect on a small or not independently established set
  specialist_changes    the identity specialist changes a class's recall a lot: the detector alone is reported too

Used when a report is written (services/evaluation.py) and when an older report is shown (services/lifecycle.py).
"""


def class_counts(items):
    """{class_name: annotated instances} of [(meta, annotation)]."""
    out = {}
    for _, a in items:
        for b in (a or {}).get("boxes") or []:
            out[b["class_name"]] = out.get(b["class_name"], 0) + 1
    return out


def _flag(code, level, cls, message):
    return {"code": code, "level": level, "class": cls, "message": message}


def integrity_flags(rep, model, registry=None, datasets=None, cfg=None):
    if (rep.get("task_type") or "detection") != "detection":
        return []
    out = []
    det = rep.get("per_class_detector") or {}
    pipe = rep.get("per_class") or {}
    cov = rep.get("class_coverage") or {}
    pre, post = cov.get("annotated") or {}, cov.get("usable") or {}
    model_classes = list(model.get("classes") or [])
    data_classes = list(cov.get("classes") or [])
    if not data_classes:
        sc = rep.get("scope") or {}
        if datasets is not None and sc.get("type") == "dataset_version":
            try:
                data_classes = list(datasets.get_version(int(sc["version"]))["classes"])
            except Exception:
                data_classes = []
    # ---- an experimental version: validation shares sessions with training
    if datasets is not None and (rep.get("scope") or {}).get("type") == "dataset_version":
        try:
            sm = datasets.get_version(int(rep["scope"]["version"])).get("split_manifest") or {}
            if sm.get("experimental"):
                out.append(_flag("experimental_split", "error", None, "EXPERIMENTAL dataset version: its validation "
                                 "images come from the same capture sessions as training - these numbers show training "
                                 "fit only, not performance on new sessions; never production evidence"))
        except Exception:
            pass
    if model.get("experimental"):
        out.append(_flag("experimental_model", "error", None, "EXPERIMENTAL model - never approvable or deployable"))
    # ---- packet ownership: the evaluated data's classes must be its product's own packet types
    sc0 = rep.get("scope") or {}
    if datasets is not None and sc0.get("type") == "dataset_version":
        try:
            vs = datasets.version_scope(datasets.get_version(int(sc0["version"])))
            for x in datasets.catalog.class_ownership(vs["product_id"], data_classes) if vs.get("product_id") else []:
                out.append(_flag("class_ownership", "error", x["class"], f"{x['class']}: {x['message']} - the class "
                                 "map mixes products; results cannot be attributed to this product's packets"))
        except Exception:
            pass
    # ---- classes the model cannot output
    for c in data_classes:
        if model_classes and c not in model_classes:
            out.append(_flag("model_missing_class", "error", c, f"{c}: required by the evaluated data but the model "
                             "has no such output class - it can never be detected"))
    # ---- classes without usable instances (and why)
    ex = rep.get("excluded") or {}
    seen_n = int(ex.get("used_for_training") or 0) + int(ex.get("same_recording_as_training") or 0) + \
        int(ex.get("near_duplicate_of_training") or 0)
    split = "+".join((rep.get("scope") or {}).get("splits") or []) or "this data"
    for c in (data_classes or model_classes):
        gt = (det.get(c) or {}).get("gt", 0)
        if gt:
            continue
        if pre.get(c):
            out.append(_flag("not_evaluated", "error", c, f"{c}: NOT evaluated - all {pre[c]} annotated instance(s) "
                             f"in {split} were excluded because the model (or a model it was fine-tuned from) was "
                             "trained on those images / recordings"))
        elif cov:
            out.append(_flag("not_evaluated", "warning", c, f"{c}: NOT evaluated - no annotated instance in {split}"))
        else:
            why = (f"; {seen_n} image(s) of the data were excluded because the model's lineage was trained on them"
                   if seen_n else "")
            out.append(_flag("not_evaluated", "warning", c, f"{c}: NOT evaluated - no usable instance in {split}{why}"))
    # ---- never detected
    for c, r in det.items():
        if r.get("gt") and not r.get("tp"):
            out.append(_flag("never_detected", "error", c, f"{c}: the detector found none of its {r['gt']} annotated "
                             "instance(s)"))
    # ---- lineage of the evaluated model
    lin = model.get("lineage") or {}
    base_id = lin.get("base_model_id")
    if registry is not None and base_id:
        try:
            base = registry.get_model(base_id)
        except Exception:
            base = None
        never = [c for c in model_classes if c not in (base or {}).get("classes", [])] if base is not None else []
        if base is not None and never:
            out.append(_flag("base_other_classes", "error", None,
                             f"fine-tuned from {base['name']} v{base['version']}, a model trained for other classes "
                             f"({', '.join((base.get('classes') or [])[:8])}) that never learned "
                             f"{', '.join(never[:8])} - its output layer was rebuilt and another product's training "
                             "is part of this model"))
        elif base is not None and list(base.get("classes") or []) != model_classes:
            out.append(_flag("base_transfer", "warning", None,
                             f"started from {base['name']} v{base['version']} ({len(base.get('classes') or [])} "
                             "classes): its output layer was rebuilt for this model's classes (transfer learning)"))
        if base is not None and datasets is not None and lin.get("dataset_version") is not None:
            try:
                tv = datasets.get_version(int(lin["dataset_version"]))
                seen = registry.training_image_sha1(base_id)
                val = [it for it in tv["images"] if it["split"] == "val"]
                n = sum(1 for it in val if it["sha1"] in seen)
                if n:
                    out.append(_flag("base_saw_validation", "error", None,
                                     f"the start weights' lineage was already trained on {n} of the {len(val)} "
                                     "validation image(s) of its training dataset - the training-time validation "
                                     "score and the best-epoch choice were not independent"))
            except Exception:
                pass
    # ---- training-time validation vs this evaluation
    best = ((model.get("training_metrics") or {}).get("best_epoch") or {}).get("mAP50")
    mp = (rep.get("map") or {}).get("map50")
    gap = float(((cfg or {}).get("simple_eval") or {}).get("fit_gap", 0.15)) if cfg else 0.15
    if best is not None and mp is not None and float(best) - float(mp) > gap:
        out.append(_flag("validation_gap", "warning", None, f"training-time validation mAP50 {float(best):.3f} vs "
                         f"{float(mp):.3f} here - check the validation independence and the training lineage"))
    # ---- suspiciously perfect
    gts = [r.get("gt", 0) for r in det.values() if r.get("gt")]
    perfect = gts and all(r.get("tp") == r.get("gt") and not r.get("fp") for r in det.values() if r.get("gt"))
    indep = (rep.get("dataset_integrity") or {}).get("independence")
    min_n = int(((cfg or {}).get("acceptance") or {}).get("min_eval_instances_per_class", 5)) if cfg else 5
    if perfect and (min(gts) < 2 * min_n or indep not in (None, "established", "verified")):
        out.append(_flag("suspicious_perfect", "warning", None, f"every class is perfect on {sum(gts)} instance(s) "
                         f"(smallest class {min(gts)}; independence {indep or 'unknown'}) - too little or too similar "
                         "data to show generalisation"))
    # ---- the specialist must not hide a defective detector
    for c, r in pipe.items():
        d = det.get(c) or {}
        if r.get("gt") and d.get("gt") and r.get("recall") is not None and d.get("recall") is not None:
            if abs(float(r["recall"]) - float(d["recall"])) >= 0.2 or (
                    r.get("precision") is not None and d.get("precision") is not None
                    and abs(float(r["precision"]) - float(d["precision"])) >= 0.2):
                out.append(_flag("specialist_changes", "warning", c,
                                 f"{c}: detector alone precision {_pct(d.get('precision'))} / recall {_pct(d['recall'])}"
                                 f", with the specialist {_pct(r.get('precision'))} / {_pct(r['recall'])} - the base "
                                 "detector is weak for this class; the specialist's own generalisation must be "
                                 "verified on independent data"))
    return out


def _pct(x):
    return "—" if x is None else f"{float(x) * 100:.0f} %"
