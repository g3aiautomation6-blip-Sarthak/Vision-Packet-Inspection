"""Where one product variant stands in the workflow - every status is DERIVED from persisted records, never set by
hand and never assumed:

  Needs data                  the variant owns / is shared no image
  Annotation in progress      some of its images are not annotated, or their labels are invalid
  Ready to split              annotated, but no split of this variant exists (no split revision, and the images do
                              not carry a recorded source split)
  Ready to train              a split exists; or a trainable dataset version of the variant exists
  Training completed          a training job on a version of this variant finished and registered a model
  Evaluation passed / failed / insufficient evidence / not evaluated
                              the newest evaluation of that model on this variant's data (version or recipe)
  Ready for inspection / Configuration unavailable
                              the operator's automatic configuration (InspectionService.resolve)
"""

EVAL_TEXT = {"PASS": "Evaluation passed", "PASS_WITH_WARNINGS": "Evaluation passed (with warnings)",
             "FAIL": "Evaluation failed", "INSUFFICIENT_EVIDENCE": "Evaluation: insufficient evidence",
             "NOT_EVALUATED": "Evaluation could not be run"}


def variant_progress(platform, pid, vid):
    p = platform
    ds = p.datasets
    scope = (pid, vid)
    imgs = ds.scope_images(scope)
    st = ds.stats(imgs)
    steps = []

    def step(key, label, done, detail):
        steps.append({"key": key, "label": label, "done": bool(done), "detail": detail})
    step("data", "Dataset", imgs, f"{len(imgs)} image(s)" if imgs else "no images yet - upload or import them")
    open_ = st["unannotated"] + st["invalid"]
    step("annotation", "Annotation", imgs and not open_,
         f"{st['annotated']} annotated, {st['negative']} without packets" + (
             f", {st['unannotated']} to annotate" if st["unannotated"] else "") +
         (f", {st['invalid']} need correction" if st["invalid"] else ""))
    srev = ds.latest_split_revision(scope)
    owned = [m for m in imgs if ds.owner_of(m) == scope]
    recorded = owned and all((m.get("provenance") or {}).get("split_source") for m in owned)
    versions = ds.versions_of(scope)
    split_done = bool(srev) or bool(recorded) or any(v["trainable"] for v in versions)
    step("split", "Split", split_done and st["per_split"].get("val", 0) > 0,
         f"split revision r{srev['revision']}" if srev else "split recorded at import (source split)" if recorded
         else "not split for this product yet")
    trainable = [v for v in versions if v["trainable"]]
    vnums = {v["version"] for v in versions}
    models = [m for m in p.models.list_models() if (m.get("origin") or {}).get("dataset_version") in vnums]
    step("version", "Dataset version", trainable,
         f"v{trainable[-1]['version']} (trainable)" if trainable else
         f"v{versions[-1]['version']} - not trainable" if versions else "no dataset version yet")
    step("training", "Training", models, f"{models[0]['name']} v{models[0]['version']}" if models else
         "no model trained on this product's data yet")
    ev = None
    for m in models:
        for e in p.evaluation.list_evaluations(model_id=m["id"]):
            sc = e.get("scope") or {}
            if (sc.get("product_id"), sc.get("variant_id")) == scope or sc.get("version") in vnums:
                ev = e if ev is None or e["finished_at"] > ev["finished_at"] else ev
    ev_status = ev and (ev.get("acceptance") or {}).get("status")
    step("evaluation", "Evaluation", ev_status in ("PASS", "PASS_WITH_WARNINGS"),
         EVAL_TEXT.get(ev_status, ev_status) if ev else "not evaluated yet")
    try:
        res = p.inspection.resolve(pid, vid)
        ready, msg = res["ready"], res["message"]
    except Exception as e:                       # never break the status page
        ready, msg = False, str(e)
    if not imgs:
        head = "Needs data"
    elif open_:
        head = "Annotation in progress"
    elif not steps[2]["done"]:
        head = "Ready to split"
    elif not models:
        head = "Ready to train"
    elif not ev:
        head = "Training completed"
    else:
        head = EVAL_TEXT.get(ev_status, "Evaluation recorded")
    return {"product_id": pid, "variant_id": vid, "label": p.catalog.variant_label(pid, vid), "status": head,
            "steps": steps, "classes": ds.variant_classes(pid, vid),
            "inspection": {"ready": ready, "status": "Ready for inspection" if ready else "Configuration unavailable",
                           "message": msg},
            "evaluation_id": ev and ev["id"]}
