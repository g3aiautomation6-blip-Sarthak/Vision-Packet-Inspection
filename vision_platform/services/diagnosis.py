"""Failure diagnosis, guided retraining and candidate comparison - evidence-based, read-only.

diagnose(evaluation)  For every failed acceptance criterion / missing evidence item: WHY, from the evaluation's own
                      evidence (error breakdown per class, confusions, confidences of near misses, localisation),
                      the model's training data (instances + capture sessions per class in its dataset version),
                      its training metrics and preprocessing. Each finding has a CATEGORY:
                         data           too few / too uniform examples (missed objects, train-vs-held-out gap)
                         annotation     probable label / class-mapping defects (confident "wrong" predictions)
                         model          look-alike confusion the architecture does not resolve
                         configuration  operating point / class list (objects seen below the threshold, a class
                                        the model never outputs, training / inference image size mismatch)
                         inference      preprocessing / input differences between training and inference
                         evidence       not enough held-out data to decide - not a model defect
                      and recommendations with links. Not every failure is "more data": the categories follow
                      the evidence. Nothing is changed, no threshold is touched.
next_actions()        the guided loop: inspect failures -> correct annotations / import data -> revalidate ->
                      new dataset version -> train a candidate -> compare -> evaluate held-out -> approve / reject
                      (approval only through the unchanged gates; nothing is deployed automatically)
compare()             candidate vs previous candidate vs deployed baseline on the SAME held-out scope, + lineage
"""
from statistics import median

from .. import tasktypes


class DiagnosisService:
    def __init__(self, evaluation, registry, datasets, catalog, requirements):
        self.evaluation, self.registry, self.datasets = evaluation, registry, datasets
        self.catalog, self.req = catalog, requirements

    # ------------------------------------------------------------------ helpers
    def _version_stats(self, model):
        """{class: {train, sessions_train}} of the dataset version the model was trained on (None if unknown)."""
        dv = (model.get("origin") or {}).get("dataset_version")
        if dv is None:
            return None, None
        try:
            v = self.datasets.get_version(dv)
        except Exception:
            return None, dv
        rows = {r["class"]: r for r in (v.get("readiness") or {}).get("class_table") or []}
        if rows:
            return {c: {"train": r["train"], "sessions_train": r.get("sessions_train")} for c, r in rows.items()}, dv
        out = {}
        for it in v["images"]:
            if it["split"] != "train":
                continue
            m = self.datasets.get_meta(it["id"])
            if "annotation_revision" in it:
                cl = [b["class_name"] for b in self.datasets.version_annotation(it)["boxes"]]
            else:
                cl = [it.get("label")]
            for c in cl:
                o = out.setdefault(c, {"train": 0, "sessions": set()})
                o["train"] += 1
                o["sessions"].add(self.datasets.session_of(m))
        return {c: {"train": o["train"], "sessions_train": len(o["sessions"])} for c, o in out.items()}, dv

    # ------------------------------------------------------------------ diagnosis
    def diagnose(self, eval_id):
        e = self.evaluation.get(eval_id)
        model = self.registry.get_model(e["model_id"])
        task = e.get("task_type") or "detection"
        acc = e["acceptance"]
        bd = e.get("error_breakdown")
        approximate = False
        if bd is None:                    # report written before error causes were recorded: rebuild from outcomes
            from .evaluation import error_breakdown
            bd, approximate = {}, True
            for x in e.get("per_image") or []:
                error_breakdown(bd, x.get("outcomes") or [], [], (e.get("params") or {}).get("iou") or 0.5,
                                x["image_id"])
        pc = e.get("per_class") or {}
        vstats, dv = self._version_stats(model)
        findings = []

        def add(criterion, category, title, evidence, recs, classes=(), examples=(), severity="error"):
            findings.append({"criterion": criterion, "category": category, "title": title, "evidence": evidence,
                             "recommendations": recs, "classes": list(classes), "examples": list(examples)[:12],
                             "severity": severity})

        failed_classes = {}
        # precision_recall_balance_v1: a FAIL, and a class with ground truth the model never reports (precision 0/0
        # -> NOT EVALUATED) are both detector problems to diagnose - in the order the classes were judged
        bal = [g for g in acc.get("gates", []) if g.get("balance") and (
            g["status"] == "fail" or (g["balance"]["status"] == "not_evaluated" and g["balance"]["gt"] > 0))]
        bal_details = {g["detail"] for g in bal}
        for g in bal:
            failed_classes.setdefault(g["balance"]["class"], []).append(g["detail"])
        for f in acc.get("failures", []):
            if f in bal_details:
                continue
            c = f.split(":")[0].strip()
            failed_classes.setdefault(c, []).append(f)
        if approximate:
            add("diagnosis precision", "evidence", "approximate diagnosis (older evaluation report)",
                ["this report predates the per-class error causes: misses cannot be split into 'below threshold' / "
                 "'localisation' / 'not detected' (all counted as not detected)"],
                ["re-run the evaluation for a complete diagnosis"], severity="warning")
        for item in acc.get("missing_evidence", []):
            if item in bal_details:
                continue
            add(item, "evidence", "held-out evidence missing", [item],
                ["collect held-out images / recorded cycles from capture sessions NOT used for training (the gate "
                 "cannot be decided on the data that exists - this is not a model defect)"],
                severity="blocker")
        # ---- global: preprocessing / operating point parity
        tr_imgsz = ((model.get("origin") or {}).get("params") or {}).get("imgsz")
        inf_imgsz = (e.get("params") or {}).get("inference", {}).get("imgsz")
        if task == "detection" and tr_imgsz and inf_imgsz and int(tr_imgsz) != int(inf_imgsz):
            add("inference configuration", "inference", "training and inference image size differ",
                [f"trained at imgsz {tr_imgsz}, evaluated / inspected at imgsz {inf_imgsz}"],
                ["evaluate (and inspect) at the training image size, or retrain at the inference size - objects "
                 "appear at a different scale than learned"], severity="warning")
        from .diagnostics import best_epoch_record
        tm = best_epoch_record(model)
        for c, fails in failed_classes.items():
            b = bd.get(c) or {}
            p = pc.get(c) or {}
            if c in ("recipe verdict accuracy", "no held-out evaluation data") or c.endswith("false PASS verdict(s) (max 0)"):
                continue
            gt = p.get("gt", 0)
            errs = {"not detected": b.get("not_detected", 0), "below threshold": b.get("below_threshold", 0),
                    "localisation": b.get("localisation", 0), "wrong class": sum((b.get("wrong_class") or {}).values())}
            fps = {"background": b.get("fp_background", 0),
                   "confused from other classes": sum((b.get("fp_confused_from") or {}).values()),
                   "duplicate / mis-placed": b.get("fp_localisation_or_duplicate", 0)}
            ev = [f"{c}: {gt} held-out instance(s), precision {p.get('precision')}, recall {p.get('recall')}",
                  "misses: " + ", ".join(f"{k} {v}" for k, v in errs.items()),
                  "false positives: " + ", ".join(f"{k} {v}" for k, v in fps.items())]
            ex = lambda k: (b.get("examples") or {}).get(k, [])                            # noqa: E731
            vs = (vstats or {}).get(c)
            if vs is not None:
                ev.append(f"trained on {vs['train']} instance(s) from {vs['sessions_train']} capture session(s) "
                          f"(dataset v{dv})")
            q = self.req.for_class(c, task)
            if any("insufficient evidence" in f for f in fails):
                add(fails[0], "evidence", f"{c}: too few held-out instances to judge", ev,
                    [f"add held-out {c} examples from new capture sessions (need {q['acceptance']['min_eval_instances']})"],
                    [c])
                continue
            if any("not detectable" in f for f in fails) or c not in model["classes"]:
                add(fails[0], "configuration", f"{c}: the model has no output for this class", ev,
                    ["train a candidate whose class list includes it (check the dataset version's class list and the "
                     "class mapping)"], [c])
                continue
            n_err = sum(errs.values())
            if gt and b.get("correct", 0) == 0 and errs["wrong class"] == 0 and (vs is None or vs["train"] == 0):
                add(fails[0], "configuration", f"{c}: never predicted and absent from the model's training data", ev,
                    ["check the class mapping of the dataset version (the class may have been dropped or renamed on "
                     "export) and the readiness 'class mapping' check"], [c])
                continue
            if n_err:
                top = max(errs, key=errs.get)
                share = errs[top] / n_err
                if top == "wrong class" and share >= 0.4:
                    conf_with = max(b["wrong_class"], key=b["wrong_class"].get)
                    confident = [o for x in e.get("per_image", []) for o in x["outcomes"]
                                 if o["outcome"] == "wrong_class" and o["gt"] == c and (o.get("conf") or 0) >= 0.85]
                    if len(confident) >= max(2, 0.5 * errs["wrong class"]):
                        add(fails[0], "annotation", f"{c}: often predicted as {conf_with} with HIGH confidence", ev + [
                            f"{len(confident)} of {errs['wrong class']} confusions at confidence >= 0.85"],
                            ["review these images first: a confident, consistent 'wrong' class is a typical sign of a "
                             "label or class-mapping error (Open in annotation); correct only what is actually wrong"],
                            [c, conf_with], [x["image_id"] for x in e.get("per_image", []) if any(
                                o["outcome"] == "wrong_class" and o["gt"] == c and (o.get("conf") or 0) >= 0.85
                                for o in x["outcomes"])])
                    else:
                        recs = [f"collect contrastive examples of {c} and {conf_with} (same positions / lighting, "
                                "different sessions)", "inspect the confused examples to rule out label errors"]
                        if c not in set(self.catalog.specialist_aliases()):
                            recs.append("compare a supported alternative: an identity specialist for the look-alike "
                                        "pair, or another detector architecture, evaluated as a separate candidate")
                        add(fails[0], "model", f"{c}: confused with {conf_with} (look-alike)", ev, recs, [c, conf_with],
                            ex(f"wrong_class:{conf_with}"))
                elif top == "below threshold" and share >= 0.4:
                    confs = b.get("below_threshold_confs") or []
                    add(fails[0], "configuration", f"{c}: found, but below the operating confidence", ev + [
                        f"{errs['below threshold']} miss(es) detected at confidence median "
                        f"{median(confs) if confs else '?'} < {e['params'].get('conf')}"],
                        ["the model does respond: more varied training examples usually raise its confidence",
                         "a threshold change may ONLY be tested as a separately evaluated experiment on independent "
                         "held-out data - never by lowering the gate to make this evaluation pass"],
                        [c], ex("below_threshold"))
                elif top == "localisation" and share >= 0.4:
                    add(fails[0], "annotation", f"{c}: found, but the box does not match the ground truth", ev,
                        ["check that boxes of this class are drawn consistently (tight vs. loose, whole packet vs. "
                         "visible part) across sessions", "check the training / inference image size"],
                        [c], ex("localisation"))
                else:
                    gap = tm.get("recall")
                    thin = vs is not None and (vs["sessions_train"] or 0) < max(3, q["readiness"]["min_train_sessions"])
                    rec_t = (q.get("recommended") or {}).get("train")
                    few = vs is not None and rec_t and vs["train"] < rec_t
                    title = f"{c}: not detected on held-out images"
                    evx = list(ev)
                    if gap is not None:
                        evx.append(f"training-time validation recall {gap:.2f} vs held-out recall {p.get('recall')}: "
                                   + ("large gap -> poor generalisation" if p.get("recall") is not None and
                                      gap - (p.get("recall") or 0) > 0.3 else "no large gap"))
                    if thin or few:
                        add(fails[0], "data", title + " - too little / too uniform training data", evx,
                            [f"collect {c} examples from NEW capture sessions (other positions, orientations, "
                             "backgrounds, lighting)" + (f"; recommended {rec_t} training instances" if rec_t else ""),
                             "group them by capture session so the split keeps them independent"],
                            [c], ex("not_detected"))
                    else:
                        add(fails[0], "model", title + " although its training data is broad", evx,
                            ["inspect the misses for a pattern (size, occlusion, lighting)",
                             "compare a supported alternative model / larger input size as a separate candidate",
                             "check inference preprocessing against training"], [c], ex("not_detected"))
            if any("precision" in f for f in fails) and sum(fps.values()) and (p.get("precision") or 0) < (
                    p.get("recall") or 0):
                top = max(fps, key=fps.get)
                if top == "background":
                    add(fails[-1], "data", f"{c}: false detections on background", ev,
                        ["add confirmed-negative images (scenes without the object) and background variety"],
                        [c], ex("fp_background"))
                elif top == "duplicate / mis-placed":
                    add(fails[-1], "annotation", f"{c}: duplicate or mis-placed boxes", ev,
                        ["check overlapping objects are annotated one box each; check NMS / agnostic NMS settings in a "
                         "separate experiment"], [c], ex("fp_localisation_or_duplicate"))
                else:
                    src = max(b["fp_confused_from"], key=b["fp_confused_from"].get)
                    add(fails[-1], "model", f"{c}: predicted for {src} objects (look-alike)", ev,
                        [f"collect contrastive examples of {c} and {src}; inspect for label errors"], [c, src])
        covered = {c for x in findings for c in x["classes"]}
        for c, fails in failed_classes.items():
            if c in pc and c not in covered:                  # never drop a failed criterion silently
                add(fails[0], "model", f"{c}: failed, cause not determined from the recorded evidence",
                    [f"{c}: {pc[c]}", *fails], ["inspect its failed examples (Per image tab) and re-run the evaluation"],
                    [c])
        for f in acc.get("failures", []):
            if f.startswith("recipe verdict accuracy") or "false PASS" in f:
                add(f, "configuration" if "false PASS" not in f else "model", "recipe verdicts disagree with the truth",
                    [f, f"per scenario: {e.get('per_scenario')}"],
                    ["inspect the failed scenarios (Failed scenarios tab); most verdict errors follow from the class "
                     "errors above"], severity="error")
        cats = {}
        for x in findings:
            cats[x["category"]] = cats.get(x["category"], 0) + 1
        return {"evaluation_id": eval_id, "model_id": model["id"], "status": acc.get("status"), "task_type": task,
                "findings": findings, "categories": cats, "approximate": approximate, "next_actions": self.next_actions(e, model, findings, dv),
                "note": "Diagnosis is derived from this evaluation's evidence; it recommends, it never changes data, "
                        "thresholds or models. More images help readiness but cannot guarantee a pass."}

    def next_actions(self, e, model, findings, dv):
        cats = {f["category"] for f in findings}
        ex = []
        for f in findings:
            ex += [i for i in f["examples"] if i not in ex]
        steps = [{"step": 1, "action": "Inspect the failed examples", "link": f"/evaluation#id={e['id']}",
                  "why": f"{len(e.get('failures', []))} failed image(s); per-image diagnosis shows each error"}]
        if "annotation" in cats or "configuration" in cats:
            steps.append({"step": 2, "action": "Correct annotations / class mapping where they are actually wrong",
                          "link": "/annotation#" + ("ids=" + ",".join(ex[:200]) if ex else ""),
                          "why": "findings point to label, box or class-mapping defects"})
        if "data" in cats or "evidence" in cats or "model" in cats:
            steps.append({"step": 3, "action": "Import new data from new capture sessions", "link": "/datasets#tab=import",
                          "why": "classes with too little / too uniform data or missing held-out evidence"})
        steps += [
            {"step": 4, "action": "Revalidate the dataset (readiness) and create a new dataset version",
             "link": "/datasets#tab=readiness&recheck=1", "why": "every repair is recalculated; only a passing version trains"},
            {"step": 5, "action": "Train a new candidate (preflight shows blockers and warnings)",
             "link": "/training", "why": f"previous candidate: {model['name']} v{model['version']} (dataset v{dv})"},
            {"step": 6, "action": "Compare it with this candidate and the deployed baseline on the same held-out scope",
             "link": f"/models#{model['id']}", "why": "same images, same gates - lineage is kept"},
            {"step": 7, "action": "Evaluate on independent held-out data, then approve or reject",
             "link": "/evaluation", "why": "approval only when every quality and evidence gate passes (unchanged "
                                          "criteria); nothing is deployed automatically"}]
        return steps

    # ------------------------------------------------------------------ lineage + comparison
    def lineage(self, model_id):
        """[model, its base, the base's base, ...] with dataset versions."""
        out, seen, mid = [], set(), model_id
        while mid and mid not in seen:
            seen.add(mid)
            try:
                m = self.registry.get_model(mid)
            except Exception:
                break
            o = m.get("origin") or {}
            out.append({"id": m["id"], "name": m["name"], "version": m["version"], "status": m["status"],
                        "adapter": m.get("adapter"), "dataset_version": o.get("dataset_version"),
                        "base": (o.get("base") or {}).get("model_id") or (o.get("base") or {}).get("weights"),
                        "created_at": m["created_at"]})
            mid = (m.get("lineage") or {}).get("base_model_id") or (o.get("base") or {}).get("model_id")
        return out

    def compare(self, model_id, version=None, others=None):
        """Candidate vs previous candidate (same task, lower version) vs deployed baseline on the SAME dataset-version
        scope (latest evaluation of each). Missing evaluations are reported, never estimated."""
        cand = self.registry.get_model(model_id)
        task = cand.get("task_type", "detection")
        if version is None:
            version = (cand.get("origin") or {}).get("dataset_version")
        if others is None:
            others = []
            prev = [m for m in self.registry.list_models() if m.get("task_type", "detection") == task
                    and m["version"] < cand["version"] and m["id"] != model_id]
            if prev:
                others.append(prev[0]["id"])
            dep = self.registry.deployed_model(task)
            if dep and dep["id"] != model_id and dep["id"] not in others:
                others.append(dep["id"])
        rows = []
        for mid in [model_id] + list(others):
            m = self.registry.get_model(mid)
            evs = [e for e in self.evaluation.list_evaluations(model_id=mid, scope_type="dataset_version")
                   if version is not None and int(e["scope"].get("version", -1)) == int(version)]
            e = evs[0] if evs else None
            role = "candidate" if mid == model_id else ("deployed baseline" if self.registry.deployed_model(task)
                                                       and self.registry.deployed_model(task)["id"] == mid
                                                       else "previous candidate")
            rows.append({"model_id": mid, "name": m["name"], "version": m["version"], "status": m["status"],
                         "role": role, "evaluation_id": e and e["id"],
                         "acceptance": e and e["acceptance"]["status"],
                         "images": e and e["summary"]["images"],
                         "inputs": e and sorted(x["id"] for x in e["inputs"]["images"]),
                         "per_class": e and {c: {k: v.get(k) for k in ("gt", "precision", "recall")}
                                             for c, v in e["per_class"].items()},
                         "lineage": self.lineage(mid)})
        have = [r for r in rows if r["inputs"] is not None]
        same = len({tuple(r["inputs"]) for r in have}) <= 1
        for r in rows:
            r.pop("inputs")
        return {"task_type": task, "dataset_version": version, "rows": rows, "same_held_out_images": same,
                "missing": [r["model_id"] for r in rows if r["evaluation_id"] is None],
                "note": None if same else "the latest evaluations used DIFFERENT held-out images (e.g. a model's own "
                                         "training images are excluded): compare per class with care"}
