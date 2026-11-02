"""Change-impact assessment: when a product / variant / recipe (classes, quantities, outcomes, rules, task type) or a
packet appearance changes, do the deployed model, the identity specialist and the dataset still cover it?

Every finding is one of six recommendations (the most severe one is the overall decision):

    retrain             Retraining or model replacement  - the deployed model of the task type cannot output a
                                                           required class, or serves another task type
    collect_data        Additional data collection       - too few (independent) training / held-out examples to
                                                           retrain or to prove the change
    fix_annotations     Annotation / dataset correction  - invalid or incomplete labels on the relevant images
    specialist_update   Specialist-model update          - a class bound to the identity specialist changed (new
                                                           binding, new appearance): re-check / retrain the specialist
    blocked_evidence    Blocked pending evidence         - the model may well cope, but held-out evidence (instances,
                                                           sessions, scenarios, a new quantity, a new appearance) is
                                                           missing - nothing is assumed
    config_only         Configuration-only update        - only rules / quantities / outcomes within what the deployed
                                                           model and the existing held-out evidence already cover

Configuration never gives a model a new capability, and a change is never assumed to need retraining: the
decision follows from the model's declared capability (task type + classes), the dataset and the evidence gates
(vision_platform.requirements). Read-only - nothing is changed.
"""
from .. import tasktypes
from .catalog import APP_PENDING, APP_RETRAIN, SUPERSEDED

KINDS = {
    "retrain": "Retraining or model replacement",
    "collect_data": "Additional data collection",
    "fix_annotations": "Annotation or dataset correction",
    "specialist_update": "Specialist-model update",
    "blocked_evidence": "Blocked pending evidence",
    "config_only": "Configuration-only update",
}
SEVERITY = list(KINDS)                     # most severe first


class ImpactService:
    def __init__(self, catalog, datasets, registry, evaluation, requirements, specialist_bound=None):
        self.catalog, self.datasets, self.registry = catalog, datasets, registry
        self.evaluation, self.req = evaluation, requirements
        self.specialist_bound = specialist_bound or (lambda: set())

    # ------------------------------------------------------------------ helpers
    def _baseline(self, pid, vid, rev_no=None):
        revs = self.catalog.list_revisions(pid, vid)
        act = [r for r in revs if r["status"] == "active" and (rev_no is None or r["revision"] != rev_no)]
        return act[-1] if act else None

    def _diff(self, base, cand):
        bq = {p["class_name"]: p.get("expected_qty") for p in (base or {}).get("packets", [])}
        cq = {p["class_name"]: p.get("expected_qty") for p in cand["packets"]}
        bo = {p["class_name"]: p.get("outcome") for p in (base or {}).get("packets", [])}
        co = {p["class_name"]: p.get("outcome") for p in cand["packets"]}
        return {"new_variant": base is None,
                "task_changed": base is not None and tasktypes.task_of(base) != tasktypes.task_of(cand),
                "added": sorted(set(cq) - set(bq)), "removed": sorted(set(bq) - set(cq)),
                "qty_up": {c: (bq[c], cq[c]) for c in cq if c in bq and cq[c] and bq[c] and cq[c] > bq[c]},
                "qty_down": {c: (bq[c], cq[c]) for c in cq if c in bq and cq[c] and bq[c] and cq[c] < bq[c]},
                "outcome_changed": {c: (bo[c], co[c]) for c in co if c in bo and co[c] != bo[c]},
                "rules_changed": base is not None and base.get("rules") != cand.get("rules")}

    def _class_data(self, classes, task, pid, vid, model):
        """Per class: usable train instances / sessions (whole dataset) and HELD-OUT instances / sessions / max
        quantity per image for this variant (images the model never trained on). Plus label problems."""
        names = set(self.catalog.class_names())
        out = {c: {"train": 0, "train_sessions": set(), "heldout": 0, "heldout_sessions": set(), "max_qty": 0}
               for c in classes}
        bad, scen_items = [], []
        trained = self.registry.training_image_sha1(model["id"]) if model else set()
        for m in self.datasets.list_images():
            if task == "detection":
                a = self.datasets.get_annotation(m["id"])
                if not a:
                    continue
                if self.datasets.annotation_issues(m, a, names) or self.datasets.completeness_issues(m, a):
                    if any(b["class_name"] in out for b in a["boxes"]) or \
                            (m.get("product_id"), m.get("variant_id")) == (pid, vid):
                        bad.append(m["id"])
                    continue
                cnt = {}
                for b in a["boxes"]:
                    cnt[b["class_name"]] = cnt.get(b["class_name"], 0) + 1
            else:
                lab = self.datasets.get_label(m["id"])
                if not lab:
                    continue
                if lab["label"] not in names:
                    bad.append(m["id"])
                    continue
                cnt = {lab["label"]: 1}
            heldout = m["split"] != "train" and m["sha1"] not in trained and \
                (m.get("product_id"), m.get("variant_id")) == (pid, vid)
            if heldout:
                scen_items.append((m, cnt))
            for c, n in cnt.items():
                if c not in out:
                    continue
                if m["split"] == "train":
                    out[c]["train"] += n
                    out[c]["train_sessions"].add(self.datasets.session_of(m))
                if heldout:
                    out[c]["heldout"] += n
                    out[c]["heldout_sessions"].add(self.datasets.session_of(m))
                    out[c]["max_qty"] = max(out[c]["max_qty"], n)
        for c in out.values():
            c["train_sessions"], c["heldout_sessions"] = len(c["train_sessions"]), len(c["heldout_sessions"])
        return out, bad, scen_items

    def _scenarios(self, cand, task, items):
        from .rules import evaluate_counts
        have = {k: 0 for k in tasktypes.get(task).scenarios}
        for _, cnt in items:
            if task == "detection":
                r = evaluate_counts(self.catalog.expected_counts(cand), cnt, cand["rules"]["fail_on_unexpected"],
                                    optional=cand["rules"].get("optional"))
                have["pass"] += r["result"] == "PASS"
                have["missing"] += bool(r["missing"])
                have["duplicate"] += bool(r["duplicates"])
            else:
                lab = next(iter(cnt))
                have["pass" if self.catalog.outcomes(cand).get(lab) == "pass" else "fail"] += 1
        return have

    # ------------------------------------------------------------------ main
    def assess_revision(self, pid, vid, rev=None, proposal=None):
        """Impact of revision `rev` (or of a proposal {packets, rules, task_type} validated like a draft) against the
        ACTIVE revision of the variant (none = a new product / variant)."""
        p, v = self.catalog.get_variant(pid, vid)
        if proposal is not None:
            task = tasktypes.require_supported(proposal.get("task_type")).id
            cand = {"product_id": pid, "variant_id": vid, "revision": None, "task_type": task,
                    "packets": self.catalog._validate_packets(proposal.get("packets") or [], task),
                    "rules": self.catalog._validate_rules(proposal.get("rules"))}
        else:
            cand = self.catalog.get_revision(pid, vid, rev)
        task = tasktypes.task_of(cand)
        base = self._baseline(pid, vid, cand.get("revision"))
        diff = self._diff(base, cand)
        model = self.registry.deployed_model(task)
        required = self.catalog.required_classes(cand)
        recs = []

        def add(kind, reason, classes=(), actions=()):
            recs.append({"kind": kind, "label": KINDS[kind], "reason": reason, "classes": list(classes),
                         "actions": list(actions)})

        # 1) model capability (declared task type + classes) - configuration cannot add a class
        missing = []
        if model is None:
            add("retrain", f"no {task} model is deployed", required,
                [f"train (or import) a {task} model, evaluate it and approve it"])
            missing = list(required)
        else:
            if model.get("task_type", "detection") != task:
                add("retrain", f"the deployed model is a {model.get('task_type')} model; this recipe needs {task}",
                    required, [f"train or import a {task} model"])
                missing = list(required)
            else:
                missing = self.registry.missing_classes(model, required)
                if missing:
                    add("retrain", f"the deployed model ({model['name']} v{model['version']}) has no output for "
                        + ", ".join(missing), missing,
                        ["annotate images of the new class(es), create a dataset version, train a candidate"])
        data, bad, scen_items = self._class_data(required, task, pid, vid, model)
        # 2) data needed to (re)train the missing classes
        for c in missing:
            rq = self.req.for_class(c, task)["readiness"]
            d = data[c]
            if d["train"] < rq["min_train_instances"] or d["train_sessions"] < rq["min_train_sessions"]:
                add("collect_data", f"{c}: {d['train']} training instance(s) in {d['train_sessions']} capture "
                    f"session(s) - the profile needs {rq['min_train_instances']} in {rq['min_train_sessions']}", [c],
                    [f"capture and annotate more {c} images in new sessions (move / turn the objects)"])
        # 3) annotation / dataset correction
        if bad:
            add("fix_annotations", f"{len(bad)} relevant image(s) have invalid or incomplete labels", [],
                ["Datasets > Readiness: open the listed images and correct them (nothing is changed automatically)"])
        # 4) appearance revisions of the recipe's packet types
        for pt in self.catalog.packet_types_in_revision(cand):
            cur = next((a for a in pt["appearance_revisions"] if a["rev"] == pt["current_appearance"]), None)
            if cur and cur["status"] == APP_PENDING and pt["class_name"] not in missing:
                add("blocked_evidence", f"{pt['code']} {pt['name']}: new appearance r{cur['rev']} not verified with "
                    "the deployed model", [pt["class_name"]],
                    ["collect images of the new appearance and run the appearance evaluation"])
            elif cur and cur["status"] == APP_RETRAIN:
                add("retrain", f"{pt['code']} {pt['name']}: appearance r{cur['rev']} needs retraining",
                    [pt["class_name"]], ["annotate images of the new appearance, train a candidate"])
                add("collect_data", f"{pt['code']}: training images of appearance r{cur['rev']} are needed",
                    [pt["class_name"]], ["import + annotate images tagged with the new appearance"])
        # 5) identity specialist
        bound = self.specialist_bound()
        aliases = self.catalog.specialist_aliases()
        for c in required:
            if c in bound and (c in diff["added"] or c in diff["qty_up"]):
                add("specialist_update", f"{c} is checked by the identity specialist and changed in this revision",
                    [c], ["run the specialist check on its labelled boxes (Products > packet type) and evaluate the "
                          "full pipeline; retrain the specialist if it does not separate the class"])
        for pt in self.catalog.packet_types_in_revision(cand):
            cur = next((a for a in pt["appearance_revisions"] if a["rev"] == pt["current_appearance"]), None)
            if pt["class_name"] in bound and cur and cur["status"] in (APP_PENDING, APP_RETRAIN):
                add("specialist_update", f"{pt['class_name']}: new appearance of a specialist-checked class",
                    [pt["class_name"]], ["re-run the specialist check on images of the new appearance"])
        for c, target in aliases.items():
            if c in diff["added"]:
                add("specialist_update", f"{c} newly enters the recipe with a specialist binding ({target})", [c],
                    ["verify the binding with the specialist check before release"])
        # 6) held-out evidence (classes the model has)
        ok_classes = [c for c in required if c not in missing]
        for c in ok_classes:
            q = self.req.for_class(c, task)
            d, need, need_s = data[c], q["evidence"]["min_heldout_instances"], q["evidence"]["min_heldout_sessions"]
            if d["heldout"] < need or d["heldout_sessions"] < need_s:
                add("blocked_evidence", f"{c}: {d['heldout']} held-out instance(s) in {d['heldout_sessions']} session(s) "
                    f"for this variant (profile {q['profile']} needs {need} in {need_s})", [c],
                    [f"add val/test images of {c} tagged with this variant (from sessions not used for training)"])
        for c, (old, new) in diff["qty_up"].items():
            if c in ok_classes and data[c]["max_qty"] < new:
                add("blocked_evidence", f"{c}: quantity {old} -> {new}, but no held-out image shows {new} x {c} - "
                    "counting at this quantity is unproven", [c],
                    [f"add held-out images with {new} x {c} (and with {new - 1} / {new + 1} for missing / duplicate "
                     "cases)"])
        scen = self._scenarios(cand, task, scen_items)
        need_sc = self.req.for_task(task)["evidence"].get("required_scenarios", [])
        lacking = [k for k in need_sc if scen.get(k, 0) < 1]
        if lacking:
            add("blocked_evidence", "held-out scenarios missing for this variant: " + ", ".join(lacking), [],
                ["add val/test images of the missing scenario(s)"])
        # 7) nothing beyond configuration
        if not recs:
            what = []
            if diff["new_variant"]:
                what.append("new variant within the model's classes")
            if diff["qty_down"] or diff["qty_up"]:
                what.append("quantities")
            if diff["outcome_changed"]:
                what.append("outcomes")
            if diff["rules_changed"]:
                what.append("rules")
            if diff["removed"]:
                what.append("removed classes")
            add("config_only", ("configuration change (" + ", ".join(what) + ")" if what else "no change in classes")
                + ": the deployed model outputs every class and the held-out evidence covers the recipe", [],
                ["evaluate the recipe revision with the deployed model, then verify and release"])
        recs.sort(key=lambda r: SEVERITY.index(r["kind"]))
        primary = recs[0]["kind"]
        return {"product": p["name"], "variant": v["name"], "revision": cand.get("revision"), "task_type": task,
                "baseline_revision": base and base["revision"], "diff": diff, "decision": primary,
                "decision_label": KINDS[primary], "recommendations": recs,
                "model": model and {"id": model["id"], "name": model["name"], "version": model["version"],
                                    "task_type": model.get("task_type"), "classes": model["classes"]},
                "class_data": data, "scenarios": scen, "required_scenarios": need_sc}

    def assess_packet_type(self, ptid):
        """Impact of a packet type's current state (e.g. a recorded appearance change) on every recipe using it."""
        out = []
        for p, v in self.catalog.variants():
            for r in self.catalog.list_revisions(p["id"], v["id"]):
                if r["status"] != SUPERSEDED and any(x["packet_type_id"] == ptid for x in r["packets"]):
                    out.append(self.assess_revision(p["id"], v["id"], r["revision"]))
        return out
