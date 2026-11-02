"""Lifecycle status: what each product variant / revision / appearance still needs before production use.

Next-step logic per variant (latest non-superseded revision):
  DRAFT                 -> edit, then submit for verification
  PENDING_VERIFICATION  -> model lacks classes / appearance needs retraining -> RETRAINING REQUIRED
                           appearance pending verification                     -> TEST EXISTING MODEL ON NEW APPEARANCE
                           otherwise                                           -> RUN RECIPE EVALUATION, then verify
  VERIFIED              -> release (with the deployed model it was verified with)
  ACTIVE                -> in production (warnings if the deployed model changed or appearance revisions are open)
"""
from .. import tasktypes
from .catalog import ACTIVE, APP_PENDING, APP_RETRAIN, DRAFT, PENDING, SUPERSEDED, VERIFIED


class WorkflowService:
    def __init__(self, catalog, datasets, registry, evaluations):
        self.catalog, self.datasets, self.registry, self.evaluations = catalog, datasets, registry, evaluations

    def revision_needs(self, revision, model=None):
        """Issues blocking a revision with the given (default: deployed, of the revision's task type) model."""
        task = tasktypes.task_of(revision)
        model = model if model is not None else self.registry.deployed_model(task)
        out = []
        if model is None:
            out.append({"kind": "model", "message": f"no deployed {task} model"})
        else:
            if model.get("task_type", "detection") != task:
                out.append({"kind": "retrain", "message": f"the deployed model is a {model.get('task_type')} model; "
                            f"this recipe is a {task} task - a {task} model is needed"})
            for c in self.registry.missing_classes(model, self.catalog.required_classes(revision)):
                out.append({"kind": "retrain", "message": f"deployed model cannot output {c}: collect + annotate "
                            "images, train a candidate"})
        for pt in self.catalog.packet_types_in_revision(revision):
            cur = next(a for a in pt["appearance_revisions"] if a["rev"] == pt["current_appearance"])
            if cur["status"] == APP_PENDING:
                out.append({"kind": "appearance", "message": f"{pt['code']} {pt['name']}: appearance r{cur['rev']} "
                            "not verified - evaluate the deployed model on images of it"})
            elif cur["status"] == APP_RETRAIN:
                out.append({"kind": "retrain", "message": f"{pt['code']} {pt['name']}: appearance r{cur['rev']} needs "
                            "retraining"})
        return out

    def variant_status(self, product, variant, model=None):
        revs = self.catalog.list_revisions(product["id"], variant["id"])
        active = next((r for r in reversed(revs) if r["status"] == ACTIVE), None)
        open_revs = [r for r in revs if r["status"] in (DRAFT, PENDING, VERIFIED)]
        latest = open_revs[-1] if open_revs else active
        task = tasktypes.task_of(latest)
        model = model if model is not None else self.registry.deployed_model(task)
        needs = self.revision_needs(latest, model) if latest else []
        if latest is None:
            step, level = "Create the first recipe revision", "warning"
        elif latest["status"] == DRAFT:
            step, level = f"r{latest['revision']} draft: complete and submit for verification", "warning"
        elif latest["status"] == PENDING:
            if any(n["kind"] == "retrain" for n in needs):
                step, level = f"r{latest['revision']}: retraining required", "error"
            elif any(n["kind"] == "appearance" for n in needs):
                step, level = f"r{latest['revision']}: verify new appearance with the existing model", "warning"
            elif any(n["kind"] == "model" for n in needs):
                step, level = "deploy an approved model", "error"
            else:
                step, level = f"r{latest['revision']}: run recipe evaluation and verify", "warning"
        elif latest["status"] == VERIFIED:
            ver_model = (latest.get("verification") or {}).get("model_id")
            if model and ver_model != model["id"]:
                step, level = f"r{latest['revision']}: re-verify with the deployed model", "warning"
            else:
                step, level = f"r{latest['revision']}: verified - release to production", "info"
        else:
            if needs:
                step, level = "in production - attention: " + needs[0]["message"], "warning"
            else:
                step, level = "in production", "ok"
        n_images = len(self.datasets.list_images(product_id=product["id"], variant_id=variant["id"]))
        return {"product": product, "variant": variant, "active": active, "latest": latest, "needs": needs,
                "next_step": step, "level": level, "images": n_images, "task_type": task,
                "model_supports_active": bool(active and model and not self.registry.compatibility(
                    model, self.catalog.required_classes(active), tasktypes.task_of(active)))}

    def tasks(self):
        return [self.variant_status(p, v) for p, v in self.catalog.variants()]

    def attention(self):
        """Dashboard list: revisions needing verification/retraining and open appearance revisions."""
        out = []
        for t in self.tasks():
            if t["level"] in ("warning", "error") or (t["latest"] and t["latest"]["status"] == VERIFIED):
                out.append({"level": t["level"], "text": f"{t['product']['name']} / {t['variant']['name']}: "
                            f"{t['next_step']}", "product_id": t["product"]["id"], "variant_id": t["variant"]["id"]})
        for pt in self.catalog.list_packet_types():
            for a in pt["appearance_revisions"]:
                if a["status"] in (APP_PENDING, APP_RETRAIN):
                    out.append({"level": "error" if a["status"] == APP_RETRAIN else "warning",
                                "text": f"Packet {pt['code']} {pt['name']}: appearance r{a['rev']} "
                                        f"({a['description']}) - {a['status'].replace('_', ' ')}",
                                "packet_type_id": pt["id"]})
        for m in self.registry.list_models():
            if m["status"] == "candidate":
                ev = m["evaluations"][-1] if m["evaluations"] else None
                txt = "not evaluated yet" if ev is None else ("last evaluation passed - decide approve/reject"
                                                              if ev["passed"] else "last evaluation failed")
                out.append({"level": "info", "text": f"Candidate {m['name']} v{m['version']}: {txt}",
                            "model_id": m["id"]})
        return out

    def _recipes(self, task_type):
        """Non-superseded recipe revisions of one task type."""
        out = []
        for p, v in self.catalog.variants():
            for r in self.catalog.list_revisions(p["id"], v["id"]):
                if r["status"] != SUPERSEDED and tasktypes.task_of(r) == task_type:
                    out.append((p, v, r))
        return out

    def training_classes(self, task_type="detection"):
        """Class list for a new dataset version / candidate of a task type: the deployed model's classes in their
        order (keeps class ids stable and the live engine compatible), then recipe classes it lacks, then annotated
        defect classes (detection)."""
        model = self.registry.deployed_model(task_type)
        if model is None:                                   # nothing deployed yet: keep the newest model's class order
            same = [m for m in self.registry.list_models() if m.get("task_type", "detection") == task_type]
            approved = [m for m in same if m["status"] == "approved"]
            model = (approved or same or [None])[0]
        out = list(model["classes"]) if model else []
        for _, _, r in self._recipes(task_type):
            for c in self.catalog.required_classes(r):
                if c not in out:
                    out.append(c)
        if task_type == "detection":
            annotated = set(self.datasets.stats()["per_class"])
            for c in self.catalog.list_classes():
                if c["kind"] == "defect" and c["name"] in annotated and c["name"] not in out:
                    out.append(c["name"])
        return out

    def readiness_context(self, task_type="detection"):
        variants, seen = [], set()
        for p, v, _ in self._recipes(task_type):
            if (p["id"], v["id"]) not in seen:
                seen.add((p["id"], v["id"]))
                variants.append((p["id"], v["id"], f"{p['name']} / {v['name']}"))
        return variants, (self.datasets.retrain_appearances() if task_type == "detection" else [])
