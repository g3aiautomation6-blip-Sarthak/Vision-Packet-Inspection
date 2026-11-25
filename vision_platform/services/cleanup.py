"""Dataset cleanup for ONE product variant: keep only chosen classes, drop unannotated images. Preview first, then
apply after confirmation, with a verified workspace backup taken immediately before any change.

Scope: images tagged with the product / variant; optionally also images WITHOUT any product tag (e.g. a YOLO folder
import) - those that are kept are then tagged with the variant. Images of other products / variants are never
touched; frozen dataset versions keep their snapshot (an image they reference is only removed from the working
dataset, never deleted); models are not changed.

Per image in scope:
    keep        valid boxes of kept classes only                      -> unchanged
    strip       kept + other classes                                   -> NEW annotation revision without the others
    remove      no annotation, no valid box, or only other classes     -> deleted permanently (all its records), or
                                                                          only removed from the working dataset when a
                                                                          frozen version / a model's training set uses it
A class outside the kept set is deleted from the catalog when nothing outside the scope still uses it (no other
variant's recipe, no annotation outside the scope); otherwise it stays and is reported.
"""
import hashlib
from pathlib import Path

from ..storage import now_iso, write_json
from .catalog import SUPERSEDED


class CleanupError(ValueError):
    pass


class CleanupService:
    def __init__(self, ws, cfg, catalog, datasets, taxonomy, backup_dir):
        self.ws, self.cfg, self.catalog, self.datasets, self.taxonomy = ws, cfg, catalog, datasets, taxonomy
        self.backup_dir = backup_dir
        self._plans = {}

    def _scope(self, pid, vid, include_untagged):
        out = []
        for m in self.datasets.list_images():
            if (m.get("product_id"), m.get("variant_id")) == (pid, vid):
                out.append((m, False))
            elif include_untagged and not m.get("product_id"):
                out.append((m, True))
        return out

    def _counts(self, metas, classes):
        per = {c: {"train": 0, "val": 0, "test": 0} for c in classes}
        boxes = 0
        for m in metas:
            a = self.datasets.get_annotation(m["id"])
            for b in (a or {}).get("boxes", []):
                boxes += 1
                if b["class_name"] in per:
                    per[b["class_name"]][m["split"]] += 1
        return per, boxes

    def plan(self, pid, vid, keep, include_untagged=False):
        p, v = self.catalog.get_variant(pid, vid)
        names = set(self.catalog.class_names())
        keep = [c for c in dict.fromkeys(keep)]
        bad = [c for c in keep if c not in names]
        if not keep or bad:
            raise CleanupError("choose at least one class to keep" if not keep else f"unknown class(es) {bad}")
        scope = self._scope(pid, vid, include_untagged)
        versions = {v_["version"]: {x["id"] for x in v_["images"]} for v_ in self.datasets.list_versions()}
        trained = set()
        for d in (self.ws.root / "models").glob("model_*"):
            from ..storage import read_json_lenient
            trained |= set(read_json_lenient(d / "training_images.json") or [])
        keep_s = set(keep)
        rows = {"keep": [], "strip": [], "remove": []}
        removed_boxes, other_classes = 0, {}
        for m, untagged in scope:
            a = self.datasets.get_annotation(m["id"])
            valid = []
            if a:
                # validity of what is KEPT: boxes of removed / foreign classes are what cleanup strips, so they do not
                # make the image invalid; a kept box that is broken (outside the image, inverted) still does
                cand = [b for b in a["boxes"] if b["class_name"] in keep_s]
                errs = self.datasets.annotation_issues(m, {"status": "annotated" if cand else a["status"],
                                                           "boxes": cand}, names) if cand else []
                valid = [] if errs else a["boxes"]
            kept = [b for b in valid if b["class_name"] in keep_s]
            others = [b for b in (a or {}).get("boxes", []) if b["class_name"] not in keep_s]
            for b in others:
                other_classes[b["class_name"]] = other_classes.get(b["class_name"], 0) + 1
            in_v = [n for n, ids in versions.items() if m["id"] in ids]
            rec = {"id": m["id"], "name": m["original_name"], "split": m["split"], "untagged": untagged,
                   "versions": in_v, "trained": m["sha1"] in trained,
                   "classes": sorted({b["class_name"] for b in (a or {}).get("boxes", [])}),
                   "annotation_revision": a and a["revision"]}
            if kept:
                if others:
                    rows["strip"].append({**rec, "removed_boxes": len(others)})
                    removed_boxes += len(others)
                else:
                    rows["keep"].append(rec)
            else:
                why = ("no annotation" if not a else "annotation invalid" if a and not valid and a["boxes"] else
                       "no boxes" if not (a or {}).get("boxes") else "only removed classes")
                rec["reason"], rec["mode"] = why, ("remove from dataset (kept for frozen version / model lineage)"
                                                   if in_v or rec["trained"] else "delete permanently")
                removed_boxes += len((a or {}).get("boxes", []))
                rows["remove"].append(rec)
        # classes to remove from the catalog: outside the keep set, unused outside the scope afterwards
        scope_ids = {m["id"] for m, _ in scope}
        cls_plan = []
        for c in sorted(names - keep_s):
            outside_boxes = sum(1 for m in self.datasets.list_images(include_archived=True) if m["id"] not in scope_ids
                                for b in (self.datasets.get_annotation(m["id"]) or {}).get("boxes", [])
                                if b["class_name"] == c)
            outside_labels = sum(1 for m in self.datasets.list_images(include_archived=True)
                                 if (self.datasets.get_label(m["id"]) or {}).get("label") == c)
            other_recipes = [f"{pp['name']} / {vv['name']} r{r['revision']}" for pp, vv in self.catalog.variants()
                             for r in self.catalog.list_revisions(pp["id"], vv["id"])
                             if r["status"] != SUPERSEDED and any(x["class_name"] == c for x in r["packets"])]
            used = bool(outside_boxes or outside_labels or other_recipes)
            cls_plan.append({"class": c, "boxes_in_scope": other_classes.get(c, 0), "delete_definition": not used,
                             "kept_because": "; ".join(filter(None, [
                                 f"{outside_boxes} box(es) outside this variant" if outside_boxes else "",
                                 f"{outside_labels} image label(s)" if outside_labels else "",
                                 f"recipes {', '.join(other_recipes)}" if other_recipes else ""])) or None})
        recipe_bad = [r["revision"] for r in self.catalog.list_revisions(pid, vid)
                      if r["status"] != SUPERSEDED and any(x["class_name"] not in keep_s for x in r["packets"])]
        before_metas = [m for m, _ in scope]
        after_metas = [m for m, _ in scope if m["id"] not in {r["id"] for r in rows["remove"]}]
        per_b, boxes_b = self._counts(before_metas, keep)
        plan_id = "cleanup_" + hashlib.sha1(repr((pid, vid, keep, include_untagged, [r["id"] for r in rows["remove"]],
                                                  [r["id"] for r in rows["strip"]])).encode(), usedforsecurity=False).hexdigest()[:16]
        impact_versions = sorted({n for r in rows["remove"] + rows["strip"] for n in r["versions"]})
        plan = {"id": plan_id, "product_id": pid, "variant_id": vid, "label": f"{p['name']} / {v['name']}",
                "keep": keep, "include_untagged": include_untagged,
                "images_in_scope": len(scope), "untagged_in_scope": sum(1 for _, u in scope if u),
                "keep_images": len(rows["keep"]), "strip": rows["strip"], "remove": rows["remove"],
                "boxes_removed": removed_boxes, "boxes_before": boxes_b,
                "remove_permanently": sum(1 for r in rows["remove"] if r["mode"] == "delete permanently"),
                "remove_from_dataset_only": sum(1 for r in rows["remove"] if r["mode"] != "delete permanently"),
                "untagged_to_tag": sum(1 for r in rows["keep"] + rows["strip"] if r["untagged"]),
                "classes": cls_plan, "recipe_revisions_with_other_classes": recipe_bad,
                "frozen_versions_affected": impact_versions,
                "frozen_versions_note": ("frozen version(s) " + ", ".join(f"v{n}" for n in impact_versions) +
                                         " reference affected images: their snapshots are kept unchanged")
                if impact_versions else "no frozen version references an affected image",
                "per_class_before": per_b, "images_after": len(after_metas)}
        self._plans[plan_id] = plan
        return plan

    def apply(self, plan_id, reason):
        plan = self._plans.get(plan_id)
        if plan is None:
            raise CleanupError("unknown or expired cleanup preview - create a new preview")
        if not str(reason or "").strip():
            raise CleanupError("a reason is required")
        fresh = self.plan(plan["product_id"], plan["variant_id"], plan["keep"], plan["include_untagged"])
        if fresh["id"] != plan_id:
            raise CleanupError("the dataset changed since the preview - review the new preview")
        if plan["recipe_revisions_with_other_classes"]:
            raise CleanupError("recipe revision(s) r" + ", r".join(map(str, plan["recipe_revisions_with_other_classes"]))
                               + " of this variant use classes outside the kept set - create a revision with the kept "
                               "classes first")
        # 1) recoverable backup of the whole workspace (dataset, labels, catalog / class mapping, splits, versions)
        from ..backup import create_backup, verify_backup
        bk = create_backup(self.ws.root, self.backup_dir() if callable(self.backup_dir) else self.backup_dir)
        ver = verify_backup(bk["path"])
        if not ver["ok"]:
            raise CleanupError(f"backup verification failed - nothing changed: {ver['problems'][:3]}")
        pid, vid = plan["product_id"], plan["variant_id"]
        keep = set(plan["keep"])
        # 2) strip other-class boxes (new revisions, history kept)
        for r in plan["strip"]:
            a = self.datasets.get_annotation(r["id"])
            self.datasets._write_annotation(r["id"], [b for b in a["boxes"] if b["class_name"] in keep], a["status"],
                                            source=f"cleanup: kept {', '.join(sorted(keep))}")
        # 3) tag kept untagged images with this variant
        kept_untagged = [x["id"] for x in self._kept_untagged(plan)]
        if kept_untagged:
            self.datasets.update_tags(kept_untagged, product_id=pid, variant_id=vid)
        # 4) remove images
        perm = [r["id"] for r in plan["remove"] if r["mode"] == "delete permanently"]
        soft = [r["id"] for r in plan["remove"] if r["mode"] != "delete permanently"]
        if perm:
            self.datasets.delete_images(perm, confirm_lineage=True)
        if soft:
            self.datasets.archive_images(soft, f"cleanup of {plan['label']}: {reason}")
        # 5) class definitions no longer used anywhere
        deleted = []
        for c in plan["classes"]:
            if c["delete_definition"] and c["class"] in self.catalog.class_names():
                u = self.taxonomy.class_usage(c["class"])
                if not u["current_recipes"] and not u["boxes"] and not u["labelled_images"]:
                    self.taxonomy.delete_class(c["class"], f"cleanup of {plan['label']}: {reason}")
                    deleted.append(c["class"])
        self.datasets.reload()
        after = [m for m in self.datasets.list_images() if (m.get("product_id"), m.get("variant_id")) == (pid, vid)]
        per_a, boxes_a = self._counts(after, plan["keep"])
        report = {"at": now_iso(), "plan": {k: v for k, v in plan.items() if k not in ("strip", "remove")},
                  "reason": reason, "backup": {"path": bk["path"], "files": bk["files"], "verified": True},
                  "stripped_images": len(plan["strip"]), "deleted_images": len(perm), "removed_from_dataset": len(soft),
                  "tagged_untagged_images": len(kept_untagged), "deleted_classes": deleted,
                  "images_after": len(after), "boxes_after": boxes_a, "per_class_after": per_a,
                  "zero_in_split": [f"{c} {sp}" for c, x in per_a.items() for sp, n in x.items() if n == 0],
                  "removed": plan["remove"], "stripped": plan["strip"]}
        out = self.datasets.root / "cleanup" / f"cleanup_{now_iso().replace(':', '')}.json"
        write_json(out, report)
        self.ws.audit("dataset.cleanup", f"{pid}/{vid}", reason=reason, backup=bk["path"], report=str(out),
                      deleted=len(perm), archived=len(soft), stripped=len(plan["strip"]), classes=deleted)
        self._plans.pop(plan_id, None)
        report["report_path"] = str(Path(out).relative_to(self.ws.root))
        return report

    def _kept_untagged(self, plan):
        removed = {r["id"] for r in plan["remove"]}
        return [m for m, u in self._scope(plan["product_id"], plan["variant_id"], plan["include_untagged"])
                if u and m["id"] not in removed]
