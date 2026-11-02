"""Class and variant management: usage, rename and delete with every dependent record kept consistent.

Nothing is silently discarded:
  * renaming a class updates every reference - the class list, its packet type, recipe revisions (the class name is
    a denormalised copy next to the packet-type id), requirement sets, annotations and image labels (as NEW
    revisions, history kept) and registered models (their output names are mapped by index; the weights keep the
    names they were trained with, `weights_classes`). Frozen dataset versions keep their snapshot.
  * deleting a class is refused while a current recipe uses it; existing annotations must be explicitly REMAPPED to
    another class or REMOVED (new revisions, history kept) - the caller chooses. Models are not changed (they keep
    the output they were trained with); frozen versions keep their snapshot.
  * deleting a variant is refused while it has an ACTIVE recipe or is the product's only variant; its recipe
    revisions are archived (catalog/archive/), images keep their product tag and lose the variant tag.
"""
import shutil

from ..storage import current_user, now_iso, read_json, read_json_lenient, write_json
from .catalog import ACTIVE, SUPERSEDED, CatalogError


class TaxonomyError(ValueError):
    pass


class TaxonomyService:
    def __init__(self, ws, catalog, datasets, registry, native_specialist_classes=None):
        self.ws, self.catalog, self.datasets, self.registry = ws, catalog, datasets, registry
        self.native = native_specialist_classes or (lambda: set())

    # ------------------------------------------------------------------ class usage
    def class_usage(self, name):
        cls = next((c for c in self.catalog.list_classes() if c["name"] == name), None)
        if cls is None:
            raise TaxonomyError(f"unknown class {name}")
        pt = self.catalog.packet_type_by_class(name)
        recipes = []
        for p, v in self.catalog.variants():
            for r in self.catalog.list_revisions(p["id"], v["id"]):
                if any(x["class_name"] == name for x in r["packets"]):
                    recipes.append({"product": p["name"], "variant": v["name"], "product_id": p["id"],
                                    "variant_id": v["id"], "revision": r["revision"], "status": r["status"]})
        boxes = images = labels = 0
        for m in self.datasets.list_images(include_archived=True):
            a = self.datasets.get_annotation(m["id"])
            n = sum(1 for b in (a or {}).get("boxes", []) if b["class_name"] == name)
            if n:
                boxes += n
                images += 1
            lab = self.datasets.get_label(m["id"])
            if lab and lab["label"] == name:
                labels += 1
        versions = [v["version"] for v in self.datasets.list_versions() if name in v.get("classes", [])]
        deployed = set(self.registry.deployed_ids().values())
        models = [{"id": m["id"], "name": f"{m['name']} v{m['version']}", "status": m["status"],
                   "deployed": m["id"] in deployed} for m in self.registry.list_models() if name in m["classes"]]
        sets = [s["id"] for s in self.catalog.list_requirement_sets() if name in (s.get("class_overrides") or {})]
        current = [r for r in recipes if r["status"] != SUPERSEDED]
        return {"class": name, "kind": cls["kind"], "packet_type": pt and {"id": pt["id"], "code": pt["code"],
                                                                           "name": pt["name"]},
                "recipes": recipes, "current_recipes": current, "annotated_images": images, "boxes": boxes,
                "labelled_images": labels, "dataset_versions": versions, "models": models,
                "requirement_sets": sets,
                "can_delete_directly": not current and not boxes and not labels}

    # ------------------------------------------------------------------ rename class
    def rename_class(self, old, new, reason):
        new = str(new or "").strip()
        if not str(reason or "").strip():
            raise TaxonomyError("a reason is required")
        if not new or any(ch.isspace() for ch in new):
            raise TaxonomyError("the new class name must be a non-empty single word")
        names = self.catalog.class_names()
        if old not in names:
            raise TaxonomyError(f"unknown class {old}")
        if new in names:
            raise TaxonomyError(f"class {new} already exists - remap instead of renaming")
        usage = self.class_usage(old)
        native_binding = old in self.native()
        # 1) class list (+ rename history)
        classes = self.catalog.list_classes()
        for c in classes:
            if c["name"] == old:
                c["name"] = new
                c.setdefault("renamed_from", []).append({"name": old, "at": now_iso(), "by": current_user(),
                                                         "reason": reason})
        write_json(self.catalog.dir / "classes.json", {"classes": classes})
        # 2) packet type (keeps its id; a native specialist binding becomes an explicit one)
        pts = self.catalog.list_packet_types()
        for pt in pts:
            if pt["class_name"] == old:
                pt["class_name"] = new
                if native_binding and not pt.get("specialist_alias"):
                    pt["specialist_alias"] = old
                    pt.setdefault("specialist_alias_history", []).append(
                        {"from": None, "to": old, "reason": f"class renamed {old} -> {new}: keep the specialist "
                         "binding of the former name", "by": current_user(), "at": now_iso()})
        self.catalog._save_packet_types(pts)
        # 3) recipe revisions: the class name next to the packet-type id is a denormalised copy
        for p, v in self.catalog.variants():
            for r in self.catalog.list_revisions(p["id"], v["id"]):
                if any(x["class_name"] == old for x in r["packets"]):
                    for x in r["packets"]:
                        if x["class_name"] == old:
                            x["class_name"] = new
                    r["history"].append({"at": now_iso(), "by": current_user(), "event": "class renamed",
                                         "from_class": old, "to_class": new, "reason": reason})
                    self.catalog._save_revision(r)
        # 4) requirement sets
        sets = self.catalog.list_requirement_sets()
        for s in sets:
            if old in (s.get("class_overrides") or {}):
                s["class_overrides"][new] = s["class_overrides"].pop(old)
        write_json(self.catalog.dir / "requirement_sets.json", {"sets": sets})
        # 5) annotations + labels: new revisions (history kept)
        n_img = 0
        if usage["boxes"] or usage["labelled_images"]:
            plan = self.datasets.plan_class_remap(old, new)
            n_img = self.datasets.apply_class_remap(plan["id"])["images"]
        # 6) models: map output names by index; the weights are never modified
        for m in self.registry.list_models():
            if old in m["classes"]:
                m.setdefault("weights_classes", list(m["classes"]))
                m["classes"] = [new if c == old else c for c in m["classes"]]
                m.setdefault("class_renames", []).append({"from": old, "to": new, "at": now_iso(),
                                                          "by": current_user()})
                self.registry._save(m)
        self.ws.audit("class.rename", old, to=new, reason=reason, images=n_img, models=len(usage["models"]))
        warnings = []
        if usage["dataset_versions"]:
            warnings.append(f"frozen dataset version(s) {usage['dataset_versions']} keep the former name {old} "
                            "(snapshots); create a new version to train with the new name")
        return {"renamed": {"from": old, "to": new}, "images_relabelled": n_img, "models_mapped": len(usage["models"]),
                "recipes_updated": len(usage["recipes"]), "warnings": warnings}

    # ------------------------------------------------------------------ delete class
    def delete_class(self, name, reason, mode=None, target=None):
        """mode: None (only if the class is unused), "remap" (existing boxes / labels -> `target`) or "remove"
        (existing boxes / labels removed as new revisions)."""
        if not str(reason or "").strip():
            raise TaxonomyError("a reason is required")
        u = self.class_usage(name)
        if u["current_recipes"]:
            raise TaxonomyError(f"{name} is used by current recipe revision(s) " + ", ".join(
                f"{r['product']} / {r['variant']} r{r['revision']} ({r['status']})" for r in u["current_recipes"]) +
                " - create recipe revisions without it first")
        if (u["boxes"] or u["labelled_images"]) and mode not in ("remap", "remove"):
            raise TaxonomyError(f"{u['annotated_images']} image(s) have {u['boxes']} box(es) and {u['labelled_images']} "
                                f"label(s) of {name}: choose to REMAP them to another class or REMOVE them (new "
                                "annotation revisions; history is kept)")
        changed = 0
        if mode == "remap":
            if target not in self.catalog.class_names() or target == name:
                raise TaxonomyError("choose an existing, different target class")
            plan = self.datasets.plan_class_remap(name, target)
            changed = self.datasets.apply_class_remap(plan["id"])["images"]
        elif mode == "remove":
            changed = self.datasets.remove_class_labels(name, reason)
        # requirement-set overrides of the class
        sets = self.catalog.list_requirement_sets()
        for s in sets:
            (s.get("class_overrides") or {}).pop(name, None)
        write_json(self.catalog.dir / "requirement_sets.json", {"sets": sets})
        # the packet type that owned the class (no current recipe uses it - checked above)
        pts = self.catalog.list_packet_types()
        gone_pt = [pt for pt in pts if pt["class_name"] == name]
        if gone_pt:
            tomb = read_json(self.catalog.dir / "deleted.json", {"packet_types": [], "classes": []})
            tomb["packet_types"] += [{**pt, "deleted_at": now_iso(), "deleted_by": current_user(), "reason": reason}
                                     for pt in gone_pt]
            write_json(self.catalog.dir / "deleted.json", tomb)
            self.catalog._save_packet_types([pt for pt in pts if pt["class_name"] != name])
        classes = self.catalog.list_classes()
        tomb = read_json(self.catalog.dir / "deleted.json", {"packet_types": [], "classes": []})
        tomb["classes"] += [{**c, "deleted_at": now_iso(), "deleted_by": current_user(), "reason": reason}
                            for c in classes if c["name"] == name]
        write_json(self.catalog.dir / "deleted.json", tomb)
        write_json(self.catalog.dir / "classes.json", {"classes": [c for c in classes if c["name"] != name]})
        self.ws.audit("class.delete", name, reason=reason, mode=mode, target=target, images=changed)
        warnings = []
        if u["models"]:
            warnings.append("model(s) " + ", ".join(m["name"] for m in u["models"]) + f" still output {name} (their "
                            "weights are unchanged); inspection reports it as an unexpected class until a model "
                            "without it is trained")
        if u["dataset_versions"]:
            warnings.append(f"frozen dataset version(s) {u['dataset_versions']} keep {name} in their snapshot")
        return {"deleted": name, "mode": mode, "target": target, "images_changed": changed,
                "packet_type_deleted": bool(gone_pt), "warnings": warnings}

    # ------------------------------------------------------------------ variants
    def variant_usage(self, pid, vid):
        p, v = self.catalog.get_variant(pid, vid)
        revs = self.catalog.list_revisions(pid, vid)
        imgs = self.datasets.list_images(product_id=pid, variant_id=vid, include_archived=True)
        evs = 0
        for f in (self.ws.root / "evaluations").glob("*.json"):
            e = read_json_lenient(f) or {}
            sc = e.get("scope") or {}
            evs += (sc.get("product_id"), sc.get("variant_id")) == (pid, vid)
        sets = [s["id"] for s in self.catalog.list_requirement_sets()
                if s["product_id"] == pid and s.get("variant_id") == vid]
        active = [r["revision"] for r in revs if r["status"] == ACTIVE]
        only = len(p["variants"]) <= 1
        return {"product": p["name"], "variant": v["name"], "revisions": [{"revision": r["revision"],
                                                                           "status": r["status"]} for r in revs],
                "active_revisions": active, "images": len(imgs), "evaluations": evs, "requirement_sets": sets,
                "only_variant": only, "can_delete": not active and not only,
                "explanation": ("it has an ACTIVE recipe in production - release a recipe of another variant or keep "
                                "it" if active else "it is the product's only variant" if only else
                                "recipe revisions are archived, images keep the product tag and lose the variant "
                                "tag, the variant's requirement sets are removed")}

    def delete_variant(self, pid, vid, reason):
        if not str(reason or "").strip():
            raise TaxonomyError("a reason is required")
        u = self.variant_usage(pid, vid)
        if not u["can_delete"]:
            raise TaxonomyError(f"{u['product']} / {u['variant']} cannot be deleted: {u['explanation']}")
        src = self.catalog._rdir(pid, vid)
        archived = None
        if src.exists():
            dst = self.catalog.dir / "archive" / "recipes" / pid / f"{vid}_{now_iso().replace(':', '')}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            archived = str(dst.relative_to(self.ws.root))
        ids = [m["id"] for m in self.datasets.list_images(product_id=pid, variant_id=vid, include_archived=True)]
        if ids:
            self.datasets.update_tags(ids, variant_id=None)
        sets = [s for s in self.catalog.list_requirement_sets() if not (s["product_id"] == pid and s.get("variant_id") == vid)]
        write_json(self.catalog.dir / "requirement_sets.json", {"sets": sets})
        p = self.catalog.get_product(pid)
        p["variants"] = [x for x in p["variants"] if x["id"] != vid]
        p.setdefault("deleted_variants", []).append({"id": vid, "name": u["variant"], "at": now_iso(),
                                                     "by": current_user(), "reason": reason,
                                                     "recipes_archived_to": archived})
        self.catalog._save_product(p)
        self.ws.audit("variant.delete", f"{pid}/{vid}", reason=reason, images_untagged=len(ids), archived=archived)
        return {"deleted": f"{pid}/{vid}", "recipes_archived_to": archived, "images_untagged": len(ids)}
