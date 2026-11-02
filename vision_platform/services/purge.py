"""Cleanup of UNWANTED data by PROVENANCE - inventory, plan (preview), apply (archived), integrity check.

What counts as unwanted is never guessed from file names, class names or "P6": a record is a candidate only through
what the platform recorded about its origin:

  imported_products    products the POC2 product import created (description "POC2 product <key> (packet_vision/
                       products.py)" + its product.add audit entry at the import) - removed with their variants and
                       exclusively owned data (services.deletion)
  imported_images      dataset images whose metadata says source "poc2_import" (provenance block) - on products that
                       are KEPT they are removed individually; their annotations / labels / thumbnails go with them
  imported_classes     packet types + classes the POC2 product import created ("POC2 <class> in product <key>") that
                       nothing else uses after the removal
  empty_products       products with no recipe, no image and no video - provenance unknown (user-created): reported
                       as AMBIGUOUS and removed only when selected explicitly
  import_configuration engine class mappings / inspection assignments the import added to KEPT products - the working
                       inspection of those products depends on them: reported, kept unless selected

Nothing is overwritten: removed files are MOVED to workspace/deleted/<stamp>_cleanup/ with a manifest; frozen
dataset versions, training jobs, evaluations, inspection records and the audit log are history and stay. After the
cleanup `integrity()` must find no broken reference (it is part of the result).
"""
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from ..storage import current_user, now_iso, read_json, read_json_lenient, write_json

IMPORT_DESC = re.compile(r"^POC2 product (?P<key>\S+) \(packet_vision/products\.py\)$")
PT_DESC = re.compile(r"^POC2 (?P<cls>\S+) in product (?P<key>\S+)$")
GROUPS = ("imported_products", "imported_images", "imported_classes", "empty_products", "import_configuration")


class PurgeError(ValueError):
    pass


class DataCleanupService:
    def __init__(self, ws, catalog, datasets, registry, deletion, taxonomy):
        self.ws, self.catalog, self.datasets, self.registry = ws, catalog, datasets, registry
        self.deletion, self.taxonomy = deletion, taxonomy
        self._plans = {}

    # ================================================================ inventory
    def _audit(self):
        f = self.ws.root / "audit" / "audit_log.jsonl"
        out = []
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out

    def inventory(self):
        """Every candidate with its provenance evidence and dependents. Read-only."""
        ds, cat = self.datasets, self.catalog
        audit = self._audit()
        added = {r["entity"]: r["at"] for r in audit if r.get("action") == "product.add"}
        imports = [r["at"] for r in audit if r.get("action") == "engine.import_poc2_products"]
        prods = cat.list_products()
        imported, empty = [], []
        for p in prods:
            m = IMPORT_DESC.match(p.get("description") or "")
            at = added.get(p["id"])
            if m and at and any(abs((_ts(x) - _ts(at)).total_seconds()) < 120 for x in imports):
                imported.append({"product_id": p["id"], "name": p["name"], "poc2_product": m.group("key"),
                                 "created_at": at, "evidence": "description + product.add at a POC2 product import",
                                 "preview": self.deletion.preview_product(p["id"])})
                continue
            has_rev = any(cat.list_revisions(p["id"], v["id"]) for v in p["variants"])
            has_img = any(ds.owner_of(x) and ds.owner_of(x)[0] == p["id"] for x in ds.list_images(include_archived=True))
            has_vid = any(ds.list_videos(p["id"], v["id"]) for v in p["variants"])
            if not (has_rev or has_img or has_vid):
                empty.append({"product_id": p["id"], "name": p["name"], "created_at": at or p.get("created_at"),
                              "evidence": "no recipe, no image, no video; provenance unknown (user-created)",
                              "ambiguous": True})
        gone = {x["product_id"] for x in imported}
        imgs = []
        for m in ds.list_images(include_archived=True):
            if m.get("source") != "poc2_import":
                continue
            o = ds.owner_of(m)
            if o and o[0] in gone:
                continue                                   # removed with its imported product
            imgs.append(m)
        versions = {v["version"]: {x["id"] for x in v["images"]} for v in ds.list_versions()}
        img_ids = {m["id"] for m in imgs}
        vdeps = [n for n, ids in versions.items() if ids & img_ids]
        by_owner = {}
        for m in imgs:
            k = ds.owner_of(m)
            k = f"{k[0]}/{k[1]}" if k else "no product (background)"
            by_owner[k] = by_owner.get(k, 0) + 1
        pts = []
        for pt in cat.list_packet_types():
            mm = PT_DESC.match(pt.get("description") or "")
            if mm:
                pts.append({"id": pt["id"], "code": pt["code"], "class_name": pt["class_name"],
                            "poc2_class": mm.group("cls"), "poc2_product": mm.group("key")})
        kept = [p for p in prods if p["id"] not in gone]
        conf = []
        for p in kept:
            for v in p["variants"]:
                if v.get("inspection_assignment"):
                    conf.append({"kind": "inspection_assignment", "variant": f"{p['id']}/{v['id']}",
                                 "value": {k: v["inspection_assignment"].get(k) for k in ("engine", "revision", "reason")}})
            for r in cat.list_revisions(p["id"], v["id"]):
                for x in r["packets"]:
                    pt = cat.get_packet_type(x["packet_type_id"])
                    if (pt.get("engine_classes") or {}).get("poc2") and not PT_DESC.match(pt.get("description") or ""):
                        conf.append({"kind": "engine_class", "packet_type": pt["id"], "value": pt["engine_classes"]})
        conf = list({json.dumps(c, sort_keys=True): c for c in conf}.values())
        return {"imported_products": imported, "imported_images": {"count": len(imgs), "by_owner": by_owner,
                                                                    "in_dataset_versions": vdeps,
                                                                    "ids": sorted(img_ids)},
                "imported_classes": pts, "empty_products": empty, "import_configuration": conf,
                "note": "candidates come from recorded provenance only; empty products are AMBIGUOUS (user-created) "
                        "and import_configuration is what the working inspection of kept products uses"}

    # ================================================================ plan / apply
    def plan(self, groups, empty_product_ids=()):
        bad = [g for g in groups if g not in GROUPS]
        if bad:
            raise PurgeError(f"unknown cleanup group(s): {bad}")
        inv = self.inventory()
        sel = {"products": [], "images": [], "classes": [], "configuration": []}
        if "imported_products" in groups:
            sel["products"] += [x["product_id"] for x in inv["imported_products"]]
        if "empty_products" in groups:
            known = {x["product_id"] for x in inv["empty_products"]}
            pick = list(empty_product_ids) or sorted(known)
            if set(pick) - known:
                raise PurgeError(f"not an empty product: {sorted(set(pick) - known)}")
            sel["products"] += pick
        if "imported_images" in groups:
            sel["images"] = list(inv["imported_images"]["ids"])
        if "imported_classes" in groups:
            sel["classes"] = [x["class_name"] for x in inv["imported_classes"]]
        if "import_configuration" in groups:
            sel["configuration"] = inv["import_configuration"]
        deps = {"dataset_versions": inv["imported_images"]["in_dataset_versions"] if sel["images"] else [],
                "product_dependents": {p["product_id"]: p["preview"]["variants"][0]["dependents"]
                                       for p in inv["imported_products"] if p["product_id"] in sel["products"]}}
        pid = "cleanup_" + datetime.now().strftime("%H%M%S%f")
        self._plans[pid] = {"id": pid, "groups": list(groups), "selection": sel, "dependents": deps,
                            "created_at": now_iso()}
        return {"id": pid, "groups": list(groups), "products": sel["products"], "images": len(sel["images"]),
                "classes": sel["classes"], "configuration": sel["configuration"], "dependents": deps}

    def apply(self, plan_id, reason, confirm_dependents=False):
        if not str(reason or "").strip():
            raise PurgeError("a reason is required")
        plan = self._plans.pop(plan_id, None)
        if plan is None:
            raise PurgeError("unknown or expired cleanup plan - create a new preview")
        sel, ds, cat = plan["selection"], self.datasets, self.catalog
        before = self.counts()
        done = {"products": [], "images": 0, "classes": [], "classes_kept": [], "configuration": []}
        for pid in sel["products"]:                                   # 1) whole products (+ owned data)
            r = self.deletion.delete_product(pid, f"cleanup: {reason}", confirm_dependents=confirm_dependents)
            done["products"].append(r)
        if sel["images"]:                                             # 2) imported images on kept products
            ids = [i for i in sel["images"] if i in {m["id"] for m in ds.list_images(include_archived=True)}]
            done["images"] = self._remove_images(ids, reason, confirm_dependents)
        for c in sel["classes"]:                                      # 3) classes nothing uses any more
            u = self.taxonomy.class_usage(c) if c in cat.class_names() else None
            if u is None:
                continue
            busy = {k: u[k] for k in ("current_recipes", "annotated_images", "labelled_images", "models") if u.get(k)}
            if busy:
                done["classes_kept"].append({"class": c, "still_used_by": busy})
                continue
            self.taxonomy.delete_class(c, f"cleanup: {reason}")
            done["classes"].append(c)
        for c in sel["configuration"]:                                # 4) import configuration on kept products
            if c["kind"] == "inspection_assignment":
                pid, vid = c["variant"].split("/")
                cat.set_inspection_assignment(pid, vid, None, f"cleanup: {reason}")
            elif c["kind"] == "engine_class":
                cat.set_packet_type_engine_class(c["packet_type"], "poc2", None, f"cleanup: {reason}")
            done["configuration"].append(c)
        ds.reload()
        report = {"at": now_iso(), "by": current_user(), "reason": str(reason).strip(), "groups": plan["groups"],
                  "before": before, "after": self.counts(), "done": done, "integrity": self.integrity()}
        d = self.ws.root / "deleted"
        d.mkdir(exist_ok=True)
        rp = d / f"cleanup_report_{datetime.now():%Y%m%d_%H%M%S}.json"
        write_json(rp, report)
        self.ws.audit("data.cleanup", "workspace", reason=reason, groups=plan["groups"],
                      products=[x["deleted"] for x in done["products"]], images=done["images"],
                      classes=done["classes"], report=str(rp.relative_to(self.ws.root)))
        report["report"] = str(rp.relative_to(self.ws.root))
        return report

    def _remove_images(self, ids, reason, confirm_dependents):
        ds = self.datasets
        locked = ds.ids_in_versions() & set(ids)
        if locked and not confirm_dependents:
            raise PurgeError(f"{len(locked)} image(s) are in frozen dataset versions - confirm explicitly")
        dest = self.ws.root / "deleted" / f"{datetime.now():%Y%m%d_%H%M%S}_cleanup_images"
        move, rollback, moved = self.deletion._mover(dest)
        root = ds.root
        try:
            for iid in ids:
                m = ds.get_meta(iid)
                keep_file = bool(ds.file_users(m["file"], excluding=ids))     # shared stored file stays
                for f in ([] if keep_file else [root / "images" / m["file"]]) + [root / "meta" / f"{iid}.json",
                          root / "annotations" / f"{iid}.json", root / "labels" / f"{iid}.json",
                          root / "thumbs" / f"{iid}.jpg", root / "annotations" / "history" / iid,
                          root / "labels" / "history" / iid]:
                    move(f)
        except Exception as e:
            rollback()
            ds.reload()
            raise PurgeError(f"image removal failed and was rolled back: {e}") from e
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / "manifest.json", {"kind": "images", "at": now_iso(), "by": current_user(),
                                            "reason": str(reason).strip(), "images": ids,
                                            "moved": [str(s.relative_to(self.ws.root)) for s, _ in moved]})
        ds.reload()
        return len(ids)

    # ================================================================ counts / integrity
    def counts(self):
        ds = self.datasets
        out = {}
        for m in ds.list_images(include_archived=True):
            o = ds.owner_of(m)
            k = f"{o[0]}/{o[1]}" if o else "no product"
            a = ds.get_annotation(m["id"])
            c = out.setdefault(k, {"images": 0, "annotated": 0, "negative": 0, "unannotated": 0, "boxes": 0})
            c["images"] += 1
            c["boxes"] += len((a or {}).get("boxes", []))
            c["annotated" if a and a["boxes"] else "negative" if a else "unannotated"] += 1
        return {"products": [p["id"] for p in self.catalog.list_products()], "images": out,
                "classes": len(self.catalog.class_names()), "packet_types": len(self.catalog.list_packet_types())}

    def integrity(self):
        """Broken references anywhere (current records; frozen history is reported separately as `history`)."""
        ds, cat, root = self.datasets, self.catalog, self.datasets.root
        issues, history = [], []
        meta, ann = ds._load()
        for f in (root / "annotations").glob("*.json"):
            if f.stem not in meta:
                issues.append(f"annotation without image: {f.name}")
        for iid, m in meta.items():
            if not (root / "images" / m["file"]).exists():
                issues.append(f"image file missing: {iid}")
            o = ds.owner_of(m)
            if o and not cat.variant_exists(*o):
                issues.append(f"image {iid} owned by a missing variant {o}")
            if m.get("product_id") and not m.get("variant_id"):
                issues.append(f"image {iid} has a product but no variant")
            for s in ds.shares_of(m):
                if not cat.variant_exists(*s):
                    issues.append(f"image {iid} shared with a missing variant {s}")
        names = set(cat.class_names())
        pts = {p["id"] for p in cat.list_packet_types()}
        for p in cat.list_products():
            for v in p["variants"]:
                for r in cat.list_revisions(p["id"], v["id"]):
                    for x in r["packets"]:
                        if x["packet_type_id"] not in pts:
                            issues.append(f"recipe {p['id']}/{v['id']} r{r['revision']} uses a missing packet type")
                        if x["class_name"] not in names:
                            issues.append(f"recipe {p['id']}/{v['id']} r{r['revision']} uses a missing class {x['class_name']}")
                a = v.get("inspection_assignment")
                if a and a.get("revision") is not None:
                    try:
                        cat.get_revision(p["id"], v["id"], a["revision"])
                    except Exception:
                        issues.append(f"inspection assignment of {p['id']}/{v['id']} points to a missing revision")
            if not p["variants"]:
                issues.append(f"product {p['id']} has no variant")
        prod_ids = {p["id"] for p in cat.list_products()}
        for pt in cat.list_packet_types():
            if pt.get("product_id") and pt["product_id"] not in prod_ids:
                issues.append(f"packet type {pt['id']} belongs to a missing product {pt['product_id']}")
            if pt["class_name"] not in names:
                issues.append(f"packet type {pt['id']} has a missing class {pt['class_name']}")
        rdir = cat.dir / "recipes"
        for d in rdir.iterdir() if rdir.exists() else []:
            if d.is_dir() and not (cat.dir / "products" / f"{d.name}.json").exists():
                issues.append(f"recipes of a missing product: {d.name}")
        for sd in (root / "splits").glob("*__*"):
            pid, vid = sd.name.split("__", 1)
            if not cat.variant_exists(pid, vid):
                issues.append(f"split revisions of a missing variant: {sd.name}")
        for v in ds.list_versions():                         # frozen history: reported, never rewritten
            miss = [x["id"] for x in v["images"] if x["id"] not in meta]
            if miss:
                history.append(f"dataset v{v['version']}: {len(miss)} image(s) no longer in the dataset "
                               "(kept as history; it cannot be re-exported for training)")
        return {"issues": issues, "history": history, "ok": not issues}


def _ts(s):
    return datetime.fromisoformat(str(s)[:19])
