"""Packet-type OWNERSHIP audit and safe migration.

Rule: a packet type (one model class) belongs to exactly one product. Another product may use it only through an
explicit, recorded share (catalog.share_packet_type). A missing owner never means "shared"; the packet types of a
deleted product are RETIRED (kept as that product's history, offered to nobody). Identical codes (P1, P2 ...) of two
products are independent packet types.

audit()  - read-only: every packet type, recipe revision, annotation, image tag, classification label, dataset version
           and model, with the evidence for its owner and what is wrong.
apply()  - backs up every file it touches (workspace/backups/ownership_<time>/), then performs only what the evidence
           supports:
             * an unowned packet type whose creation record names its product gets that owner back (retired when the
               product was deleted); without such a record it stays unowned and is REPORTED for a person;
             * a recipe that uses a packet type its product does not own gets the product's OWN packet type for that
               slot (same code, a new class of this product): draft revisions are updated, submitted / active ones get a
               new DRAFT (frozen revisions never change);
             * annotation boxes / image tags / classification labels of THIS product's images that use such a foreign
               class are relabelled to the product's own class ONLY with confirm_relabel=True (new annotation
               revision, history kept) - the evidence: the image belongs to the product and the class is the one the
               product's recipe slot pointed to; never by name;
             * dataset versions and models whose class map contains another product's packet types are FLAGGED
               (models: class_map_status contaminated -> they cannot be approved or deployed); nothing is retrained.
The report (workspace/ownership/report_<time>.json) lists each action and every unresolved item.
"""
import shutil
from datetime import datetime
from pathlib import Path

from ..storage import current_user, now_iso, read_json, write_json


class OwnershipService:
    def __init__(self, ws, catalog, datasets, models):
        self.ws, self.catalog, self.datasets, self.models = ws, catalog, datasets, models
        self.dir = ws.root / "ownership"
        self.dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- evidence
    def _creation_owner(self):
        """{packet type id: product id} from the audit trail (the product recorded when the type was created)."""
        out = {}
        for e in reversed(self.ws.read_audit(limit=200000)):            # oldest first
            if e.get("action") == "packet_type.add" and e.get("product_id") and e["entity"] not in out:
                out[e["entity"]] = e["product_id"]
        return out

    def _slot_record(self):
        """{"pid|vid|foreign class": {slot, to, at}} - every recipe slot a migration moved to the product's own packet
        type: the evidence that stays after the recipe itself was corrected (for a later, confirmed relabelling)."""
        return read_json(self.dir / "slot_map.json", {}) or {}

    def _products(self):
        return {p["id"]: p for p in self.catalog.list_products()}

    @staticmethod
    def _owner_ok(pt, pid):
        """Ownership at any time (also for history of a deleted product): owner or explicit share."""
        return pt.get("product_id") == pid or pid in (pt.get("shared_with") or [])

    # ---------------------------------------------------------------- audit (read-only)
    def audit(self):
        prods = self._products()
        created = self._creation_owner()
        pts = self.catalog.list_packet_types()
        types = []
        for pt in pts:
            owner, ev = pt.get("product_id"), created.get(pt["id"])
            row = {"id": pt["id"], "code": pt["code"], "class": pt["class_name"], "owner": owner,
                   "status": pt.get("status", "active"), "shared_with": pt.get("shared_with") or [],
                   "creation_owner": ev}
            if not owner:
                if ev and ev in prods:
                    row.update(problem="unowned", action="restore_owner", to=ev,
                               evidence=f"created for product {ev} (audit packet_type.add)")
                elif ev:
                    row.update(problem="unowned", action="restore_owner_retire", to=ev,
                               evidence=f"created for product {ev} (audit packet_type.add), which was deleted")
                else:
                    row.update(problem="unowned", action="unresolved",
                               evidence=pt.get("unowned_reason") or "no record of the product it was created for")
            elif owner not in prods and pt.get("status", "active") != "retired":
                row.update(problem="owner deleted", action="retire", to=owner,
                           evidence=f"product {owner} no longer exists")
            types.append(row)
        planned = {t["id"]: t for t in types}

        def owner_after(pt):                                             # the owner once the safe fixes are applied
            t = planned.get(pt["id"]) or {}
            return t.get("to") if t.get("action") in ("restore_owner", "restore_owner_retire") else pt.get("product_id")

        def status_after(pt):
            t = planned.get(pt["id"]) or {}
            return "retired" if t.get("action") in ("restore_owner_retire", "retire") else pt.get("status", "active")
        by_id = {p["id"]: p for p in pts}
        by_class = {p["class_name"]: p for p in pts}

        def foreign_for(pid, pt):
            return not (owner_after(pt) == pid or pid in (pt.get("shared_with") or [])) or \
                (owner_after(pt) == pid and status_after(pt) == "retired" and pid in prods)
        recipes, slot_map = [], {}
        for prod in prods.values():
            for v in prod["variants"]:
                for r in self.catalog.list_revisions(prod["id"], v["id"]):
                    bad = [x for x in r["packets"] if x["packet_type_id"] in by_id and foreign_for(prod["id"], by_id[x["packet_type_id"]])]
                    if not bad:
                        continue
                    for x in bad:
                        slot_map.setdefault((prod["id"], v["id"]), {})[x["class_name"]] = x["slot"]
                    recipes.append({"product_id": prod["id"], "variant_id": v["id"], "revision": r["revision"],
                                    "status": r["status"], "foreign": [{"slot": x["slot"], "class": x["class_name"],
                                                                         "owner": owner_after(by_id[x["packet_type_id"]])}
                                                                        for x in bad],
                                    "action": "update_draft" if r["status"] == "draft" else
                                    ("new_draft" if r["status"] in ("submitted", "active", "pending_verification")
                                     else "history_only")})
        annotations = {}
        for m in self.datasets.list_images(include_archived=True):
            own = self.datasets.owner_of(m)
            if not own:
                continue
            a = self.datasets.get_annotation(m["id"])
            classes = [b["class_name"] for b in (a or {}).get("boxes") or []]
            lab = self.datasets.get_label(m["id"])
            if lab and lab.get("label"):
                classes.append(lab["label"])
            tags = [by_id[t]["class_name"] for t in m.get("packet_type_ids") or [] if t in by_id]
            for c in set(classes + tags):
                pt = by_class.get(c)
                if pt is None or not foreign_for(own[0], pt):
                    continue
                k = (own[0], own[1], c)
                e = annotations.setdefault(k, {"product_id": own[0], "variant_id": own[1], "class": c,
                                               "owner": owner_after(pt), "images": 0, "boxes": 0, "labels": 0, "tags": 0,
                                               "ids": []})
                e["images"] += 1
                e["boxes"] += classes.count(c) - (1 if lab and lab.get("label") == c else 0)
                e["labels"] += 1 if lab and lab.get("label") == c else 0
                e["tags"] += 1 if c in tags else 0
                e["ids"].append(m["id"])
        done = self._slot_record()                                       # remappings of earlier migrations
        for e in annotations.values():
            slot = slot_map.get((e["product_id"], e["variant_id"]), {}).get(e["class"])
            rec = done.get(f"{e['product_id']}|{e['variant_id']}|{e['class']}")
            if not slot and rec:
                slot = rec["slot"]
                e["own_class"] = rec["to"]
            e["action"] = "relabel_to_owned" if slot else "unresolved"
            e["evidence"] = (f"the images belong to {e['product_id']}/{e['variant_id']} and its recipe slot {slot!r} "
                             f"pointed to {e['class']}" if slot else "no recipe slot of this product used the class - "
                             "the intended packet cannot be established")
            e["requires_confirmation"] = True
        versions = []
        for v in self.datasets.list_versions():
            sc = self.datasets.version_scope(v)
            if not sc.get("product_id"):
                continue
            bad = [c for c in v["classes"] if c in by_class and not (owner_after(by_class[c]) == sc["product_id"] or
                                                                        sc["product_id"] in (by_class[c].get("shared_with") or []))]
            if bad:
                versions.append({"version": v["version"], "product_id": sc["product_id"], "variant_id": sc["variant_id"],
                                 "foreign_classes": bad, "action": "flag_contaminated"})
        bad_versions = {x["version"] for x in versions}
        models = []
        for m in self.models.list_models():
            n = (m.get("lineage") or {}).get("dataset_version")
            if n is not None and int(n) in bad_versions:
                models.append({"model_id": m["id"], "status": m["status"], "dataset_version": int(n),
                               "action": "flag_contaminated", "reason": f"trained on dataset version {n}, whose class "
                               "map contains packets of another product"})
        return {"audited_at": now_iso(), "packet_types": types, "recipes": recipes,
                "annotations": sorted(annotations.values(), key=lambda e: (e["product_id"], e["class"])),
                "dataset_versions": versions, "models": models,
                "summary": {"packet_types_to_fix": sum(1 for t in types if t.get("action") not in (None, "unresolved")),
                            "packet_types_unresolved": sum(1 for t in types if t.get("action") == "unresolved"),
                            "recipes": len(recipes), "annotation_groups": len(annotations),
                            "contaminated_versions": len(versions), "contaminated_models": len(models)}}

    # ---------------------------------------------------------------- apply (backup first)
    def _backup(self, stamp, files):
        dest, k = self.ws.root / "backups" / f"ownership_{stamp}", 1
        while dest.exists():                                             # never mix two migrations' backups
            k += 1
            dest = self.ws.root / "backups" / f"ownership_{stamp}_{k}"
        dest.mkdir(parents=True)
        for f in files:
            f = Path(f)
            if f.exists():
                t = dest / f.relative_to(self.ws.root)
                t.parent.mkdir(parents=True, exist_ok=True)
                (shutil.copytree if f.is_dir() else shutil.copy2)(f, t)
        return dest

    def apply(self, confirm_relabel=False, reason="packet ownership migration"):
        a = self.audit()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ds_root = self.datasets.root
        touched = [self.catalog.dir]
        for e in a["annotations"]:
            for i in e["ids"]:
                touched += [ds_root / "annotations" / f"{i}.json", ds_root / "meta" / f"{i}.json",
                            ds_root / "labels" / f"{i}.json"]
        touched += [self.models.dir / m["model_id"] / "model.json" for m in a["models"]]
        backup = self._backup(stamp, touched)
        actions, unresolved = [], []
        # 1 packet types: owner from evidence; deleted owner -> retired
        pts = self.catalog.list_packet_types()
        for t in a["packet_types"]:
            act = t.get("action")
            if act is None:
                continue
            if act == "unresolved":
                unresolved.append({"kind": "packet_type", **t})
                continue
            pt = next(p for p in pts if p["id"] == t["id"])
            if act in ("restore_owner", "restore_owner_retire"):
                pt["product_id"] = t["to"]
                pt.pop("unowned_reason", None)
            if act in ("restore_owner_retire", "retire"):
                pt.update(status="retired", shared_with=[], retired_at=now_iso(),
                          retired_reason=f"owner {t['to']} deleted ({t['evidence']})")
            pt.setdefault("ownership_history", []).append({"action": act, "evidence": t["evidence"], "at": now_iso(),
                                                           "by": current_user()})
            actions.append({"kind": "packet_type", "id": t["id"], "action": act, "owner": t.get("to")})
        self.catalog._save_packet_types(pts)
        # 2 recipes: the product's OWN packet type for each foreign slot
        replacement = {}                                                   # (pid, foreign class) -> own packet type

        record = self._slot_record()

        def own_type(pid, foreign_cls, vid=None):
            k = (pid, foreign_cls)
            if k not in replacement and vid is not None and f"{pid}|{vid}|{foreign_cls}" in record:
                replacement[k] = self.catalog.packet_type_by_class(record[f"{pid}|{vid}|{foreign_cls}"]["to"])
            if k not in replacement:
                src = self.catalog.packet_type_by_class(foreign_cls)
                have = {p["code"].strip().lower(): p for p in self.catalog.packet_types_for(pid)}
                pt = have.get(src["code"].strip().lower()) or self.catalog.create_product_packet_type(
                    pid, src["code"], src.get("name") or src["code"])
                replacement[k] = pt
                actions.append({"kind": "packet_type", "id": pt["id"], "action": "own_type_for_slot", "owner": pid,
                                "replaces": foreign_cls})
            return replacement[k]
        for r in a["recipes"]:
            pid, vid = r["product_id"], r["variant_id"]
            if r["action"] == "history_only":
                unresolved.append({"kind": "recipe_history", **r, "note": "superseded revision kept unchanged"})
                continue
            rev = self.catalog.get_revision(pid, vid, r["revision"])
            fmap = {x["class"]: own_type(pid, x["class"], vid)["id"] for x in r["foreign"]}
            for x in r["foreign"]:
                record[f"{pid}|{vid}|{x['class']}"] = {"slot": x["slot"], "to": own_type(pid, x["class"], vid)["class_name"],
                                                       "at": now_iso()}
            write_json(self.dir / "slot_map.json", record)
            rows = [{**x, "packet_type_id": fmap.get(x["class_name"], x["packet_type_id"])} for x in rev["packets"]]
            rows = [{k: v for k, v in x.items() if k != "class_name"} for x in rows]
            if r["action"] == "update_draft":
                self.catalog.update_draft(pid, vid, r["revision"], packets=rows,
                                          note=(rev.get("note") or "") + f" [{reason}]")
                actions.append({"kind": "recipe", "product": f"{pid}/{vid}", "revision": r["revision"],
                                "action": "draft updated to the product's own packet types"})
            else:
                nr = self.catalog.create_revision(pid, vid, rows, rules=rev.get("rules"), change_type="other",
                                                  note=f"{reason}: own packet types instead of {', '.join(fmap)}",
                                                  task_type=rev.get("task_type"))
                actions.append({"kind": "recipe", "product": f"{pid}/{vid}", "revision": nr["revision"],
                                "action": f"new DRAFT replacing r{r['revision']} (submit it to use it)"})
        # 3 annotations / tags / labels of this product's images: relabel only with confirmation
        for e in a["annotations"]:
            if e["action"] != "relabel_to_owned":
                unresolved.append({"kind": "annotations", **{k: v for k, v in e.items() if k != "ids"}})
                continue
            if not confirm_relabel:
                unresolved.append({"kind": "annotations", "awaiting_confirmation": True,
                                   **{k: v for k, v in e.items() if k != "ids"}})
                continue
            new = own_type(e["product_id"], e["class"], e["variant_id"])
            old_pt = self.catalog.packet_type_by_class(e["class"])
            n = 0
            for i in e["ids"]:
                ann = self.datasets.get_annotation(i)
                if ann and any(b["class_name"] == e["class"] for b in ann.get("boxes") or []):
                    boxes = [{**b, "class_name": new["class_name"]} if b["class_name"] == e["class"] else b
                             for b in ann["boxes"]]
                    self.datasets.save_annotation(i, boxes, negative=ann["status"] == "negative",
                                                  expected_revision=ann["revision"])
                    n += 1
                m = self.datasets.get_meta(i)
                if old_pt and old_pt["id"] in (m.get("packet_type_ids") or []):
                    tags = [new["id"] if t == old_pt["id"] else t for t in m["packet_type_ids"]]
                    self.datasets.update_tags([i], packet_type_ids=tags)
                lab = self.datasets.get_label(i)
                if lab and lab.get("label") == e["class"]:
                    self.datasets.save_label(i, new["class_name"], expected_revision=lab.get("revision"),
                                             source="ownership migration")
            actions.append({"kind": "annotations", "product": f"{e['product_id']}/{e['variant_id']}",
                            "from": e["class"], "to": new["class_name"], "images": len(e["ids"]), "relabelled": n})
        # 4 flag contaminated versions and models (no retraining, no relabelling of frozen data)
        flags = read_json(self.dir / "flags.json", {}) or {}
        for v in a["dataset_versions"]:
            flags.setdefault("dataset_versions", {})[str(v["version"])] = {"status": "contaminated", **v, "at": now_iso()}
            actions.append({"kind": "dataset_version", "version": v["version"], "action": "flagged contaminated"})
        write_json(self.dir / "flags.json", flags)
        for x in a["models"]:
            m = self.models.get_model(x["model_id"])
            m["class_map_status"] = {"status": "contaminated", "reason": x["reason"], "at": now_iso()}
            self.models._save(m)
            actions.append({"kind": "model", "id": x["model_id"], "action": "flagged contaminated"})
        rep = {"applied_at": now_iso(), "by": current_user(), "reason": reason, "confirm_relabel": bool(confirm_relabel),
               "backup": str(backup.relative_to(self.ws.root)), "actions": actions, "unresolved": unresolved,
               "audit_before": a["summary"]}
        write_json(self.dir / f"report_{stamp}.json", rep)
        self.ws.audit("ownership.migrate", "catalog", actions=len(actions), unresolved=len(unresolved),
                      backup=rep["backup"], confirm_relabel=bool(confirm_relabel))
        return rep

    def version_flag(self, version):
        return ((read_json(self.dir / "flags.json", {}) or {}).get("dataset_versions") or {}).get(str(version))
