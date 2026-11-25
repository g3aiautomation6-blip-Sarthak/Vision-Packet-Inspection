"""Deletion of a product or one product variant - PREVIEW first, then an explicit, confirmed, reasoned deletion.

Ownership decides what goes (services.datasets: an image is owned by one variant; other variants use it only through
an explicit share). Deleting a variant removes ONLY what that variant exclusively owns:

  removed from the platform (moved to workspace/deleted/<stamp>_<product>[_<variant>]/, with a manifest - nothing is
  overwritten, it can be restored by moving the files back):
      owned images (file, metadata, annotation + every revision, classification label + revisions, thumbnail),
      owned recorded cycles (videos), the variant's split revisions and readiness reports,
      the variant's recipe revisions (archived), requirement sets, inspection assignment and class configuration;
  kept unchanged (shared / immutable history):
      images owned by another variant (only the share with the deleted variant ends), global classes and packet
      types, model weights, dataset versions, training jobs, evaluation reports, inspection records, audit log.

The preview lists every dependent record: dataset versions that contain the variant's images (they stay as
history but can no longer be re-exported for training), models trained on them (deployed ones included),
evaluations, an ACTIVE recipe, packet types only this variant uses. When such dependents exist the caller must
confirm them explicitly. The moves are rolled back if any step fails, so no half-deleted variant remains.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

from ..storage import current_user, now_iso, read_json, read_json_lenient, write_json
from .catalog import ACTIVE, SUPERSEDED


class DeletionError(ValueError):
    pass


class DeletionService:
    def __init__(self, ws, catalog, datasets, registry, live=None, taxonomy=None):
        self.ws, self.catalog, self.datasets, self.registry = ws, catalog, datasets, registry
        self.taxonomy = taxonomy
        self.live = live or (lambda: None)                 # -> the open live inspection session (or None)

    # ================================================================ preview
    def _variant_preview(self, pid, vid):
        p, v = self.catalog.get_variant(pid, vid)
        ds = self.datasets
        scope = (pid, vid)
        owned = [m for m in ds.list_images(include_archived=True) if ds.owner_of(m) == scope]
        shared = [m for m in ds.list_images(include_archived=True) if scope in ds.shares_of(m)]
        owned_ids = {m["id"] for m in owned}
        ann = sum(1 for m in owned if ds.get_annotation(m["id"]))
        boxes = sum(len((ds.get_annotation(m["id"]) or {}).get("boxes", [])) for m in owned)
        videos = ds.list_videos(pid, vid)
        revs = self.catalog.list_revisions(pid, vid)
        versions = []
        for x in ds.list_versions():
            n = sum(1 for i in x["images"] if i["id"] in owned_ids)
            if n:
                vs = ds.version_scope(x)
                versions.append({"version": x["version"], "images_of_variant": n, "images": len(x["images"]),
                                 "scope": vs["label"], "only_this_variant": n == len(x["images"])})
        vnums = {x["version"] for x in versions}
        dep = self.registry.deployed_ids() if hasattr(self.registry, "deployed_ids") else {}
        models = [{"id": m["id"], "name": m["name"], "version": m["version"], "status": m["status"],
                   "deployed": m["id"] in set(dep.values()),
                   "dataset_version": (m.get("origin") or {}).get("dataset_version")}
                  for m in self.registry.list_models()
                  if (m.get("origin") or {}).get("dataset_version") in vnums]
        evals = []
        for f in sorted((self.ws.root / "evaluations").glob("*.json")):
            e = read_json_lenient(f) or {}
            sc = e.get("scope") or {}
            if (sc.get("product_id"), sc.get("variant_id")) == scope or sc.get("version") in vnums:
                evals.append(f.stem)
        usage = self.catalog.packet_type_usage()
        mine = {x["packet_type_id"] for r in revs if r["status"] != SUPERSEDED for x in r["packets"]}
        label = f"{p['name']} / {v['name']}"
        only_here = sorted(self.catalog.get_packet_type(pt)["code"] for pt in mine
                           if all(u.startswith(label + " ") for u in usage.get(pt, [])))
        live = self.live()
        live_open = bool(live and (live.st["product"]["id"], live.st["variant"]["id"]) == scope)
        return {"product_id": pid, "variant_id": vid, "label": label,
                "delete": {"images": len(owned), "annotated_images": ann, "boxes": boxes, "videos": len(videos),
                           "recipe_revisions_archived": len(revs),
                           "split_revisions": len(ds.list_split_revisions(scope)) if ds.catalog.variant_exists(*scope) else 0,
                           "requirement_sets": sum(1 for s in self.catalog.list_requirement_sets()
                                                   if s["product_id"] == pid and s.get("variant_id") == vid),
                           "inspection_assignment": bool(v.get("inspection_assignment"))},
                "keep": {"shared_images_unshared": len(shared), "evaluations": evals,
                         "packet_types_only_used_here": only_here,
                         "note": "global classes / packet types, model weights, dataset versions, training jobs, "
                                 "evaluation reports and inspection records are kept"},
                "dependents": {"dataset_versions": versions, "models": models,
                               "active_recipe": [r["revision"] for r in revs if r["status"] == ACTIVE]},
                "blocked": "a live inspection of this variant is open - close it first" if live_open else None,
                "_owned": [m["id"] for m in owned], "_shared": [m["id"] for m in shared],
                "_videos": [x["id"] for x in videos]}

    @staticmethod
    def _needs_confirm(pv):
        d = pv["dependents"]
        return bool(d["dataset_versions"] or d["models"] or d["active_recipe"])

    @staticmethod
    def _public(pv):
        return {k: v for k, v in pv.items() if not k.startswith("_")}

    def preview_variant(self, pid, vid):
        p = self.catalog.get_product(pid)
        pv = self._variant_preview(pid, vid)
        out = self._public(pv)
        out["only_variant"] = len(p["variants"]) <= 1
        out["needs_confirmation"] = self._needs_confirm(pv)
        if out["only_variant"]:
            out["blocked"] = out["blocked"] or "it is the product's only variant - delete the product instead"
        return out

    def preview_product(self, pid):
        p = self.catalog.get_product(pid)
        vs = [self._variant_preview(pid, v["id"]) for v in p["variants"]]
        tot = {}
        for pv in vs:
            for k, v in pv["delete"].items():
                tot[k] = tot.get(k, 0) + (int(v) if not isinstance(v, bool) else int(v))
        tot["packet_types"] = [pt["code"] for pt in self.catalog.list_packet_types() if pt.get("product_id") == pid]
        return {"product_id": pid, "label": p["name"], "variants": [self._public(x) for x in vs], "delete": tot,
                "needs_confirmation": any(self._needs_confirm(x) for x in vs),
                "blocked": next((x["blocked"] for x in vs if x["blocked"]), None)}

    # ================================================================ execute
    def _mover(self, dest):
        moved = []

        def move(src):
            src = Path(src)
            if not src.exists():
                return
            rel = src.relative_to(self.ws.root)
            dst = dest / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved.append((src, dst))

        def rollback():
            for src, dst in reversed(moved):
                try:
                    src.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst), str(src))
                except OSError:
                    pass
        return move, rollback, moved

    def _check(self, preview, reason, confirm_dependents):
        if not str(reason or "").strip():
            raise DeletionError("a reason is required")
        if preview.get("blocked"):
            raise DeletionError(f"{preview['label']} cannot be deleted: {preview['blocked']}")
        if preview["needs_confirmation"] and not confirm_dependents:
            raise DeletionError(f"{preview['label']}: dependent records exist (dataset versions / models / an ACTIVE "
                                "recipe) - review the preview and confirm them explicitly")

    def _remove_variant_data(self, pv, move, stamp):
        """Move the variant's exclusively owned files; end its shares. Returns the manifest part."""
        ds, root = self.datasets, self.datasets.root
        scope = (pv["product_id"], pv["variant_id"])
        gone = set(pv["_owned"])
        for iid in pv["_owned"]:
            m = ds.get_meta(iid)
            # the stored file stays while another product's record still uses it (product-scoped import shares it)
            keep_file = bool(ds.file_users(m["file"], excluding=gone))
            for f in ([] if keep_file else [root / "images" / m["file"]]) + [root / "meta" / f"{iid}.json", root / "annotations" / f"{iid}.json",
                      root / "labels" / f"{iid}.json", root / "thumbs" / f"{iid}.jpg",
                      root / "annotations" / "history" / iid, root / "labels" / "history" / iid]:
                move(f)
        for vid_ in pv["_videos"]:
            x = ds.get_video(vid_)
            move(root / "videos" / x["file"])
            move(root / "videos" / f"{vid_}.json")
        move(ds._split_dir(scope))
        for f in root.glob(f"readiness_latest_{scope[0]}__{scope[1]}*.json"):
            move(f)
        move(self.catalog._rdir(*scope))
        return {"images": pv["_owned"], "videos": pv["_videos"], "unshared": pv["_shared"]}

    def repair_missing_files(self, apply=False):
        """Records whose image file is missing but an IDENTICAL copy exists in a deleted bundle (e.g. removed by a
        product deletion while another product's record still used the shared file). A copy is used only when its
        SHA-1 equals the record's stored hash, the record belongs to an existing product and nothing exists at the
        destination (never overwritten); after copying the hash is checked again. apply=True COPIES (the bundle stays
        complete); annotations and their history are not touched. {found, restorable, unrecoverable, restored}."""
        import hashlib
        import shutil

        def sha1(f):
            h = hashlib.sha1(usedforsecurity=False)
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()
        bundles = sorted((self.ws.root / "deleted").glob("*/datasets/main/images"), reverse=True)
        products = {p["id"] for p in self.catalog.list_products()}
        out, restored = [], 0
        for x in self.datasets.missing_files():
            m = self.datasets.get_meta(x["id"])
            want = m.get("sha1")
            row = {**x, "sha1": want, "source": None, "problem": None}
            if x.get("product_id") not in products:
                row["problem"] = "the record's product does not exist"
            else:
                cands = [b / x["file"] for b in bundles if (b / x["file"]).exists()]
                match = next((c for c in cands if sha1(c) == want), None)
                if match is None:
                    row["problem"] = "no copy with the record's SHA-1" if cands else "no copy in any deleted bundle"
                else:
                    row["source"] = str(match.relative_to(self.ws.root))
            dst = self.datasets.root / "images" / x["file"]
            if apply and row["source"] and not row["problem"]:
                if dst.exists():
                    row["problem"] = "a file exists at the destination now - not overwritten"
                else:
                    shutil.copy2(self.ws.root / row["source"], dst)
                    if sha1(dst) != want:
                        dst.unlink()
                        row["problem"] = "hash mismatch after copying - removed again"
                    else:
                        row["restored"] = True
                        restored += 1
            out.append(row)
        if apply and restored:
            self.ws.audit("data.repair_missing_files", "main", restored=restored,
                          ids=[r["id"] for r in out if r.get("restored")][:200])
        return {"found": len(out), "restorable": [x for x in out if x["source"] and not x["problem"]],
                "unrecoverable": [x for x in out if x["problem"]], "restored": restored, "items": out}

    def _unshare(self, pv):
        ds = self.datasets
        for iid in pv["_shared"]:
            m = dict(ds.get_meta(iid))
            m["shared_with"] = [s for s in m.get("shared_with") or []
                                if (s["product_id"], s["variant_id"]) != (pv["product_id"], pv["variant_id"])]
            write_json(ds.root / "meta" / f"{iid}.json", m)

    def delete_variant(self, pid, vid, reason, confirm_dependents=False):
        preview = self.preview_variant(pid, vid)
        self._check(preview, reason, confirm_dependents)
        pv = self._variant_preview(pid, vid)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = self.ws.root / "deleted" / f"{stamp}_{pid}_{vid}"
        move, rollback, moved = self._mover(dest)
        try:
            part = self._remove_variant_data(pv, move, stamp)
            self._unshare(pv)
            p = self.catalog.get_product(pid)
            v = next(x for x in p["variants"] if x["id"] == vid)
            sets = self.catalog.list_requirement_sets()
            removed_sets = [s for s in sets if s["product_id"] == pid and s.get("variant_id") == vid]
            write_json(self.catalog.dir / "requirement_sets.json",
                       {"sets": [s for s in sets if s not in removed_sets]})
            p["variants"] = [x for x in p["variants"] if x["id"] != vid]
            p.setdefault("deleted_variants", []).append({"id": vid, "name": v["name"], "at": now_iso(),
                                                         "by": current_user(), "reason": str(reason).strip(),
                                                         "archive": str(dest.relative_to(self.ws.root))})
            self.catalog._save_product(p)
        except Exception as e:
            rollback()
            self.datasets.reload()
            raise DeletionError(f"deletion failed and was rolled back: {e}") from e
        manifest = {"kind": "variant", "at": now_iso(), "by": current_user(), "reason": str(reason).strip(),
                    "product_id": pid, "variant_id": vid, "variant": v, "requirement_sets": removed_sets,
                    "preview": preview, **part, "moved": [str(s.relative_to(self.ws.root)) for s, _ in moved]}
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / "manifest.json", manifest)
        self.datasets.reload()
        self.ws.audit("variant.delete", f"{pid}/{vid}", reason=reason, images=len(part["images"]),
                      videos=len(part["videos"]), unshared=len(part["unshared"]),
                      archive=str(dest.relative_to(self.ws.root)), dependents=preview["dependents"])
        return {"deleted": f"{pid}/{vid}", "archive": str(dest.relative_to(self.ws.root)),
                "images_removed": len(part["images"]), "videos_removed": len(part["videos"]),
                "shares_ended": len(part["unshared"]), "kept": preview["keep"], "dependents": preview["dependents"]}

    def _remove_product_packet_types(self, pid, reason):
        """Packet types that belonged ONLY to the deleted product: removed (class + packet type, tombstoned) when
        nothing uses them any more; still referenced (frozen dataset versions, models, annotations) -> RETIRED: the
        owner is kept, the type stays as history and is offered to no other product (it never becomes "shared")."""
        out = []
        for pt in [x for x in self.catalog.list_packet_types() if x.get("product_id") == pid]:
            u = self.taxonomy.class_usage(pt["class_name"]) if self.taxonomy else None
            if u is not None and not (u["recipes"] or u["boxes"] or u["labelled_images"]):
                self.taxonomy.delete_class(pt["class_name"], f"product {pid} deleted: {reason}")
                out.append({"code": pt["code"], "class": pt["class_name"], "action": "deleted"})
            else:
                pts = self.catalog.list_packet_types()
                for x in pts:
                    if x["id"] == pt["id"]:
                        x.update(status="retired", shared_with=[], retired_at=now_iso(),
                                 retired_reason=f"product {pid} deleted: {reason}")
                self.catalog._save_packet_types(pts)
                out.append({"code": pt["code"], "class": pt["class_name"],
                            "action": "retired (kept as history of the deleted product, offered to no other product)"})
        return out

    def delete_product(self, pid, reason, confirm_dependents=False):
        preview = self.preview_product(pid)
        self._check(preview, reason, confirm_dependents)
        p = self.catalog.get_product(pid)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = self.ws.root / "deleted" / f"{stamp}_{pid}"
        move, rollback, moved = self._mover(dest)
        parts = []
        try:
            pvs = [self._variant_preview(pid, v["id"]) for v in p["variants"]]
            for pv in pvs:
                parts.append(self._remove_variant_data(pv, move, stamp))
                self._unshare(pv)
            move(self.catalog.dir / "recipes" / pid)
            sets = self.catalog.list_requirement_sets()
            removed_sets = [s for s in sets if s["product_id"] == pid]
            write_json(self.catalog.dir / "requirement_sets.json", {"sets": [s for s in sets if s not in removed_sets]})
            move(self.catalog.dir / "products" / f"{pid}.json")
            tomb = read_json(self.catalog.dir / "deleted.json", {"packet_types": [], "classes": []})
            tomb.setdefault("products", []).append({"id": pid, "name": p["name"], "code": p.get("code"),
                                                    "at": now_iso(), "by": current_user(),
                                                    "reason": str(reason).strip(),
                                                    "archive": str(dest.relative_to(self.ws.root))})
            write_json(self.catalog.dir / "deleted.json", tomb)
        except Exception as e:
            rollback()
            self.datasets.reload()
            raise DeletionError(f"deletion failed and was rolled back: {e}") from e
        imgs = [i for x in parts for i in x["images"]]
        pts_done = self._remove_product_packet_types(pid, reason)
        manifest = {"kind": "product", "at": now_iso(), "by": current_user(), "reason": str(reason).strip(),
                    "packet_types": pts_done,
                    "product": p, "requirement_sets": removed_sets, "preview": preview,
                    "images": imgs, "videos": [i for x in parts for i in x["videos"]],
                    "unshared": [i for x in parts for i in x["unshared"]],
                    "moved": [str(s.relative_to(self.ws.root)) for s, _ in moved]}
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / "manifest.json", manifest)
        self.datasets.reload()
        self.ws.audit("product.delete", pid, reason=reason, variants=[v["id"] for v in p["variants"]],
                      images=len(imgs), archive=str(dest.relative_to(self.ws.root)))
        return {"deleted": pid, "archive": str(dest.relative_to(self.ws.root)), "variants": len(p["variants"]),
                "packet_types": pts_done,
                "images_removed": len(imgs), "videos_removed": len(manifest["videos"]),
                "shares_ended": len(manifest["unshared"])}
