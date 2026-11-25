"""Dataset management: images, tags, bounding-box annotations (with revision history), readiness and versions.

datasets/main/
  images/<image_id>.<ext>             the image (copied in; the original is never modified)
  meta/<image_id>.json                tags: product/variant, packet types shown, appearance revisions, split, source
  annotations/<image_id>.json         current annotation {revision, status annotated|negative, boxes[class, xyxy px]}
  annotations/history/<id>/r0001.json every earlier revision (an annotation is never silently overwritten)
  versions/v0001.json                 frozen dataset version: image ids + annotation revisions + classes + readiness
  thumbs/<image_id>.jpg               grid thumbnails (cache)

No annotation file = not annotated. "negative" = an annotator confirmed the image shows none of the classes.
Readiness is decided by per-class/per-split coverage, label completeness and validity - never by image count alone.
"""
import csv
import hashlib
import uuid
import os
import shutil
import threading
from pathlib import Path

import numpy as np
import yaml

from ..storage import current_user, now_iso, read_json, read_json_lenient, write_json
from .catalog import APP_RETRAIN

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")
ANNOTATED, NEGATIVE, UNANNOTATED = "annotated", "negative", "unannotated"
MIN_BOX_PX = 2


SCENARIO_LABELS = ("complete", "missing", "duplicate", "partial", "undetermined")


class DatasetError(ValueError):
    pass


class AnnotationConflict(DatasetError):
    pass


class SplitConfirmRequired(DatasetError):
    """Applying the split would move images that belong to a frozen dataset version (their version keeps its own
    snapshot, but the user must confirm explicitly)."""


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha1(path):
    h = hashlib.sha1(usedforsecurity=False)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path_or_img, size=8):
    """64-bit difference hash (hex) - near-identical captures have a small Hamming distance."""
    import cv2
    img = path_or_img
    if not hasattr(img, "shape"):
        img = cv2.imdecode(np.fromfile(str(path_or_img), np.uint8), cv2.IMREAD_GRAYSCALE)
    elif img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img is None:
        return None
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return "%016x" % int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def _image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size                                     # (w, h), header only


def allocate_units(sizes, unit_classes, ratios, passes=4, pinned=None):
    """Assign whole, independent units (recording groups merged with their near-duplicates) to train / val / test.
    sizes: images per unit (in the planner's seeded order - ties follow it, so the plan is reproducible);
    unit_classes: per unit {class: annotated boxes}; ratios: {split: percent}.
    Constraints (never relaxed): a unit is never split; every class with annotated boxes keeps >= 1 unit in TRAIN
    (holding a class's only unit out would make it untrainable), and a unit is held out only when at least as many
    instances of each of its classes stay available for training (a class whose big session goes to test while 3
    video frames stay for training is not trainable either).
    Goals, in order: 1) class-aware held-out data - rarest class first, each requested held-out split gets a unit
    with that class while another unit with it stays for training; 2) no requested split left empty when a unit can
    be held out; 3) image counts close to the ratios - largest units first by RELATIVE deficit, then single-unit
    moves that reduce the squared error. Returns (split per unit, feasibility report)."""
    n = len(sizes)
    total = float(sum(sizes)) or 1.0
    active = [s for s in SPLITS if ratios.get(s, 0) > 0]
    held = [s for s in ("val", "test") if s in active]
    target = {s: ratios.get(s, 0) / 100.0 * total for s in SPLITS}
    where = [None] * n
    count = {s: 0 for s in SPLITS}
    holders = {}
    for i, cs in enumerate(unit_classes):
        for c in cs:
            holders.setdefault(c, []).append(i)

    def put(i, s):
        if where[i] is not None:
            count[where[i]] -= sizes[i]
        where[i] = s
        count[s] += sizes[i]
    pinned = dict(pinned or {})
    for i, s in pinned.items():                          # e.g. a recording of a capture kind training must contain
        put(i, s)

    def trainable_without(i):
        """Every class of unit i keeps another unit that is (or may still go to) train, with at least as many of its
        instances as unit i holds."""
        for c in unit_classes[i]:
            rest = [j for j in holders[c] if j != i and where[j] in (None, "train")]
            if not rest or sum(unit_classes[j].get(c, 0) for j in rest) < unit_classes[i][c]:
                return False
        return True

    def has(s, c):
        return any(where[j] == s for j in holders.get(c, []))
    # 1) class-aware held-out data (rarest class first; the unit that keeps the split closest to its target)
    for c in sorted(holders, key=lambda c: (len(holders[c]), c)):
        for s in held:
            if has(s, c):
                continue
            cand = [i for i in holders[c] if where[i] is None and trainable_without(i)]
            if cand:
                put(min(cand, key=lambda i: (abs(count[s] + sizes[i] - target[s]), sizes[i], i)), s)
    # 2) every requested held-out split gets a unit if one can be held out
    for s in held:
        if count[s] == 0:
            cand = [i for i in range(n) if where[i] is None and trainable_without(i)]
            if cand:
                put(min(cand, key=lambda i: (abs(sizes[i] - target[s]), i)), s)
    # 3) the rest, largest first, to the split with the largest RELATIVE deficit (an absolute deficit always favours
    #    the big train split and starves test); a unit whose class would leave train goes to train
    for i in sorted((i for i in range(n) if where[i] is None), key=lambda i: (-sizes[i], i)):
        ok = [s for s in active if s == "train" or trainable_without(i)]
        put(i, max(ok, key=lambda s: ((target[s] - count[s]) / target[s], s == "train")))
    if "train" in active and count["train"] == 0 and n:     # degenerate: train must not be empty
        put(max(range(n), key=lambda i: sizes[i]), "train")

    # 4) local improvement: single-unit moves while the error drops, never breaking a constraint or coverage
    def err():
        return sum((count[s] - target[s]) ** 2 for s in active)
    for _ in range(passes):
        improved = False
        for i in sorted(range(n), key=lambda i: (-sizes[i], i)):
            if i in pinned:
                continue
            for dst in active:
                src = where[i]
                if dst == src:
                    continue
                if src == "train" and not trainable_without(i):
                    continue
                if count[src] - sizes[i] <= 0:                              # never empty a split
                    continue
                if src in held and any(sum(1 for j in holders[c] if where[j] == src) == 1 for c in unit_classes[i]):
                    continue                                                # keep the class's held-out coverage
                before = err()
                put(i, dst)
                if err() < before - 1e-9:
                    improved = True
                else:
                    put(i, src)
        if not improved:
            break
    # feasibility report: why a requested split is empty / a class is not held out
    msgs, status = [], "ok"
    class_units = {c: len(v) for c, v in holders.items()}
    single = sorted(c for c, v in holders.items() if len(v) == 1)
    for s in held:
        if count[s] == 0:
            status = "insufficient"
            why = (f"the data has only {n} independent unit(s) for {len(active)} splits" if n < len(active) else
                   "every remaining unit holds the only training data of " +
                   ", ".join(f"{c} (in {class_units[c]} independent unit)" for c in single) if single else
                   f"the data has only {n} independent unit(s)")
            msgs.append(f"{s}: no independent unit can be held out - {why}. Capture more separate sessions "
                        f"(or set {s} to 0 %)")
    for c in sorted(holders):
        miss = [s for s in held if count[s] and not has(s, c)]
        if miss:
            status = "limited" if status == "ok" else status
            msgs.append(f"{c}: in {class_units[c]} independent unit(s) - not in {', '.join(miss)} "
                        f"(needs >= {1 + len(held)} separate sessions with it)")
    return where, {"status": status, "units": n, "class_units": class_units, "messages": msgs,
                   "images": {s: count[s] for s in SPLITS},
                   "target_images": {s: round(target[s], 1) for s in SPLITS}}


class DatasetService:
    def __init__(self, ws, catalog, cfg):
        self.ws, self.catalog, self.cfg = ws, catalog, cfg
        self.root = ws / "datasets" / "main"
        for d in ("images", "meta", "annotations/history", "labels/history", "versions", "thumbs", "videos"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._meta = None                                  # id -> meta (cache; all writes go through this service)
        self._plans = {}                                   # split plan id -> plan (in memory until applied)
        self._ann = None                                   # id -> annotation

    # ================================================================ cache
    def _load(self):
        with self._lock:
            if self._meta is None:
                meta = {f.stem: read_json_lenient(f) for f in (self.root / "meta").glob("*.json")}
                ann = {f.stem: read_json_lenient(f) for f in (self.root / "annotations").glob("*.json")}
                self._meta = {k: v for k, v in meta.items() if v}
                self._ann = {k: v for k, v in ann.items() if v}
            return self._meta, self._ann

    def reload(self):
        with self._lock:
            self._meta = self._ann = None

    # ================================================================ ownership (product / variant)
    # Every image is OWNED by at most one product variant (meta product_id + variant_id, which must exist in the
    # catalog). Another variant may use it only through an explicit, reasoned share (meta shared_with). A variant's
    # dataset = its owned images + images explicitly shared with it - never images that merely look alike, have the
    # same file name or carry same-named classes. Splits, versions, readiness and annotation classes are computed
    # per variant scope; a workspace-wide operation is refused once two variants have data (it would mix them).
    @staticmethod
    def owner_of(meta):
        return (meta["product_id"], meta["variant_id"]) if meta.get("product_id") and meta.get("variant_id") else None

    @staticmethod
    def shares_of(meta):
        return [(s["product_id"], s["variant_id"]) for s in meta.get("shared_with") or []]

    def in_scope(self, meta, scope):
        scope = tuple(scope)
        return self.owner_of(meta) == scope or scope in self.shares_of(meta)

    def scope_images(self, scope, include_archived=False, owned_only=False):
        """The variant's dataset: images it owns (+ images explicitly shared with it unless owned_only)."""
        if not scope or not all(scope):
            raise DatasetError("choose a product variant")
        pid, vid = scope
        if not self.catalog.variant_exists(pid, vid):
            raise DatasetError(f"unknown product variant {pid}/{vid}")
        return [m for m in self.list_images(include_archived=include_archived)
                if self.owner_of(m) == (pid, vid) or (not owned_only and (pid, vid) in self.shares_of(m))]

    def file_users(self, file, excluding=()):
        """Records (ids) other than `excluding` that reference the stored image file `file` (product-scoped imports
        share ONE stored file between products' records)."""
        meta, _ = self._load()
        ex = set(excluding)
        return [i for i, m in meta.items() if m.get("file") == file and i not in ex]

    def missing_files(self):
        """Records whose stored image file is missing: [{id, file, product_id, variant_id, in_versions}]."""
        meta, _ = self._load()
        locked = self.ids_in_versions()
        return [{"id": i, "file": m.get("file"), "product_id": m.get("product_id"), "variant_id": m.get("variant_id"),
                 "in_versions": i in locked}
                for i, m in meta.items() if m.get("file") and not (self.root / "images" / m["file"]).exists()]

    def owners_with_data(self):
        return sorted({self.owner_of(m) for m in self.list_images() if self.owner_of(m)})

    def resolve_scope(self, scope, what):
        """-> (images, scope) for an operation over a dataset. With a scope: exactly that variant's images. Without:
        the legacy workspace-wide dataset, allowed ONLY while at most one variant has data (nothing to mix)."""
        if scope:
            return self.scope_images(tuple(scope)), tuple(scope)
        owners = self.owners_with_data()
        if len(owners) > 1:
            raise DatasetError(f"{len(owners)} product variants have data ({', '.join(self.catalog.variant_label(*o) for o in owners)}) - "
                               f"choose the product variant to {what}; its data is never mixed with another product's")
        return self.list_images(), (owners[0] if owners else None)

    def _class_stamp(self, pid, vid):
        d = self.catalog._rdir(pid, vid)
        files = sorted(d.glob("rev_*.json")) if d.exists() else []
        cf = self.catalog.dir / "classes.json"
        pf = self.catalog.dir / "products" / f"{pid}.json"            # declared class_config lives on the variant
        return (tuple((f.name, f.stat().st_mtime_ns) for f in files), cf.stat().st_mtime_ns if cf.exists() else 0,
                pf.stat().st_mtime_ns if pf.exists() else 0)

    def variant_classes(self, pid, vid):
        cache = self.__dict__.setdefault("_vcls", {})
        st = self._class_stamp(pid, vid)
        hit = cache.get((pid, vid))
        if hit is None or hit[0] != st:
            hit = cache[(pid, vid)] = (st, list(self.catalog.variant_classes(pid, vid)))
        return hit[1]

    def allowed_classes(self, meta, memo=None):
        """Classes a box on this image may have: its owner variant's class configuration, narrowed to what every
        variant it is shared with also knows. None = the image belongs to no variant (legacy workspace-wide data).
        memo: a dict shared by one pass over many images (each lookup checks the catalog files on disk)."""
        owner, shares = self.owner_of(meta), self.shares_of(meta)
        scopes = ([owner] if owner else []) + shares
        if not scopes:
            return None
        key = tuple(tuple(s) for s in scopes)
        if memo is not None and key in memo:
            return memo[key]
        out = None
        for s in scopes:
            cs = set(self.variant_classes(*s)) if self.catalog.variant_exists(*s) else set()
            out = cs if out is None else out & cs
        if memo is not None:
            memo[key] = out
        return out

    def check_packet_tags(self, pid, vid, ptids):
        """Packet tags of an image must be packet types configured for ITS variant (never another product's)."""
        ptids = list(ptids or [])
        if not ptids:
            return
        if not (pid and vid):
            return                       # legacy workspace-wide data (no owner): its tags are not variant-scoped
        allowed = {p["id"]: p for p in self.catalog.variant_packet_types(pid, vid)}
        if not allowed:
            raise DatasetError(f"{self.catalog.variant_label(pid, vid)} has no packets configured yet - define them in "
                               "Products & Recipes first.")
        bad = [x for x in ptids if x not in allowed]
        if bad:
            names = {p["id"]: p["code"] for p in self.catalog.list_packet_types()}
            raise DatasetError(f"Packet(s) {', '.join(names.get(x, x) for x in bad)} are not configured for "
                               f"{self.catalog.variant_label(pid, vid)}.")

    def _check_owner(self, pid, vid):
        """Referential integrity of an image's owner: none, or an existing product (+ an existing variant of it)."""
        if vid and not pid:
            raise DatasetError("a variant needs its product")
        if pid and vid and not self.catalog.variant_exists(pid, vid):
            raise DatasetError(f"unknown product variant {pid}/{vid}")
        if pid and not vid:
            self.catalog.get_product(pid)

    def share_images(self, ids, pid, vid, reason, remove=False):
        """EXPLICIT sharing: let another variant use images it does not own (e.g. background negatives), with a
        reason. Refused when an image's boxes are not classes of that variant. remove=True ends the share."""
        if not str(reason or "").strip():
            raise DatasetError("a reason is required")
        self._check_owner(pid, vid)
        if not pid or not vid:
            raise DatasetError("choose the product variant to share with")
        staged = []
        for image_id in dict.fromkeys(ids):
            m = dict(self.get_meta(image_id))
            shares = [s for s in m.get("shared_with") or [] if (s["product_id"], s["variant_id"]) != (pid, vid)]
            if not remove:
                if self.owner_of(m) == (pid, vid):
                    raise DatasetError(f"{m['original_name']} is already owned by {self.catalog.variant_label(pid, vid)}")
                a = self.get_annotation(image_id)
                bad = sorted({b["class_name"] for b in (a or {}).get("boxes", [])} - set(self.variant_classes(pid, vid)))
                if bad:
                    raise DatasetError(f"{m['original_name']}: its boxes ({', '.join(bad)}) are not packets of "
                                       f"{self.catalog.variant_label(pid, vid)} - it cannot be shared with it")
                shares.append({"product_id": pid, "variant_id": vid, "reason": str(reason).strip(),
                               "by": current_user(), "at": now_iso()})
            m["shared_with"] = shares
            staged.append(m)
        for m in staged:
            write_json(self.root / "meta" / f"{m['id']}.json", m)
            with self._lock:
                self._meta[m["id"]] = m
        self.ws.audit("dataset.unshare" if remove else "dataset.share", f"{pid}/{vid}", ids=list(ids), reason=reason)
        return {"images": len(staged), "variant": f"{pid}/{vid}", "shared": not remove}

    # ================================================================ queries
    def image_path(self, image_id):
        m = self.get_meta(image_id)
        return self.root / "images" / m["file"]

    def get_meta(self, image_id):
        meta, _ = self._load()
        if image_id not in meta:
            raise DatasetError(f"unknown image {image_id}")
        return meta[image_id]

    def get_annotation(self, image_id):
        _, ann = self._load()
        return ann.get(image_id)

    def status_of(self, image_id):
        a = self.get_annotation(image_id)
        return a["status"] if a else UNANNOTATED

    def list_images(self, product_id=None, variant_id=None, packet_type_id=None, status=None, split=None,
                    appearance=None, ids=None, include_archived=False):
        """Metadata of matching images (sorted by import time, then name). appearance=(ptid, rev)."""
        meta, _ = self._load()
        with self._lock:
            metas = list(meta.values())
        out = []
        for m in metas:
            if ids is not None and m["id"] not in ids:
                continue
            if m.get("archived") and not include_archived:
                continue
            if product_id and m.get("product_id") != product_id:
                continue
            if variant_id and m.get("variant_id") != variant_id:
                continue
            if packet_type_id and packet_type_id not in (m.get("packet_type_ids") or []):
                continue
            if split and m.get("split") != split:
                continue
            if appearance and (m.get("appearance") or {}).get(appearance[0]) != appearance[1]:
                continue
            if status and self.status_of(m["id"]) != status:
                continue
            out.append(m)
        return sorted(out, key=lambda m: (m["imported_at"], m["original_name"]))

    def stats(self, images=None):
        images = self.list_images() if images is None else images
        names = set(self.catalog.class_names())
        allowed_memo = {}
        s = {"total": len(images), ANNOTATED: 0, NEGATIVE: 0, UNANNOTATED: 0, "invalid": 0, "boxes": 0,
             "per_class": {}, "per_split": {k: 0 for k in SPLITS}}
        for m in images:
            st = self.status_of(m["id"])
            s[st] += 1
            s["per_split"][m.get("split", "train")] = s["per_split"].get(m.get("split", "train"), 0) + 1
            a = self.get_annotation(m["id"])
            if a:
                if self.annotation_issues(m, a, names, allowed_memo):
                    s["invalid"] += 1
                for b in a["boxes"]:
                    s["boxes"] += 1
                    s["per_class"][b["class_name"]] = s["per_class"].get(b["class_name"], 0) + 1
        s["remaining"] = s[UNANNOTATED]
        s["done"] = s[ANNOTATED] + s[NEGATIVE]
        return s

    # ================================================================ import / capture
    def _auto_split(self, sha1, group=None):
        """Deterministic split by GROUP (video / photo burst / capture session) when known, else by image hash:
        frames of one recording can never end up on both sides of a train / test boundary."""
        sp = self.cfg["readiness"]["auto_split"]
        key = hashlib.md5(str(group).encode("utf-8"), usedforsecurity=False).hexdigest() if group else sha1
        v = int(key[:8], 16) % 100
        if v < sp["train"]:
            return "train"
        return "val" if v < sp["train"] + sp["val"] else "test"

    def _known_sha1(self):
        meta, _ = self._load()
        with self._lock:
            return {m["sha1"]: m["id"] for m in meta.values()}

    def _known_in_scope(self, scope):
        """{sha1: image id} of the images already in ONE dataset - a product variant's own + explicitly shared ones
        (scope None = images without a product). Duplicates are judged here only: the same file may be imported
        into another product as that product's own record (own annotation, split and history)."""
        meta, _ = self._load()
        with self._lock:
            if scope is None:
                return {m["sha1"]: m["id"] for m in meta.values() if self.owner_of(m) is None}
            return {m["sha1"]: m["id"] for m in meta.values() if self.in_scope(m, scope)}

    def _stored_file(self, sha):
        """The stored file of an image with this content, if any (shared physically by records of other products)."""
        meta, _ = self._load()
        with self._lock:
            for m in meta.values():
                if m.get("sha1") == sha and (self.root / "images" / m["file"]).exists():
                    return m["file"]
        return None

    def _default_appearance(self, ptids):
        """Tag = the newest appearance revision that is already trusted (baseline / verified) - imported legacy data
        must not be counted as evidence for an appearance revision that is still pending."""
        out = {}
        for ptid in ptids:
            try:
                pt = self.catalog.get_packet_type(ptid)
            except Exception:
                continue
            ok = [a["rev"] for a in pt["appearance_revisions"] if a["status"] in ("baseline", "verified")]
            out[ptid] = max(ok) if ok else pt["current_appearance"]
        return out

    def _add_file(self, src, tags, split, source, known, original_name=None, group=None, extra=None):
        src = Path(src)
        self._check_owner(tags.get("product_id"), tags.get("variant_id"))
        sha = _sha1(src)
        if sha in known:
            return None, known[sha]
        w, h = _image_size(src)
        image_id = f"img_{sha[:12]}"
        if image_id in (self._meta or {}):              # the same file already belongs to another product: a new,
            owner = f"{tags.get('product_id') or ''}/{tags.get('variant_id') or ''}"   # independent record
            base = f"{image_id}_{hashlib.md5(owner.encode('utf-8'), usedforsecurity=False).hexdigest()[:6]}"
            image_id, k = base, 1
            while image_id in self._meta:
                image_id, k = f"{base}_{k}", k + 1
        stored = self._stored_file(sha)                  # one physical copy, referenced by every product's record
        dst = self.root / "images" / (stored or f"{image_id}{src.suffix.lower()}")
        if not stored:
            shutil.copy2(src, dst)
        ptids = list(tags.get("packet_type_ids") or [])
        appearance = dict(tags.get("appearance") or {}) or self._default_appearance(ptids)
        # `group` remains the compatibility field for older workspaces and APIs.  New
        # records also store the provenance concepts separately: an import batch is
        # never a capture session, and only an explicit session participates in the
        # recorded-session grouping used by the split planner.
        group = group or tags.get("recording_session_id") or tags.get("group") or None
        batch_id = (extra or {}).get("import_batch_id") or tags.get("import_batch_id")
        m = {"id": image_id, "file": dst.name, "original_name": original_name or src.name, "sha1": sha,
             "width": w, "height": h, "imported_at": now_iso(), "imported_by": current_user(), "source": source,
             "product_id": tags.get("product_id"), "variant_id": tags.get("variant_id"),
             "packet_type_ids": ptids, "appearance": appearance,
             "split": self._auto_split(sha, group) if split in (None, "auto") else split, "group": group,
             "recording_session_id": group, "import_batch_id": batch_id,
             "dhash": dhash(dst), "note": tags.get("note", "")}
        if extra:                                        # e.g. provenance of an imported source (never overrides)
            m.update({k: v for k, v in extra.items() if k not in m})
        if m["split"] not in SPLITS:
            raise DatasetError(f"invalid split {split}")
        write_json(self.root / "meta" / f"{image_id}.json", m)
        with self._lock:
            self._meta[image_id] = m
        known[sha] = image_id
        return image_id, None

    def import_images(self, paths, tags=None, split="auto", source="import", progress=None, cancel=None, extras=None):
        """Copy image files into the dataset (exact duplicates by SHA-1 are skipped). Returns a summary."""
        self._load()
        tags = tags or {}
        self._check_owner(tags.get("product_id"), tags.get("variant_id"))
        self.check_packet_tags(tags.get("product_id"), tags.get("variant_id"), tags.get("packet_type_ids"))
        scope = (tags["product_id"], tags["variant_id"]) if tags.get("product_id") and tags.get("variant_id") else None
        known, everywhere = self._known_in_scope(scope), self._known_sha1()
        res = {"imported": [], "duplicates": [], "errors": [], "also_in_other_products": 0}
        paths = [Path(p) for p in paths]
        # One stable identity per import operation. It is provenance only; it is
        # deliberately excluded from split grouping so independent photos imported
        # together remain independently groupable.
        batch_id = "batch_" + uuid.uuid4().hex
        for i, p in enumerate(paths):
            if cancel and cancel():
                res["cancelled"] = True
                break
            if p.suffix.lower() not in IMAGE_EXT:
                res["errors"].append(f"{p.name}: not an image ({p.suffix})")
                continue
            try:
                extra = dict((extras or {}).get(str(p)) or {})
                extra.setdefault("import_batch_id", batch_id)
                new, dup = self._add_file(p, tags, split, source, known, extra=extra)
                (res["imported"] if new else res["duplicates"]).append(new or dup)
                if new and self.get_meta(new)["sha1"] in everywhere:
                    res["also_in_other_products"] += 1     # same file, separate record (stored once)
            except Exception as e:
                res["errors"].append(f"{p.name}: {e}")
            if progress:
                progress(i + 1, len(paths))
        res["import_batch_id"] = batch_id
        self.ws.audit("dataset.import", "main", n=len(res["imported"]), duplicates=len(res["duplicates"]),
                      source=source, tags={k: v for k, v in tags.items() if k != "note"})
        return res

    def add_frame(self, frame_bgr, tags=None, split="auto"):
        """Camera capture -> dataset image (JPEG)."""
        import tempfile

        import cv2
        fd, tmp = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            if not cv2.imwrite(tmp, frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise DatasetError("could not encode the captured frame")
            res = self.import_images([tmp], tags, split, source="capture")
        finally:
            os.unlink(tmp)
        if res["errors"]:
            raise DatasetError(res["errors"][0])
        return (res["imported"] or res["duplicates"])[0]

    def import_yolo_dataset(self, folder, tags=None, register_unknown_classes=False, limit=None, progress=None,
                            cancel=None, product_by_manifest=None):
        """Import an Ultralytics YOLO dataset (data.yaml + images/<split> + labels/<split>) WITH its existing labels.
        Labels are converted, not invented: a missing label file -> unannotated; an empty label file -> negative.
        product_by_manifest: {manifest product value: (product_id, variant_id)} - tags from a manifest CSV with
        `image_path` and `product` columns (e.g. POC2 v2_manifest.csv), when present.
        Optional per-image manifest columns (provenance of a consolidated dataset): `group` (capture session),
        `original_name`, `held` (1 = every box of the image is a packet in the operator's hand) and `meta_<key>`
        (stored as meta <key>; never overrides a platform field)."""
        folder = Path(folder)
        data = folder / "data.yaml"
        if not data.exists():
            raise DatasetError(f"no data.yaml in {folder}")
        y = yaml.safe_load(data.read_text(encoding="utf-8-sig")) or {}
        names = y.get("names")
        names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names or [])
        if not names:
            raise DatasetError("data.yaml has no class names")
        known_cls = set(self.catalog.class_names())
        unknown = [n for n in names if n not in known_cls]
        if unknown and not register_unknown_classes:
            raise DatasetError("classes not registered in the platform: " + ", ".join(unknown)
                               + " - add their packet types first, or allow registering them")
        for n in unknown:
            self.catalog.add_class(n, "packet", f"registered by YOLO import from {folder.name}")
        manifest, manifest_errors = {}, []
        from ..tabular import DATASET_MANIFEST_SCHEMA, check_header, validate_row
        for mf in folder.glob("*manifest*.csv"):
            with open(mf, encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                bad_header = check_header(reader.fieldnames, DATASET_MANIFEST_SCHEMA)
                if bad_header:                           # typed columns: a manifest without image_path is refused
                    raise DatasetError(f"{mf.name}: " + "; ".join(bad_header))
                for line, row in enumerate(reader, start=2):
                    typed, errs = validate_row(row, DATASET_MANIFEST_SCHEMA, line)
                    if errs:                             # a row with a wrong data type is not used at all
                        manifest_errors += [f"{mf.name} {e}" for e in errs]
                        continue
                    manifest[typed["image_path"]] = {k: ("" if v is None else v) for k, v in typed.items()}
        files = []
        for split_dir in sorted((folder / "images").iterdir()) if (folder / "images").is_dir() else []:
            split = {"valid": "val", "validation": "val"}.get(split_dir.name, split_dir.name)
            if split not in SPLITS or not split_dir.is_dir():
                continue
            files += [(split, split_dir.name, f) for f in sorted(split_dir.iterdir()) if f.suffix.lower() in IMAGE_EXT]
        if limit:
            files = files[:int(limit)]
        if not files:
            raise DatasetError(f"no images under {folder / 'images'}/<train|val|test>")
        self._load()
        tags = dict(tags or {})
        batch_id = "batch_" + uuid.uuid4().hex
        known_by = {}                                    # duplicates are judged per product variant (row scope)
        res = {"imported": [], "duplicates": [], "errors": list(manifest_errors), "annotated": 0, "negative": 0,
               "unannotated": 0}
        pt_by_class = {p["class_name"]: p["id"] for p in self.catalog.list_packet_types()}
        for i, (split, split_name, f) in enumerate(files):
            if cancel and cancel():
                res["cancelled"] = True
                break
            try:
                label = folder / "labels" / split_name / f"{f.stem}.txt"
                boxes = None
                row = manifest.get(f"images/{split_name}/{f.name}")
                held = (row or {}).get("held") is True
                if label.exists():
                    w, h = _image_size(f)
                    boxes = []
                    for ln, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                        parts = line.split()
                        if not parts:
                            continue
                        if len(parts) != 5:
                            raise DatasetError(f"{label.name} line {ln}: expected 5 values (detection labels)")
                        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                        if not 0 <= c < len(names):
                            raise DatasetError(f"{label.name} line {ln}: class id {c} not in data.yaml")
                        boxes.append({"class_name": names[c], "x1": round((cx - bw / 2) * w, 1),
                                      "y1": round((cy - bh / 2) * h, 1), "x2": round((cx + bw / 2) * w, 1),
                                      "y2": round((cy + bh / 2) * h, 1), **({"held": True} if held else {})})
                t = dict(tags)
                if product_by_manifest and row and row.get("product") in product_by_manifest:
                    t["product_id"], t["variant_id"] = product_by_manifest[row["product"]]
                if boxes and not t.get("packet_type_ids"):
                    t["packet_type_ids"] = sorted({pt_by_class[b["class_name"]] for b in boxes
                                                   if b["class_name"] in pt_by_class})
                group = (row or {}).get("group") or None
                extra = {"import_batch_id": batch_id,
                         **{k[5:]: v for k, v in (row or {}).items() if k.startswith("meta_") and k[5:] and v != ""}}
                sc = (t["product_id"], t["variant_id"]) if t.get("product_id") and t.get("variant_id") else None
                if sc not in known_by:
                    known_by[sc] = self._known_in_scope(sc)
                new, dup = self._add_file(f, t, split, "yolo_import", known_by[sc],
                                          original_name=(row or {}).get("original_name") or f.name,
                                          group=group, extra=extra)
                if not new:
                    res["duplicates"].append(dup)
                    continue
                res["imported"].append(new)
                if boxes is None:
                    res["unannotated"] += 1
                else:
                    self._write_annotation(new, boxes, NEGATIVE if not boxes else ANNOTATED, source="yolo_import")
                    res["negative" if not boxes else "annotated"] += 1
            except Exception as e:
                res["errors"].append(f"{f.name}: {e}")
            if progress:
                progress(i + 1, len(files))
        self.ws.audit("dataset.import_yolo", "main", folder=str(folder), n=len(res["imported"]),
                      annotated=res["annotated"], negative=res["negative"], errors=len(res["errors"]))
        res["import_batch_id"] = batch_id
        return res

    # ================================================================ tags / split / delete
    def update_tags(self, ids, **changes):
        allowed = {"product_id", "variant_id", "packet_type_ids", "appearance", "split", "note", "group",
                   "recording_session_id",
                   "scenario", "inspection_cycle"}
        bad = set(changes) - allowed
        if bad:
            raise DatasetError(f"cannot change {bad}")
        # inspection-case labels (evaluation of the inspection DECISION): what the image shows, as stated by a person
        # - never derived from the model. None clears the label.
        if changes.get("scenario") not in (None, "", *SCENARIO_LABELS):
            raise DatasetError(f"scenario must be one of {', '.join(SCENARIO_LABELS)} (or empty)")
        if "scenario" in changes and not changes["scenario"]:
            changes["scenario"] = None
        if "inspection_cycle" in changes:
            cyc = str(changes["inspection_cycle"] or "").strip()
            if len(cyc) > 80:
                raise DatasetError("inspection_cycle: at most 80 characters")
            changes["inspection_cycle"] = cyc or None
        if "recording_session_id" in changes:
            session = str(changes["recording_session_id"] or "").strip()
            if len(session) > 200:
                raise DatasetError("recording_session_id: at most 200 characters")
            changes["recording_session_id"] = session or None
        if "split" in changes and changes["split"] not in SPLITS:
            raise DatasetError(f"split must be one of {SPLITS}")
        owner_change = "product_id" in changes or "variant_id" in changes
        locked = self.ids_in_versions() if ("split" in changes or owner_change) else set()
        staged = []
        for image_id in ids:                          # validate EVERY image first: all or nothing
            m = dict(self.get_meta(image_id))
            if "split" in changes and image_id in locked and changes["split"] != m["split"]:
                raise DatasetError(f"{m['original_name']} is part of a dataset version; its split is frozen")
            new = {**m, **changes}
            if "packet_type_ids" in changes and changes["packet_type_ids"]:
                self.check_packet_tags(new.get("product_id"), new.get("variant_id"), changes["packet_type_ids"])
            if owner_change and (new.get("product_id"), new.get("variant_id")) != (m.get("product_id"), m.get("variant_id")):
                self._check_owner(new.get("product_id"), new.get("variant_id"))
                if image_id in locked and self.owner_of(m):
                    raise DatasetError(f"{m['original_name']} is part of a frozen dataset version of "
                                       f"{self.catalog.variant_label(*self.owner_of(m))}; its owner cannot change")
                a = self.get_annotation(image_id)
                if a and a["boxes"] and self.owner_of(new):
                    allowed = set(self.variant_classes(*self.owner_of(new)))
                    bad = sorted({b["class_name"] for b in a["boxes"] if b["class_name"] not in allowed})
                    if bad:
                        raise DatasetError(f"{m['original_name']}: its boxes ({', '.join(bad)}) are not packets of "
                                           f"{self.catalog.variant_label(*self.owner_of(new))} - it cannot move there "
                                           "with these annotations")
            staged.append((image_id, m))
        for image_id, m in staged:
            if "group" in changes and (changes["group"] or None) != (m.get("group") or None):
                # recording-session corrections are recorded, never silent (who, when, from what)
                m.setdefault("group_history", []).append({"from": m.get("group"), "from_source": m.get("group_source"),
                                                          "to": changes["group"] or None, "by": current_user(),
                                                          "at": now_iso()})
                m["group_source"] = "manual" if changes["group"] else None
                m["recording_session_id"] = changes["group"] or None
            elif "recording_session_id" in changes and (changes["recording_session_id"] or None) != (m.get("recording_session_id") or m.get("group") or None):
                m.setdefault("group_history", []).append({"from": m.get("recording_session_id") or m.get("group"),
                                                          "from_source": m.get("group_source"),
                                                          "to": changes["recording_session_id"] or None,
                                                          "by": current_user(), "at": now_iso()})
                m["group_source"] = "manual" if changes["recording_session_id"] else None
                m["group"] = changes["recording_session_id"] or None
                m["recording_session_id"] = changes["recording_session_id"] or None
            m.update(changes)
            if "group" in changes and "recording_session_id" not in changes:
                m["recording_session_id"] = m.get("group") or None
            if "recording_session_id" in changes and "group" not in changes:
                m["group"] = m.get("recording_session_id") or None
            if "group" in changes and not changes["group"]:
                m["group"] = None
                m["recording_session_id"] = None
            if "packet_type_ids" in changes and "appearance" not in changes:
                # keep the appearance tags of packets that stay tagged; new packets get the trusted default
                old = m.get("appearance") or {}
                dflt = self._default_appearance(changes["packet_type_ids"])
                m["appearance"] = {k: old.get(k, dflt.get(k)) for k in changes["packet_type_ids"]}
            write_json(self.root / "meta" / f"{image_id}.json", m)
            with self._lock:
                self._meta[image_id] = m
        self.ws.audit("dataset.tags", "main", n=len(ids), changes=changes)

    def ids_in_versions(self):
        out = set()
        for v in self.list_versions():
            out |= {x["id"] for x in v["images"]}
        return out

    def image_usage(self, image_id):
        """Where an image is used: frozen dataset versions (they must stay reproducible), models trained on it
        (lineage by SHA-1), evaluations that scored it. Read-only."""
        m = self.get_meta(image_id)
        versions = [v["version"] for v in self.list_versions() if any(x["id"] == image_id for x in v["images"])]
        models = []
        for d in sorted((self.ws.root / "models").glob("model_*")):
            sha = read_json_lenient(d / "training_images.json") or []
            if m["sha1"] in sha:
                rec = read_json_lenient(d / "model.json") or {}
                models.append({"id": d.name, "name": f"{rec.get('name', d.name)} v{rec.get('version', '?')}"})
        evals = 0
        for f in (self.ws.root / "evaluations").glob("*.json"):
            e = read_json_lenient(f) or {}
            if any(x.get("id") == image_id for x in (e.get("inputs") or {}).get("images", [])):
                evals += 1
        a = self.get_annotation(image_id)
        return {"id": image_id, "name": m["original_name"], "sha1": m["sha1"], "archived": bool(m.get("archived")),
                "annotation_revision": a and a["revision"], "label": (self.get_label(image_id) or {}).get("label"),
                "versions": versions, "trained_models": models, "evaluations": evals,
                "can_delete": not versions,
                "explanation": (f"part of frozen dataset version(s) {', '.join('v' + str(x) for x in versions)}: "
                                "deleting it would break their reproducibility - remove it from the dataset instead "
                                "(the versions keep it)") if versions else
                               (f"models {', '.join(x['name'] for x in models)} were trained on it: deleting keeps their "
                                "lineage record (SHA-1) but the image itself is gone" if models else
                                "not used by any dataset version or model")}

    def delete_images(self, ids, confirm_lineage=False):
        """PERMANENTLY remove images that are not part of any dataset version: the image file, metadata, current
        annotation + every annotation revision, classification label + revisions and the thumbnail. Nothing else
        is touched (the original source files outside the workspace are never deleted). Images used to train a
        model need confirm_lineage (their SHA-1 stays in the model's lineage record)."""
        ids = list(dict.fromkeys(ids))
        locked = self.ids_in_versions() & set(ids)
        if locked:
            raise DatasetError(f"{len(locked)} selected image(s) belong to a frozen dataset version and cannot be "
                               "deleted - remove them from the dataset instead (the versions keep them)")
        if not confirm_lineage:
            used = [u for u in (self.image_usage(i) for i in ids) if u["trained_models"]]
            if used:
                raise DatasetError(f"{len(used)} image(s) were used to train model(s) "
                                   f"{', '.join(sorted({x['name'] for u in used for x in u['trained_models']}))} - "
                                   "confirm to delete them anyway (the models keep their lineage record)")
        gone = []
        for image_id in ids:
            m = self.get_meta(image_id)
            shared_file = any(o["file"] == m["file"] and o["id"] != image_id for o in (self._meta or {}).values())
            for p in ([] if shared_file else [self.root / "images" / m["file"]]) + [self.root / "meta" / f"{image_id}.json",
                      self.root / "annotations" / f"{image_id}.json", self.root / "labels" / f"{image_id}.json",
                      self.root / "thumbs" / f"{image_id}.jpg"]:
                if p.exists():
                    p.unlink()
            for d in (self.root / "annotations" / "history" / image_id, self.root / "labels" / "history" / image_id):
                if d.exists():
                    shutil.rmtree(d)
            with self._lock:
                if self._meta is not None:
                    self._meta.pop(image_id, None)
                if self._ann is not None:
                    self._ann.pop(image_id, None)
            gone.append({"id": image_id, "name": m["original_name"], "sha1": m["sha1"]})
        self.ws.audit("dataset.delete", "main", ids=ids, images=gone)
        return {"deleted": len(gone), "images": gone}

    def archive_images(self, ids, reason, archived=True):
        """Remove images from the working dataset WITHOUT deleting anything (or restore them): they disappear from
        the image list, readiness, splits and new versions; frozen versions and models keep their references."""
        if archived and not str(reason or "").strip():
            raise DatasetError("a reason is required")
        for image_id in ids:
            m = dict(self.get_meta(image_id))
            m["archived"] = bool(archived)
            if archived:
                m["archived_reason"], m["archived_at"], m["archived_by"] = str(reason).strip(), now_iso(), current_user()
            write_json(self.root / "meta" / f"{image_id}.json", m)
            with self._lock:
                self._meta[image_id] = m
        self.ws.audit("dataset.archive" if archived else "dataset.restore", "main", ids=list(ids), reason=reason)
        return {"images": len(ids), "archived": bool(archived)}

    # ================================================================ annotations
    def annotation_issues(self, meta, ann, class_names=None, allowed_memo=None):
        """Validation errors of one annotation (empty list = valid). allowed_memo: see allowed_classes."""
        class_names = set(self.catalog.class_names()) if class_names is None else class_names
        errs = []
        if ann["status"] == NEGATIVE and ann["boxes"]:
            errs.append("marked negative but has boxes")
        if ann["status"] == ANNOTATED and not ann["boxes"]:
            errs.append("annotated without boxes (mark it negative instead)")
        W, H = meta["width"], meta["height"]
        allowed = self.allowed_classes(meta, allowed_memo)
        owner = self.owner_of(meta)
        not_held =set((self.cfg.get("annotation") or {}).get("held_not_allowed", {}).get(
            f"{owner[0]}/{owner[1]}" if owner else "", []))
        for i, b in enumerate(ann["boxes"], 1):
            if b.get("held") and b["class_name"] in not_held:
                errs.append(f"box {i}: {b['class_name']} must not be annotated in hand for this product - "
                            "annotate it only when it lies above the inverter (unmark 'in hand' or remove the box)")
            if b["class_name"] not in class_names:
                errs.append(f"box {i}: unknown class {b['class_name']}")
            elif allowed is not None and b["class_name"] not in allowed:
                errs.append(f"box {i}: class {b['class_name']} is not a packet of "
                            f"{self.catalog.variant_label(*self.owner_of(meta)) if self.owner_of(meta) else 'the variants sharing this image'}"
                            + ("" if allowed else " (define its expected packets in Products & Recipes first)"))
            if b["x2"] - b["x1"] < MIN_BOX_PX or b["y2"] - b["y1"] < MIN_BOX_PX:
                errs.append(f"box {i}: too small or inverted")
            if b["x1"] < -1 or b["y1"] < -1 or b["x2"] > W + 1 or b["y2"] > H + 1:
                errs.append(f"box {i}: outside the image")
        return errs

    def label_diagnosis(self, meta, ann, class_names=None):
        """One image's labels against the project's annotation rules - the four concepts are kept separate:

          annotation status  unannotated | annotated (reviewed, has boxes) | negative (reviewed, intentionally no
                             target object: zero boxes is CORRECT for a confirmed negative without packet tags)
          label validity     saved boxes are structurally valid (known class, inside the image, not degenerate)
          label completeness every packet the image is TAGGED as showing has at least one box of its class
          tag consistency    boxes of classes the image is not tagged with (warning: tag or label may be wrong)

        Categories: ok | not_annotated | invalid | class_mismatch (a tagged class has no box but boxes of
        untagged classes exist - typically a box drawn with the wrong class) | missing_box | negative_with_tags |
        unknown_tag (a tag points to a packet type that no longer exists) | untagged_classes (warning only)."""
        tags, unknown_tags = [], []
        for ptid in meta.get("packet_type_ids") or []:
            try:
                pt = self.catalog.get_packet_type(ptid)
                tags.append({"packet_type_id": ptid, "code": pt["code"], "class_name": pt["class_name"]})
            except Exception:
                unknown_tags.append(ptid)
        expected = [t["class_name"] for t in tags]
        actual = {}
        for b in (ann or {}).get("boxes", []):
            actual[b["class_name"]] = actual.get(b["class_name"], 0) + 1
        # a packet configured "hidden after placement" is legitimately invisible in a correct image: its tag without
        # a box is not an annotation gap (whether it was placed is an inspection-case question, not a box question)
        hidden = {t["class_name"] for t in tags
                  if (self.catalog.get_packet_type(t["packet_type_id"]) or {}).get("placement")
                  == "hidden_after_placement"}
        missing = [c for c in expected if c not in actual and c not in hidden]
        unexpected = sorted(c for c in actual if c not in expected) if expected else []
        status = ann["status"] if ann else UNANNOTATED
        errors = self.annotation_issues(meta, ann, class_names) if ann else []
        d = {"id": meta["id"], "name": meta["original_name"], "split": meta.get("split"), "group": meta.get("group"),
             "status": status, "revision": ann.get("revision") if ann else None, "tags": tags,
             "unknown_tags": unknown_tags, "expected": expected, "actual": actual, "missing": missing,
             "unexpected": unexpected, "validity_errors": errors, "complete": True, "category": "ok",
             "explanation": "labels match the image tags"}
        if not ann:
            d.update(complete=False, category="not_annotated", explanation="not reviewed / annotated yet")
        elif errors:
            d.update(complete=False, category="invalid", explanation="the saved labels are invalid: " + "; ".join(errors))
        elif unknown_tags:
            d.update(complete=False, category="unknown_tag", explanation="tagged with packet type(s) that no longer "
                     f"exist: {', '.join(unknown_tags)} - correct the image tags")
        elif status == NEGATIVE and expected:
            d.update(complete=False, category="negative_with_tags", explanation="marked as a confirmed negative (no "
                     f"objects) but tagged as showing {', '.join(expected)} - either draw the boxes or remove the tags")
        elif missing and unexpected:
            d.update(complete=False, category="class_mismatch", explanation=f"tagged {', '.join(missing)} but the "
                     f"box(es) are labelled {', '.join(unexpected)} - the box class is probably wrong (or the tag is)")
        elif missing:
            d.update(complete=False, category="missing_box", explanation=f"tagged {', '.join(missing)} but there is "
                     "no box of that class - if the packet IS visible, add just that box (the other boxes stay); if "
                     "it is not in the image, make the tags match the boxes (no box is redrawn)")
        elif unexpected:
            d.update(category="untagged_classes", explanation=f"boxes of {', '.join(unexpected)} although the image "
                     "is not tagged with them - check the tags (does not block training)")
        return d

    # what needs a PERSON at the boxes vs what is metadata only (never mixed in one list)
    DEFECT_CATEGORIES = ("not_annotated", "invalid", "class_mismatch", "negative_with_tags", "unknown_tag")
    TAG_CATEGORIES = ("missing_box",)

    def review_category(self, meta, ann=None):
        """"defect" (the boxes need work), "tags" (packet tags list a packet without a box: add that one box or
        make the tags match), or None. Untagged boxes are a warning only."""
        ann = self.get_annotation(meta["id"]) if ann is None else ann
        c = self.label_diagnosis(meta, ann)["category"]
        return "defect" if c in self.DEFECT_CATEGORIES else "tags" if c in self.TAG_CATEGORIES else None

    def sync_tags_to_boxes(self, ids, reason):
        """Set each image's packet tags to the packet types of the classes it has boxes of. Metadata only: the
        annotation (boxes, revision, history) and every frozen dataset version stay exactly as they are. Tags of
        packets configured "hidden after placement" are kept (their absence in an image is expected)."""
        if not str(reason or "").strip():
            raise DatasetError("a reason is required")
        pts = self.catalog.list_packet_types()
        by_class = {p["class_name"]: p["id"] for p in pts}
        hidden_ids = {p["id"] for p in pts if p.get("placement") == "hidden_after_placement"}
        changed = []
        for iid in ids:
            m = self.get_meta(iid)
            a = self.get_annotation(iid)
            if not a:
                continue
            boxed = [by_class[c] for c in dict.fromkeys(b["class_name"] for b in a["boxes"]) if c in by_class]
            keep = [t for t in (m.get("packet_type_ids") or []) if t not in boxed and t in hidden_ids]
            new = boxed + keep
            if sorted(new) != sorted(m.get("packet_type_ids") or []):
                changed.append({"id": iid, "from": list(m.get("packet_type_ids") or []), "to": new})
                self.update_tags([iid], packet_type_ids=new)
        self.ws.audit("dataset.sync_tags", "main", reason=reason, images=len(changed), changes=changed[:200])
        return {"changed": len(changed), "images": changed}

    def completeness_issues(self, meta, ann):
        """Completeness problems of one annotation as text (empty = complete). See label_diagnosis()."""
        if not ann:
            return []
        d = self.label_diagnosis(meta, ann)
        if d["category"] in ("ok", "untagged_classes", "invalid"):
            return []
        return [d["explanation"]]

    def state_fingerprint(self):
        """Changes whenever anything readiness depends on changes (labels, tags, splits, groups, classes)."""
        h = hashlib.sha1(usedforsecurity=False)
        for m in sorted(self.list_images(), key=lambda m: m["id"]):
            a = self.get_annotation(m["id"])
            h.update(repr((m["id"], m.get("split"), m.get("group"), sorted(m.get("packet_type_ids") or []),
                           sorted((m.get("appearance") or {}).items()), a and a["revision"], a and a["status"]))
                     .encode())
        h.update(repr(sorted(self.catalog.class_names())).encode())
        h.update(repr(sorted((p["id"], p["class_name"]) for p in self.catalog.list_packet_types())).encode())
        return h.hexdigest()

    def _write_annotation(self, image_id, boxes, status, source="manual"):
        old = self.get_annotation(image_id)
        if old:
            write_json(self.root / "annotations" / "history" / image_id / f"r{old['revision']:04d}.json", old)
        a = {"image_id": image_id, "revision": (old["revision"] + 1) if old else 1, "status": status,
             "boxes": boxes, "updated_at": now_iso(), "updated_by": current_user(), "source": source}
        write_json(self.root / "annotations" / f"{image_id}.json", a)
        with self._lock:
            self._ann[image_id] = a
        return a

    def save_annotation(self, image_id, boxes, negative=False, expected_revision=None):
        """Save an edited annotation as a new revision. expected_revision guards against overwriting a newer save
        (None = image had no annotation). Identical content is not re-saved (the revision stays)."""
        m = self.get_meta(image_id)
        old = self.get_annotation(image_id)
        if (old["revision"] if old else None) != expected_revision:
            raise AnnotationConflict("the annotation was changed elsewhere since it was opened - reload it")
        clean = [{"class_name": b["class_name"], "x1": round(float(min(b["x1"], b["x2"])), 1),
                  "y1": round(float(min(b["y1"], b["y2"])), 1), "x2": round(float(max(b["x1"], b["x2"])), 1),
                  "y2": round(float(max(b["y1"], b["y2"])), 1), **({"held": True} if b.get("held") else {})}
                 for b in boxes]                 # held: the packet is in the operator's hand (presentation condition)
        # saving checks STRUCTURE only (known class, inside the image, sensible size). Classes the recipe expects
        # but the image does not show are never required: an image with no box is saved as reviewed, no objects.
        status = NEGATIVE if (negative or not clean) else ANNOTATED
        errs = self.annotation_issues(m, {"status": status, "boxes": clean})
        if errs:
            raise DatasetError("; ".join(errs))
        if old and old["status"] == status and old["boxes"] == clean:
            return old
        a = self._write_annotation(image_id, clean, status)
        self.ws.audit("annotation.save", image_id, revision=a["revision"], status=status, boxes=len(clean))
        return a

    def annotation_history(self, image_id):
        d = self.root / "annotations" / "history" / image_id
        return [read_json(f) for f in sorted(d.glob("r*.json"))] if d.exists() else []

    # ================================================================ readiness
    # ================================================================ classification labels (image_label layer)
    # labels/<image_id>.json {image_id, revision, label, updated_at, updated_by, source}; labels/history/<id>/rNNNN.json
    # keep every earlier revision. Separate from the box annotations: an image can carry both, and a detection
    # annotation is never changed by labelling the image for a classification task.
    def get_label(self, image_id):
        return read_json_lenient(self.root / "labels" / f"{image_id}.json")

    def label_history(self, image_id):
        d = self.root / "labels" / "history" / image_id
        return [read_json(x) for x in sorted(d.glob("r*.json"))] if d.exists() else []

    def save_label(self, image_id, label, expected_revision=None, source="manual"):
        """Classification label of an image as a new revision (expected_revision guards concurrent edits)."""
        m = self.get_meta(image_id)
        label = str(label or "").strip()
        if label not in set(self.catalog.class_names()):
            raise DatasetError(f"unknown class {label!r}")
        allowed = self.allowed_classes(m)
        if allowed is not None and label not in allowed:
            raise DatasetError(f"class {label} is not a class of {self.catalog.variant_label(*self.owner_of(m)) if self.owner_of(m) else 'the variants sharing this image'}")
        old = self.get_label(image_id)
        if (old["revision"] if old else None) != expected_revision:
            raise AnnotationConflict("the label was changed elsewhere since it was opened - reload it")
        if old and old["label"] == label:
            return old
        if old:
            write_json(self.root / "labels" / "history" / image_id / f"r{old['revision']:04d}.json", old)
        rec = {"image_id": image_id, "revision": (old["revision"] + 1) if old else 1, "label": label,
               "updated_at": now_iso(), "updated_by": current_user(), "source": source}
        write_json(self.root / "labels" / f"{image_id}.json", rec)
        self.ws.audit("label.save", image_id, revision=rec["revision"], label=label)
        return rec

    def version_label(self, item):
        cur = self.get_label(item["id"])
        if cur and cur["revision"] == item["label_revision"]:
            return cur
        return read_json(self.root / "labels" / "history" / item["id"] / f"r{item['label_revision']:04d}.json")

    def _requirements(self):
        req = getattr(self, "requirements", None)
        if req is None:
            from ..requirements import Requirements
            req = Requirements(self.cfg, self.catalog)
        return req

    @staticmethod
    def session_of(meta):
        """Independent capture unit of an image: the authoritative recorded session, else the image itself.

        Older data can have either `group` or `recording_session_id` populated; both are the same provenance
        concept and must be treated as equivalent when planning splits or checking evidence.
        """
        return meta.get("recording_session_id") or meta.get("group") or f"image:{meta['id']}"

    @staticmethod
    def _session_key(meta):
        """Canonical recording group/session id used by the planner and readiness checks."""
        return meta.get("recording_session_id") or meta.get("group")

    @classmethod
    def _known_provenance(cls, meta):
        """True when the capture unit is KNOWN: a recorded session, or the frames of one imported video (its source
        video). Time-gap bursts and lone files are inferences / unknown provenance."""
        if cls._has_recorded_session(meta):
            return True
        g = str(cls._session_key(meta) or "")
        return g.startswith("video:") and meta.get("group_source") != "derived" and meta.get("source") == "video_frames"

    @classmethod
    def _has_recorded_session(cls, meta):
        session = cls._session_key(meta)
        return bool(session and meta.get("group_source") != "derived"
                    and not str(session).startswith(("burst:", "video:")))

    # ================================================================ readiness
    def readiness(self, classes, variants=(), retrain_appearances=(), task_type=None, scope=None):
        """Training readiness of the current dataset for `classes` of one TASK TYPE (default detection).
        Requirements per class come from the requirement profiles (vision_platform.requirements: task type + class
        risk) - nothing is hard-coded per product.
        variants: [(product_id, variant_id, label)] the model must serve (coverage + held-out scenario checks).
        retrain_appearances: [(packet_type_id, rev, label)] whose new appearance must be learned.
        Every check: {level ok|warning|blocker, status PASS|WARNING|BLOCKED, check, message, count, action,
        images (affected image ids), details (affected records: images, groups, pairs or classes)}.
        `fingerprint` identifies the dataset state the report was computed for (stale detection)."""
        from .. import tasktypes
        try:
            tt = tasktypes.require_supported(task_type)
        except tasktypes.TaskTypeError as e:
            raise DatasetError(str(e))
        req = self._requirements()
        r = self.cfg["readiness"]
        checks = []
        STATUS = {"ok": "PASS", "warning": "WARNING", "blocker": "BLOCKED"}

        def add(level, check, msg, images=None, details=None, action="", count=None):
            images = list(images or [])
            checks.append({"level": level, "status": STATUS[level], "check": check, "message": msg,
                           "count": len(images) if count is None else count, "images": images[:500],
                           "details": list(details or [])[:500], "action": action if level != "ok" else ""})
        names = set(self.catalog.class_names())
        images, scope = self.resolve_scope(scope, "check")          # one variant's dataset, never a mix
        if scope and self.catalog.variant_exists(*scope):
            variants = [v for v in variants if (v[0], v[1]) == tuple(scope)] or \
                [(scope[0], scope[1], self.catalog.variant_label(*scope))]
        grouping = {"video_frames": True,
                    "capture_burst_s": float((self.cfg.get("integrity") or {}).get("burst_gap_s", 15))}
        derived_groups = self.derive_groups(images, grouping)

        def capture_unit(meta):
            return self._session_key(meta) or derived_groups.get(meta["id"]) or f"image:{meta['id']}"

        counts = self.stats(images)
        strict_tags = bool(r.get("tags_require_boxes", False))
        per_class = {c: {"train": 0, "val": 0, "test": 0, "images": 0} for c in classes}
        units = {c: {"train": set(), "eval": set()} for c in classes}
        # per split: unique images and capture sessions; held-out instances per image (independence estimate)
        sx = {c: {sp: {"images": set(), "sessions": set()} for sp in ("train", "val", "test")} for c in classes}
        ev_img = {c: {} for c in classes}                 # held-out image -> instances of the class

        def note(c, m):
            sp, ses = m["split"], capture_unit(m)
            if sp in sx[c]:
                sx[c][sp]["images"].add(m["id"])
                sx[c][sp]["sessions"].add(ses)
            if sp != "train":
                ev_img[c][m["id"]] = (ses, ev_img[c].get(m["id"], (ses, 0))[1] + 1)
        invalid, incomplete, unannotated, untagged, foreign = [], [], [], [], {}
        usable = []
        if tt.annotation == "boxes":
            for m in images:
                a = self.get_annotation(m["id"])
                d = self.label_diagnosis(m, a, names)
                if d["category"] == "not_annotated":
                    unannotated.append(d)
                    continue
                if d["category"] == "invalid":
                    invalid.append(d)
                    for bx in a["boxes"]:                 # a foreign / misspelled class still gets its mapping hint
                        if bx["class_name"] not in per_class:
                            foreign.setdefault(bx["class_name"], set()).add(m["id"])
                    continue
                if not d["complete"]:
                    incomplete.append(d)
                    if strict_tags:
                        continue                          # configured rule: a tagged packet needs a box
                if d["category"] == "untagged_classes":
                    untagged.append(d)
                usable.append(m)
                seen = set()
                for bx in a["boxes"]:
                    c = bx["class_name"]
                    if c in per_class:
                        per_class[c][m["split"]] += 1
                        units[c]["train" if m["split"] == "train" else "eval"].add(capture_unit(m))
                        note(c, m)
                        if c not in seen:
                            per_class[c]["images"] += 1
                            seen.add(c)
                    else:
                        foreign.setdefault(c, set()).add(m["id"])
        else:                                              # one label per image
            for m in images:
                lab = self.get_label(m["id"])
                rec = {"id": m["id"], "name": m["original_name"], "split": m.get("split"), "group": m.get("group"),
                       "status": "labelled" if lab else "unlabelled", "revision": lab and lab["revision"],
                       "expected": [], "actual": {lab["label"]: 1} if lab else {}, "missing": [], "unexpected": [],
                       "validity_errors": [], "tags": [], "unknown_tags": []}
                if not lab:
                    unannotated.append({**rec, "category": "not_annotated", "complete": False,
                                        "explanation": "no classification label yet"})
                    continue
                if lab["label"] not in names:
                    invalid.append({**rec, "category": "invalid", "complete": False,
                                    "validity_errors": [f"unknown class {lab['label']}"],
                                    "explanation": f"label {lab['label']} is not a known class"})
                    continue
                usable.append(m)
                c = lab["label"]
                if c in per_class:
                    per_class[c][m["split"]] += 1
                    per_class[c]["images"] += 1
                    units[c]["train" if m["split"] == "train" else "eval"].add(capture_unit(m))
                    note(c, m)
                else:
                    foreign.setdefault(c, set()).add(m["id"])
        ids = lambda ds: [x["id"] for x in ds]
        unit_word = "boxes" if tt.annotation == "boxes" else "labelled images"
        if not classes:
            add("blocker", "classes", "no target classes selected", action="define packet types / recipes first")
        add("ok" if not invalid else "blocker", "label validity",
            f"{len(invalid)} image(s) have structurally invalid labels" if invalid else "all saved labels are valid",
            ids(invalid), invalid, "open each image and fix or delete the invalid labels (unknown class, box outside "
            "the image, degenerate size, or an 'annotated' image without boxes)")
        if tt.annotation == "boxes":
            cats = {}
            for d in incomplete:
                cats[d["category"]] = cats.get(d["category"], 0) + 1
            breakdown = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(cats.items()))
            add(("blocker" if strict_tags else "warning") if incomplete else "ok", "label completeness",
                (f"{len(incomplete)} image(s) have packet tags without a box of that class ({breakdown})" +
                 ("" if strict_tags else " - the boxes are used as drawn (a packet that is not visible needs no box); "
                  "warning only")) if incomplete else "every tagged packet has a box of its class",
                ids(incomplete), incomplete,
                "check only the images where a packet IS visible but has no box (or a wrong class); untick tags of "
                "packets that are not in the image. Nothing is changed automatically." +
                ("" if strict_tags else " (readiness.tags_require_boxes: false)"))
            add("ok" if not untagged else "warning", "tag consistency",
                f"{len(untagged)} image(s) have boxes of classes they are not tagged with" if untagged
                else "box classes agree with the image tags", ids(untagged), untagged,
                "add the missing tags (or fix the box classes); does not block training")
        add("ok" if not unannotated else "warning", "annotation backlog",
            f"{len(unannotated)} image(s) not annotated yet for {tt.id} - they are excluded from a dataset version"
            if unannotated else "no unannotated images", ids(unannotated), unannotated,
            "annotate them, or mark the ones without any target object as confirmed negative" if tt.annotation ==
            "boxes" else "give each image its class label (Annotation page, classification mode)")
        if foreign:
            add("warning", "extra classes", "annotations of classes outside the target list are dropped on export: "
                + ", ".join(sorted(foreign)), [i for v in foreign.values() for i in v],
                [{"class": c, "images": len(v)} for c, v in sorted(foreign.items())],
                "add a packet type / recipe for the class, or relabel those images")
        near = self.near_duplicates(images)
        near_ids = {x[0] for x in near}
        cov_bad = False
        block_no_train = bool(r.get("block_class_without_train_data", False))
        class_table, rec_short, q_rows = [], [], {}
        for c, pc in per_class.items():
            q = req.for_class(c, tt.id)
            rq, mq = q["readiness"], q["mandatory"]
            ses_t = len(units[c]["train"])
            ses_e = len(units[c]["eval"] - units[c]["train"])
            leaked = sorted(units[c]["eval"] & units[c]["train"])
            # held-out instances that are independent of training: not from a training session, not a near-duplicate
            indep = sum(n for i_, (s_, n) in ev_img[c].items() if s_ not in units[c]["train"] and i_ not in near_ids)
            need_ev = max(q["evidence"].get("min_heldout_instances", 0), q["acceptance"].get("min_eval_instances", 0))
            need_ev_s = q["evidence"].get("min_heldout_sessions", 1)
            det = [{"class": c, **pc, "need_train": rq["min_train_instances"], "need_val": rq["min_val_instances"],
                    "need_test": rq["min_test_instances"], "sessions_train": ses_t, "sessions_eval": ses_e,
                    "need_sessions_train": rq["min_train_sessions"], "need_sessions_eval": rq["min_eval_sessions"],
                    "profile": q["profile"], "profile_reasons": q["reasons"], "unit": unit_word,
                    "recommended": q["recommended"], "recommended_mandatory": q["recommended_mandatory"],
                    "sources": [x["label"] for x in q["sources"]],
                    "groups_train": sorted(units[c]["train"])[:50],
                    "groups_eval": sorted(units[c]["eval"] - units[c]["train"])[:50],
                    "images_split": {sp: len(sx[c][sp]["images"]) for sp in sx[c]},
                    "sessions_split": {sp: len(sx[c][sp]["sessions"]) for sp in sx[c]},
                    "leaked_sessions": leaked[:50], "leaked_session_count": len(leaked),
                    "mandatory": mq, "heldout_independent": indep, "need_heldout": need_ev,
                    "need_heldout_sessions": need_ev_s}]
            short_min = {sp: rq[f"min_{sp}_instances"] - pc[sp] for sp in ("train", "val", "test")
                         if pc[sp] < rq[f"min_{sp}_instances"]}
            short_mand = {sp: mq[f"min_{sp}_instances"] - pc[sp] for sp in ("train", "val", "test")
                          if pc[sp] < mq.get(f"min_{sp}_instances", 0)}
            ses_short = ses_t < rq["min_train_sessions"] or ses_e < rq["min_eval_sessions"]
            ses_mand = ses_t < mq.get("min_train_sessions", 0) or ses_e < mq.get("min_eval_sessions", 0)
            short_rec = {sp: n - pc[sp] for sp, n in q["recommended"].items() if pc[sp] < n}
            blocked = bool(short_mand or ses_mand or (pc["train"] == 0 and block_no_train) or
                           (short_rec and q["recommended_mandatory"]))
            warned = bool(short_min or ses_short or short_rec or pc["train"] == 0 or leaked)
            ev_ok = indep >= need_ev and ses_e >= need_ev_s
            class_table.append({**det[0], "status": "BLOCKED" if blocked else ("WARNING" if warned else "PASS"),
                                "short_of_minimum": short_min, "short_of_mandatory": short_mand,
                                "short_of_recommended": short_rec,
                                "evidence_status": "SUFFICIENT" if ev_ok else "INSUFFICIENT",
                                "blocked_by": [x for x, on in (
                                    ("mandatory instance minimum", short_mand), ("mandatory session minimum", ses_mand),
                                    ("no training instance (configured to block)", pc["train"] == 0 and block_no_train),
                                    ("mandatory recommended target", short_rec and q["recommended_mandatory"])) if on]})
            if short_rec:
                rec_short.append((c, short_rec, det[0]))
            q_rows[c] = (q, det[0], ses_t, ses_e)
        # one check per requirement kind, listing every short class (actual vs required) in its records.
        # Counts below a TARGET are warnings (train with the data you have); only MANDATORY minimums block.
        no_train = [c for c, pc in per_class.items() if pc["train"] == 0]
        if classes and len(no_train) == len(per_class):
            cov_bad = True
            add("blocker", "training data", f"none of the {len(per_class)} target classes has a single training "
                f"{unit_word[:-1] if unit_word.endswith('es') else unit_word}: there is nothing to learn from",
                [], [q_rows[c][1] for c in no_train],
                "annotate images of the target classes and put them in the train split (Split tab)",
                count=len(no_train))
        elif no_train:
            cov_bad = True
            add("blocker" if block_no_train else "warning", "missing class",
                f"{len(no_train)} class(es) without any training instance: " + "; ".join(
                    f"{c} (val {per_class[c]['val']}, test {per_class[c]['test']})" for c in no_train[:8]) +
                " - the model gets these classes as outputs but CANNOT learn them: they will not be detected and "
                "their evaluation will fail" + (" (readiness.block_class_without_train_data: true)" if block_no_train
                                                else "; training of the other classes is allowed"),
                [], [q_rows[c][1] for c in no_train],
                "annotate images of these classes (from new capture sessions) and put some in the train split; or "
                "train without them by removing them from the recipe / target classes", count=len(no_train))

        def short_of(c, key):
            src = q_rows[c][0][key]
            return {sp: (per_class[c][sp], src[f"min_{sp}_instances"]) for sp in ("train", "val", "test")
                    if per_class[c][sp] < src.get(f"min_{sp}_instances", 0)}
        mand = [(c, short_of(c, "mandatory")) for c in per_class if c not in no_train]
        mand = [(c, x) for c, x in mand if x]
        if mand:
            cov_bad = True
            add("blocker", "class coverage", f"{len(mand)} class(es) below a MANDATORY minimum (configured to block "
                "training): " + "; ".join(f"{c} " + ", ".join(f"{sp} {h}/{n}" for sp, (h, n) in x.items())
                                          for c, x in mand[:8]),
                [], [q_rows[c][1] for c, _ in mand],
                "annotate more images of these classes from new capture sessions, or untick 'minimum is mandatory' "
                "on the requirement set (Products & recipes) if the minimum is meant as guidance", count=len(mand))
        short = [(c, {k: v for k, v in short_of(c, "readiness").items()
                      if k not in dict(mand).get(c, {})}) for c in per_class if c not in no_train]
        short = [(c, x) for c, x in short if x]
        if short:
            cov_bad = True
            add("warning", "class coverage", f"{len(short)} class(es) below their instance TARGET: " + "; ".join(
                f"{c} " + ", ".join(f"{sp} {h}/{n}" for sp, (h, n) in x.items()) for c, x in short[:8]) +
                " - training is allowed with the data you have; small val / test sets give weak evidence, which "
                "the evaluation gates report before any approval",
                [], [q_rows[c][1] for c, _ in short],
                "annotate more images of these classes from new capture sessions, or re-plan the split (Split tab) "
                "when val / test are short but train has enough", count=len(short))

        def ses_bad(c, key):
            src = q_rows[c][0][key]
            return (q_rows[c][2] < src.get("min_train_sessions", 0) or
                    q_rows[c][3] < src.get("min_eval_sessions", 0))
        thin_m = [c for c in per_class if c not in no_train and ses_bad(c, "mandatory")]
        thin = [c for c in per_class if c not in no_train and c not in thin_m and ses_bad(c, "readiness")]
        for lvl, lst, word in (("blocker", thin_m, "MANDATORY"), ("warning", thin, "target")):
            if not lst:
                continue
            cov_bad = True
            key = "mandatory" if lvl == "blocker" else "readiness"
            add(lvl, "capture sessions", f"{len(lst)} class(es) below the {word} number of independent capture "
                "sessions: " + "; ".join(
                    f"{c} train {q_rows[c][2]}/{q_rows[c][0][key].get('min_train_sessions', 0)}, held-out "
                    f"{q_rows[c][3]}/{q_rows[c][0][key].get('min_eval_sessions', 0)}" for c in lst[:8]) +
                ("" if lvl == "blocker" else " - training is allowed; the model may memorise one arrangement and "
                 "its held-out evidence for these classes is not independent"),
                [], [q_rows[c][1] for c in lst],
                "capture new sessions of these classes (move / turn the objects, change positions) and group them "
                "(Split tab: group by capture time); a burst of one arrangement is ONE session", count=len(lst))
        if rec_short:
            mand = any(d["recommended_mandatory"] for _, _, d in rec_short)
            add("blocker" if mand else "warning", "recommended targets",
                f"{len(rec_short)} class(es) below their recommended dataset target: " + "; ".join(
                    f"{c} " + ", ".join(f"{sp} {per_class[c][sp]}/{d['recommended'][sp]}" for sp in s)
                    for c, s, d in rec_short[:8]) + (" (configured as MANDATORY)" if mand else
                                                      " - guidance, not a blocker"), [], [d for _, _, d in rec_short],
                "collect and annotate more examples of these classes from NEW capture sessions; meeting a count "
                "target makes the dataset more representative but never guarantees accuracy", count=len(rec_short))
        # class mapping: names that differ from a target class only by case / separators are almost always one
        # class split in two by a mapping defect (e.g. an imported dataset)
        norm = lambda n: "".join(ch for ch in str(n).lower() if ch.isalnum())          # noqa: E731
        targets = {norm(c): c for c in classes}
        mapping = []
        for cname, ids_ in foreign.items():
            t = targets.get(norm(cname))
            if t and t != cname:
                mapping.append({"class": cname, "suggested": t, "images": len(ids_), "ids": sorted(ids_)[:200]})
        add("blocker" if mapping else "ok", "class mapping",
            f"{len(mapping)} annotated class name(s) look like a target class under another spelling: " +
            ", ".join(f"{x['class']} -> {x['suggested']} ({x['images']} images)" for x in mapping) if mapping else
            "every annotated class maps to exactly one target class name",
            [i for x in mapping for i in x["ids"]], mapping,
            "remap the class (Readiness: 'Remap class' - preview, then apply; every changed annotation gets a new "
            "revision) or fix the class names at the source", count=len(mapping))
        tr = {c: pc["train"] for c, pc in per_class.items() if pc["train"] > 0}
        ratio_max = float(self.cfg["readiness"].get("max_class_imbalance", 5.0))
        if len(tr) >= 2 and max(tr.values()) / min(tr.values()) > ratio_max:
            lo = sorted(tr, key=tr.get)[:3]
            add("warning", "class balance", f"train instances range {min(tr.values())}-{max(tr.values())} (ratio "
                f"{max(tr.values()) / min(tr.values()):.1f} > {ratio_max:g}); weakest: " +
                ", ".join(f"{c} {tr[c]}" for c in lo), [], [{"class": c, "train": tr[c]} for c in sorted(tr, key=tr.get)],
                "add examples of the weakest classes (new sessions) rather than removing data of the others",
                count=len(lo))
        # split integrity: one recording (group) on both sides of the train / evaluation boundary inflates metrics
        gsplits = {}
        for m in images:
            session = self._session_key(m) or derived_groups.get(m["id"])
            if session:
                gsplits.setdefault(session, {}).setdefault(m.get("split"), []).append(m["id"])
        mixed = sorted(g for g, sp in gsplits.items() if "train" in sp and len(sp) > 1)
        ungrouped = sum(1 for m in images if not self._session_key(m) and m["id"] not in derived_groups)
        add(("blocker" if r.get("block_split_leakage", False) else "warning") if mixed else "ok", "split integrity",
            f"{len(mixed)} recording group(s) have images in train AND val/test - LEAKAGE: their val/test images are "
            "not independent of training (the evaluation excludes images of recording groups the model was trained "
            "on, so they are not counted as evidence)" if mixed else
            f"no group spans train and val/test ({len(gsplits)} groups, {ungrouped} ungrouped images)",
            [i for g in mixed for v in gsplits[g].values() for i in v],
            [{"group": g, "splits": {k: v for k, v in gsplits[g].items()}} for g in mixed],
            "use the Split tab: preview + apply keeps every group in one split (nothing changes without your "
            "confirmation)", count=len(mixed))
        dg = None
        if scope:                                      # independent evidence (the split planner's own diagnosis)
            try:
                dg = self.split_diagnosis(scope)
                hard = [i for i in dg["issues"] if i["kind"] in ("insufficient_groups", "missing_class", "impossible_split")]
                add("ok" if dg["qualification_possible"] else "warning", "independent evaluation",
                    f"{dg['status']}" + (": " + "; ".join(i["message"] for i in hard[:4]) if hard else ""),
                    [], [{"class": c, **{k: x[k] for k in ("images", "instances", "independent_units", "unit_kinds",
                                                         "units_per_split")}} for c, x in dg["classes"].items()],
                    dg["smallest_action"] or "", count=len(hard))
            except DatasetError:
                pass
        loose = [m for m in images if not self._known_provenance(m)
                 and m.get("split") in ("val", "test")]
        derived_only = sum(1 for m in loose if m["id"] in derived_groups)
        add("warning" if loose else "ok", "recording groups",
            f"{len(loose)} val/test image(s) have no recorded capture-session ID"
            + (f"; {derived_only} are assigned only to timestamp/video-derived groups" if derived_only else "")
            + " - filenames/timestamps can identify possible bursts but do not establish independent capture sessions"
            if loose else "every val/test image belongs to a recorded capture session",
            [m["id"] for m in loose],
            [{"id": m["id"], "name": m["original_name"], "split": m["split"],
              "derived_group": derived_groups.get(m["id"]), "status": "", "expected": [],
              "actual": {}, "missing": [], "unexpected": [],
              "explanation": "no recorded capture-session ID; any derived group is unverified"} for m in loose],
            "record each real capture session at import/recording time; use the split preview to keep derived bursts "
            "together, but do not treat filename-derived groups as independent-session evidence")
        add("warning" if near else "ok", "near duplicates",
            (f"{len(near)} val/test image(s) are near-identical to a train image (dHash <= "
             f"{self.cfg['readiness']['near_duplicate_hamming']}) - evaluation excludes them as leakage") if near
            else "no near-identical images across the train / evaluation boundary", [x[0] for x in near],
            [{"eval_id": e, "eval_name": self.get_meta(e)["original_name"], "eval_split": self.get_meta(e)["split"],
              "train_id": t, "train_name": self.get_meta(t)["original_name"], "distance": dist}
             for e, t, dist in near],
            "re-plan the split (it merges near-duplicates into one unit), or move the listed val/test image to train")
        if not any(m["split"] == "val" for m in usable):
            add("blocker", "splits", "the validation split has no usable image: the training pipeline needs "
                "validation images to select the best weights, and reusing training images as validation would "
                "fake the evaluation", action="re-plan the split (Split tab) so at least one capture session is in "
                "val", count=0)
        if not any(m["split"] == "test" for m in usable):
            add("warning", "test split", "no usable test-split image: training is allowed; evaluation can only use "
                "validation images (weaker evidence)", action="re-plan the split with a test share", count=0)
        for pid, vid, label in variants:
            n = sum(1 for m in usable if m.get("product_id") == pid and m.get("variant_id") == vid)
            if n < r["min_images_per_variant"]:
                add("warning", "variant coverage", f"{label}: {n} usable annotated image(s) (recommended "
                    f">= {r['min_images_per_variant']})", action="import / annotate images tagged with this variant",
                    count=n)
        self._scenario_checks(add, tt, usable, variants, req)
        for ptid, rev, label in retrain_appearances:
            n = sum(1 for m in usable if m["split"] == "train" and (m.get("appearance") or {}).get(ptid) == rev)
            nv = sum(1 for m in usable if m["split"] != "train" and (m.get("appearance") or {}).get(ptid) == rev)
            lvl = "blocker" if n == 0 else "warning" if n < r["min_images_per_new_appearance"] else "ok"
            add(lvl, "new appearance", f"{label}: {n} train / {nv} val+test images of the new appearance "
                f"(minimum {r['min_images_per_new_appearance']} train)",
                action="import and annotate images of the new appearance (tag them with it)", count=n)
        nosrc = [m for m in images if not m.get("sha1") or not m.get("source")]
        add("warning" if nosrc else "ok", "provenance",
            f"{len(nosrc)} image(s) without content hash or source record" if nosrc else
            "every image has a content hash (SHA-1) and an import source", [m["id"] for m in nosrc],
            [{"id": m["id"], "name": m.get("original_name"), "split": m.get("split"), "explanation":
              "missing sha1 / source"} for m in nosrc], "re-import the listed images")
        dep = self._deployed_for_lineage(tt.id)
        if dep is not None:
            known = bool(dep["training_sha1"])
            add("ok" if known else "warning", "model lineage",
                f"deployed {tt.id} model {dep['name']}: " + (f"training images known ({len(dep['training_sha1'])}) - "
                                                            "held-out evaluation can exclude them" if known else
                                                            "training images UNKNOWN - its evaluation on this data "
                                                            "cannot exclude leakage"), [],
                [{"model_id": dep["id"], "lineage": dep.get("lineage") or {}}],
                "import the model with its training-image list, or evaluate it only on newly captured data",
                count=0 if known else 1)
        if classes and not cov_bad:
            add("ok", "class coverage", f"all {len(classes)} target classes meet the per-split instance and capture-"
                "session targets of their requirement profile")
        for ch in checks:
            ch["link"] = self.CHECK_LINKS.get(ch["check"])
            ch["scope"] = self.CHECK_SCOPES.get(ch["check"], "training")
        blockers = [c for c in checks if c["level"] == "blocker"]
        warns = [c for c in checks if c["level"] == "warning"]
        eligible = bool(classes) and not blockers
        no_test = dg is not None and not dg["test_evaluable"]           # trainable only as an EXPERIMENT
        training_status = {
            "status": "BLOCKED" if not eligible else "EXPERIMENTAL_ONLY" if no_test else
                      "READY_WITH_WARNINGS" if warns else "READY",
            "eligible": eligible, "blockers": [f"{c['check']}: {c['message']}" for c in blockers],
            "warnings": len(warns)}
        short_ev = [x for x in class_table if x["evidence_status"] != "SUFFICIENT"]
        production_status = {
            "status": "INSUFFICIENT_EVIDENCE" if short_ev or not class_table else "EVIDENCE_AVAILABLE",
            "classes_insufficient": [
                {"class": x["class"], "heldout": x["heldout_independent"], "need": x["need_heldout"],
                 "sessions": x["sessions_eval"], "need_sessions": x["need_heldout_sessions"]} for x in short_ev],
            "message": ("held-out data is too small for an approval decision for " +
                        ", ".join(f"{x['class']} ({x['heldout_independent']}/{x['need_heldout']} independent "
                                  f"held-out {unit_word}, {x['sessions_eval']}/{x['need_heldout_sessions']} sessions)"
                                  for x in short_ev[:6]) +
                        " - a model trained on this version can be evaluated and approved, but its per-class results rest on "
                        "few held-out examples (weak evidence)"
                        if short_ev else "enough independent held-out data exists for the acceptance gates to decide"
                        if class_table else "no target classes"),
            "note": "Production approval is decided ONLY by a passing held-out evaluation of a trained model "
                    "(Evaluation -> Models: approve). Training completing never makes a model production-ready."}
        if no_test:                                    # never "can be approved" without an independent test
            production_status = {"status": "NO_INDEPENDENT_TEST", "classes_insufficient": [
                {"class": i["class"], "message": i["message"]} for i in dg["issues"]
                if i["kind"] in ("insufficient_groups", "missing_class")],
                "message": f"{dg['status']}. A production model cannot be qualified on this data. Next: "
                           f"{dg['smallest_action'] or 'collect independent capture sessions'}",
                "note": production_status["note"]}
        return {"passed": eligible, "training_status": training_status, "production_status": production_status,
                "independent_evidence": dg and {k: dg[k] for k in ("status", "test_evaluable", "qualification_possible",
                                                                  "smallest_action")},
                "checks": checks, "per_class": per_class, "class_table": class_table,
                "note": "Instance targets are guidance for a representative dataset; falling short is a warning, not a "
                        "blocker (unless a requirement set marks it mandatory). They never guarantee detection "
                        "accuracy - only the held-out evaluation gates decide approval.",
                "counts": {k: counts[k] for k in ("total", ANNOTATED, NEGATIVE, UNANNOTATED)},
                "usable_images": len(usable), "classes": list(classes), "task_type": tt.id,
                "scope": scope and {"product_id": scope[0], "variant_id": scope[1],
                                    "label": self.catalog.variant_label(*scope)},
                "checked_at": now_iso(), "fingerprint": self.state_fingerprint()}

    # training: affects whether / how well a model can be trained; evaluation: affects the held-out evidence
    # (production approval); info: bookkeeping
    CHECK_SCOPES = {"split integrity": "evaluation", "recording groups": "evaluation", "near duplicates": "evaluation",
                    "test split": "evaluation", "evaluation scenarios": "evaluation", "model lineage": "evaluation",
                    "provenance": "info", "annotation backlog": "info", "extra classes": "info"}

    CHECK_LINKS = {
        "label validity": "/annotation#filter=issues%3D1", "label completeness": "/datasets#tab=readiness",
        "tag consistency": "/datasets#tab=images", "annotation backlog": "/annotation#filter=status%3Dunannotated",
        "extra classes": "/products#tab=classes", "class mapping": "/datasets#tab=readiness",
        "missing class": "/datasets#tab=import", "class coverage": "/datasets#tab=import",
        "recommended targets": "/datasets#tab=import", "capture sessions": "/datasets#tab=split",
        "class balance": "/datasets#tab=import", "split integrity": "/datasets#tab=split",
        "recording groups": "/datasets#tab=split", "near duplicates": "/datasets#tab=split",
        "splits": "/datasets#tab=split", "test split": "/datasets#tab=split", "training data": "/datasets#tab=import",
        "variant coverage": "/datasets#tab=import",
        "evaluation scenarios": "/datasets#tab=import", "new appearance": "/products#tab=packets",
        "provenance": "/datasets#tab=images", "model lineage": "/models", "classes": "/products"}

    def _deployed_for_lineage(self, task):
        """{id, name, training_sha1, lineage} of the deployed model of a task type (read from the registry files)."""
        reg = read_json_lenient(self.ws / "models" / "registry.json") or {}
        mid = (reg.get("deployed_by_task") or {}).get(task) or (reg.get("deployed_model_id") if task == "detection"
                                                                else None)
        if not mid:
            return None
        m = read_json_lenient(self.ws / "models" / mid / "model.json") or {}
        return {"id": mid, "name": f"{m.get('name', mid)} v{m.get('version', '?')}", "lineage": m.get("lineage"),
                "training_sha1": read_json_lenient(self.ws / "models" / mid / "training_images.json") or []}

    # ---------------------------------------------------------------- class remap (mapping repair)
    def plan_class_remap(self, source, target):
        """PREVIEW: every box (detection) and image label (classification) of class `source` would become `target`.
        Nothing is changed here."""
        names = set(self.catalog.class_names())
        if target not in names:
            raise DatasetError(f"target class {target!r} is not a known class")
        if source == target:
            raise DatasetError("source and target are the same class")
        boxes, labels = [], []
        for m in self.list_images(include_archived=True):
            a = self.get_annotation(m["id"])
            n = sum(1 for b in (a or {}).get("boxes", []) if b["class_name"] == source)
            if n:
                boxes.append({"id": m["id"], "name": m["original_name"], "boxes": n, "revision": a["revision"]})
            lab = self.get_label(m["id"])
            if lab and lab["label"] == source:
                labels.append({"id": m["id"], "name": m["original_name"], "revision": lab["revision"]})
        plan_id = "remap_" + hashlib.sha1(repr((source, target, boxes, labels)).encode(), usedforsecurity=False).hexdigest()[:16]
        plan = {"id": plan_id, "source": source, "target": target, "boxes": boxes, "labels": labels,
                "n_boxes": sum(x["boxes"] for x in boxes), "n_labels": len(labels)}
        self._plans[plan_id] = plan
        return plan

    def apply_class_remap(self, plan_id):
        """Apply a previewed remap: one NEW annotation / label revision per affected image (history kept)."""
        plan = self._plans.get(plan_id)
        if plan is None or not plan_id.startswith("remap_"):
            raise DatasetError("unknown or expired remap preview - create a new preview")
        for x in plan["boxes"]:
            a = self.get_annotation(x["id"])
            if a is None or a["revision"] != x["revision"]:
                raise DatasetError(f"{x['name']} changed since the preview - create a new preview")
        for x in plan["labels"]:
            lab = self.get_label(x["id"])
            if lab is None or lab["revision"] != x["revision"]:
                raise DatasetError(f"{x['name']} changed since the preview - create a new preview")
        src, dst = plan["source"], plan["target"]
        for x in plan["boxes"]:
            a = self.get_annotation(x["id"])
            boxes = [{**b, "class_name": dst if b["class_name"] == src else b["class_name"]} for b in a["boxes"]]
            new = self._write_annotation(x["id"], boxes, a["status"], source=f"remap {src} -> {dst}")
            self.ws.audit("annotation.remap", x["id"], revision=new["revision"], source=src, target=dst)
        for x in plan["labels"]:
            self.save_label(x["id"], dst, expected_revision=x["revision"], source=f"remap {src} -> {dst}")
        self._plans.pop(plan_id, None)
        self.ws.audit("dataset.remap", "main", source=src, target=dst, images=len(plan["boxes"]) + len(plan["labels"]))
        return {"source": src, "target": dst, "images": len(plan["boxes"]) + len(plan["labels"]),
                "boxes": plan["n_boxes"]}

    def remove_class_labels(self, name, reason):
        """Remove every box of class `name` (new annotation revisions; an image left without boxes becomes
        'reviewed, no objects') and every image label of it (the label moves to its history). Returns images changed."""
        n = 0
        for m in self.list_images(include_archived=True):
            a = self.get_annotation(m["id"])
            if a and any(b["class_name"] == name for b in a["boxes"]):
                boxes = [b for b in a["boxes"] if b["class_name"] != name]
                self._write_annotation(m["id"], boxes, a["status"] if boxes else NEGATIVE,
                                       source=f"class {name} deleted")
                n += 1
            lab = self.get_label(m["id"])
            if lab and lab["label"] == name:
                write_json(self.root / "labels" / "history" / m["id"] / f"r{lab['revision']:04d}.json", lab)
                (self.root / "labels" / f"{m['id']}.json").unlink()
                n += 1
        self.ws.audit("dataset.remove_class", "main", cls=name, images=n, reason=reason)
        return n

    def _scenario_checks(self, add, tt, usable, variants, req):
        """Held-out (val/test) scenario coverage per variant recipe: what a recipe evaluation will be able to prove.
        Warning only - it does not block training, but a recipe cannot be validated without these cases."""
        from .rules import evaluate_counts
        need = req.for_task(tt.id)["evidence"].get("required_scenarios", [])
        if not need:
            return
        for pid, vid, label in variants:
            revs = [x for x in self.catalog.list_revisions(pid, vid) if x["status"] != "superseded"]
            rev = revs[-1] if revs else None
            if rev is None or (rev.get("task_type") or "detection") != tt.id:
                continue
            have = {k: 0 for k in tt.scenarios}
            for m in usable:
                if m["split"] == "train" or m.get("product_id") != pid or m.get("variant_id") != vid:
                    continue
                if tt.annotation == "boxes":
                    a = self.get_annotation(m["id"])
                    gt = {}
                    for bx in (a or {}).get("boxes", []):
                        gt[bx["class_name"]] = gt.get(bx["class_name"], 0) + 1
                    res = evaluate_counts(self.catalog.expected_counts(rev), gt, rev["rules"]["fail_on_unexpected"],
                                          optional=rev["rules"].get("optional"))
                    have["pass"] += res["result"] == "PASS"
                    have["missing"] += bool(res["missing"])
                    have["duplicate"] += bool(res["duplicates"])
                else:
                    lab = self.get_label(m["id"])
                    out = self.catalog.outcomes(rev).get(lab["label"]) if lab else None
                    have["pass" if out == "pass" else "fail"] += 1
            lacking = [k for k in need if have.get(k, 0) < 1]
            add("warning" if lacking else "ok", "evaluation scenarios",
                f"{label} r{rev['revision']}: held-out cases " + ", ".join(f"{k} {have.get(k, 0)}" for k in need)
                + (f" - missing: {', '.join(lacking)}" if lacking else ""), [],
                [{"variant": label, "revision": rev["revision"], "have": have, "need": need}],
                "add val/test images of the missing scenarios (e.g. a box with one packet removed for 'missing', an "
                "extra packet for 'duplicate'); a recipe cannot be validated without them", count=len(lacking))

    # ================================================================ versions
    # Every version keeps its platform-wide number `version` (the file name and the key all records use: training
    # jobs, evaluations, model lineage, augmentation sets). Operators see the PRODUCT-SCOPED number: each product
    # variant counts its own versions v1, v2, ... (`product_version`, stored in the version file when it is created).
    # Versions frozen before that existed are numbered once, in creation order per product, in
    # versions/product_versions.json - their own files are never rewritten.
    def list_versions(self):
        return [v for v in (read_json_lenient(f) for f in sorted((self.root / "versions").glob("v*.json"))) if v]

    def _pv_index_path(self):
        return self.root / "versions" / "product_versions.json"

    def product_version_index(self):
        """{internal version (str): product version} for every scoped version (built / extended once, persisted)."""
        with self._lock:
            idx = read_json(self._pv_index_path(), None) or {"versions": {}}
            known = idx["versions"]
            vs = self.list_versions()
            missing = [v for v in vs if "product_version" not in v and str(v["version"]) not in known]
            if missing:
                top = {}
                for v in vs:                                   # highest number per scope so far
                    pv = v.get("product_version") or known.get(str(v["version"]))
                    sc = self.version_scope(v)
                    if pv and sc["product_id"]:
                        k = (sc["product_id"], sc["variant_id"])
                        top[k] = max(top.get(k, 0), int(pv))
                for v in sorted(missing, key=lambda x: int(x["version"])):
                    sc = self.version_scope(v)
                    if not sc["product_id"]:
                        continue                               # several / no products: keeps its platform number
                    k = (sc["product_id"], sc["variant_id"])
                    top[k] = top.get(k, 0) + 1
                    known[str(v["version"])] = top[k]
                idx.update(versions=known, updated_at=now_iso())
                write_json(self._pv_index_path(), idx)
                self.ws.audit("dataset.version_index", "main", numbered=len(missing))
            return dict(known)

    def version_ref(self, v, index=None):
        """{version (platform key), product_version, product_id, variant_id, label} - label e.g. 'Kit A v4'."""
        if not isinstance(v, dict):
            v = self.get_version(v)
        sc = self.version_scope(v)
        pv = v.get("product_version") or (index if index is not None else self.product_version_index()).get(
            str(v["version"]))
        label = f"{sc['label']} v{pv}" if pv else f"v{v['version']} ({sc['label']})"
        return {"version": int(v["version"]), "product_version": pv, "product_id": sc["product_id"],
                "variant_id": sc["variant_id"], "label": label, "short": f"v{pv}" if pv else f"#{v['version']}"}

    def version_refs(self):
        idx = self.product_version_index()
        return {str(v["version"]): self.version_ref(v, idx) for v in self.list_versions()}

    def _version_lock(self, timeout=30.0):
        """Cross-process lock for allocating version numbers (two creations can never get the same number)."""
        import contextlib
        import time as _t
        lock = self.root / "versions" / ".allocate.lock"

        @contextlib.contextmanager
        def held():
            end = _t.monotonic() + timeout
            while True:
                try:
                    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    break
                except FileExistsError:
                    try:                                       # a lock left by a crashed process (> 2 min old)
                        if _t.time() - lock.stat().st_mtime > 120:
                            lock.unlink()
                            continue
                    except OSError:
                        pass
                    if _t.monotonic() > end:
                        raise DatasetError("another dataset version is being created - try again")
                    _t.sleep(0.05)
            try:
                yield
            finally:
                os.close(fd)
                try:
                    lock.unlink()
                except OSError:
                    pass
        return held()

    def get_version(self, n):
        v = read_json(self.root / "versions" / f"v{int(n):04d}.json")
        if v is None:
            raise DatasetError(f"unknown dataset version {n}")
        return v

    def create_version(self, classes, note="", variants=(), retrain_appearances=(), task_type=None, scope=None):
        """Freeze the currently usable images (valid + complete labels of the TASK TYPE) with their label revisions.
        The readiness report is stored with the version; only a passing version can be trained.
        scope (product_id, variant_id): the version holds ONLY that variant's dataset, with the variant's class
        configuration as its class map, the split revision its splits came from and the scope itself - immutable."""
        from .. import tasktypes
        tt = tasktypes.get(task_type)
        explicit = bool(scope)
        images, scope = self.resolve_scope(scope, "freeze a dataset version for")
        if explicit:                               # the variant's class configuration IS the version's class map
            classes = self.variant_classes(*scope)
            if not classes:
                raise DatasetError(f"{self.catalog.variant_label(*scope)} has no classes configured yet - define its "
                                   "expected packets (Products & Recipes) before freezing a version")
            foreign = self.catalog.class_ownership(scope[0], classes)
            if foreign:                           # never freeze another product's packet identities into a class map
                raise DatasetError(f"{self.catalog.variant_label(*scope)}: its class map contains packets it does not "
                                   "own - " + "; ".join(x["message"] for x in foreign[:6]) + " (Products & Recipes / "
                                   "System -> packet ownership audit)")
        rep = self.readiness(classes, variants, retrain_appearances, task_type=tt.id, scope=scope)
        strict = bool(self.cfg["readiness"].get("tags_require_boxes", False))
        bad = {i for c in rep["checks"] if c["check"] == "label validity" or (strict and c["check"] == "label completeness")
               for i in c["images"]}
        items = []
        names = set(self.catalog.class_names())
        for m in images:
            if m["id"] in bad:
                continue
            if tt.annotation == "boxes":
                a = self.get_annotation(m["id"])
                if a and not self.annotation_issues(m, a) and not (strict and self.completeness_issues(m, a)):
                    items.append({"id": m["id"], "split": m["split"], "annotation_revision": a["revision"],
                                  "sha1": m["sha1"]})
            else:
                lab = self.get_label(m["id"])
                if lab and lab["label"] in names:
                    items.append({"id": m["id"], "split": m["split"], "label_revision": lab["revision"],
                                  "label": lab["label"], "sha1": m["sha1"], "group": m.get("group")})
        if not items:
            raise DatasetError("no annotated images to put in a version")
        srev = self.latest_split_revision(scope)
        with self._lock, self._version_lock():
            v = self._write_new_version(scope, note, classes, srev, tt, items, rep)
        n = v["version"]
        self.ws.audit("dataset.version", "main", version=n, product_version=v.get("product_version"), images=len(items),
                      trainable=rep["passed"], scope=scope and f"{scope[0]}/{scope[1]}")
        return v

    def _write_new_version(self, scope, note, classes, srev, tt, items, rep):
        """Allocate the next platform number and the next PRODUCT number (under the allocation lock) and create the
        file exclusively - an existing version file is never overwritten."""
        existing = self.list_versions()
        n = max([int(x["version"]) for x in existing] + [len(list((self.root / "versions").glob("v*.json")))]) + 1
        pv = None
        if scope:
            idx = self.product_version_index()
            pv = 1 + max([int(x.get("product_version") or idx.get(str(x["version"])) or 0)
                          for x in existing if (self.version_scope(x)["product_id"],
                                                self.version_scope(x)["variant_id"]) == tuple(scope)] + [0])
        v = {"version": n, "product_version": pv, "created_at": now_iso(), "created_by": current_user(), "note": note,
             "scope": scope and {"product_id": scope[0], "variant_id": scope[1],
                                 "label": self.catalog.variant_label(*scope)},
             "class_map": {str(i): c for i, c in enumerate(classes)},
             "split_revision": srev and srev["revision"],
             # how the frozen split was made (algorithm, seed, grouping, source version) - reproducible evidence
             "split_manifest": srev and {k: srev.get(k) for k in ("revision", "algorithm", "seed", "ratios", "grouping",
                                                                  "based_on_version", "leakage", "coverage",
                                                                  "created_at", "created_by", "experimental",
                                                                  "experimental_validation", "experimental_test")},
             "task_type": tt.id, "classes": list(classes), "images": items, "readiness": rep,
             "trainable": rep["passed"],
             "split_counts": {s: sum(1 for x in items if x["split"] == s) for s in SPLITS}}
        if scope:
            v["label"] = f"{self.catalog.variant_label(*scope)} v{pv}"
        path = self.root / "versions" / f"v{n:04d}.json"
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)   # never overwrites an existing version
        os.close(fd)
        write_json(path, v)
        return v

    def version_scope(self, v):
        """{product_id, variant_id, label, source} of a dataset version: recorded at creation, or - for versions
        frozen before scoping existed (their files are never rewritten) - derived from the owners of its images:
        one owner = that variant (source derived), several = mixed (no single variant)."""
        if v.get("scope"):
            return {**v["scope"], "source": "recorded"}
        owners = set()
        meta, _ = self._load()
        for x in v["images"]:
            m = meta.get(x["id"])
            owners.add(self.owner_of(m) if m else None)
        owners.discard(None)
        if len(owners) == 1:
            o = next(iter(owners))
            return {"product_id": o[0], "variant_id": o[1], "label": self.catalog.variant_label(*o), "source": "derived"}
        return {"product_id": None, "variant_id": None, "source": "mixed" if owners else "unowned",
                "label": "several products" if owners else "no product"}

    def versions_of(self, scope):
        out = []
        for v in self.list_versions():
            s = self.version_scope(v)
            if (s["product_id"], s["variant_id"]) == tuple(scope):
                out.append(v)
        return out

    def version_annotation(self, item):
        """The annotation exactly as frozen in a version (current file or its history)."""
        a = self.get_annotation(item["id"])
        if a and a["revision"] == item["annotation_revision"]:
            return a
        return read_json(self.root / "annotations" / "history" / item["id"] / f"r{item['annotation_revision']:04d}.json")

    def export_yolo(self, version_no, out_dir, classes=None, splits=("train", "val")):
        """Ultralytics dataset of a frozen version (labels in the class order `classes`)."""
        v = self.get_version(version_no)
        classes = list(classes or v["classes"])
        idx = {c: i for i, c in enumerate(classes)}
        out = Path(out_dir)
        n = {s: 0 for s in splits}
        for item in v["images"]:
            if item["split"] not in splits:
                continue
            m = self.get_meta(item["id"])
            a = self.version_annotation(item)
            src = self.root / "images" / m["file"]
            img_dst = out / "images" / item["split"] / m["file"]
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, img_dst)
            except OSError:
                shutil.copy2(src, img_dst)
            W, H = m["width"], m["height"]
            lines = []
            for b in a["boxes"]:
                if b["class_name"] not in idx:
                    continue
                x1, y1 = max(0.0, b["x1"]), max(0.0, b["y1"])
                x2, y2 = min(float(W), b["x2"]), min(float(H), b["y2"])
                lines.append(f"{idx[b['class_name']]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            lbl = out / "labels" / item["split"] / f"{Path(m['file']).stem}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            n[item["split"]] += 1
        data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                "names": {i: c for i, c in enumerate(classes)}}
        (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return out / "data.yaml", n

    def export_imagefolder(self, version_no, out_dir, classes=None, splits=("train", "val")):
        """Image-folder dataset (<split>/<class>/<image>) of a frozen CLASSIFICATION version. Every class gets a
        folder in every split, so the class index order (sorted folder names) is the same everywhere."""
        v = self.get_version(version_no)
        if (v.get("task_type") or "detection") != "classification":
            raise DatasetError(f"dataset v{version_no} is not a classification version")
        classes = list(classes or v["classes"])
        out = Path(out_dir)
        for sp in splits:
            for c in classes:
                (out / sp / c).mkdir(parents=True, exist_ok=True)
        n = {sp: 0 for sp in splits}
        for item in v["images"]:
            if item["split"] not in splits:
                continue
            lab = self.version_label(item)
            if not lab or lab["label"] not in classes:
                continue
            m = self.get_meta(item["id"])
            src = self.root / "images" / m["file"]
            dst = out / item["split"] / lab["label"] / m["file"]
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            n[item["split"]] += 1
        return out, n

    # ================================================================ leakage
    def ensure_dhash(self, images=None):
        """Compute and persist missing perceptual hashes (images imported before hashing existed)."""
        n = 0
        for m in images if images is not None else self.list_images():
            if not m.get("dhash"):
                m = dict(m)
                m["dhash"] = dhash(self.root / "images" / m["file"])
                write_json(self.root / "meta" / f"{m['id']}.json", m)
                with self._lock:
                    self._meta[m["id"]] = m
                n += 1
        return n

    def _label_key(self, image_id):
        """The packets an image shows (its annotated class set) - None when it is not annotated (unknown content).
        Two images showing DIFFERENT packets are never near-duplicates, however similar their whole-frame hash is
        (hand-held close-ups on one background hash alike: measured dHash 3-4 between P1 and P4 photos)."""
        a = self.get_annotation(image_id)
        if not a or a.get("status") not in ("annotated", "negative"):
            return None
        return frozenset(b["class_name"] for b in a.get("boxes") or [])

    def _same_content(self, a_id, b_id):
        ka, kb = self._label_key(a_id), self._label_key(b_id)
        return ka is None or kb is None or ka == kb

    def near_duplicates(self, images=None, train_sha1=None):
        """[(eval image id, train image id, distance)]: images near-identical to a training image.
        train_sha1: the reference training set (default: this dataset's train split)."""
        images = self.list_images() if images is None else images
        self.ensure_dhash(images)
        images = [self.get_meta(m["id"]) for m in images]
        thr = int(self.cfg["readiness"]["near_duplicate_hamming"])
        if train_sha1 is None:
            train = [m for m in images if m["split"] == "train" and m.get("dhash")]
        else:
            train = [m for m in self.list_images() if m["sha1"] in train_sha1]
            self.ensure_dhash(train)
            train = [self.get_meta(m["id"]) for m in train]
            train = [m for m in train if m.get("dhash")]
        if not train:
            return []
        tv = np.array([int(m["dhash"], 16) for m in train], dtype=np.uint64)
        out = []
        for m in images:
            is_train = m["split"] == "train" if train_sha1 is None else m["sha1"] in train_sha1
            if is_train or not m.get("dhash"):
                continue
            x = np.bitwise_xor(tv, np.uint64(int(m["dhash"], 16)))
            d = np.array([bin(int(v)).count("1") for v in x])
            for j in np.argsort(d, kind="stable"):
                if d[j] > thr:
                    break
                if self._same_content(m["id"], train[int(j)]["id"]):    # different packets: not a duplicate
                    out.append((m["id"], train[int(j)]["id"], int(d[j])))
                    break
        return out

    # ================================================================ split planning
    def _near_dup_pairs(self, images):
        """All pairs (i, j) of near-identical images (dHash distance <= threshold), vectorised."""
        self.ensure_dhash(images)
        metas = [self.get_meta(m["id"]) for m in images]
        idx = [k for k, m in enumerate(metas) if m.get("dhash")]
        if len(idx) < 2:
            return []
        h = np.array([int(metas[k]["dhash"], 16) for k in idx], dtype=np.uint64)
        thr = int(self.cfg["readiness"]["near_duplicate_hamming"])
        pairs = []
        for a in range(0, len(h), 256):
            x = np.bitwise_xor(h[a:a + 256, None], h[None, :])
            bits = np.unpackbits(x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8), axis=2).sum(axis=2)
            ii, jj = np.nonzero(bits <= thr)
            for i, j in zip(ii + a, jj):
                if i < j:
                    if self._same_content(metas[idx[i]]["id"], metas[idx[j]]["id"]):
                        pairs.append((idx[i], idx[j]))
                    else:
                        self._near_blocked = getattr(self, "_near_blocked", 0) + 1     # reported by the planner
        return pairs

    SPLIT_ALGORITHM = "group-level stratified split v2 (whole source groups, near-duplicates merged, rarest class first)"

    def derive_groups(self, images, grouping):
        """{image id: derived source key} for images WITHOUT a recorded group: frames of one video (file name
        '<video>_frame_<n>') and capture bursts (capture times less than grouping['capture_burst_s'] apart).
        Derived keys are prefixed 'video:' / 'burst:' so they are never mistaken for recorded sessions."""
        from .integrity import FRAME_RE
        out = {}
        if grouping.get("video_frames", True):
            for m in images:
                mt = FRAME_RE.match(m.get("original_name") or "")
                if mt and not self._session_key(m):
                    out[m["id"]] = f"video:{mt.group(1)}"
        gap = grouping.get("capture_burst_s")
        if gap:
            ts = sorted(((self.capture_time(m), m) for m in images
                         if not self._session_key(m) and m["id"] not in out),
                        key=lambda t: (t[0] is None, t[0] or 0))
            prev, key = None, None
            for t, m in ts:
                if t is None:
                    continue
                if prev is None or t - prev > float(gap):
                    key = f"burst:{m.get('original_name') or m['id']}"
                out[m["id"]] = key
                prev = t
        return out

    def plan_split(self, ratios, seed=0, scope=None, grouping=None):
        """Group-level split proposal. Units = recording groups (video / burst / capture session) + DERIVED groups for
        images without one (frames of one video, capture bursts - `grouping`); near-identical images are merged
        into one unit, so neither the same source nor near-duplicates can end up on both sides. Units are assigned
        in a seeded order to the split with the largest image deficit. Nothing is written until apply_split()."""
        grouping = {"recorded": True, "video_frames": True,
                    "capture_burst_s": float((self.cfg.get("integrity") or {}).get("burst_gap_s", 15)),
                    **(grouping or {})}
        try:
            r = {k: int(ratios.get(k, 0)) for k in SPLITS}
        except (TypeError, ValueError):
            raise DatasetError("split ratios must be whole percentages")
        if any(v < 0 for v in r.values()) or sum(r.values()) != 100 or r["train"] <= 0 or r["val"] <= 0:
            raise DatasetError("ratios must be >= 0, sum to 100, with train > 0 and val > 0")
        images, scope = self.resolve_scope(scope, "split")
        shared = []
        if scope:                                  # only the variant's OWN images move; shared ones keep their split
            shared = [m["id"] for m in images if self.owner_of(m) != tuple(scope)]
            images = [m for m in images if self.owner_of(m) == tuple(scope)]
        if not images:
            raise DatasetError("the dataset has no images" + (f" for {self.catalog.variant_label(*scope)}" if scope else ""))
        parent = list(range(len(images)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
        first = {}
        derived = self.derive_groups(images, grouping)
        for k, m in enumerate(images):
            g = (self._session_key(m) if grouping.get("recorded", True) else None) or derived.get(m["id"])
            if g:
                if g in first:
                    union(first[g], k)
                else:
                    first[g] = k
        self._near_blocked = 0
        near = self._near_dup_pairs(images)
        near_blocked = self._near_blocked
        merged_by_near = 0
        for i, j in near:
            if find(i) != find(j):
                merged_by_near += 1
            union(i, j)
        units = {}
        for k in range(len(images)):
            units.setdefault(find(k), []).append(k)
        order = sorted(units.values(), key=lambda u: hashlib.md5(f"{seed}:{images[u[0]]['id']}".encode(), usedforsecurity=False).hexdigest())
        unit_boxes = []                                        # per unit: {class: annotated boxes}
        for u in order:
            cs = {}
            for k in u:
                a = self.get_annotation(images[k]["id"])
                for b in (a or {}).get("boxes", []):
                    cs[b["class_name"]] = cs.get(b["class_name"], 0) + 1
            unit_boxes.append(cs)
        where, feasibility = allocate_units([len(u) for u in order], unit_boxes, r)
        # training must contain the capture KINDS it is evaluated on (e.g. workflow videos vs hand-held photo
        # sessions): a kind held out completely while it has >= 2 units -> its largest unit is pinned to train
        def kind_of(u):
            ms = [images[k] for k in u]
            return "video" if any(str(m.get("group") or derived.get(m["id"]) or "").startswith("video:")
                                  or m.get("source") == "video_frames" for m in ms) else "photo"
        kinds = [kind_of(u) for u in order]
        pins = {}
        for kd in sorted(set(kinds)):
            idx = [n for n, kk in enumerate(kinds) if kk == kd]
            if len(idx) >= 2 and all(where[n] in ("val", "test") for n in idx):
                pins[max(idx, key=lambda n: len(order[n]))] = "train"
        if pins:
            w2, f2 = allocate_units([len(u) for u in order], unit_boxes, r, pinned=pins)
            if f2.get("status") != "insufficient" or feasibility.get("status") == "insufficient":
                where, feasibility = w2, {**f2, "pinned_for_domain": [kinds[n] for n in pins]}
        independent_units_by_class = {}
        for n, boxes in enumerate(unit_boxes):
            for class_name in boxes:
                row = independent_units_by_class.setdefault(
                    class_name, {"total": 0, **{split: 0 for split in SPLITS}})
                row["total"] += 1
                row[where[n]] += 1
        assign = {images[k]["id"]: where[n] for n, u in enumerate(order) for k in u}
        unit_of = {images[k]["id"]: n for n, u in enumerate(order) for k in u}
        locked = self.ids_in_versions()
        changed = [i for i, s in assign.items() if self.get_meta(i)["split"] != s]
        plan_id = uuid.uuid4().hex[:12]           # unique: two previews in the same second must never collide
        summary = self._split_summary(assign, unit_of)
        warnings = list(feasibility["messages"]) + [
            f"{c}: no annotated boxes in {s}" for c, per in summary["per_class"].items()
            for s in ("val", "test") if r[s] and per[s] == 0]
        leak = self._leakage(assign, [{**m, "group": self._session_key(m) or derived.get(m["id"])} for m in images])
        # expected evaluation coverage: per class held-out instances vs the acceptance's minimum; blocking only
        # when the readiness policy enforces minimums
        need = int(self.cfg["acceptance"].get("min_eval_instances_per_class", 5))
        cov = {c: {"val": per["val"], "test": per["test"],
                   "ok": per["val"] >= need and (not r["test"] or per["test"] >= need)}
               for c, per in summary["per_class"].items()}
        short = [c for c, v in cov.items() if not v["ok"]]
        empty = [s for s in SPLITS if r[s] and summary["per_split"][s]["annotated"] == 0]
        coverage = {"need": need, "classes": cov, "short": short, "empty_splits": empty,
                    "level": ("blocker" if self.cfg["readiness"].get("enforce_minimums") else "warning") if short else "ok"}
        dg = {}
        for i, key in derived.items():
            dg.setdefault(key, []).append(i)
        unverified_images = [
            {"id": m["id"], "name": m.get("original_name") or m["id"], "split": m.get("split"),
             "derived_group": derived.get(m["id"])}
            for m in sorted(images, key=lambda x: (x.get("original_name") or "", x["id"]))
            if not self._has_recorded_session(m)
        ]
        grouping_rec = {**grouping, "derived_groups": len(dg), "images_in_derived_groups": len(derived),
                        "images_with_recorded_group": sum(1 for m in images if self._has_recorded_session(m)),
                        "images_without_any_group": sum(1 for m in images
                                                        if not self._session_key(m) and m["id"] not in derived),
                        "images_without_recorded_session": len(unverified_images),
                        "unverified_images": unverified_images}
        vs = [v for v in self.versions_of(tuple(scope)) if v] if scope else []
        if scope:
            others = [m for m in self.list_images() if m["id"] in assign and self.owner_of(m) != tuple(scope)]
            if others:                              # the plan itself is checked, not only the query that built it
                raise DatasetError(f"split plan contains {len(others)} image(s) of another product variant")
        plan = {"id": plan_id, "ratios": r, "seed": int(seed), "assignment": assign, "derived_groups": derived,
                "algorithm": self.SPLIT_ALGORITHM, "grouping": grouping_rec, "coverage": coverage,
                "based_on_version": vs[-1]["version"] if vs else None,
                "scope": scope and {"product_id": scope[0], "variant_id": scope[1],
                                    "label": self.catalog.variant_label(*scope)},
                "shared_kept": len(shared), "leakage": leak,
                "image_ids": sorted(assign), "units": len(units),
                "units_merged_by_near_duplicates": merged_by_near, "near_duplicate_pairs": len(near),
                "near_duplicates_not_merged_different_packets": near_blocked,
                "feasibility": feasibility, "independent_units_by_class": independent_units_by_class,
                "changed": len(changed), "changed_in_versions": len(set(changed) & locked),
                "summary": summary, "warnings": warnings, "created_at": now_iso(), "unit_of": unit_of}
        self._plans[plan_id] = plan
        return {k: v for k, v in plan.items() if k not in ("assignment", "image_ids", "derived_groups", "unit_of")}

    EXPERIMENTAL_ALGORITHM = ("EXPERIMENTAL temporal hold-out within capture units - validation images come from the "
                              "SAME sessions as training (not independent); no test split")

    def protected_test_images(self, scope):
        """Test images of this variant's frozen versions whose split was INDEPENDENT (integrity audit: no leakage) and
        whose provenance is KNOWN (recorded sessions / source videos): a real production test set - never moved into
        training, not even by an experimental run."""
        from .integrity import version_integrity
        out = set()
        for v in self.versions_of(tuple(scope)):
            if not v or not any(it["split"] == "test" for it in v["images"]):
                continue
            try:
                it = version_integrity(self, self.catalog, self.cfg, v["version"])
            except Exception:
                continue
            test = [x["id"] for x in v["images"] if x["split"] == "test"]
            known = all(self._known_provenance(self.get_meta(i)) for i in test)   # bursts guessed from timestamps
            if it["independence"] != "violated" and not it["leakage"] and known:   # are no production test
                out |= set(test)
        return out

    def plan_experimental_split(self, scope, val_share=0.2, seed=0, ratios=None):
        """Only when no honest production split exists. Independent test images of earlier frozen versions stay TEST
        (untouched, never trained on). Validation: whole capture units when every class has a second unit
        ("independent validation", still no test); otherwise the later part (by capture time, else name) of every
        unit ("same-session validation - NOT independent"). Marked experimental everywhere it goes (split revision,
        frozen version, model, Model Check). Nothing is written."""
        # 1) the normal group-aware train / val / test split when the (inferred) units allow one: whole units per split,
        #    a real untouched test - its independence is only as good as the provenance (reported, never qualifying)
        prod = self.plan_split(ratios or {"train": 70, "val": 15, "test": 15}, seed=seed, scope=scope)
        pfull = self._plans[prod["id"]]
        if (prod.get("feasibility") or {}).get("status") != "insufficient" and not prod["coverage"]["empty_splits"] and \
                all(per["val"] > 0 and per["test"] > 0 for per in prod["summary"]["per_class"].values()):
            plan = {**pfull, "id": uuid.uuid4().hex[:12], "experimental": True,
                    "experimental_validation": "inferred_sessions",
                    "experimental_mode": "group-aware train / validation / test split of capture units inferred from "
                                         "video names, capture times and near-duplicates - independence UNVERIFIED",
                    "algorithm": pfull.get("algorithm") + " [EXPERIMENTAL: units inferred, independence unverified]",
                    "protected_test": 0,
                    "warnings": ["EXPERIMENTAL: the capture units are inferred (no recorded sessions) - the test is "
                                 "untouched but its independence from training is not established"]}
            self._plans[plan["id"]] = plan
            return {k: v for k, v in plan.items() if k not in ("assignment", "image_ids", "derived_groups", "unit_of")}
        base = self.plan_split({"train": 70, "val": 30, "test": 0}, seed=seed, scope=scope)
        full = self._plans[base["id"]]
        protected = self.protected_test_images(scope) & set(full["unit_of"])
        unit_of = full["unit_of"]
        by_unit = {}
        for i, u in unit_of.items():
            if i not in protected:
                by_unit.setdefault(u, []).append(self.get_meta(i))
        assign = {i: "test" for i in protected}
        indep = (base.get("feasibility") or {}).get("status") != "insufficient" and all(
            per["val"] > 0 for per in base["summary"]["per_class"].values()) and not protected
        if indep:                                                  # whole units: validation independent of training
            for i, sp in full["assignment"].items():
                assign[i] = "val" if sp == "val" else "train"
            mode = "independent validation (whole capture sessions), no test split"
        else:
            # temporal hold-out inside every unit: the LATEST frames -> test (when the ratios ask for one), the frames
            # before them -> validation; both share the session with training (NOT independent, flagged everywhere)
            test_share = float((ratios or {}).get("test", 0) or 0) / 100.0
            if ratios:
                val_share = float(ratios.get("val", 0) or 0) / 100.0 or val_share
            n_test = 0
            for ms in by_unit.values():
                ms = sorted(ms, key=lambda m: (self.capture_time(m) or 0, m.get("original_name") or m["id"]))
                # an independent test of an earlier version exists: it stays THE test (never diluted by same-session
                # frames, which would also be scored under the relaxed rule)
                kt = int(round(len(ms) * test_share)) if len(ms) >= 5 and test_share > 0 and not protected else 0
                kv = int(round(len(ms) * float(val_share))) if len(ms) >= 3 else 0
                for n, m in enumerate(ms):
                    assign[m["id"]] = ("test" if kt and n >= len(ms) - kt else
                                       "val" if kv and n >= len(ms) - kt - kv else "train")
                n_test += kt
            mode = ("same-session validation and test - NOT independent (the latest frames of each session are "
                    "held out as test, the frames before them as validation)" if n_test else
                    "same-session validation - NOT independent (later frames of each session held out)")
        summary = self._split_summary(assign, unit_of)
        plan = {**full, "id": uuid.uuid4().hex[:12], "assignment": assign,
                "algorithm": self.EXPERIMENTAL_ALGORITHM if not indep else
                "EXPERIMENTAL group-level train / validation split (no test split)",
                "experimental": True, "experimental_validation": "independent" if indep else "same_session",
                "experimental_test": "same_session" if not indep and any(v == "test" for i, v in assign.items()
                                                                          if i not in protected) else None,
                "experimental_mode": mode, "protected_test": len(protected),
                "ratios": {sp: round(100 * sum(1 for v in assign.values() if v == sp) / max(1, len(assign)))
                           for sp in ("train", "val", "test")},
                "summary": summary, "coverage": {**full["coverage"], "empty_splits": [], "level": "warning"},
                "changed": sum(1 for i, sp in assign.items() if self.get_meta(i)["split"] != sp),
                "warnings": [f"EXPERIMENTAL: {mode}" + (f"; {len(protected)} independent test image(s) of an earlier "
                                                      "version kept as test" if protected else "")]}
        self._plans[plan["id"]] = plan
        return {k: v for k, v in plan.items() if k not in ("assignment", "image_ids", "derived_groups", "unit_of")}

    # ================================================================ split diagnosis (readiness, UI)
    WEAK_GAP_S = 600       # derived bursts of one class closer than this are one sitting: weak independence

    def split_diagnosis(self, scope, ratios=None, seed=0, grouping=None):
        """Why a product variant can / cannot be split honestly - ONE explanation for readiness, Augment & Train and
        the UI, built on the same planner (plan_split). Per class: images, instances, independent units and what makes
        them independent (a recorded session, a video, a burst derived from a time gap, a single image), units per
        split. Issue kinds: missing_annotations, missing_class, insufficient_images, insufficient_groups,
        weak_group_metadata, impossible_split - each with the smallest data action. Nothing is written."""
        ratios = ratios or {"train": 70, "val": 15, "test": 15}
        images, scope = self.resolve_scope(scope, "diagnose")
        images = [m for m in images if self.owner_of(m) == tuple(scope)]
        classes = list(self.variant_classes(*scope))
        ann = {m["id"]: self.get_annotation(m["id"]) for m in images}
        annotated = [m for m in images if (ann[m["id"]] or {}).get("status") in ("annotated", "negative")]
        out = {"scope": {"product_id": scope[0], "variant_id": scope[1], "label": self.catalog.variant_label(*scope)},
               "ratios": ratios, "totals": {"originals": len(images), "annotated": len(annotated),
                                            "coverage": round(len(annotated) / len(images), 3) if images else 0.0,
                                            "unannotated": len(images) - len(annotated)},
               "classes": {}, "issues": [], "plan": None}
        if not images:
            out["issues"].append({"kind": "insufficient_images", "class": None, "message": "no images yet",
                                  "action": "import or record images of this product"})
            return self._diag_finish(out)
        try:
            plan = self.plan_split(ratios, seed=seed, scope=scope, grouping=grouping)
            full = self._plans[plan["id"]]
        except DatasetError as e:
            out["issues"].append({"kind": "impossible_split", "class": None, "message": str(e), "action": ""})
            return self._diag_finish(out)
        unit_of, assign, derived = full["unit_of"], full["assignment"], full["derived_groups"]
        unit_kind, unit_time = {}, {}
        for m in images:
            u = unit_of[m["id"]]
            g = self._session_key(m) or derived.get(m["id"])
            gs = str(g or "")
            if self._has_recorded_session(m):
                kind = "recorded session"
            elif gs.startswith("video:"):
                kind = "video"
            elif g:
                kind = "time-gap burst"
            else:
                kind = "single image"
            unit_kind.setdefault(u, set()).add(kind)
            t = self.capture_time(m)
            if t is not None:
                lo, hi = unit_time.get(u, (t, t))
                unit_time[u] = (min(lo, t), max(hi, t))
        unit_split = {unit_of[i]: sp for i, sp in assign.items()}
        for c in classes:
            ims = [m for m in annotated if any(b["class_name"] == c for b in (ann[m["id"]] or {}).get("boxes") or [])]
            inst = sum(1 for m in ims for b in ann[m["id"]]["boxes"] if b["class_name"] == c)
            units = sorted({unit_of[m["id"]] for m in ims})
            kinds = {}
            for u in units:
                k = "recorded session" if "recorded session" in unit_kind[u] else sorted(unit_kind[u])[0]
                kinds[k] = kinds.get(k, 0) + 1
            per = {sp: sum(1 for u in units if unit_split.get(u) == sp) for sp in SPLITS}
            spans = sorted(unit_time[u] for u in units if u in unit_time)
            recorded = any("recorded session" in unit_kind[u] for u in units)
            weak = sum(1 for (a0, a1), (b0, b1) in zip(spans, spans[1:]) if b0 - a1 < self.WEAK_GAP_S) if not recorded else 0
            unverified = sum(1 for u in units if unit_kind[u] & {"single image", "time-gap burst"})
            out["classes"][c] = {"images": len(ims), "instances": inst, "independent_units": len(units),
                                 "unit_kinds": kinds, "units_per_split": per, "weakly_independent_pairs": weak,
                                 "unverified_units": unverified,
                                 "multi_packet_images": sum(1 for m in ims if len(ann[m["id"]]["boxes"]) > 1),
                                 "held_instances": sum(1 for m in ims for b in ann[m["id"]]["boxes"]
                                                       if b["class_name"] == c and b.get("held"))}
        need_units = sum(1 for sp in SPLITS if ratios.get(sp)) or 1
        for c, x in out["classes"].items():
            if not x["images"]:
                out["issues"].append({"kind": "missing_class", "class": c, "message": f"{c}: no annotated image",
                                      "action": f"capture and annotate {c} in at least {need_units} separate sessions"})
            elif x["independent_units"] < need_units:
                more = need_units - x["independent_units"]
                out["issues"].append({"kind": "insufficient_groups", "class": c,
                                      "message": f"{c}: {x['images']} image(s) but only {x['independent_units']} "
                                                 "independent capture unit(s) - its images come from the same "
                                                 "session(s), so no independent validation / test example exists",
                                      "action": f"capture {c} in {more} more separate session(s) (another time, "
                                                "position or lighting), each recorded as its own session"})
            elif x["unverified_units"]:
                out["issues"].append({"kind": "weak_group_metadata", "class": c,
                                      "message": f"{c}: {x['unverified_units']} unit(s) are based on individual files or "
                                                 "time-gap bursts; timestamps and filenames do not establish separate "
                                                 "capture sessions",
                                      "action": f"assign {c} images to recording sessions using collection records, "
                                                "or capture and label new independent sessions"})
            if x["independent_units"] >= need_units:
                for sp in ("val", "test"):
                    if ratios.get(sp) and x["units_per_split"][sp] == 0:
                        out["issues"].append({"kind": "impossible_split", "class": c,
                                              "message": f"{c}: no independent unit could be placed in {sp}",
                                              "action": "re-plan with another seed or collect one more session"})
        if out["totals"]["unannotated"]:
            out["issues"].append({"kind": "missing_annotations", "class": None,
                                  "message": f"{out['totals']['unannotated']} original image(s) not annotated",
                                  "action": "annotate them (every visible packet, held or placed)"})
        if (plan.get("feasibility") or {}).get("status") == "insufficient" and not any(
                i["kind"] in ("insufficient_groups", "missing_class") for i in out["issues"]):
            out["issues"].append({"kind": "impossible_split", "class": None,
                                  "message": "; ".join(plan["feasibility"]["messages"])[:400], "action": ""})
        out["plan"] = {"units": plan["units"], "status": (plan.get("feasibility") or {}).get("status"),
                       "per_split": plan["summary"]["per_split"],
                       "merged_by_near_duplicates": plan["units_merged_by_near_duplicates"],
                       "near_duplicates_not_merged_different_packets":
                           plan.get("near_duplicates_not_merged_different_packets", 0),
                       "grouping": plan["grouping"]}
        unverified = [
            {"id": m["id"], "name": m.get("original_name") or m["id"], "split": m.get("split"),
             "derived_group": derived.get(m["id"])}
            for m in sorted(images, key=lambda x: (x.get("original_name") or "", x["id"]))
            if not self._known_provenance(m)
        ]
        out["provenance"] = {
            "recorded_session_images": sum(1 for m in images if self._has_recorded_session(m)),
            "video_images": sum(1 for m in images if self._known_provenance(m) and not self._has_recorded_session(m)),
            "unverified_images": unverified,
            "unverified_image_count": len(unverified),
            "derived_group_count": plan["grouping"]["derived_groups"],
        }
        return self._diag_finish(out)

    @staticmethod
    def _diag_finish(out):
        kinds = {i["kind"] for i in out["issues"]}
        hard = kinds & {"insufficient_groups", "missing_class", "impossible_split", "insufficient_images"}
        out["test_evaluable"] = not hard and bool(out["classes"]) and "weak_group_metadata" not in kinds
        out["qualification_possible"] = out["test_evaluable"]
        out["experimental_possible"] = bool(out["classes"]) and all(x["images"] for x in out["classes"].values())
        out["status"] = ("ready for production qualification" if out["qualification_possible"] else
                         "trainable, but capture-session independence is unverified" if not hard and "weak_group_metadata" in kinds
                         else "experimental training only - no honest independent test is possible"
                         if out["experimental_possible"] else "not trainable")
        acts = [i["action"] for i in out["issues"] if i["action"]]
        out["smallest_action"] = "; ".join(dict.fromkeys(acts)) if acts else None
        return out

    def _split_summary(self, assign, unit_of=None):
        """Per split: images, annotated images, independent groups (the planner's units: recording / derived groups
        merged with their near-duplicates; without a plan, recorded groups) and per class: boxes per split."""
        per_split = {s: {"images": 0, "annotated": 0, "groups": set()} for s in SPLITS}
        per_class = {}
        for image_id, s in assign.items():
            m = self.get_meta(image_id)
            a = self.get_annotation(image_id)
            per_split[s]["images"] += 1
            per_split[s]["groups"].add(unit_of[image_id] if unit_of else (m.get("group") or image_id))
            if a:
                per_split[s]["annotated"] += 1
                for b in a["boxes"]:
                    per_class.setdefault(b["class_name"], {k: 0 for k in SPLITS})[s] += 1
        return {"per_split": {s: {"images": v["images"], "annotated": v["annotated"], "groups": len(v["groups"])}
                              for s, v in per_split.items()}, "per_class": per_class}

    # ================================================================ capture-session groups
    _TS = __import__("re").compile(r"(20\d{2})(\d{2})(\d{2})[_-](\d{2})[_-](\d{2})[_-](\d{2})")

    def capture_time(self, meta):
        """Capture time (epoch seconds) of an image: the camera timestamp in the original file name (e.g. Windows
        Camera 'WIN_20260923_15_40_34_Pro.jpg'), else EXIF DateTimeOriginal; None if neither exists."""
        from datetime import datetime
        mt = self._TS.search(meta.get("original_name") or "")
        if mt:
            try:
                return datetime(*map(int, mt.groups())).timestamp()
            except ValueError:
                pass
        try:
            from PIL import Image
            with Image.open(self.image_path(meta["id"])) as im:
                v = im.getexif().get_ifd(0x8769).get(36867) or im.getexif().get(306)
            if v:
                return datetime.strptime(str(v).strip(), "%Y:%m:%d %H:%M:%S").timestamp()
        except Exception:
            pass
        return None

    def plan_capture_groups(self, gap_s=15, only_ungrouped=True):
        """PREVIEW of recording groups from capture times: consecutive images less than `gap_s` seconds apart are
        one capture session (a burst of near-identical photos of the same arrangement). Nothing is changed here;
        apply_capture_groups(plan_id) writes them after the user confirmed the preview."""
        from datetime import datetime
        gap_s = float(gap_s)
        if not 1 <= gap_s <= 3600:
            raise DatasetError("the gap must be between 1 and 3600 seconds")
        imgs = [m for m in self.list_images() if not (only_ungrouped and m.get("group"))]
        timed, untimed = [], []
        for m in imgs:
            t = self.capture_time(m)
            (timed if t is not None else untimed).append((t, m))
        timed.sort(key=lambda x: (x[0], x[1]["id"]))
        sessions, cur, last = [], [], None
        for t, m in timed:
            if cur and (t - last) > gap_s:
                sessions.append(cur)
                cur = []
            cur.append((t, m))
            last = t
        if cur:
            sessions.append(cur)
        out = []
        for ses in sessions:
            t0 = ses[0][0]
            name = "capture-" + datetime.fromtimestamp(t0).strftime("%Y%m%d-%H%M%S")
            splits = {}
            for _, m in ses:
                splits[m["split"]] = splits.get(m["split"], 0) + 1
            out.append({"group": name, "ids": [m["id"] for _, m in ses], "names": [m["original_name"] for _, m in ses],
                        "first": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
                        "last": datetime.fromtimestamp(ses[-1][0]).isoformat(timespec="seconds"), "splits": splits,
                        "mixed": sum(1 for k in splits if k != "train") > 0 and "train" in splits})
        plan_id = "groups_" + hashlib.sha1(repr([(g["group"], g["ids"]) for g in out]).encode(), usedforsecurity=False).hexdigest()[:16]
        plan = {"id": plan_id, "gap_s": gap_s, "groups": out, "untimed": [m["id"] for _, m in untimed],
                "images": sum(len(g["ids"]) for g in out), "mixed_groups": sum(1 for g in out if g["mixed"]),
                "only_ungrouped": only_ungrouped}
        self._plans[plan_id] = plan
        return plan

    def apply_capture_groups(self, plan_id):
        """Write the previewed capture-session groups (only the `group` tag; splits are NOT changed - a group that
        spans train and val/test is then reported by the split-integrity check and fixed with the split planner)."""
        plan = self._plans.get(plan_id)
        if plan is None or not plan_id.startswith("groups_"):
            raise DatasetError("unknown or expired group preview - create a new preview")
        for g in plan["groups"]:
            for image_id in g["ids"]:
                m = self.get_meta(image_id)
                if plan["only_ungrouped"] and m.get("group"):
                    raise DatasetError("the dataset changed since the preview - create a new preview")
        n = 0
        for g in plan["groups"]:
            self.update_tags(g["ids"], group=g["group"])
            n += len(g["ids"])
        self._plans.pop(plan_id, None)
        self.ws.audit("dataset.capture_groups", "main", groups=len(plan["groups"]), images=n, gap_s=plan["gap_s"])
        return {"groups": len(plan["groups"]), "images": n, "mixed_groups": plan["mixed_groups"]}

    def apply_split(self, plan_id, confirm_overwrite=False, persist_groups=True):
        """Write a planned split + save it as a split revision (splits/split_NNNN.json). Frozen dataset versions keep
        their own split snapshot; moving their images needs confirm_overwrite."""
        plan = self._plans.get(plan_id)
        if plan is None:
            raise DatasetError("unknown or expired split plan - create a new preview")
        scope = plan.get("scope") and (plan["scope"]["product_id"], plan["scope"]["variant_id"])
        now = self.scope_images(scope, owned_only=True) if scope else self.list_images()
        if sorted(m["id"] for m in now) != plan["image_ids"]:
            raise DatasetError("the dataset changed since the preview - create a new preview")
        if scope and any(self.owner_of(self.get_meta(i)) != scope for i in plan["assignment"]):
            raise DatasetError("the split plan contains images of another product variant - refused")
        if (plan.get("coverage") or {}).get("empty_splits"):
            raise DatasetError("the plan leaves " + ", ".join(plan["coverage"]["empty_splits"]) + " without annotated "
                               f"images: the data has only {plan['units']} independent source unit(s) - "
                               + "; ".join((plan.get("feasibility") or {}).get("messages") or
                                           ["capture new, separate sessions instead of splitting near-identical images"]))
        if (plan.get("coverage") or {}).get("level") == "blocker":
            raise DatasetError("class coverage below the readiness minimum: " + ", ".join(plan["coverage"]["short"]) +
                               " - add held-out data first (readiness.enforce_minimums is on)")
        changed = [i for i, s in plan["assignment"].items() if self.get_meta(i)["split"] != s]
        locked = set(changed) & self.ids_in_versions()
        if locked and not confirm_overwrite:
            raise SplitConfirmRequired(f"{len(locked)} image(s) belong to a frozen dataset version; their version keeps "
                                       "its own split, but confirm to change the working split")
        sdir = self._split_dir(scope)
        sdir.mkdir(parents=True, exist_ok=True)
        prev = sorted(sdir.glob("split_*.json"))
        if not prev:                                        # keep the split that existed before the first revision
            write_json(sdir / "split_0000.json", {"revision": 0, "created_at": now_iso(), "created_by": current_user(),
                                                  "note": "split before the first split revision (import-time)",
                                                  "scope": plan.get("scope"),
                                                  "assignment": {m["id"]: m["split"] for m in now}})
            prev = sorted(sdir.glob("split_*.json"))
        n = int(prev[-1].stem.split("_")[1]) + 1
        derived = plan.get("derived_groups") or {} if persist_groups else {}
        for image_id in sorted(set(changed) | set(derived)):
            m = dict(self.get_meta(image_id))
            m["split"] = plan["assignment"][image_id]
            if derived.get(image_id) and not self._session_key(m):     # the derived source group is recorded (marked)
                m["group"] = derived[image_id]          # a planner inference, NOT a recorded session: the canonical
                m["group_source"] = "derived"            # recording_session_id stays empty
            write_json(self.root / "meta" / f"{image_id}.json", m)
            with self._lock:
                self._meta[image_id] = m
        rec = {"revision": n, "created_at": now_iso(), "created_by": current_user(), "ratios": plan["ratios"],
               "scope": plan.get("scope"), "leakage": plan.get("leakage"),
               "seed": plan["seed"], "units": plan["units"], "changed": len(changed),
               "changed_in_versions": len(locked), "summary": plan["summary"], "assignment": plan["assignment"],
               "algorithm": plan.get("algorithm"), "grouping": plan.get("grouping"), "coverage": plan.get("coverage"),
               "based_on_version": plan.get("based_on_version"), "groups_recorded": len(derived),
               "experimental": bool(plan.get("experimental")),
               "experimental_validation": plan.get("experimental_validation"),
               "experimental_test": plan.get("experimental_test")}
        write_json(sdir / f"split_{n:04d}.json", rec)
        self._plans.pop(plan_id, None)
        self.ws.audit("dataset.split", "main", revision=n, ratios=plan["ratios"], seed=plan["seed"], changed=len(changed),
                      scope=scope and f"{scope[0]}/{scope[1]}")
        return {k: v for k, v in rec.items() if k != "assignment"}

    def _split_dir(self, scope):
        """Split revisions per variant (splits/<product>__<variant>/); the workspace-wide history stays in splits/."""
        return self.root / "splits" / (f"{scope[0]}__{scope[1]}" if scope else "")

    def list_split_revisions(self, scope=None):
        """Split revisions of a variant: its own (splits/<product>__<variant>/) after the workspace-wide ones made
        before scoping existed that contain ONLY its images (legacy, marked). Without a scope: the single variant
        with data, else the workspace-wide history."""
        if not scope:
            owners = self.owners_with_data()
            scope = owners[0] if len(owners) == 1 else None
        legacy_dir = self.root / "splits"
        legacy = [read_json_lenient(f) for f in sorted(legacy_dir.glob("split_*.json"))] if legacy_dir.exists() else []
        legacy = [x for x in legacy if x]
        if scope:
            meta, _ = self._load()
            legacy = [x for x in legacy if x.get("assignment") and
                      all(self.owner_of(meta[i]) == tuple(scope) for i in x["assignment"] if i in meta)]
            d = self._split_dir(tuple(scope))
            own = [read_json_lenient(f) for f in sorted(d.glob("split_*.json"))] if d.exists() else []
        else:
            own = []
        out = [{**x, "legacy": True} for x in legacy] + [x for x in own if x]
        return [{k: v for k, v in x.items() if k != "assignment"} for x in out]

    def latest_split_revision(self, scope=None):
        revs = [x for x in self.list_split_revisions(scope) if not x.get("legacy")]
        return revs[-1] if revs else None

    def _leakage(self, assign, images):
        """Leakage the assignment WOULD have: recording groups spanning splits, near-identical pairs across splits
        (both 0 by construction of the planner; reported as evidence, computed independently here)."""
        groups = {}
        for m in images:
            session = self._session_key(m)
            if session:
                groups.setdefault(session, set()).add(assign[m["id"]])
        pairs = self._near_dup_pairs(images)
        return {"groups_spanning_splits": sum(1 for s in groups.values() if len(s) > 1),
                "near_duplicate_pairs_across_splits": sum(1 for i, j in pairs
                                                          if assign[images[i]["id"]] != assign[images[j]["id"]]),
                "groups": len(groups), "near_duplicate_pairs": len(pairs)}

    # ================================================================ video -> frames
    def import_video_frames(self, path, every_n=15, tags=None, split="auto", max_frames=1000, progress=None,
                            cancel=None):
        """Extract every n-th frame of a video into the dataset. All frames get ONE group (the video), so the
        split keeps them together. A 0-byte / undecodable file is refused."""
        import tempfile

        import cv2
        src = Path(path)
        if not src.exists() or src.stat().st_size == 0:
            raise DatasetError(f"{src.name}: empty or missing video file")
        every_n = int(every_n)
        if every_n < 1 or every_n > 1000:
            raise DatasetError("every_n must be between 1 and 1000")
        tg = tags or {}
        self._check_owner(tg.get("product_id"), tg.get("variant_id"))
        self.check_packet_tags(tg.get("product_id"), tg.get("variant_id"), tg.get("packet_type_ids"))
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise DatasetError(f"{src.name}: cannot be decoded")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        video_sha = _sha256(src)
        tmp = Path(tempfile.mkdtemp(prefix="vp_frames_"))
        files, extras, i = [], {}, 0
        try:
            while len(files) < max_frames:
                if cancel and cancel():
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                if i % every_n == 0:
                    f = tmp / f"{src.stem}_frame_{i:06d}.jpg"
                    cv2.imwrite(str(f), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    files.append(f)
                    extras[str(f)] = {"source_video": src.name, "source_video_sha256": video_sha, "frame_index": i,
                                      "timestamp_s": round(i / fps, 3) if fps > 0 else None,
                                      "video_fps": round(fps, 3)}
                i += 1
                if progress and total:
                    progress(min(i, total), total * 2)
            cap.release()
            if not files:
                raise DatasetError(f"{src.name}: no frames could be decoded")
            group = f"video:{src.name}:{video_sha[:8]}"
            res = self.import_images(files, {**(tags or {}), "group": group}, split, source="video_frames",
                                     progress=(lambda a, b: progress(total + a * total // max(1, b), total * 2))
                                     if progress and total else None, cancel=cancel, extras=extras)
            res["group"] = group
            res["frames_extracted"] = len(files)
            return res
        finally:
            cap.release()
            for f in tmp.glob("*"):
                f.unlink()
            tmp.rmdir()

    # ================================================================ evaluation videos
    def list_videos(self, product_id=None, variant_id=None):
        out = [read_json_lenient(f) for f in (self.root / "videos").glob("*.json")]
        return sorted([v for v in out if v and (not product_id or v.get("product_id") == product_id)
                       and (not variant_id or v.get("variant_id") == variant_id)], key=lambda v: v["original_name"])

    def get_video(self, video_id):
        v = read_json(self.root / "videos" / f"{video_id}.json")
        if v is None:
            raise DatasetError(f"unknown video {video_id}")
        return v

    def video_path(self, video_id):
        return self.root / "videos" / self.get_video(video_id)["file"]

    def import_video(self, path, product_id, variant_id, true_counts, group=None, source="import", notes=""):
        """Register a recording of ONE complete packing cycle with its TRUE packet list (what was really placed:
        {class: qty}). The expected PASS / FAIL is derived at evaluation time from the recipe revision. The file is
        copied in and checked (opens, frames > 0) - a 0-byte or unreadable file is refused."""
        import cv2
        src = Path(path)
        if not src.exists() or src.stat().st_size == 0:
            raise DatasetError(f"{src.name}: empty or missing video file")
        cap = cv2.VideoCapture(str(src))
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if not ok or frame is None or n <= 0:
            raise DatasetError(f"{src.name}: cannot be decoded")
        if not true_counts or any(int(q) < 0 for q in true_counts.values()):
            raise DatasetError("give the true packet list of the recorded cycle")
        names = set(self.catalog.class_names())
        unknown = [c for c in true_counts if c not in names]
        if unknown:
            raise DatasetError("unknown classes in the packet list: " + ", ".join(unknown))
        sha = _sha256(src)
        for v in self.list_videos():
            if v["sha256"] == sha:
                return v
        vid = f"vid_{sha[:12]}"
        shutil.copy2(src, self.root / "videos" / f"{vid}{src.suffix.lower()}")
        rec = {"id": vid, "file": f"{vid}{src.suffix.lower()}", "original_name": src.name, "sha256": sha,
               "fps": round(float(fps or 0), 3), "frames": n, "width": frame.shape[1], "height": frame.shape[0],
               "product_id": product_id, "variant_id": variant_id,
               "true_counts": {k: int(q) for k, q in true_counts.items() if int(q) > 0},
               "group": group or src.name, "source": source, "notes": notes, "imported_at": now_iso(),
               "imported_by": current_user()}
        write_json(self.root / "videos" / f"{vid}.json", rec)
        self.ws.audit("dataset.video", vid, name=src.name, product=product_id, variant=variant_id)
        return rec

    def video_training_frames(self, video, train_sha1):
        """Number of this video's labelled frames (same group) that a model was trained on."""
        return sum(1 for m in self.list_images() if m.get("group") == video.get("group") and m["sha1"] in train_sha1)

    # ================================================================ thumbnails
    def thumbnail(self, image_id, size=176):
        t = self.root / "thumbs" / f"{image_id}.jpg"
        if not t.exists():
            import cv2
            import numpy as np
            img = cv2.imdecode(np.fromfile(str(self.image_path(image_id)), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None
            h, w = img.shape[:2]
            s = size / max(h, w)
            small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                return None
            buf.tofile(str(t))
        return t

    def retrain_appearances(self):
        """[(ptid, rev, label)] appearance revisions marked NEEDS_RETRAINING."""
        out = []
        for pt in self.catalog.list_packet_types():
            for a in pt["appearance_revisions"]:
                if a["status"] == APP_RETRAIN:
                    out.append((pt["id"], a["rev"], f"{pt['code']} {pt['name']} appearance r{a['rev']}"))
        return out
