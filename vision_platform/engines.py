"""Inspection ENGINES - which model executes an inspection, selected explicitly, never substituted silently.

  poc2      the proven POC2 pipeline (try-packet/packet_vision), demonstration mode: POC2's own Detector (YOLOv8n V2,
            12 frozen classes), its P2/P3 MobileNet ONNX specialist + fusion, its tracking / temporal confirmation and
            cycle engine. Weights and specialist come from POC2's OWN config (packet_vision/config.yaml) and are
            verified by md5 - the platform never copies or changes them. Nothing is registered, approved or deployed.
  platform  a model of the platform's registry (default: the deployed one; any other model only explicitly, shown
            with its approval status), with the platform's configured inference and inspection logic.

Class mapping is catalog DATA: a packet type's `engine_classes` {engine: class} says which output of an engine is the
same physical packet (POC2's P2/P3 `specialist_alias` counts as its poc2 mapping). A recipe class without a mapping,
a mapping to a class the engine does not have, or two recipe classes on one engine class is a COMPATIBILITY ERROR -
the inspection is refused (never a misleading PASS).
"""
import hashlib
import threading
from contextlib import contextmanager
from pathlib import Path

from .engine import _ensure_path

POC2, PLATFORM = "poc2", "platform"
ENGINES = (POC2, PLATFORM)
_lock = threading.Lock()
_cache = {}


class EngineError(ValueError):
    pass


_md5_cache = {}


def _md5(p):
    st = Path(p).stat()                                      # re-hashed whenever the file changes (size / mtime)
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _md5_cache:
        _md5_cache[key] = hashlib.md5(Path(p).read_bytes(), usedforsecurity=False).hexdigest()
    return _md5_cache[key]


def poc2_config(cfg):
    _ensure_path(cfg)
    from packet_vision.config import load_config
    return load_config()


def poc2_info(cfg):
    """POC2's own detector / specialist as configured in packet_vision/config.yaml, verified on disk."""
    try:
        pc = poc2_config(cfg)
    except Exception as e:                                   # engine missing / unreadable config
        return {"available": False, "error": f"POC2 engine unavailable: {e}"}
    det, spec = Path(pc.detector.weights), Path(pc.p2p3_specialist.weights)
    if not spec.is_absolute():
        spec = Path(cfg.engine_root) / spec
    out = {"available": True, "error": None, "name": f"POC2 {pc.detector.name} (proven pipeline)",
           "detector": {"path": str(det), "exists": det.exists(), "md5": _md5(det) if det.exists() else None,
                        "imgsz": int(pc.detector.imgsz), "min_conf": float(pc.detector.min_conf),
                        "nms_iou": float(pc.detector.nms_iou), "agnostic_nms": bool(pc.detector.agnostic_nms)},
           "specialist": {"path": str(spec), "exists": spec.exists(), "md5": _md5(spec) if spec.exists() else None,
                          "enabled": bool(getattr(pc.p2p3_specialist, "enabled", True)),
                          "w_yolo": float(pc.p2p3_specialist.w_yolo), "w_spec": float(pc.p2p3_specialist.w_spec)},
           "tracking": str(getattr(pc.tracking, "backend", "builtin")),
           "hidden_classes": list(getattr(pc.p6, "classes", []) or [])}     # the engine's hidden-packet rule
    if not det.exists():
        out.update(available=False, error=f"POC2 detector weights not found: {det}")
    return out


def poc2_classes(cfg):
    from .engine import frozen_classes
    return frozen_classes(cfg)


def poc2_record(cfg):
    """A record describing the POC2 engine's detector (NOT a registry entry: it is never approved / deployed)."""
    info = poc2_info(cfg)
    if not info["available"]:
        raise EngineError(info["error"])
    d = info["detector"]
    return {"id": f"poc2-engine-{d['md5'][:8]}", "name": info["name"], "version": "POC2", "md5": d["md5"],
            "classes": poc2_classes(cfg), "task_type": "detection", "adapter": "ultralytics_detect",
            "status": "demonstration (POC2 engine, not a registry model)", "engine": POC2,
            "weights_path": d["path"], "preprocessing": {"imgsz": d["imgsz"], "min_conf": d["min_conf"],
                                                         "nms_iou": d["nms_iou"], "agnostic_nms": d["agnostic_nms"]}}


@contextmanager
def frozen_class_view(cfg):
    """POC2's Detector checks the loaded model against the engine's WHOLE class list, which the platform may have
    extended at runtime (append-only). While POC2's own Detector is constructed, the list shows only its 12 frozen
    classes (same object, same indices 0..11); the extension is restored afterwards. No POC2 file is changed."""
    _ensure_path(cfg)
    from packet_vision.products import CLASS_NAMES, NUM_CLASSES
    from .pipeline_adapter import _cls_lock
    with _cls_lock:
        extra = list(CLASS_NAMES[NUM_CLASSES:])
        del CLASS_NAMES[NUM_CLASSES:]
        try:
            yield
        finally:
            CLASS_NAMES.extend(x for x in extra if x not in CLASS_NAMES)


def poc2_detector(cfg):
    """POC2's OWN Detector (packet_vision.detector.Detector) with POC2's config - loaded once per process."""
    with _lock:
        if "detector" not in _cache:
            from packet_vision.detector import Detector
            pc = poc2_config(cfg)
            with frozen_class_view(cfg):
                _cache["detector"] = Detector(pc.detector)
        return _cache["detector"]


def poc2_specialist(cfg):
    """POC2's OWN P2/P3 specialist (P2P3Specialist via the platform's thin handle) with POC2's config weights."""
    with _lock:
        if "specialist" not in _cache:
            from .pipeline_adapter import Poc2SpecialistHandle
            _cache["specialist"] = Poc2SpecialistHandle(cfg)          # weights=None -> POC2 config.yaml
        return _cache["specialist"]


# ==================================================================== class mapping / compatibility
def class_map(catalog, revision, engine):
    """{recipe class: engine class} for a detection recipe revision (identity for the platform engine)."""
    out = {}
    for p in (revision or {}).get("packets", []):
        c = p["class_name"]
        if engine == PLATFORM:
            out[c] = c
            continue
        pt = catalog.packet_type_by_class(c) or {}
        m = (pt.get("engine_classes") or {}).get(engine)
        if m is None and engine == POC2:
            m = pt.get("specialist_alias")               # the declared P2/P3 identity is a POC2 mapping too
        if m is None and engine == POC2 and c in set(poc2_classes_safe(catalog)):
            m = c                                        # recipe already written in POC2 class names
        out[c] = m
    return out


def poc2_classes_safe(catalog):
    try:
        from packet_vision.products import CLASS_NAMES, NUM_CLASSES
        return list(CLASS_NAMES[:NUM_CLASSES])
    except Exception:
        return []


def compatibility(cfg, catalog, revision, engine, model_classes):
    """[blocking reasons] for running `engine` (whose model outputs `model_classes`) on a recipe revision."""
    cm = class_map(catalog, revision, engine)
    probs = []
    unmapped = [c for c, m in cm.items() if not m]
    if unmapped:
        probs.append(f"no {engine} class mapping for {', '.join(unmapped)} - declare it on the packet type (Products "
                     "→ packet type → engine classes) or import the engine's product configuration")
    bad = [f"{c} → {m}" for c, m in cm.items() if m and m not in model_classes]
    if bad:
        probs.append(f"the {engine} model has no output for {', '.join(bad)} - this product cannot be inspected "
                     "with it")
    seen = {}
    for c, m in cm.items():
        if m:
            seen.setdefault(m, []).append(c)
    clash = {m: cs for m, cs in seen.items() if len(cs) > 1}
    if clash:
        probs.append("two recipe packets map to one engine class (counts would merge): " +
                     "; ".join(f"{m} ← {', '.join(cs)}" for m, cs in clash.items()))
    return probs, cm


# ==================================================================== POC2 product configurations (catalog data)
def import_poc2_products(platform, reason, products=None):
    """Create / update the platform catalog from POC2's OWN product table (packet_vision.products.PRODUCTS) - the
    verified mapping, read at runtime, never re-typed here. Idempotent and explicit (a reason is recorded):
      * an existing product whose code matches the POC2 product key keeps its packet types; each packet type of
        its latest recipe gets engine_classes.poc2 by SLOT (P1 → POC2's P1 class of that product);
      * a missing product is created with packet types P<n>_<product> and a recipe revision submitted for
        verification - nothing is ACTIVE, deployed or approved;
      * packets whose POC2 class is in POC2's p6.classes get placement 'hidden_after_placement' when not set yet.
    Returns a report per product."""
    if not str(reason or "").strip():
        raise EngineError("a reason is required")
    from .engine import poc2_products
    cat = platform.catalog
    table, labels = poc2_products(platform.cfg)
    info = poc2_info(platform.cfg)
    engine_hidden = set(info.get("hidden_classes") or [])
    report = []
    for key, packets in table.items():
        if products and key not in products:
            continue
        code = key.lower().replace(".", "_")                       # product key -> catalog code (dots -> _)
        suffix = key.lower()                                       # class-name suffix of its packet types
        prod = next((x for x in cat.list_products() if x["code"] in (code, key.lower(), key)), None)
        created = prod is None
        if created:
            prod = cat.add_product(f"Inverter {labels.get(key, key)}", code=code,
                                   description=f"POC2 product {key} (packet_vision/products.py)")
        v = prod["variants"][0]
        revs = cat.list_revisions(prod["id"], v["id"])
        done = []
        if not revs:
            rows = []
            for slot, pc in packets.items():
                cls = f"{slot}_{suffix}"
                pt = cat.packet_type_by_class(cls) or cat.add_packet_type(
                    slot, f"Packet {slot} ({labels.get(key, key)})", cls, description=f"POC2 {pc} in product {key}",
                    product_id=prod["id"])
                rows.append({"slot": slot, "packet_type_id": pt["id"], "expected_qty": 1})
            r = cat.create_revision(prod["id"], v["id"], rows, change_type="new_product",
                                    note=f"from POC2 PRODUCTS['{key}']; verify before production")
            cat.submit(prod["id"], v["id"], r["revision"])
            revs = cat.list_revisions(prod["id"], v["id"])
        live = [r for r in revs if r["status"] != "superseded"]
        submitted = [r for r in live if r["status"] != "draft"]
        rev = (submitted or live)[-1]
        seen = set()
        for p in [x for r in live for x in r["packets"]]:          # every current revision's packets, once
            if p["class_name"] in seen:
                continue
            seen.add(p["class_name"])
            pt = cat.packet_type_by_class(p["class_name"])
            # the packet NUMBER: the packet type's code, else the recipe slot (with or without the letter prefix)
            num = next((k for k in (pt.get("code"), p["slot"], f"P{p['slot']}") if k in packets), None)
            pc = packets.get(num) if num else None
            if pc is None:
                done.append(f"{p['class_name']}: no POC2 packet {pt.get('code') or p['slot']} in {key} - left unmapped")
                continue
            if (pt.get("engine_classes") or {}).get(POC2) != pc:
                cat.set_packet_type_engine_class(pt["id"], POC2, pc, reason)
                done.append(f"{p['class_name']} → {pc}")
            if pc in engine_hidden and not pt.get("placement"):
                cat.set_packet_type_placement(pt["id"], "hidden_after_placement",
                                              f"POC2 hidden-packet rule ({pc}): placed inside the product, then hidden")
                done.append(f"{p['class_name']}: hidden after placement (POC2 hidden-packet rule)")
        report.append({"poc2_product": key, "product_id": prod["id"], "variant_id": v["id"], "created": created,
                       "revision": rev["revision"], "revision_status": rev["status"], "changes": done})
    platform.ws.audit("engine.import_poc2_products", "catalog", reason=reason,
                      products=[r["poc2_product"] for r in report])
    return report


# ==================================================================== POC2 annotated data -> the products' datasets
POC2_DETECTOR_DATASET = "Packet _ Dataset/yolo_dataset_v2"
SPLIT_SOURCE = ("POC2 yolo_dataset_v2 split_manifest.json - group-aware (no burst / video spans train and val); "
                "no test split (POC2 benchmarked on new recordings); val was used for POC2's checkpoint selection")


def _product_of(cat, key):
    code = key.lower().replace(".", "_")
    return next((x for x in cat.list_products() if x["code"] in (code, key.lower(), key)), None)


def _engine_to_recipe(cat, prod, vid):
    """{POC2 class: recipe class} of a variant, from the catalog's recorded mapping over all current revisions.
    Raises EngineError when one POC2 class maps to two recipe classes (the box's meaning would be ambiguous)."""
    inv = {}
    for rev in cat.list_revisions(prod["id"], vid):
        if rev["status"] == "superseded":
            continue
        for c, e in class_map(cat, rev, POC2).items():
            if e is None:
                continue
            if inv.get(e, c) != c:
                raise EngineError(f"{prod['name']}: POC2 class {e} maps to both {inv[e]} and {c}")
            inv[e] = c
    return inv


def import_poc2_dataset(platform, reason, dry_run=False, progress=None, cancel=None, limit_per_product=None):
    """Bring POC2's annotated detector dataset (yolo_dataset_v2) into the products' datasets - read-only on the source.

    Every image keeps its label file's boxes; each box's POC2 class is translated to the PRODUCT's own class by the
    catalog mapping (`engine_classes.poc2`, written by import_poc2_products). Nothing is guessed: a missing file, an
    invalid label line, a class without a mapping or a split that disagrees between the folder and POC2's manifests
    REFUSES that image (listed in the report). Images already in the dataset (same SHA-1) are left exactly as they are
    (their annotations are never overwritten). The POC2 split and capture group are kept, with their source recorded.
    Product-less background images are imported as reviewed negatives without a product. dry_run: report only.
    limit_per_product: only the first N manifest rows of each product (tests)."""
    import csv
    import json
    from collections import Counter

    import yaml

    from .services.datasets import ANNOTATED, NEGATIVE, _image_size, _sha1
    if not str(reason or "").strip():
        raise EngineError("a reason is required")
    cfg, cat, ds = platform.cfg, platform.catalog, platform.datasets
    root = Path(cfg.engine_root) / POC2_DETECTOR_DATASET
    for f in ("data.yaml", "v2_manifest.csv", "split_manifest.json"):
        if not (root / f).exists():
            raise EngineError(f"POC2 dataset file missing: {root / f}")
    y = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig")) or {}
    names = y.get("names")
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names or [])
    if names != poc2_classes(cfg):
        raise EngineError("yolo_dataset_v2/data.yaml classes differ from the POC2 engine's frozen classes")
    rows = list(csv.DictReader(open(root / "v2_manifest.csv", encoding="utf-8-sig", newline="")))
    if limit_per_product:
        seen = Counter()
        rows = [r for r in rows if (seen.update([r.get("product") or ""]) or seen[r.get("product") or ""]) <= limit_per_product]
    split_m = {r["name"]: r for r in json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))}
    from .engine import poc2_products
    table, _ = poc2_products(cfg)
    by_lower = {k.lower(): k for k in table}
    targets = {}                                   # manifest product -> (product, variant id, inverse map) or error
    for low, key in by_lower.items():
        prod = _product_of(cat, key)
        if prod is None:
            targets[low] = f"product {key} is not in the catalog - run Import POC2 products first"
            continue
        vid = prod["variants"][0]["id"]
        try:
            targets[low] = (prod, vid, _engine_to_recipe(cat, prod, vid))
        except EngineError as e:
            targets[low] = str(e)
    pt_by_class = {p["class_name"]: p["id"] for p in cat.list_packet_types()}
    ds._load()
    known = ds._known_sha1()
    rep = {"source": str(root), "dry_run": bool(dry_run), "rows": len(rows), "products": {}, "refused": [],
           "split_source": SPLIT_SOURCE}
    bg_ids = []

    def bucket(label):
        return rep["products"].setdefault(label, {"imported": 0, "already_present": 0, "refused": 0, "annotated": 0,
                                                  "negative": 0, "boxes": 0, "classes": Counter(), "splits": Counter(),
                                                  "conflicts": []})
    for i, row in enumerate(rows):
        if cancel and cancel():
            rep["cancelled"] = True
            break
        if progress:
            progress(i + 1, len(rows))
        low = row.get("product") or ""
        tgt = targets.get(low) if low else None
        label = tgt[0]["id"] if isinstance(tgt, tuple) else (low or "background (no product)")
        b = bucket(label)

        def refuse(why):
            b["refused"] += 1
            rep["refused"].append({"image": row.get("image_path"), "product": low or None, "reason": why})
        if low and not isinstance(tgt, tuple):
            refuse(tgt or f"unknown POC2 product {low!r}")
            continue
        ip, lp = root / row["image_path"], root / row["label_path"]
        if not ip.exists() or not lp.exists():
            refuse(f"missing {'image' if not ip.exists() else 'label'} file")
            continue
        split = row["v2_split"]
        if not row["image_path"].startswith(f"images/{split}/") or (split_m.get(row["name"]) or {}).get("split") != split:
            refuse("the split differs between the folder, v2_manifest.csv and split_manifest.json")
            continue
        try:
            w, h = _image_size(ip)
            boxes, src_cls = [], []
            for ln, line in enumerate(lp.read_text(encoding="utf-8").splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    raise EngineError(f"label line {ln}: expected 5 values")
                c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                if not 0 <= c < len(names):
                    raise EngineError(f"label line {ln}: class id {c} is not in data.yaml")
                if not (0 <= cx - bw / 2 + 1e-6 and cx + bw / 2 <= 1 + 1e-6 and 0 <= cy - bh / 2 + 1e-6
                        and cy + bh / 2 <= 1 + 1e-6 and bw > 0 and bh > 0):
                    raise EngineError(f"label line {ln}: box outside the image")
                e = names[c]
                if not low:
                    raise EngineError(f"background image has a {e} box")
                rc = tgt[2].get(e)
                if rc is None:
                    raise EngineError(f"POC2 class {e} has no mapping in {tgt[0]['name']}")
                src_cls.append(e)
                boxes.append({"class_name": rc, "x1": round((cx - bw / 2) * w, 3), "y1": round((cy - bh / 2) * h, 3),
                              "x2": round((cx + bw / 2) * w, 3), "y2": round((cy + bh / 2) * h, 3)})
        except Exception as e:
            refuse(str(e))
            continue
        sha = _sha1(ip)
        if not low and sha in known and known[sha] != "(dry run)":
            bg_ids.append(known[sha])
        if sha in known:
            b["already_present"] += 1
            m = ds.get_meta(known[sha]) if known[sha] in ds._meta else None
            if m is not None and low and (m.get("product_id"), m.get("variant_id")) != (tgt[0]["id"], tgt[1]):
                b["conflicts"].append(f"{row['image_path']}: already in the dataset as {m['original_name']} tagged "
                                      f"{m.get('product_id') or 'no product'} - left unchanged")
            continue
        b["imported"] += 1
        b["annotated" if boxes else "negative"] += 1
        b["boxes"] += len(boxes)
        b["classes"].update(x["class_name"] for x in boxes)
        b["splits"][split] += 1
        if dry_run:
            known[sha] = "(dry run)"
            continue
        tags = {"product_id": tgt[0]["id"], "variant_id": tgt[1],
                "packet_type_ids": sorted({pt_by_class[x["class_name"]] for x in boxes if x["class_name"] in pt_by_class})} \
            if low else {}
        prov = {"source": "POC2 yolo_dataset_v2", "source_image": row["image_path"], "source_label": row["label_path"],
                "source_sha1": sha, "source_file": row.get("source_file") or None,
                "source_type": row.get("source_type") or None, "source_video": row.get("source_video") or None,
                "source_frame": row.get("source_frame") or None, "poc2_product": low or None,
                "poc2_classes": src_cls, "split_source": SPLIT_SOURCE, "import_reason": str(reason).strip()}
        image_id, _ = ds._add_file(ip, tags, split, "poc2_import", known, original_name=f"{row['name']}{ip.suffix.lower()}",
                                   group=row.get("group") or None, extra={"provenance": prov})
        ds._write_annotation(image_id, boxes, ANNOTATED if boxes else NEGATIVE, source="poc2_import")
        if not low:
            bg_ids.append(image_id)
    # POC2's background images (manifest product empty) are negatives it trained EVERY product with: they belong to
    # no single product, so they are SHARED explicitly (reasoned, recorded) with each imported POC2 variant -
    # never merged into one product's ownership and never inferred from names.
    rep["background_shared_with"] = []
    for low_, tgt_ in targets.items():
        if not isinstance(tgt_, tuple) or not bg_ids:
            continue
        scope_ = (tgt_[0]["id"], tgt_[1])
        todo = [i for i in dict.fromkeys(bg_ids) if scope_ not in ds.shares_of(ds.get_meta(i))]
        if todo and not dry_run:
            ds.share_images(todo, *scope_, "POC2 background negative (yolo_dataset_v2 manifest: no product) - "
                                          "POC2 trained every product with it; " + str(reason).strip())
        rep["background_shared_with"].append({"variant": tgt_[0]["id"], "newly_shared": len(todo),
                                              "background_images": len(set(bg_ids))})
    for v in rep["products"].values():
        v["classes"], v["splits"] = dict(v["classes"]), dict(v["splits"])
    if not dry_run:
        platform.ws.audit("dataset.import_poc2", "main", reason=reason, source=str(root),
                          imported={k: v["imported"] for k, v in rep["products"].items()},
                          already_present={k: v["already_present"] for k, v in rep["products"].items()},
                          refused=len(rep["refused"]))
    return rep


def map_verdict(v, back):
    """A verdict computed in an engine's class space, returned in the recipe's class names (back: engine -> recipe)."""
    out = dict(v)
    for k in ("missing", "duplicates", "unexpected", "uncertain", "unverifiable", "expected", "detected", "counts",
              "packet_states"):
        if isinstance(v.get(k), dict):
            out[k] = {back.get(c, c): n for c, n in v[k].items()}
    if isinstance(v.get("placements"), list):
        out["placements"] = [{**p, "class": back.get(p.get("class"), p.get("class")), "engine_class": p.get("class")}
                             for p in v["placements"]]
    return out
