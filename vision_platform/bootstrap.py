"""Import the POC2 baseline into an empty workspace - an explicit, user-started action (GUI or CLI).

What it imports (nothing is invented):
  * the 12 frozen detector classes as packet types (packet_vision/products.py);
  * the 3 POC2 products as products with one variant "Standard" and recipe revision r1 (each packet x1), SUBMITTED
    for verification - they become ACTIVE only after a passing recipe evaluation with an approved, deployed model;
  * the POC2 YOLOv8n V2 detector (models/yolo_v2/best.pt) as a CANDIDATE with its recorded training metrics and the
    SHA-1 list of its training images (so evaluations exclude them). It is NOT approved or deployed;
  * the POC2 P2/P3 specialist (MobileNetV3-Large ONNX, models/p2_p3_specialist_v2) UNCHANGED as the BASELINE
    specialist - it is what POC2 runs in production, so it becomes the initial specialist in use (recoverable copy);
  * optionally the POC2 annotated dataset (yolo_dataset_v2) with its existing labels, tagged with product variants
    from its manifest, and the POC2 production videos as evaluation cycles. Their TRUE packet list is the complete
    recipe: POC2 recorded them as normal complete packing cycles (docs/LIVE_VALIDATION_REPORT.md). 0-byte files
    (10kw_test02.mp4) are refused.

CLI:  python -m vision_platform.bootstrap [--dataset] [--limit N]
"""
import argparse
import hashlib
import json
from pathlib import Path

from .engine import frozen_classes, poc2_products

POC2_MODEL = "models/yolo_v2/best.pt"
POC2_DATASET = "Packet _ Dataset/yolo_dataset_v2"
POC2_SPECIALIST = "models/p2_p3_specialist_v2/model.onnx"
def poc2_video_dirs(platform):
    """{product code: '<code>/<code>_Videos'} - POC2's recording folder layout, derived from POC2's own product table
    (no product written here); only folders that exist."""
    products, _ = poc2_products(platform.cfg)
    root = platform.cfg.engine_root / "Packet _ Dataset"
    out = {}
    for key in products:
        code = key.lower()
        if (root / code / f"{code}_Videos").is_dir():
            out[code] = f"{code}/{code}_Videos"
    return out


def _pt_name(class_name, products=None, labels=None):
    """Packet type code + display name of a POC2 class: the products that use it, read from POC2's table."""
    code = class_name.split("_")[0]
    users = [(labels or {}).get(k, k) for k, pk in (products or {}).items() if class_name in pk.values()]
    return code, f"Packet {code} ({' / '.join(users) if users else class_name})"


def poc2_dataset_dir(platform):
    d = platform.cfg.engine_root / POC2_DATASET
    return d if (d / "data.yaml").exists() else None


def import_catalog(platform):
    cat = platform.catalog
    table, tlabels = poc2_products(platform.cfg)
    existing = {p["class_name"]: p for p in cat.list_packet_types()}
    for c in frozen_classes(platform.cfg):
        if c not in existing:
            code, name = _pt_name(c, table, tlabels)
            existing[c] = cat.add_packet_type(code, name, c,
                                              description="imported from POC2 (frozen 12-class detector)",
                                              unowned_reason="a class of the POC2 12-class detector (several products) - offered "
                                                             "to a product only after an explicit owner / share decision")
    # POC2 packet types belong to the concrete product instance that owns them; shared classes are the same packet type
    # and are then explicitly shared to the other products that use them.
    products, labels = poc2_products(platform.cfg)
    for key, packets in products.items():
        pid_code = key.lower()
        p = next((x for x in cat.list_products() if x["code"] == pid_code), None)
        if p is None:
            p = cat.add_product(f"Inverter {labels.get(key, key)}", code=pid_code,
                                description=f"POC2 product {key} (packet_vision/products.py)")
        live = {pt["class_name"]: pt for pt in cat.list_packet_types()}
        existing.update(live)
        for slot, class_name in packets.items():
            pt = live.get(class_name) or existing.get(class_name)
            if pt is None:
                code, name = _pt_name(class_name, table, tlabels)
                pt = cat.add_packet_type(code, name, class_name,
                                         description="imported from POC2 (packet used by a product recipe)",
                                         product_id=p["id"],
                                         unowned_reason=None)
            fresh = cat.get_packet_type(pt["id"])
            if not fresh.get("product_id"):
                pt = cat.assign_owner(fresh["id"], p["id"], "POC2 bootstrap: packet type belongs to this product")
            elif fresh["product_id"] != p["id"] and p["id"] not in (fresh.get("shared_with") or []):
                pt = cat.share_packet_type(fresh["id"], p["id"], "POC2 bootstrap: same packet is used by this product")
            else:
                pt = fresh
            live[class_name] = pt
            existing[class_name] = pt
    pt_by_class = {p["class_name"]: p for p in cat.list_packet_types()}
    # POC2 knowledge, written as catalog DATA (not platform code): the classes POC2's P2/P3 specialist exists for are
    # its largest identity-error source -> requirement profile "high"
    from .pipeline_adapter import engine_modules
    for c in engine_modules(platform.cfg).spec.YOLO_FAMILY:
        pt = pt_by_class.get(c)
        if pt and not pt.get("risk") and "high" in platform.requirements.profile_names():
            cat.set_packet_type_risk(pt["id"], "high", "POC2: P2/P3 identity confusion is the largest error source "
                                     "(packet_vision.p2p3_specialist)", platform.requirements.profile_names())
    variant_of = {}
    for key, packets in products.items():
        pid_code = key.lower()
        p = next((x for x in cat.list_products() if x["code"] == pid_code), None)
        if p is None:
            p = cat.add_product(f"Inverter {labels.get(key, key)}", code=pid_code,
                                description=f"POC2 product {key} (packet_vision/products.py)")
        v = p["variants"][0]
        variant_of[pid_code] = (p["id"], v["id"])
        if not cat.list_revisions(p["id"], v["id"]):
            rows = [{"slot": slot, "packet_type_id": pt_by_class[c]["id"], "expected_qty": 1}
                    for slot, c in packets.items()]
            r = cat.create_revision(p["id"], v["id"], rows, change_type="new_product",
                                    note="imported from POC2; verify with an approved model before production")
            cat.submit(p["id"], v["id"], r["revision"])
    return variant_of


def poc2_training_sha1(platform):
    """SHA-1 of the images the POC2 production detector was trained on (yolo_dataset_v2 train split)."""
    ds = poc2_dataset_dir(platform)
    if ds is None:
        return None
    return [hashlib.sha1(f.read_bytes(), usedforsecurity=False).hexdigest() for f in sorted((ds / "images" / "train").iterdir())]


def poc2_model_md5(platform):
    src = platform.cfg.engine_root / POC2_MODEL
    return hashlib.md5(src.read_bytes(), usedforsecurity=False).hexdigest() if src.exists() else None


def link_poc2_training_images(platform):
    """Registered copies of the POC2 detector (e.g. imported through the UI as 'best.pt') whose training images are
    unknown get POC2's training list attached - otherwise their evaluation counts POC2's own training images as
    held-out evidence. Returns the model ids that were corrected."""
    md5 = poc2_model_md5(platform)
    if md5 is None:
        return []
    fixed, sha = [], None
    for m in platform.models.list_models():
        if m["md5"] == md5 and not platform.models.training_image_sha1(m["id"]):
            sha = sha if sha is not None else poc2_training_sha1(platform)
            if sha:
                platform.models.set_training_images(m["id"], sha, "identified as the POC2 production detector "
                                                    "(same md5) - its yolo_dataset_v2 training images")
                fixed.append(m["id"])
    return fixed


def import_model(platform):
    src = platform.cfg.engine_root / POC2_MODEL
    if not src.exists():
        raise FileNotFoundError(f"POC2 model not found: {src}")
    md5 = hashlib.md5(src.read_bytes(), usedforsecurity=False).hexdigest()
    for m in platform.models.list_models():
        if m["md5"] == md5:
            return m                                             # already imported
    summ_p = src.parent / "training_summary.json"
    summ = json.loads(summ_p.read_text(encoding="utf-8")) if summ_p.exists() else {}
    sha = []
    ds = poc2_dataset_dir(platform)
    if ds is not None:
        for f in sorted((ds / "images" / "train").iterdir()):
            sha.append(hashlib.sha1(f.read_bytes(), usedforsecurity=False).hexdigest())
    metrics = {"source": "POC2 models/yolo_v2/training_summary.json", **{k: summ.get(k) for k in (
        "train_images", "val_images", "epochs_trained", "best_epoch", "best_pt_revalidated")}}
    return platform.models.register(
        src, "YOLOv8n V2 (POC2)",
        origin={"type": "imported", "source_path": str(src), "note": "POC2 detector, trained on yolo_dataset_v2 train "
                "split (Kaggle T4). Imported as CANDIDATE: evaluate and approve before deployment."},
        training_metrics=metrics, training_image_sha1=sha)


def import_specialist(platform):
    from .pipeline_adapter import SpecialistHandle
    src = platform.cfg.engine_root / POC2_SPECIALIST
    if not src.exists():
        return None

    def validate(path):
        h = SpecialistHandle(platform.cfg, path)
        return h.available, h.status
    x = platform.specialists.register(src, "P2/P3 specialist V2 (POC2 MobileNetV3-Large ONNX)",
                                      {"type": "poc2_baseline", "source_path": str(src),
                                       "note": "registered unchanged; POC2 production component"},
                                      status="baseline", validate=validate)
    platform.specialists.adopt_baseline(x["id"], "POC2 production P2/P3 specialist (packet_vision/config.yaml)")
    return x


def poc2_specialist_baseline(platform):
    """Recorded POC2 facts about its P2/P3 specialist (shown in the specialist report next to new results)."""
    from .storage import read_json
    root = platform.cfg.engine_root
    m = read_json(root / "models" / "p2_p3_specialist_v2" / "metrics.json", {}) or {}
    crop = (m.get("crop_level") or {}).get("VALIDATION (V2 val stills)", {}).get("all", {})
    return {"source": "try-packet/models/p2_p3_specialist_v2/metrics.json + docs/LIVE_VALIDATION_REPORT.md",
            "specialist_crop_val": {k: crop.get(k) for k in ("n", "acc", "P2->P3", "P3->P2")},
            "live_validation": {"unseen P2 frames": "10/12", "unseen P3 frames": "34/34",
                                "3.6kw_03 (unseen)": "PASS", "5.4kw_test03 (unseen)": "FAIL: MISSING P1, DUPLICATE P2"}}


def ensure_poc2_specialist(platform):
    """A workspace created without the bootstrap has NO specialist registered, so every evaluation silently ran
    YOLO-only ("Specialist: none"). Register the unchanged POC2 production specialist as the baseline (no approval
    claim; same as the bootstrap) when no specialist exists yet. Returns the record, or None if nothing was done."""
    if platform.specialists.list():
        return None
    return import_specialist(platform)


def import_videos(platform, variant_of):
    """POC2 production videos -> evaluation cycles. Returns (imported, refused messages)."""
    from .engine import poc2_products
    prods, _ = poc2_products(platform.cfg)
    by_code = {k.lower(): v for k, v in prods.items()}
    root = platform.cfg.engine_root / "Packet _ Dataset"
    out, refused = [], []
    for code, folder in poc2_video_dirs(platform).items():
        d = root / folder
        if not d.is_dir() or code not in variant_of:
            continue
        for f in sorted(d.glob("*.mp4")):
            try:
                out.append(platform.datasets.import_video(
                    f, *variant_of[code], {c: 1 for c in by_code[code].values()}, group=f"{folder}/{f.name}",
                    source="poc2", notes="POC2 production recording of a normal complete packing cycle"))
            except Exception as e:
                refused.append(f"{f.name}: {e}")
    return out, refused


def import_dataset(platform, variant_of, limit=None, progress=None):
    ds = poc2_dataset_dir(platform)
    if ds is None:
        raise FileNotFoundError("POC2 dataset (yolo_dataset_v2) not found next to the engine")
    return platform.datasets.import_yolo_dataset(ds, product_by_manifest=variant_of, limit=limit, progress=progress)


def bootstrap(platform, with_dataset=False, limit=None, progress=None):
    variant_of = import_catalog(platform)
    model = import_model(platform)
    spec = import_specialist(platform)
    out = {"products": len(variant_of), "packet_types": len(platform.catalog.list_packet_types()), "model": model["id"],
           "specialist": spec["id"] if spec else None}
    if with_dataset:
        res = import_dataset(platform, variant_of, limit, progress)
        out["dataset"] = {k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}
        vids, refused = import_videos(platform, variant_of)
        out["videos"] = len(vids)
        out["videos_refused"] = refused
    platform.ws.audit("bootstrap.poc2", "workspace", **{k: v for k, v in out.items() if k not in ("dataset",)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="store_true", help="also import the POC2 annotated dataset")
    ap.add_argument("--limit", type=int, default=None, help="import at most N dataset images")
    a = ap.parse_args()
    from .core import Platform
    p = Platform()
    print(json.dumps(bootstrap(p, a.dataset, a.limit, progress=lambda i, n: print(f"\r{i}/{n}", end="")), indent=1))


if __name__ == "__main__":
    main()
