"""Kaggle GPU training package of one product variant: YOLO detection dataset + crop-classification dataset from ONE
immutable dataset version, manifests, audit, contact sheets, training scripts / notebook and import instructions.
Nothing is trained here.

    python tools/build_kaggle_package.py <pid> <vid> <out_dir> --check          # gate only (what is missing)
    python tools/build_kaggle_package.py <pid> <vid> <out_dir> --create-version  # split (provenance rules) + freeze
    python tools/build_kaggle_package.py <pid> <vid> <out_dir> --version N        # package an existing version
        [--pad 0.15]  [--note "..."]

Gate (refused otherwise): no unannotated active image of the product, valid labels, and no image of an archive
manifest (reports/archive_<pid>_*.json) in the package - old archived labels can never leak in.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TEMPLATES = Path(__file__).resolve().parent / "kaggle_templates"


def archived_records(p, pid):
    ids, sha = set(), set()
    for f in sorted((p.ws.root / "reports").glob(f"archive_{pid}_*.json")) if (p.ws.root / "reports").exists() else []:
        d = json.loads(f.read_text(encoding="utf-8"))
        ids |= {x["image_id"] for x in d.get("images") or []}
        sha |= {x["sha1"] for x in d.get("images") or []}
    return ids, sha


def gate(p, pid, vid):
    ds = p.datasets
    imgs = ds.scope_images((pid, vid), owned_only=True)
    problems = []
    unann = [m for m in imgs if ds.status_of(m["id"]) == "unannotated"]
    if unann:
        problems.append(f"{len(unann)} active image(s) are not annotated yet (annotate them or archive them first)")
    classes = list(ds.variant_classes(pid, vid))
    bad = []
    for m in imgs:
        a = ds.get_annotation(m["id"]) or {}
        for b in a.get("boxes") or []:
            if b.get("class_name") not in classes or not (b["x2"] > b["x1"] and b["y2"] > b["y1"]):
                bad.append(m["id"])
    if bad:
        problems.append(f"{len(set(bad))} image(s) with invalid boxes / classes: {sorted(set(bad))[:10]}")
    arch_ids, arch_sha = archived_records(p, pid)
    leak = [m["id"] for m in imgs if m["id"] in arch_ids or m["sha1"] in arch_sha]
    if leak:
        problems.append(f"{len(leak)} archived image(s) are active again: {leak[:10]}")
    return {"ok": not problems, "problems": problems, "unannotated": [m["id"] for m in unann],
            "active_images": len(imgs), "archived_excluded": len(arch_ids), "classes": classes}


def create_version(p, pid, vid, note):
    ds = p.datasets
    s = p.augment.settings(pid, vid)
    dg = ds.split_diagnosis((pid, vid), s["ratios"])
    if dg["qualification_possible"]:
        plan = ds.plan_split(s["ratios"], seed=s["seed"], scope=(pid, vid))
    else:
        plan = ds.plan_experimental_split((pid, vid), seed=s["seed"], ratios=s["ratios"])
    ds.apply_split(plan["id"], confirm_overwrite=True)
    v = ds.create_version(list(ds.variant_classes(pid, vid)), note or "Kaggle package", scope=(pid, vid))
    return v, dg, plan


def yolo_line(b, W, H, classes):
    cx, cy = (b["x1"] + b["x2"]) / 2 / W, (b["y1"] + b["y2"]) / 2 / H
    w, h = (b["x2"] - b["x1"]) / W, (b["y2"] - b["y1"]) / H
    vals = [min(1.0, max(0.0, x)) for x in (cx, cy, w, h)]
    return f"{classes.index(b['class_name'])} " + " ".join(f"{x:.6f}" for x in vals)


def main(argv=None, p=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pid"), ap.add_argument("vid"), ap.add_argument("out")
    ap.add_argument("--check", action="store_true"), ap.add_argument("--create-version", action="store_true")
    ap.add_argument("--version", type=int), ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--note", default="")
    ap.add_argument("--augment", type=int, default=0, help="generated TRAIN variants (0 = none); total train images "
                    "= train originals + this")
    ap.add_argument("--preset", default="station")
    ap.add_argument("--class-weights", default="", help="e.g. P3_kw=1.75 (presentations relative to other classes)")
    ap.add_argument("--group-weights", default="", help="e.g. video:=4 - originals whose dataset group starts with "
                                                         "the prefix get that many times more variants")
    ap.add_argument("--max-per-image", type=int, default=12)
    ap.add_argument("--crop-share", type=float, default=0.2)
    ap.add_argument("--near-dup-policy", choices=("drop-train", "drop-heldout"), default="drop-train")
    ap.add_argument("--docs", nargs="*", default=[], help="annotation guide / review / audit files copied to docs/")
    a = ap.parse_args(argv)
    import os
    os.chdir(ROOT)
    from vision_platform.adapters.onnx_classifier import crop_box
    if p is None:
        from vision_platform.core import Platform
        p = Platform()
    ds = p.datasets
    g = gate(p, a.pid, a.vid)
    print(json.dumps({k: g[k] for k in ("ok", "problems", "active_images", "archived_excluded")}, indent=1))
    if a.check:
        return g
    if not g["ok"]:
        raise SystemExit("package refused: " + "; ".join(g["problems"]))
    dg = plan = None
    if a.create_version:
        v, dg, plan = create_version(p, a.pid, a.vid, a.note)
    elif a.version:
        v = ds.get_version(a.version)
    else:
        raise SystemExit("--create-version or --version N")
    classes = list(v["classes"])
    arch_ids, arch_sha = archived_records(p, a.pid)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{a.pid}_{a.vid}_v{v['version']}_kaggle_{stamp}"
    root = Path(a.out) / name
    if root.exists():
        shutil.rmtree(root)
    sm = v.get("split_manifest") or {}
    experimental = None
    if sm.get("experimental"):
        experimental = (f"split '{sm.get('experimental_validation')}' / test '{sm.get('experimental_test')}': capture "
                        "sessions are inferred or shared - validation / test are NOT independent")
    img_rows, crop_rows, train_sha, counts = [], [], [], {}
    # near-identical images on both sides of the train / held-out boundary (e.g. neighbouring frames of a same-session
    # hold-out) would score memory, not generalisation. Default: the TRAIN side is left out (with every augmented
    # variant made from it) - held-out images are the scarce ones; --near-dup-policy drop-heldout leaves out the
    # validation / test side instead
    metas = [ds.get_meta(it["id"]) for it in v["images"]]
    split_of = {it["id"]: it["split"] for it in v["images"]}
    near_excl = {}
    for i, j in ds._near_dup_pairs(metas):
        a_, b_ = metas[i]["id"], metas[j]["id"]
        if (split_of[a_] == "train") == (split_of[b_] == "train"):
            continue
        tr_, ho = (a_, b_) if split_of[a_] == "train" else (b_, a_)
        drop, other = (tr_, ho) if a.near_dup_policy == "drop-train" else (ho, tr_)
        near_excl.setdefault(drop, (other, None))
    for it in v["images"]:
        m = ds.get_meta(it["id"])
        if it["id"] in arch_ids or m["sha1"] in arch_sha:
            raise SystemExit(f"archived image {it['id']} is in version {v['version']} - refused")
        if it["id"] in near_excl:
            continue
        ann = ds.version_annotation(it) or {}
        sp = it["split"]
        src = ds.root / "images" / m["file"]
        img = cv2.imread(str(src))
        H, W = img.shape[:2]
        (root / "detection" / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "detection" / "labels" / sp).mkdir(parents=True, exist_ok=True)
        ext = Path(m["file"]).suffix.lower()
        shutil.copy2(src, root / "detection" / "images" / sp / f"{it['id']}{ext}")
        lines = [yolo_line(b, W, H, classes) for b in ann.get("boxes") or []]
        (root / "detection" / "labels" / sp / f"{it['id']}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                                           encoding="utf-8")
        if sp == "train":
            train_sha.append(m["sha1"])
        sess = ds.session_of(m)
        img_rows.append({"image_id": it["id"], "file": f"detection/images/{sp}/{it['id']}{ext}",
                         "original_name": m.get("original_name"), "sha1": m["sha1"], "split": sp,
                         "classes": ";".join(b["class_name"] for b in ann.get("boxes") or []),
                         "boxes": len(ann.get("boxes") or []), "capture_unit": sess,
                         "provenance": "recorded session" if ds._has_recorded_session(m) else
                         "video (known)" if ds._known_provenance(m) else "inferred (capture time / name)",
                         "annotation_revision": it.get("annotation_revision"), "imported_at": m.get("imported_at")})
        for k, b in enumerate(ann.get("boxes") or []):
            counts.setdefault(sp, {}).setdefault(b["class_name"], {"objects": 0, "images": set()})
            counts[sp][b["class_name"]]["objects"] += 1
            counts[sp][b["class_name"]]["images"].add(it["id"])
            c = crop_box(img, [b["x1"], b["y1"], b["x2"], b["y2"]], a.pad)
            if c is None:
                continue
            cf = root / "classification" / sp / b["class_name"] / f"{it['id']}_{k}.jpg"
            cf.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cf), c, [cv2.IMWRITE_JPEG_QUALITY, 95])
            crop_rows.append({"crop_file": cf.relative_to(root).as_posix(), "image_id": it["id"], "sha1": m["sha1"],
                              "class_name": b["class_name"], "split": sp, "box_xyxy": json.dumps(
                                  [round(b[x], 1) for x in ("x1", "y1", "x2", "y2")]), "pad": a.pad,
                              "crop_size": f"{c.shape[1]}x{c.shape[0]}", "capture_unit": sess})
    aug = augment_into(p, a, v, root, classes, set(near_excl)) if a.augment else None
    # ---- data.yaml, manifests, counts
    (root / "detection" / "data.yaml").write_text(
        "# class order = the platform's dataset version order - do not change\n"
        f"path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: {len(classes)}\nnames:\n" +
        "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)), encoding="utf-8")
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    for fn, rows in (("images.csv", img_rows), ("crops.csv", crop_rows)):
        with open(root / "manifests" / fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for sp in ("train", "val", "test"):
        (root / "manifests" / f"{sp}.txt").write_text("\n".join(r["file"] for r in img_rows if r["split"] == sp) + "\n",
                                                      encoding="utf-8")
    (root / "manifests" / "training_images.json").write_text(json.dumps(sorted(train_sha)), encoding="utf-8")
    with open(root / "manifests" / "excluded_near_duplicates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "split", "near_identical_image", "near_identical_split", "policy"])
        for e, (t, _) in sorted(near_excl.items()):
            w.writerow([e, split_of[e], t, split_of[t], a.near_dup_policy])
    cnt = {sp: {c: {"objects": x["objects"], "images": len(x["images"]),
                     "crops": sum(1 for r in crop_rows if r["split"] == sp and r["class_name"] == c)}
                for c, x in sorted(cs.items())} for sp, cs in counts.items()}
    units = {}
    for r in img_rows:
        for c in r["classes"].split(";"):
            units.setdefault(c, {}).setdefault(r["split"], set()).add(r["capture_unit"])
    pkg = {"package_id": name, "product_id": a.pid, "variant_id": a.vid, "dataset_version": v["version"],
           "classes": classes, "crop_pad": a.pad, "created_at": stamp, "experimental": experimental,
           "split_manifest": {k: sm.get(k) for k in ("algorithm", "experimental", "experimental_validation",
                                                       "experimental_test", "ratios")},
           "archived_excluded": {"images": len(arch_ids), "check": "no archived image id / SHA-1 in this package"},
           "counts": cnt, "capture_units_per_class": {c: {sp: len(u) for sp, u in s.items()} for c, s in units.items()},
           "diagnosis": dg and {k: dg[k] for k in ("status", "test_evaluable", "qualification_possible")},
           "excluded_near_duplicates": len(near_excl), "augmentation": aug and aug["summary"],
           "background_images": {sp: sum(1 for r in img_rows if r["split"] == sp and not r["boxes"])
                                 for sp in ("train", "val", "test")}}
    (root / "platform_package.json").write_text(json.dumps(pkg, indent=1), encoding="utf-8")
    # ---- audit of the EXPORTED labels (what Kaggle will read)
    audit = {"label_files": 0, "objects": 0, "errors": []}
    for lf in (root / "detection" / "labels").rglob("*.txt"):
        audit["label_files"] += 1
        for ln in lf.read_text(encoding="utf-8").split("\n"):
            if not ln.strip():
                continue
            parts = ln.split()
            audit["objects"] += 1
            k, xs = int(parts[0]), [float(x) for x in parts[1:]]
            if not 0 <= k < len(classes) or len(xs) != 4 or not all(0 <= x <= 1 for x in xs) or xs[2] <= 0 or xs[3] <= 0:
                audit["errors"].append(f"{lf.relative_to(root)}: {ln}")
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / "label_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    sheets(root, classes, crop_rows)
    # ---- training material
    for f in TEMPLATES.iterdir():                      # the template FILES only (never caches / folders)
        if f.is_file() and f.suffix in (".py", ".ipynb", ".yaml", ".md", ".txt"):
            shutil.copy2(f, root / f.name)
    for f in a.docs:                                   # annotation guide, review, correction log, audit
        (root / "docs").mkdir(exist_ok=True)
        shutil.copy2(f, root / "docs" / Path(f).name)
    (root / "augmentation").mkdir(exist_ok=True)       # the generating code (reference; regenerated by the platform)
    shutil.copy2(ROOT / "vision_platform" / "services" / "augment.py", root / "augmentation" / "augment_reference.py")
    # the qualification criteria are frozen INTO the package before any model exists: their hash is recorded
    crit = (root / "qualification_criteria.yaml").read_bytes() if (root / "qualification_criteria.yaml").exists() else b""
    pkg["qualification_criteria_sha256"] = hashlib.sha256(crit).hexdigest() if crit else None
    (root / "platform_package.json").write_text(json.dumps(pkg, indent=1), encoding="utf-8")
    (root / "README.md").write_text(readme(pkg, audit), encoding="utf-8")
    zp = Path(a.out) / f"{name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                z.write(f, f"{name}/{f.relative_to(root).as_posix()}")
    digest = hashlib.sha256(zp.read_bytes()).hexdigest()
    print(json.dumps({"zip": str(zp), "sha256": digest, "version": v["version"], "counts": cnt,
                      "label_audit_errors": len(audit["errors"]), "experimental": experimental,
                      "excluded_near_duplicates": len(near_excl), "augmentation": aug and aug["summary"]}, indent=1))
    return {"zip": str(zp), "sha256": digest, "package": pkg, "audit": audit, "augmentation": aug}


def augment_into(p, a, v, root, classes, excluded=frozenset()):
    """Generate (or reuse - same inputs, same set) the platform augmentation set of the version's TRAIN originals and
    add its valid variants to detection/images/train. Variants inherit their source's train split; validation and
    test are never augmented. Every variant is listed with its source and operations; INVALID variants are left out."""
    weights = {k: float(x) for k, x in (kv.split("=") for kv in a.class_weights.split(",") if "=" in kv)}
    unknown = set(weights) - set(classes)
    if unknown:
        raise SystemExit(f"--class-weights: unknown class(es) {sorted(unknown)}")
    s = {"target_variants": int(a.augment), "multiplier": int(a.max_per_image), "preset": a.preset,
         "hflip": False, "full_frame": True, "packet_crops": a.crop_share > 0, "crop_share": float(a.crop_share),
         "crops_per_packet": 2, "rotation_angles": [], "class_weights": weights,
         "exclude_sources": sorted(excluded)}
    gw = {k: float(x) for k, x in (kv.rsplit("=", 1) for kv in a.group_weights.split(",") if "=" in kv)}
    if gw:
        s["group_weights"] = gw
    man = p.augment.generate(v["version"], a.pid, a.vid, settings=s)
    man = p.augment.ensure_ready(man["id"])
    val = man["validation"]["items"]
    sdir = p.augment.root / man["id"]
    rows, per_cls = [], {}
    for o in man["outputs"]:
        st = (val.get(o["file"]) or {}).get("status")
        if st == "invalid" or o["source_image_id"] in excluded:      # never a variant of a left-out original
            continue
        stem = Path(o["file"]).stem
        shutil.copy2(sdir / "images" / o["file"], root / "detection" / "images" / "train" / o["file"])
        shutil.copy2(sdir / "labels" / f"{stem}.txt", root / "detection" / "labels" / "train" / f"{stem}.txt")
        for b in o["boxes"]:
            per_cls[b["class_name"]] = per_cls.get(b["class_name"], 0) + 1
        rows.append({"variant_file": f"detection/images/train/{o['file']}", "kind": o["kind"], "sha1": o["sha1"],
                     "source_image_id": o["source_image_id"], "source_sha1": o["source_sha1"], "split": "train",
                     "classes": ";".join(b["class_name"] for b in o["boxes"]), "validation": st,
                     "ops": json.dumps(o["ops"], sort_keys=True), "seed": json.dumps(o["seed"])})
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    with open(root / "manifests" / "augmentation.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["variant_file"])
        w.writeheader()
        w.writerows(rows)
    orig = {}
    for it in v["images"]:
        if it["split"] == "train" and it["id"] not in excluded:
            for b in (p.datasets.version_annotation(it) or {}).get("boxes") or []:
                orig[b["class_name"]] = orig.get(b["class_name"], 0) + 1
    from collections import Counter
    ops = Counter(k for r in rows for k in ("glare", "shade", "colour_temp") if k in json.loads(r["ops"]))
    summary = {"set_id": man["id"], "settings": s, "generated": man["generated"],
               "invalid_excluded": man["validation"]["summary"]["invalid"],
               "warnings": man["validation"]["summary"]["warning"], "duplicates_dropped": man["duplicates_dropped"],
               "rejected_transformations": man["rejected"], "short": len(man["short"]), "added_to_train": len(rows),
               "variants_of_left_out_originals_dropped": sum(1 for o in man["outputs"]
                                                             if o["source_image_id"] in excluded),
               "train_presentations_per_class": {c: {"originals": orig.get(c, 0), "variants": per_cls.get(c, 0),
                                                      "total": orig.get(c, 0) + per_cls.get(c, 0)} for c in classes},
               "lighting_ops": dict(ops), "val_test_augmented": 0}
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "augmentation_report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (root / "augmentation").mkdir(exist_ok=True)
    (root / "augmentation" / "settings.json").write_text(json.dumps({"preset": a.preset, "transform": man["transform"],
                                                                     **s}, indent=1), encoding="utf-8")
    out = root / "reports" / "augmented_contact_sheets"
    out.mkdir(parents=True, exist_ok=True)
    for c in classes:
        tiles = []
        for r in [r for r in rows if c in r["classes"].split(";")][:40]:
            im = cv2.imread(str(root / r["variant_file"]))
            lab = root / "detection" / "labels" / "train" / f"{Path(r['variant_file']).stem}.txt"
            H, W = im.shape[:2]
            for ln in lab.read_text(encoding="utf-8").split("\n"):
                if ln.strip():
                    k, cx, cy, bw, bh = ln.split()
                    cx, cy, bw, bh = float(cx) * W, float(cy) * H, float(bw) * W, float(bh) * H
                    cv2.rectangle(im, (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2)),
                                  (0, 255, 0), max(2, W // 300))
            t = cv2.resize(im, (240, int(240 * H / W)) if W >= H else (int(240 * W / H), 240))
            tile = np.full((240, 240, 3), 40, np.uint8)
            tile[(240 - t.shape[0]) // 2:(240 - t.shape[0]) // 2 + t.shape[0],
                 (240 - t.shape[1]) // 2:(240 - t.shape[1]) // 2 + t.shape[1]] = t
            o = json.loads(r["ops"])
            txt = f"{c} {o.get('mode')} r{o.get('rotate_deg', 0)}" + (" glare" if "glare" in o else "") + \
                  (" shade" if "shade" in o else "")
            cv2.rectangle(tile, (0, 0), (240, 14), (0, 0, 0), -1)
            cv2.putText(tile, txt, (2, 11), 0, 0.36, (0, 255, 255), 1)
            tiles.append(tile)
        if tiles:
            while len(tiles) % 8:
                tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out / f"{c}_augmented.jpg"), np.vstack([np.hstack(tiles[i:i + 8])
                                                                    for i in range(0, len(tiles), 8)]))
    return {"summary": summary, "rows": rows}


def sheets(root, classes, crop_rows):
    out = root / "reports" / "contact_sheets"
    out.mkdir(parents=True, exist_ok=True)
    for c in classes:
        tiles = []
        for r in [r for r in crop_rows if r["class_name"] == c]:
            im = cv2.imread(str(root / r["crop_file"]))
            if im is None:
                continue
            t = cv2.resize(im, (160, 160))
            cv2.rectangle(t, (0, 0), (160, 14), (0, 0, 0), -1)
            cv2.putText(t, f"{c} {r['split']}", (2, 11), 0, 0.38, (0, 255, 255), 1)
            cv2.putText(t, r["image_id"][-10:], (2, 156), 0, 0.35, (255, 255, 0), 1)
            tiles.append(t)
        for k in range(0, len(tiles), 80):
            ch = tiles[k:k + 80]
            while len(ch) % 10:
                ch.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out / f"{c}_{k // 80 + 1}.jpg"), np.vstack([np.hstack(ch[i:i + 10])
                                                                        for i in range(0, len(ch), 10)]))


def readme(pkg, audit):
    rows = "\n".join(f"| {sp} | " + " | ".join(f"{c}: {x['images']} img / {x['objects']} obj / {x['crops']} crops"
                                               for c, x in cs.items()) + " |" for sp, cs in pkg["counts"].items())
    units = "\n".join(f"| {c} | " + ", ".join(f"{sp} {n}" for sp, n in s.items()) + " |"
                      for c, s in pkg["capture_units_per_class"].items())
    return f"""# {pkg['package_id']}

Product **{pkg['product_id']} / {pkg['variant_id']}**, dataset version **v{pkg['dataset_version']}** (immutable in
the platform). Classes (index = order): {', '.join(f'{i}={c}' for i, c in enumerate(pkg['classes']))}.

{('**EXPERIMENTAL:** ' + pkg['experimental']) if pkg['experimental'] else 'Independent capture sessions per split.'}
Do not report the test results of this package as independent evidence when it is marked EXPERIMENTAL.

## Contents
* `detection/` – YOLO dataset (`data.yaml`, images/labels for train / val / test). Test images are for the final
  evaluation only – never train or tune on them.
* `classification/<split>/<class>/` – packet crops (the WHOLE packet + {int(pkg['crop_pad'] * 100)} % margin per side,
  native resolution) of the same images and splits.
* `manifests/` – `images.csv` (split, capture unit, provenance, SHA-1, annotation revision), `crops.csv` (crop →
  source image + box), `train.txt` / `val.txt` / `test.txt`, `training_images.json` (SHA-1 of the train originals).
* `reports/` – `label_audit.json` ({audit['label_files']} label files, {audit['objects']} objects,
  {len(audit['errors'])} errors), contact sheets of every crop; with augmentation `augmentation_report.json` and
  `augmented_contact_sheets/`.
* `manifests/augmentation.csv` – every generated TRAIN variant → its source image, operations, seed, validation
  status (validation / test are never augmented); `manifests/excluded_near_duplicates.csv` – validation / test
  images left out because they are near-identical to a training image ({pkg.get('excluded_near_duplicates', 0)}).
* `augmentation/` – settings and the generating code (reference copy of the platform's augment service).
* `kaggle_train.ipynb` (run this), `train_detector.py`, `train_classifier.py`, `evaluate.py`,
  `recommended_config.yaml`, `requirements.txt`.
* `qualification_criteria.yaml` – fixed BEFORE training (SHA-256 recorded in `platform_package.json`).
* `INTEGRATION.md` (import + platform checks + live cycle), `GLARE_AND_HARDWARE.md`.

Background-only images: {pkg.get('background_images')} – {'none: false positives on unseen backgrounds cannot be measured or trained against; record empty-station / hands-only frames' if not any((pkg.get('background_images') or {}).values()) else 'see counts'}.

## Expected outputs (Kaggle `/kaggle/working/outputs/`)
`detector/best.pt`, `detector/metrics.json`, `detector/environment.json`, `detector/run/results.csv`;
`classifier/model.onnx`, `classifier/config.json` (incl. reject thresholds), `classifier/metrics.json`;
`evaluation/evaluation.json`, `evaluation/report.md`, `evaluation/confusion_*.csv` → `outputs.zip`.

## Counts
| split | per class |
|---|---|
{rows}

Capture units per class and split:

| class | units |
|---|---|
{units}

## Train on Kaggle (GPU)
1. Upload this ZIP as a Kaggle dataset; create a notebook with a GPU; add the dataset.
2. Run `kaggle_train.ipynb`: dataset check → detector sanity run → full detector → classifier → evaluation.
   Detector: **Ultralytics YOLO11s** (`yolo11s.pt`, COCO-pretrained; `ultralytics>=8.3,<8.4` from requirements.txt).
   `train_detector.py` / `evaluate.py` refuse any other model family (e.g. YOLO26 / YOLOv8).
3. Download `/kaggle/working/outputs.zip`.

## Import into the platform
* Detector: Models → Import → upload `best.pt` **together with** `training_images.json` and `platform_package.json`
  (held-out evaluation then excludes the training images; an EXPERIMENTAL package marks the model experimental).
* Classifier: upload `model.onnx` + `config.json` + `platform_package.json` to `POST /api/specialists/import` with
  `product_id={pkg['product_id']}`, `variant_id={pkg['variant_id']}` – it is registered as this product's identity
  classifier candidate; then calibrate on validation and compare in Products & Recipes → Identity verification.
* Neither is deployed by importing; qualification and approval stay in the platform.
"""


if __name__ == "__main__":
    main()
