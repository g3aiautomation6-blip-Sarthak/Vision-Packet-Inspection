"""Audit of one product variant's ORIGINAL annotated dataset before any training data is prepared. Read-only: no
image, annotation or split is changed - findings are for a person to review (a model prediction never changes a
label).

    python tools/audit_dataset.py <pid> <vid> <out_dir> [--pairs P1_kw:P2_kw,P2_kw:P3_kw,P3_kw:P4_kw]

CRITICAL (the package must not be built): image missing / unreadable / size differs from its record, class not of the
variant, zero-area box, box outside the image, identical image (SHA-1) annotated twice, images of the archive
manifests active again.
REVIEW (a person decides): box touching the image border (packet possibly cut off), box size / aspect ratio outlier
of its class (possibly a partial box), very small box, two boxes overlapping strongly (duplicate), near-identical
images (dHash) labelled with different classes.
Outputs in <out_dir>/audit_<pid>_<vid>_<time>/: audit.json (every finding + a frozen record: image id, SHA-1,
annotation revision, boxes), audit.md, contact sheets per class (full frame, filename, box, class), focused pair
sheets (packet + 35 % surroundings so a box missing a tip / pin / ring is visible) and a sheet of every flagged image.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

EDGE_PX = 2.0           # a box side this close to the image border may cut the packet off
MIN_SIDE_PX = 24.0
OUTLIER_Z = 3.5         # robust z-score (median / MAD) of box area or aspect within its class
DUP_IOU = 0.7


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def robust_z(values):
    v = np.asarray(values, np.float64)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / mad if mad > 0 else np.zeros_like(v)


def load_baseline(path):
    """{image id: record} of a tools/backup_annotations.py manifest (the boxes before re-boxing)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {r["image_id"]: r for r in d["records"]}


def rebox_compare(frozen, baseline, review):
    """Per image: re-boxed since the backup? Old vs new box (IoU, area ratio). Within a class, an area ratio far from
    the others (robust z) is flagged - a possible convention slip (e.g. the old bag box kept). Area similarity is NOT
    proof of a correct box: the sheets are for the person to check the class-defining parts."""
    rows = {}
    for r in frozen:
        b0 = baseline.get(r["image_id"])
        if not b0 or not r["boxes"]:
            continue
        r["rebox"] = {"changed": b0["revision"] != r["annotation_revision"] or b0["boxes"] != r["boxes"],
                      "old_boxes": b0["boxes"]}
        if not r["rebox"]["changed"]:
            review.append({"image_id": r["image_id"], "check": "not_reboxed", "class": r["boxes"][0]["class_name"],
                           "detail": "annotation unchanged since the backup"})
            continue
        if len(b0["boxes"]) == 1 and len(r["boxes"]) == 1:
            o, n = b0["boxes"][0], r["boxes"][0]
            ao = (o["x2"] - o["x1"]) * (o["y2"] - o["y1"])
            an = (n["x2"] - n["x1"]) * (n["y2"] - n["y1"])
            r["rebox"].update(iou_old_new=round(iou([o[k] for k in ("x1", "y1", "x2", "y2")],
                                                    [n[k] for k in ("x1", "y1", "x2", "y2")]), 3),
                              area_ratio=round(an / ao, 3) if ao > 0 else None)
            if o["class_name"] != n["class_name"]:
                review.append({"image_id": r["image_id"], "check": "class_changed", "class": n["class_name"],
                               "detail": f"{o['class_name']} -> {n['class_name']} while re-boxing"})
            if r["rebox"]["area_ratio"]:
                rows.setdefault(n["class_name"], []).append((r["image_id"], np.log(r["rebox"]["area_ratio"])))
        elif len(b0["boxes"]) != len(r["boxes"]):
            review.append({"image_id": r["image_id"], "check": "box_count_changed", "class": r["boxes"][0]["class_name"],
                           "detail": f"{len(b0['boxes'])} -> {len(r['boxes'])} boxes (one box per packet)"})
    for c, rs in rows.items():
        for (iid, _), z in zip(rs, robust_z([x for _, x in rs])):
            if abs(z) > OUTLIER_Z:
                review.append({"image_id": iid, "check": "rebox_inconsistent", "class": c,
                               "detail": f"new/old box area ratio far from the class's other re-boxed images "
                                         f"(z {z:+.1f}) - check the convention"})


def load_review_list(path, ds, pid, vid):
    """Human flags (CSV: original_name or image_id, reason) -> review items; never changes or removes an image."""
    import csv
    by_name = {m.get("original_name"): m["id"] for m in ds.scope_images((pid, vid), owned_only=True)}
    out = []
    for r in csv.DictReader(Path(path).open(encoding="utf-8-sig")):
        iid = (r.get("image_id") or "").strip() or by_name.get((r.get("original_name") or "").strip())
        reason = (r.get("reason") or "").strip()
        if not iid or not reason:
            continue
        kind = "p6_hardware_decision" if "hardware" in reason.lower() else \
            "identity_not_visible" if "not visible" in reason.lower() or "hidden" in reason.lower() else "human_flag"
        out.append({"image_id": iid, "check": kind, "class": (r.get("class") or "").strip(), "detail": reason})
    return out


def audit(p, pid, vid, baseline=None, human_flags=None):
    from build_kaggle_package import archived_records
    ds = p.datasets
    classes = list(ds.variant_classes(pid, vid))
    imgs = ds.scope_images((pid, vid), owned_only=True)
    critical, review, frozen, boxes_of = [], [], [], {}
    for m in imgs:
        a = ds.get_annotation(m["id"]) or {}
        status = ds.status_of(m["id"])
        f = ds.root / "images" / m["file"]
        rec = {"image_id": m["id"], "original_name": m.get("original_name"), "sha1": m["sha1"], "status": status,
               "annotation_revision": a.get("revision"), "boxes": a.get("boxes") or []}
        frozen.append(rec)
        if status == "unannotated":
            critical.append({"image_id": m["id"], "check": "missing_annotation", "detail": "not annotated"})
        if not f.exists():
            critical.append({"image_id": m["id"], "check": "missing_file", "detail": str(f)})
            continue
        data = f.read_bytes()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            critical.append({"image_id": m["id"], "check": "unreadable", "detail": m["file"]})
            continue
        if hashlib.sha1(data).hexdigest() != m["sha1"]:
            critical.append({"image_id": m["id"], "check": "file_changed", "detail": "SHA-1 differs from the record"})
        H, W = img.shape[:2]
        if m.get("width") and (W, H) != (m["width"], m["height"]):
            critical.append({"image_id": m["id"], "check": "size_mismatch",
                             "detail": f"{W}x{H} vs recorded {m['width']}x{m['height']}"})
        bs = rec["boxes"]
        boxes_of[m["id"]] = (W, H, bs)
        for k, b in enumerate(bs):
            xy = [float(b[x]) for x in ("x1", "y1", "x2", "y2")]
            if b.get("class_name") not in classes:
                critical.append({"image_id": m["id"], "check": "invalid_class", "detail": f"box {k}: {b.get('class_name')}"})
            if not (xy[2] > xy[0] and xy[3] > xy[1]):
                critical.append({"image_id": m["id"], "check": "zero_area", "detail": f"box {k}: {xy}"})
                continue
            if xy[0] < -1 or xy[1] < -1 or xy[2] > W + 1 or xy[3] > H + 1:
                critical.append({"image_id": m["id"], "check": "outside_image", "detail": f"box {k}: {xy} in {W}x{H}"})
            edges = [s for s, ok in (("left", xy[0] <= EDGE_PX), ("top", xy[1] <= EDGE_PX),
                                     ("right", xy[2] >= W - EDGE_PX), ("bottom", xy[3] >= H - EDGE_PX)) if ok]
            if edges:
                review.append({"image_id": m["id"], "check": "touches_border", "class": b["class_name"],
                               "detail": f"box {k} touches the {'/'.join(edges)} border - packet may be cut off"})
            if min(xy[2] - xy[0], xy[3] - xy[1]) < MIN_SIDE_PX:
                review.append({"image_id": m["id"], "check": "small_box", "class": b["class_name"],
                               "detail": f"box {k}: {xy[2] - xy[0]:.0f}x{xy[3] - xy[1]:.0f} px"})
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                o = iou([bs[i][x] for x in ("x1", "y1", "x2", "y2")], [bs[j][x] for x in ("x1", "y1", "x2", "y2")])
                if o >= DUP_IOU:
                    review.append({"image_id": m["id"], "check": "duplicate_box",
                                   "detail": f"boxes {i} ({bs[i]['class_name']}) and {j} ({bs[j]['class_name']}) IoU {o:.2f}"})
    # identical files annotated more than once
    by_sha = {}
    for r in frozen:
        by_sha.setdefault(r["sha1"], []).append(r)
    for sha, rs in by_sha.items():
        if len(rs) > 1:
            labels = {tuple(sorted(b["class_name"] for b in r["boxes"])) for r in rs}
            critical.append({"image_id": rs[0]["image_id"], "check": "identical_image_twice",
                             "detail": f"{[r['image_id'] for r in rs]} labels {sorted(labels)}"})
    # box size / aspect outliers per class (a partial box is usually much smaller or differently shaped)
    per = {}
    for iid, (W, H, bs) in boxes_of.items():
        for k, b in enumerate(bs):
            w, h = b["x2"] - b["x1"], b["y2"] - b["y1"]
            if w > 0 and h > 0:
                per.setdefault(b["class_name"], []).append((iid, k, np.log(w * h), np.log(max(w, h) / min(w, h))))
    stats = {}
    for c, rows in per.items():
        za, zr = robust_z([r[2] for r in rows]), robust_z([r[3] for r in rows])
        stats[c] = {"boxes": len(rows), "median_area_px": round(float(np.exp(np.median([r[2] for r in rows])))),
                    "median_long_short_ratio": round(float(np.exp(np.median([r[3] for r in rows]))), 2)}
        for (iid, k, la, lr), a_, r_ in zip(rows, za, zr):
            if abs(a_) > OUTLIER_Z or abs(r_) > OUTLIER_Z:
                review.append({"image_id": iid, "check": "box_shape_outlier", "class": c,
                               "detail": f"box {k}: area z {a_:+.1f}, aspect z {r_:+.1f} (class median "
                                         f"{stats[c]['median_area_px']} px², ratio {stats[c]['median_long_short_ratio']})"})
    # near-identical images with different labels (the same view cannot be two packets)
    pairs = ds._near_dup_pairs(imgs)
    for i, j in pairs:
        ci = sorted(b["class_name"] for b in frozen[i]["boxes"])
        cj = sorted(b["class_name"] for b in frozen[j]["boxes"])
        if ci != cj:
            review.append({"image_id": frozen[i]["image_id"], "check": "near_duplicate_label_conflict",
                           "detail": f"near-identical to {frozen[j]['image_id']} but labelled {ci} vs {cj}"})
    arch_ids, arch_sha = archived_records(p, pid)
    for r in frozen:
        if r["image_id"] in arch_ids or r["sha1"] in arch_sha:
            critical.append({"image_id": r["image_id"], "check": "archived_active", "detail": "archived image active"})
    if baseline:
        rebox_compare(frozen, baseline, review)
    for f in human_flags or []:
        review.append(f)
    counts = {c: {"images": sum(1 for r in frozen if c in {b["class_name"] for b in r["boxes"]}),
                  "boxes": sum(1 for r in frozen for b in r["boxes"] if b["class_name"] == c)} for c in classes}
    return {"product": f"{pid}/{vid}", "classes": classes, "class_ids": {c: i for i, c in enumerate(classes)},
            "images": len(frozen), "counts": counts, "box_stats": stats, "near_duplicate_pairs": len(pairs),
            "archived_excluded": len(arch_ids), "critical": critical, "review": review, "frozen": frozen,
            "rebox_progress": {c: {"reboxed": sum(1 for r in frozen if r.get("rebox", {}).get("changed") and
                                                  r["boxes"] and r["boxes"][0]["class_name"] == c),
                                   "unchanged": sum(1 for r in frozen if "rebox" in r and not r["rebox"]["changed"]
                                                    and r["boxes"] and r["boxes"][0]["class_name"] == c)}
                               for c in classes} if baseline else None}


def _label(t, text, y, colour):
    cv2.rectangle(t, (0, y - 11), (t.shape[1], y + 3), (0, 0, 0), -1)
    cv2.putText(t, text[:44], (2, y), 0, 0.36, colour, 1, cv2.LINE_AA)


def _grid(tiles, cols, path):
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def full_tile(img, rec, w=300):
    s = w / img.shape[1]
    t = cv2.resize(img, (w, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    for b in rec["boxes"]:
        cv2.rectangle(t, (int(b["x1"] * s), int(b["y1"] * s)), (int(b["x2"] * s), int(b["y2"] * s)), (0, 255, 0), 2)
    _label(t, f"{','.join(b['class_name'] for b in rec['boxes'])}", 12, (0, 255, 255))
    _label(t, rec["original_name"] or rec["image_id"], t.shape[0] - 4, (255, 255, 0))
    return t


def context_tile(img, rec, k=0, size=220, pad=0.35):
    """The packet with 35 % surroundings and its box drawn: a tip / pin / ring outside the box is visible."""
    b = rec["boxes"][k]
    H, W = img.shape[:2]
    bw, bh = b["x2"] - b["x1"], b["y2"] - b["y1"]
    x0, y0 = int(max(0, b["x1"] - pad * bw)), int(max(0, b["y1"] - pad * bh))
    x1, y1 = int(min(W, b["x2"] + pad * bw)), int(min(H, b["y2"] + pad * bh))
    c = img[y0:y1, x0:x1].copy()
    cv2.rectangle(c, (int(b["x1"] - x0), int(b["y1"] - y0)), (int(b["x2"] - x0), int(b["y2"] - y0)), (0, 255, 0),
                  max(1, int(round(max(c.shape[:2]) / size))))
    s = size / max(c.shape[:2])
    c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
    t = np.full((size, size, 3), 40, np.uint8)
    oy, ox = (size - c.shape[0]) // 2, (size - c.shape[1]) // 2
    t[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
    _label(t, b["class_name"], 12, (0, 255, 255))
    _label(t, rec["original_name"] or rec["image_id"], size - 4, (255, 255, 0))
    return t


def sheets(p, res, out, pairs):
    ds = p.datasets
    recs = {r["image_id"]: r for r in res["frozen"]}
    cache = {}

    def load(iid):
        if iid not in cache:
            cache.clear()
            cache[iid] = cv2.imread(str(ds.root / "images" / ds.get_meta(iid)["file"]))
        return cache[iid]
    made = []
    (out / "contact_sheets").mkdir(parents=True, exist_ok=True)
    for c in res["classes"]:
        rs = sorted((r for r in res["frozen"] if c in {b["class_name"] for b in r["boxes"]}),
                    key=lambda r: r["original_name"] or "")
        for n in range(0, len(rs), 48):
            f = out / "contact_sheets" / f"{c}_{n // 48 + 1:02d}.jpg"
            _grid([full_tile(load(r["image_id"]), r) for r in rs[n:n + 48]], 6, f)
            made.append(f)
    (out / "pair_sheets").mkdir(exist_ok=True)
    for a, b in pairs:
        ra = sorted((r for r in res["frozen"] if a in {x["class_name"] for x in r["boxes"]}), key=lambda r: r["original_name"] or "")
        rb = sorted((r for r in res["frozen"] if b in {x["class_name"] for x in r["boxes"]}), key=lambda r: r["original_name"] or "")
        # alternating rows of 8: class A above class B, so the distinguishing parts can be compared directly
        rows, n = [], 0
        while n < max(len(ra), len(rb)):
            for rs, cls in ((ra, a), (rb, b)):
                part = rs[n:n + 8]
                ts = [context_tile(load(r["image_id"]), r, [x["class_name"] for x in r["boxes"]].index(cls)) for r in part]
                while len(ts) < 8:
                    ts.append(np.full((220, 220, 3), 40, np.uint8))
                rows.append(np.hstack(ts))
            n += 8
        for k in range(0, len(rows), 10):
            f = out / "pair_sheets" / f"{a}_vs_{b}_{k // 10 + 1:02d}.jpg"
            cv2.imwrite(str(f), np.vstack(rows[k:k + 10]), [cv2.IMWRITE_JPEG_QUALITY, 88])
            made.append(f)
    # before / after of the re-boxed images: old box red, new box green
    changed = [r for r in res["frozen"] if (r.get("rebox") or {}).get("changed")]
    if changed:
        (out / "before_after").mkdir(exist_ok=True)
        for c in res["classes"]:
            tiles = []
            for r in [r for r in changed if r["boxes"] and r["boxes"][0]["class_name"] == c]:
                img = load(r["image_id"]).copy()
                for b in r["rebox"]["old_boxes"]:
                    cv2.rectangle(img, (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"])), (0, 0, 255), 4)
                t = context_tile(img, r, size=260, pad=0.45)
                _label(t, f"IoU old/new {r['rebox'].get('iou_old_new')}", 26, (0, 140, 255))
                tiles.append(t)
            for k in range(0, len(tiles), 48):
                f = out / "before_after" / f"{c}_{k // 48 + 1:02d}.jpg"
                _grid(tiles[k:k + 48], 8, f)
                made.append(f)
    flagged = sorted({x["image_id"] for x in res["review"] + res["critical"] if x["image_id"] in recs})
    if flagged:
        tiles = []
        for iid in flagged:
            r = recs[iid]
            img = load(iid)
            if img is None or not r["boxes"]:
                continue
            t = context_tile(img, r)
            why = sorted({x["check"] for x in res["review"] + res["critical"] if x["image_id"] == iid})
            _label(t, ",".join(why), 26, (0, 140, 255))
            tiles.append(t)
        for k in range(0, len(tiles), 64):
            f = out / f"flagged_{k // 64 + 1:02d}.jpg"
            _grid(tiles[k:k + 64], 8, f)
            made.append(f)
    return made


def markdown(res, made, out):
    from collections import Counter
    rc = Counter(x["check"] for x in res["review"])
    cc = Counter(x["check"] for x in res["critical"])
    lines = [f"# Dataset audit {res['product']} ({res['created_at']})", "",
             f"**{'CRITICAL ERRORS - do not build training data' if res['critical'] else 'No critical label error'}**"
             f" · {res['images']} original images · archived (excluded) {res['archived_excluded']}", "",
             "Class ids (= YOLO index): " + ", ".join(f"{i} {c}" for c, i in res["class_ids"].items()), "",
             "| class | images | boxes | median box px² | median long/short |", "|---|---|---|---|---|"]
    for c in res["classes"]:
        s = res["box_stats"].get(c, {})
        lines.append(f"| {c} | {res['counts'][c]['images']} | {res['counts'][c]['boxes']} | "
                     f"{s.get('median_area_px', '-')} | {s.get('median_long_short_ratio', '-')} |")
    if res.get("rebox_progress"):
        lines += ["", "Re-boxing since the backup: " + ", ".join(f"{c} {x['reboxed']} re-boxed / {x['unchanged']} "
                                                                 "unchanged" for c, x in res["rebox_progress"].items())]
    lines += ["", "## Critical", ""] + ([f"* {k}: {n}" for k, n in cc.items()] or ["none"])
    lines += [f"  - {x['image_id']}: {x['check']} - {x['detail']}" for x in res["critical"][:200]]
    lines += ["", "## For review (no label was changed)", ""] + ([f"* {k}: {n}" for k, n in rc.items()] or ["none"])
    lines += [f"  - {x['image_id']} ({x.get('class', '')}): {x['check']} - {x['detail']}" for x in res["review"][:300]]
    lines += ["", f"Near-identical image pairs (dHash): {res['near_duplicate_pairs']} (kept in one split unit by the "
                  "split planner)", "", "## Sheets", ""] + [f"* `{f.relative_to(out).as_posix()}`" for f in made]
    (out / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None, p=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pid"), ap.add_argument("vid"), ap.add_argument("out")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--baseline", help="BACKUP_MANIFEST.json of tools/backup_annotations.py (boxes before re-boxing)")
    ap.add_argument("--review-list", help="CSV original_name|image_id, class, reason - images flagged by a person")
    a = ap.parse_args(argv)
    import os
    os.chdir(ROOT)
    if p is None:
        from vision_platform.core import Platform
        p = Platform()
    res = audit(p, a.pid, a.vid, load_baseline(a.baseline) if a.baseline else None,
                load_review_list(a.review_list, p.datasets, a.pid, a.vid) if a.review_list else None)
    res["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = Path(a.out) / f"audit_{a.pid}_{a.vid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",") if ":" in x]
    made = [] if a.no_sheets else sheets(p, res, out, pairs)
    res["frozen_sha256"] = hashlib.sha256(json.dumps(res["frozen"], sort_keys=True).encode()).hexdigest()
    (out / "audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    markdown(res, made, out)
    from collections import Counter
    print(json.dumps({"out": str(out), "images": res["images"], "counts": res["counts"],
                      "critical": dict(Counter(x["check"] for x in res["critical"])),
                      "review": dict(Counter(x["check"] for x in res["review"])),
                      "near_duplicate_pairs": res["near_duplicate_pairs"],
                      "rebox_progress": res["rebox_progress"]}, indent=1))
    return {**res, "out": str(out)}


if __name__ == "__main__":
    main()
