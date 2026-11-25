"""YOLO11 + classifier training package for 3.6 kW: the manual dataset + frames of PASSED production cycles labelled
with the cycle's CONFIRMED identities (not the detector's guess). Same layout as tools/build_kaggle_package.py
(detection/, classification/, manifests/, platform_package.json, the kaggle_templates scripts + notebook), so the
trained model is imported through Models -> Import as usual. Nothing is trained here.

    python tools/build_yolo11_package.py --out exports \
        --sources workspace/inspection_engine  D:/from_production/inspection_engine  [...]

Why a passed cycle can label its own frames: PASS = every required packet confirmed exactly once (no duplicate, no
unresolved). Each confirmed packet's identity and position are recorded in the cycle (events with boxes). Frames of
the cycle's recording are run through the detector; a frame is kept ONLY when every detected box matches exactly one
confirmed packet (IoU >= --match-iou) and every confirmed, visible packet has exactly one box - so a frame never
carries a wrong, missing or extra label. The label is the confirmed identity: frames where the detector read the P1
bag as P2 become P1 examples (the errors the new model must stop making). Frames of one cycle never span two splits.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
TEMPLATES = ROOT / "tools" / "kaggle_templates"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def yolo_line(cls_idx, box, W, H):
    x1, y1, x2, y2 = (max(0.0, min(float(v), lim)) for v, lim in zip(box, (W, H, W, H)))
    return f"{cls_idx} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def crop_box(img, box, pad):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    c = img[int(max(0, y1 - pad * bh)):int(min(H, y2 + pad * bh)), int(max(0, x1 - pad * bw)):int(min(W, x2 + pad * bw))]
    return c if c.size and min(c.shape[:2]) >= 24 else None


def split_of(key, val_pct, test_pct):
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 100
    return "test" if h < test_pct else "val" if h < test_pct + val_pct else "train"


# ---------------------------------------------------------------- passed cycles -> labelled frames
def cycle_packets(d, fix=None):
    """{pid: {"identity", "box", "t_rel", "inferred"}} of the packets of a PASS cycle (positions from events). fix =
    {physical_id: true identity} from the correction file: a FAILED cycle whose wrong packet was identified by a person
    (its duplicates are then packets with a known identity too)."""
    ev = d.get("events") or []
    t0 = next((e["t"] for e in ev if e["type"] == "cycle.started"), None)
    if t0 is None:
        return None
    recs = (d.get("confirmed") or []) + ((d.get("duplicates") or []) if fix else [])
    conf = {r["physical_id"]: dict(r) for r in recs if r.get("physical_id") is not None}
    for pid, ident in (fix or {}).items():
        if int(pid) in conf:
            conf[int(pid)]["identity"] = ident
    out = {}
    for e in ev:
        dd = e.get("data") or {}
        pid = dd.get("physical_id")
        if pid not in conf or e["type"] not in ("packet.transfer_confirmed", "packet.identity_corrected"):
            continue
        p = out.setdefault(pid, {"identity": conf[pid]["identity"], "box": None, "t_rel": e["t"] - t0,
                                 "inferred": bool(conf[pid].get("inferred"))})
        if dd.get("box"):
            p["box"] = dd["box"]
    return out


def label_cycle(det, names, d, video, a, fix=None):
    """-> list of (frame, [(class, box, detector_class)]) for the cycle's acceptable frames."""
    pk = cycle_packets(d, fix)
    if fix and pk is not None:
        ids = Counter(p["identity"] for p in pk.values())
        need = {c: q for c, q in (d.get("required") or {}).items() if c not in (d.get("optional") or {})}
        if any(ids.get(c, 0) != q for c, q in need.items()) or any(v > (d.get("required") or {}).get(c, 0)
                                                                      for c, v in ids.items()):
            return [], "corrected cycle still not exactly one of each packet"
    if not pk or any(p["box"] is None and not p["inferred"] for p in pk.values()):
        return [], "packet positions missing"
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(a.step * fps))
    kept, seen, why = [], {}, Counter()
    for fi in range(0, n, step):
        tv = fi / fps
        visible = {pid: p for pid, p in pk.items() if p["box"] and not p["inferred"]}
        if not visible or any(p["t_rel"] > tv - a.settle for p in visible.values()):
            continue                                  # only once EVERY packet of the cycle is confirmed: a packet that
        active = visible                              # lies there but is not confirmed yet would be an unlabelled one
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            break
        dets = [x for x in det.predict(frame, a.conf, iou=0.5, agnostic=True)]
        used, labels, bad = set(), [], None
        for x in dets:
            best = max(active, key=lambda pid: iou(active[pid]["box"], x["box"]))
            if iou(active[best]["box"], x["box"]) < a.match_iou:
                bad = "box not matching a confirmed packet"
                break
            if best in used:
                bad = "two boxes on one packet"
                break
            used.add(best)
            labels.append((active[best]["identity"], x["box"], x["class_name"]))
        if bad is None and len(used) != len(active):
            bad = "a confirmed packet not detected"
        if bad is None:
            # any further object, even faint (a packet in the hand the detector barely sees), would be an UNLABELLED
            # packet in a training image: the frame is not used
            boxes = [b for _, b, _ in labels]
            for x in det.predict(frame, a.probe_conf, iou=0.5, agnostic=True):
                if all(iou(x["box"], b) < 0.3 for b in boxes):
                    bad = "an unlabelled (faint) object"
                    break
        if bad is None and fi >= step:
            # motion outside the labelled packets = a hand / a packet being carried: not used
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fi - max(1, round(0.33 * fps))))
            ok2, prev = cap.read()
            if ok2:
                diff = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)) > 35
                for x1, y1, x2, y2 in boxes:
                    diff[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = False
                if diff.mean() > a.max_motion:
                    bad = "motion outside the packets (hand)"
        if bad:
            why[bad] += 1
            continue
        sig = (tuple(sorted(c for c, _, _ in labels)), tuple(sorted(tuple(round(v / 60) for v in b) for _, b, _ in labels)))
        if sig in seen and tv - seen[sig] < a.same_gap:
            why["same scene as a kept frame"] += 1
            continue
        seen[sig] = tv
        kept.append((frame, labels))
    cap.release()
    if len(kept) > a.max_per_cycle:                   # spread over the cycle, keep the frames with the most packets late
        idx = np.linspace(0, len(kept) - 1, a.max_per_cycle).round().astype(int)
        kept = [kept[i] for i in sorted(set(idx))]
    return kept, dict(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exports")
    ap.add_argument("--sources", nargs="+", default=[str(ROOT / "workspace" / "inspection_engine")],
                    help="inspection_engine folders with cycles/ and recordings/ (this PC, copies from production)")
    ap.add_argument("--product", default="3_6kw")
    ap.add_argument("--variant", default="standard")
    ap.add_argument("--model", default="model_v019_882cd6", help="detector that draws the boxes (labels = confirmed)")
    ap.add_argument("--step", type=float, default=0.5, help="seconds between examined frames")
    ap.add_argument("--settle", type=float, default=1.0, help="a packet is labelled this long after its confirmation")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--match-iou", type=float, default=0.45)
    ap.add_argument("--max-per-cycle", type=int, default=12)
    ap.add_argument("--probe-conf", type=float, default=0.08, help="any extra object above this rejects the frame")
    ap.add_argument("--max-motion", type=float, default=0.004, help="share of moving pixels outside the packets")
    ap.add_argument("--same-gap", type=float, default=8.0, help="seconds before the same scene may be kept again")
    ap.add_argument("--val-pct", type=int, default=12)
    ap.add_argument("--test-pct", type=int, default=12)
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--limit-cycles", type=int, default=0, help="test: stop after this many used cycles")
    ap.add_argument("--only-fixes", action="store_true", help="test: only the corrected cycles")
    ap.add_argument("--fixes", help="JSON {cycle_id: {physical_id: true identity}} for FAILED cycles a person checked")
    ap.add_argument("--no-manual", action="store_true", help="test: skip the manual dataset")
    a = ap.parse_args()

    from replay_engine_v2 import registry_model
    fixes = json.loads(Path(a.fixes).read_text(encoding="utf-8")) if a.fixes else {}
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    p = Platform(load_config())
    ds = p.datasets
    det = registry_model(a.model)
    names = list(det.names)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{a.product}_{a.variant}_yolo11_production_{stamp}"
    root = Path(a.out) / name
    shutil.rmtree(root, ignore_errors=True)
    rows, crops, train_sha = [], [], []
    report = {"manual": Counter(), "auto": {"cycles_used": 0, "cycles_skipped": {}, "frames": 0,
                                            "boxes_relabelled_by_cycle": Counter(), "frame_rejections": Counter()}}

    def add(img, labels, sp, src, key, extra):
        H, W = img.shape[:2]
        (root / "detection" / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "detection" / "labels" / sp).mkdir(parents=True, exist_ok=True)
        fn = f"{key}.jpg"
        cv2.imwrite(str(root / "detection" / "images" / sp / fn), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (root / "detection" / "labels" / sp / f"{key}.txt").write_text(
            "".join(yolo_line(names.index(c), b, W, H) + "\n" for c, b in labels), encoding="utf-8")
        sha = hashlib.sha1((root / "detection" / "images" / sp / fn).read_bytes()).hexdigest()
        if sp == "train":
            train_sha.append(sha)
        rows.append({"image_id": key, "file": f"detection/images/{sp}/{fn}", "split": sp, "source": src, "sha1": sha,
                     "capture_unit": extra.get("cycle") or extra.get("unit") or key,
                     "classes": ";".join(c for c, _ in labels), "boxes": len(labels), **extra})
        for k, (c, b) in enumerate(labels):
            cr = crop_box(img, b, a.pad)
            if cr is None:
                continue
            cf = root / "classification" / sp / c / f"{key}_{k}.jpg"
            cf.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cf), cr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            crops.append({"crop_file": cf.relative_to(root).as_posix(), "class_name": c, "split": sp, "source": src})

    # ---- 1. the manual dataset of the product (annotated / reviewed-negative images, their own splits)
    for f in ([] if a.no_manual else sorted((ds.root / "meta").glob("*.json"))):
        m = json.loads(f.read_text(encoding="utf-8"))
        if m.get("product_id") != a.product or m.get("variant_id") != a.variant or m.get("split") not in ("train", "val", "test"):
            continue
        ann = ds.get_annotation(m["id"])
        if not ann or ann.get("status") not in ("annotated", "negative"):
            report["manual"]["skipped (not annotated)"] += 1
            continue
        boxes = [(b["class_name"], (b["x1"], b["y1"], b["x2"], b["y2"])) for b in ann.get("boxes") or []
                 if b["class_name"] in names]
        img = cv2.imread(str(ds.root / "images" / m["file"]))
        if img is None:
            continue
        add(img, boxes, m["split"], "manual", m["id"], {"cycle": "", "detector_classes": "",
                                                         "unit": ds.session_of(m) if hasattr(ds, "session_of") else m["id"]})
        report["manual"][m["split"]] += 1

    # ---- 2. frames of PASSED cycles, labelled with the confirmed identities
    for src in a.sources:
        src = Path(src)
        for cf in sorted((src / "cycles").glob("*/*.json")):
            d = json.loads(cf.read_text(encoding="utf-8"))
            cid = cf.stem
            skip = None
            fix = fixes.get(cid)
            if a.only_fixes and not fix:
                continue
            if d.get("result") != "PASS" and not fix:
                skip = "not PASS"
            elif d.get("product_id") not in (a.product, None) or d.get("recovered"):
                skip = "other product / recovered"
            vids = list((src / "recordings").glob(f"*/{cid}.mp4"))
            if not skip and not vids:
                skip = "no recording"
            if skip:
                report["auto"]["cycles_skipped"][skip] = report["auto"]["cycles_skipped"].get(skip, 0) + 1
                continue
            if a.limit_cycles and report["auto"]["cycles_used"] >= a.limit_cycles:
                break
            kept, why = label_cycle(det, names, d, vids[0], a, fix)
            for r, k in (why.items() if isinstance(why, dict) else []):
                report["auto"]["frame_rejections"][r] += k
            if not kept:
                report["auto"]["cycles_skipped"]["no clean frame"] = report["auto"]["cycles_skipped"].get("no clean frame", 0) + 1
                continue
            sp = split_of(cid, a.val_pct, a.test_pct)
            report["auto"]["cycles_used"] += 1
            for i, (frame, labels) in enumerate(kept):
                for c, _, dc in labels:
                    if c != dc:
                        report["auto"]["boxes_relabelled_by_cycle"][f"{dc} -> {c}"] += 1
                add(frame, [(c, b) for c, b, _ in labels], sp, "corrected_cycle" if fix else "passed_cycle", f"{cid}_{i:02d}",
                    {"cycle": cid, "detector_classes": ";".join(dc for _, _, dc in labels)})
                report["auto"]["frames"] += 1
            print(f"{cid}: {len(kept)} frames -> {sp}", flush=True)

    # ---- dataset files, manifests, training material
    (root / "detection" / "data.yaml").write_text(
        "# class order = the deployed model's order - do not change\n"
        f"path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: {len(names)}\nnames:\n" +
        "".join(f"  {i}: {c}\n" for i, c in enumerate(names)), encoding="utf-8")
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    for fn, rr in (("images.csv", rows), ("crops.csv", crops)):
        with open(root / "manifests" / fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    for sp in ("train", "val", "test"):
        (root / "manifests" / f"{sp}.txt").write_text("\n".join(r["file"] for r in rows if r["split"] == sp) + "\n",
                                                      encoding="utf-8")
    (root / "manifests" / "training_images.json").write_text(json.dumps(sorted(train_sha)), encoding="utf-8")
    counts = {sp: dict(Counter(c for r in rows if r["split"] == sp for c in r["classes"].split(";") if c))
              for sp in ("train", "val", "test")}
    pkg = {"package_id": name, "product_id": a.product, "variant_id": a.variant, "classes": names,
           "dataset_version": f"production_{stamp}",
           "experimental": None,                          # splits are by cycle / session: independent test
           "crop_pad": a.pad, "created_at": stamp, "label_source_model": a.model,
           "images": {sp: sum(1 for r in rows if r["split"] == sp) for sp in ("train", "val", "test")},
           "objects": counts, "report": {"manual": dict(report["manual"]), "auto": {
               **{k: v for k, v in report["auto"].items() if k not in ("boxes_relabelled_by_cycle", "frame_rejections")},
               "boxes_relabelled_by_cycle": dict(report["auto"]["boxes_relabelled_by_cycle"]),
               "frame_rejections": dict(report["auto"]["frame_rejections"])}}}
    for f in TEMPLATES.iterdir():
        if f.is_file() and f.suffix in (".py", ".ipynb", ".yaml", ".md", ".txt"):
            shutil.copy2(f, root / f.name)
    rc = (root / "recommended_config.yaml").read_text(encoding="utf-8")
    rc = rc.replace("  imgsz: 1024                   # small distinguishing parts (pins, rings) need resolution; 1280 if the GPU allows",
                    f"  imgsz: {a.imgsz}                    # = the deployed model's input (live speed); P1/P2/P3 parts stay visible")
    rc = rc.replace("    P3_kw: 1.75                 # P3 is confused with P2",
                    "    P1_3.6kw: 1.5               # P1 / P2 / P3 are the confused connector packets\n"
                    "    P2_3.6kw: 1.5\n    P3_3.6kw: 1.5")
    (root / "recommended_config.yaml").write_text(rc, encoding="utf-8")
    pkg["qualification_criteria_sha256"] = hashlib.sha256((root / "qualification_criteria.yaml").read_bytes()).hexdigest() \
        if (root / "qualification_criteria.yaml").exists() else None
    (root / "platform_package.json").write_text(json.dumps(pkg, indent=1), encoding="utf-8")
    (root / "README_PRODUCTION.md").write_text(readme(pkg), encoding="utf-8")
    contact_sheets(root, rows, names)
    zp = Path(a.out) / f"{name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(root.parent))
    print(json.dumps({"zip": str(zp), "images": pkg["images"], "objects": counts, "report": pkg["report"]}, indent=1))


def contact_sheets(root, rows, names):
    """Auto-labelled frames with their labels drawn: look at them before training."""
    out = root / "reports" / "auto_label_sheets"
    out.mkdir(parents=True, exist_ok=True)
    auto = [r for r in rows if r["source"] != "manual"]
    cols = {n: c for n, c in zip(names, [(230, 120, 20), (40, 180, 40), (40, 40, 230), (0, 200, 220), (200, 0, 200),
                                         (128, 128, 128)])}
    for s in range(0, min(len(auto), 96), 24):
        tiles = []
        for r in auto[s:s + 24]:
            img = cv2.imread(str(root / r["file"]))
            H, W = img.shape[:2]
            lf = root / r["file"].replace("images", "labels").rsplit(".", 1)[0]
            for ln in Path(str(lf) + ".txt").read_text(encoding="utf-8").split("\n"):
                if not ln.strip():
                    continue
                k, cx, cy, w, h = ln.split()
                k, cx, cy, w, h = int(k), float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                c = cols[names[k]]
                cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), c, 3)
                cv2.putText(img, names[k].split("_")[0], (int(cx - w / 2) + 4, int(cy - h / 2) + 28), 0, 1.0, c, 3)
            tiles.append(cv2.resize(img, (480, 270)))
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"sheet_{s // 24 + 1}.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


def readme(pkg):
    a = pkg["report"]["auto"]
    return f"""# {pkg['package_id']}

YOLO11 detector + crop classifier training package for 3.6 kW (P1-P6), built {pkg['created_at']}.

## Data
* manual dataset (platform annotations, own splits): {pkg['report']['manual']}
* frames of PASSED production cycles, labelled with the cycle's confirmed identities: {a['frames']} frames from
  {a['cycles_used']} cycles. A frame is used only when every detected box matches exactly one confirmed packet and every
  confirmed packet is detected. Boxes where the old detector said something else (now labelled correctly):
  {a['boxes_relabelled_by_cycle']}
* frames of one cycle are in ONE split (never train and val/test together).
* images per split: {pkg['images']}; objects per split: {pkg['objects']}
* look at `reports/auto_label_sheets/` before training.

## Train (Kaggle / Colab GPU, ~2-4 h on a T4)
Open `kaggle_train.ipynb`, add this zip as a dataset, run all cells. Or:

    pip install -r requirements.txt
    python train_detector.py --data detection --out outputs/detector --sanity      # 3 epochs: loss must fall
    python train_detector.py --data detection --out outputs/detector               # full run (YOLO11s, imgsz {960})
    python train_classifier.py --data classification --out outputs/classifier
    python evaluate.py --package . --detector outputs/detector/best.pt --classifier outputs/classifier

Against overfitting (recommended_config.yaml): COCO-pretrained YOLO11s, early stopping on VALIDATION (patience 40),
best.pt = best validation checkpoint, mosaic/HSV/scale augmentation, validation and test cycles never seen in training,
test evaluated once at the end. Check per-class P1 / P2 / P3 precision and recall in metrics.json.

## Back into the platform
Models -> Import: `outputs/detector/best.pt` (+ `training_images.json`, `platform_package.json`), then Model Check
against v019, then deploy. Details: INTEGRATION.md.
"""


if __name__ == "__main__":
    main()
