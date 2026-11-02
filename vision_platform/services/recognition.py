"""Recognition diagnostics: where does a packet get lost or misnamed in the LIVE pipeline?

Every annotated packet of the selected images is traced through the product's live engine (the same code path as
Live Inspection - InspectionService.platform_pipeline) and attributed to the FIRST stage that goes wrong:

  1 no detection          nothing overlaps the packet even at a very low confidence (0.05)
  2 low confidence        the right class is found only below the operating confidence
  3 wrong class           the detector names another packet (at the operating confidence, or below it)
  4 changed by identity   the detector was right, the identity step (P2/P3 specialist / product verification) changed it
  5 not confirmed         (recorded sequences only) the right class was detected but the tracker never confirmed it
  ok                      correct (also "ok - corrected by identity": the identity step fixed a detector error)

Results are split by presentation condition: boxes marked `held` (the packet is in the operator's hand) vs placed.
Detections that match no annotated packet are listed separately: each is either a false positive or a visible packet
nobody labelled (e.g. a packet held in a hand left unlabelled) - they are shown for review, never assumed either way.
Nothing is changed by a diagnostic run; the report is saved in workspace/recognition/<id>.json.
"""
import time
from pathlib import Path

import numpy as np

from ..storage import current_user, new_id, now_iso, read_json, write_json

LOW_CONF = 0.05
MATCH_IOU = 0.4
OUTCOMES = ("ok", "ok - corrected by identity", "1 no detection", "2 low confidence", "3 wrong class",
            "4 changed by identity", "5 not confirmed")
CONF_BINS = [0.0, 0.25, 0.4, 0.55, 0.7, 0.85, 1.01]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def _best(gb, dets, cls=None):
    cand = [(iou(gb, d[2]), d) for d in dets if cls is None or d[0] == cls]
    m = max(cand, default=(0.0, None), key=lambda x: x[0])
    return m[1] if m[0] >= MATCH_IOU else None


def classify(gt_cls, gb, raw, s1, s2, track=None):
    """The outcome of ONE annotated packet from its stage outputs ([(class, conf, box)] each)."""
    d1, d2 = _best(gb, s1), _best(gb, s2)
    low_right = _best(gb, raw, gt_cls)
    if d1 is None:
        if low_right is not None:
            return "2 low confidence", low_right
        anyraw = _best(gb, raw)
        return ("3 wrong class", anyraw) if anyraw is not None else ("1 no detection", None)
    if d1[0] != gt_cls:
        return ("ok - corrected by identity", d2) if d2 is not None and d2[0] == gt_cls else ("3 wrong class", d2 or d1)
    if d2 is not None and d2[0] != gt_cls:
        return "4 changed by identity", d2
    if track is not None and track.get("status") != "LOCKED":
        return "5 not confirmed", d2 or d1
    return "ok", d2 or d1


class RecognitionService:
    def __init__(self, ws, cfg, datasets, inspection):
        self.ws, self.cfg, self.datasets, self.inspection = ws, cfg, datasets, inspection
        self.dir = ws.root / "recognition"
        self.dir.mkdir(parents=True, exist_ok=True)

    def list(self, pid=None, vid=None):
        out = []
        for f in sorted(self.dir.glob("rec_*.json"), reverse=True):
            r = read_json(f)
            if r and (pid is None or (r["product_id"], r["variant_id"]) == (pid, vid)):
                out.append({k: r.get(k) for k in ("id", "created_at", "product_id", "variant_id", "model", "scope",
                                                  "summary")})
        return out

    def get(self, rid):
        r = read_json(self.dir / f"{rid}.json")
        if r is None:
            raise ValueError(f"unknown recognition report {rid}")
        return r

    def _items(self, pid, vid, version=None, splits=None, image_ids=None):
        ds = self.datasets
        if image_ids:
            metas = [ds.get_meta(i) for i in image_ids]
            items = [(m, ds.get_annotation(m["id"])) for m in metas]
            return items, {"type": "images", "count": len(items)}
        if version is None:
            vs = [v for v in ds.list_versions() if (ds.version_scope(v)["product_id"], ds.version_scope(v)["variant_id"])
                  == (pid, vid)]
            if not vs:
                raise ValueError("this product has no dataset version yet")
            version = max(vs, key=lambda v: int(v["version"]))["version"]
        v = ds.get_version(int(version))
        splits = list(splits or ["val", "test"])
        items = [(ds.get_meta(it["id"]), ds.version_annotation(it)) for it in v["images"] if it["split"] in splits]
        return items, {"type": "dataset_version", "version": int(version), "splits": splits}

    def run(self, pid, vid, version=None, splits=None, model_id=None, image_ids=None, progress=None, cancel=None):
        import cv2
        sel = self.inspection.selection({"model_id": model_id, "source": "override"} if model_id else None)
        st = self.inspection.task_status(pid, vid, sel)
        if not st.get("model"):
            raise ValueError("this product has no model to diagnose (deploy one, or choose a model)")
        pipe, blockers, mode = self.inspection.platform_pipeline(st, require_start=False)
        from packet_vision.products import CLASS_NAMES                 # importable once the engine is built
        loaded = self.inspection.models.get(st["model"]["id"])
        op_conf = float(pipe.detector.info.get("min_conf") or 0.25)
        items, scope = self._items(pid, vid, version, splits, image_ids)
        items = [(m, a) for m, a in items if a and a.get("boxes") is not None]
        # recorded live sequences (group live-...): tracked in frame order, so "not confirmed" can be measured
        seq = {}
        for m, a in items:
            g = m.get("group") or ""
            if g.startswith("live-"):
                seq.setdefault(g, []).append((m, a))
        rows, unmatched, missing, t0 = [], [], [], time.time()
        conf_ok, conf_bad = [], []
        done = 0

        def frame(m):
            p = self.datasets.image_path(m["id"])
            img = cv2.imread(str(p)) if p.exists() else None
            if img is None:
                missing.append(m["id"])
            return img

        def stages(img):
            raw = [(d["class_name"], float(d["conf"]), list(map(float, d["box"]))) for d in loaded.predict(img, LOW_CONF)]
            dets = pipe.detector.detect(img)
            s1 = [(CLASS_NAMES[d.cls], float(d.conf), [float(x) for x in d.box]) for d in dets]
            if getattr(pipe, "specialist", None) is not None and dets:
                pipe._apply_specialist(img, dets)
            s2 = [(CLASS_NAMES[d.cls], float(d.conf), [float(x) for x in d.box]) for d in dets]
            return raw, s1, s2

        def record(m, a, raw, s1, s2, views=None):
            used = set()
            for b in a["boxes"]:
                gb = [b["x1"], b["y1"], b["x2"], b["y2"]]
                trk = None
                if views is not None:
                    tv = max(((iou(gb, list(v.box)), v) for v in views), default=(0, None), key=lambda x: x[0])
                    trk = {"status": tv[1].status, "class": tv[1].class_name} if tv[0] >= MATCH_IOU else {"status": None}
                out, d = classify(b["class_name"], gb, raw, s1, s2, trk)
                if d is not None:
                    used.add(id(d))
                    (conf_ok if out.startswith("ok") else conf_bad).append(round(d[1], 3))
                rows.append({"image_id": m["id"], "group": m.get("group"), "class": b["class_name"],
                             "condition": "hand-held" if b.get("held") else "placed", "outcome": out,
                             "predicted": d[0] if d else None, "conf": round(d[1], 3) if d else None,
                             "box": [round(x, 1) for x in gb]})
            for d in s2:                                   # detections that match no annotated packet
                if max((iou(d[2], [b["x1"], b["y1"], b["x2"], b["y2"]]) for b in a["boxes"]), default=0.0) < 0.1:
                    unmatched.append({"image_id": m["id"], "class": d[0], "conf": round(d[1], 3),
                                      "box": [round(x, 1) for x in d[2]]})
        n_total = len(items)
        in_seq = {id(x[0]) for g in seq.values() for x in g}
        for m, a in items:                                # single images: detector + identity stages
            if id(m) in in_seq:
                continue
            if cancel and cancel():
                raise ValueError("cancelled")
            img = frame(m)
            if img is not None:
                record(m, a, *stages(img))
            done += 1
            if progress:
                progress(done, n_total, f"image {done}/{n_total}")
        for g, frames in seq.items():                    # recorded sequences: the full engine incl. tracking
            frames.sort(key=lambda x: (x[0].get("frame_index") or 0, x[0].get("captured_at") or "", x[0]["id"]))
            spipe, _, _ = self.inspection.platform_pipeline(st, require_start=False)
            for k, (m, a) in enumerate(frames):
                img = frame(m)
                if img is None:
                    continue
                raw = [(d["class_name"], float(d["conf"]), list(map(float, d["box"]))) for d in
                       loaded.predict(img, LOW_CONF)]
                dets = spipe.detector.detect(img)
                s1 = [(CLASS_NAMES[d.cls], float(d.conf), [float(x) for x in d.box]) for d in dets]
                views = spipe.process(img, float(m.get("frame_t") or k / 3.0))
                s2 = [(v.class_name, float(v.conf), list(v.box)) for v in views]
                record(m, a, raw, s1, s2, views)
                done += 1
                if progress:
                    progress(done, n_total, f"sequence {g}: frame {k + 1}/{len(frames)}")
        report = self._summarise(rows, unmatched, conf_ok, conf_bad)
        rid = new_id("rec")
        rep = {"id": rid, "created_at": now_iso(), "created_by": current_user(), "product_id": pid, "variant_id": vid,
               "model": {k: st["model"].get(k) for k in ("id", "name", "version", "md5")}, "pipeline": mode,
               "identity_step": getattr(pipe, "specialist_status", None), "operating_conf": op_conf,
               "low_conf": LOW_CONF, "scope": scope, "images": n_total, "sequences": sorted(seq),
               "missing_files": missing, "seconds": round(time.time() - t0, 1), "rows": rows,
               "unmatched_detections": unmatched[:500], **report}
        write_json(self.dir / f"{rid}.json", rep)
        self.ws.audit("recognition.diagnose", rid, product=f"{pid}/{vid}", model_id=st["model"]["id"],
                      boxes=len(rows))
        return rep

    @staticmethod
    def _summarise(rows, unmatched, conf_ok, conf_bad):
        per = {}
        for r in rows:
            c = per.setdefault(r["condition"], {}).setdefault(r["class"], {"gt": 0, "outcomes": {}, "confusion": {}})
            c["gt"] += 1
            c["outcomes"][r["outcome"]] = c["outcomes"].get(r["outcome"], 0) + 1
            if r["outcome"] == "3 wrong class" and r["predicted"]:
                c["confusion"][r["predicted"]] = c["confusion"].get(r["predicted"], 0) + 1
        for cond in per.values():
            for c in cond.values():
                ok = sum(n for k, n in c["outcomes"].items() if k.startswith("ok"))
                c["recall"] = round(ok / c["gt"], 4) if c["gt"] else None
        # precision of the final class decisions: matched correct vs all final detections of that class
        pred = {}
        for r in rows:
            if r["predicted"] and r["outcome"] not in ("2 low confidence",):
                p = pred.setdefault(r["predicted"], {"tp": 0, "wrong": 0, "unmatched": 0})
                p["tp" if r["outcome"].startswith("ok") else "wrong"] += 1
        for u in unmatched:
            pred.setdefault(u["class"], {"tp": 0, "wrong": 0, "unmatched": 0})["unmatched"] += 1
        for p in pred.values():
            n = p["tp"] + p["wrong"] + p["unmatched"]
            p["precision_upper"] = round(p["tp"] / n, 4) if n else None        # unmatched may be unlabelled packets
            p["precision_labelled"] = round(p["tp"] / (p["tp"] + p["wrong"]), 4) if p["tp"] + p["wrong"] else None
        hist = lambda xs: np.histogram(xs, bins=CONF_BINS)[0].tolist() if xs else [0] * (len(CONF_BINS) - 1)  # noqa
        tot = {cond: {"gt": sum(c["gt"] for c in v.values()),
                      "recall": round(sum(sum(n for k, n in c["outcomes"].items() if k.startswith("ok"))
                                          for c in v.values()) / max(1, sum(c["gt"] for c in v.values())), 4)}
               for cond, v in per.items()}
        return {"per_condition": per, "precision": pred, "totals": tot,
                "confidence": {"bins": CONF_BINS[:-1], "correct": hist(conf_ok), "incorrect": hist(conf_bad)},
                "summary": "; ".join(f"{cond}: recall {100 * t['recall']:.1f} % of {t['gt']} packet(s)"
                                     for cond, t in sorted(tot.items())) + f"; {len(unmatched)} detection(s) match no "
                                     "label (false positive or unlabelled packet - review)"}
