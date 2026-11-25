"""Product-specific identity verification: YOLO stays the detector; an OPTIONAL per product / variant MobileNet
classifier verifies the identity of detections of configured look-alike classes.

    image -> YOLO (boxes, classes, confidence; the product's model, its saved class map)
          -> routing      which detections need identity verification (configured strategy, calibrated)
          -> classifier   crop of the YOLO box + the classifier's own margin and preprocessing (onnx config.json)
          -> fusion       detector + classifier evidence -> VERIFIED / CORRECTED / KEPT / UNCERTAIN (never invents)
          -> the existing inspection rules (counts, duplicates, placement, temporal state) - unchanged

Nothing here is product specific: a product variant configures 1..N verification GROUPS of its own classes (e.g.
two look-alike packet classes); another product configures completely different classes and counts.

Records (workspace/verification/):
  configs/<product>__<variant>.json   versioned configuration {versions: [...], active: n | None}
  crop_datasets/<id>.json             frozen crop manifest built from a frozen detection dataset version
                                      (image id, sha1, annotation revision, box, class, split, capture session)
  calibrations/<id>.json              threshold / strategy calibration on VALIDATION crops only
Classifiers are records of the specialist registry (models/specialists/<id>) with purpose "product_verifier",
product_id / variant_id, the ordered class map (class name + packet type id) and the crop / preprocessing settings.

Separation of concerns (never mixed):
  * existence  = YOLO. The classifier never creates or deletes a detection and never moves a box.
  * identity   = fusion of YOLO's class + confidence with the classifier's probabilities.
  * UNCERTAIN  = the identity could not be established (crop invalid, evidence below the calibrated thresholds,
                 class outside the classifier). The detection keeps its YOLO class (counts unchanged) and is marked
                 identity_uncertain: the inspection result can then not be a silent PASS.
  * a configured but unavailable / incompatible classifier is a BLOCKER - never a silent YOLO-only fallback and
    never another product's classifier.
  * REJECTED   (only for a classifier trained with a reject label, e.g. "not_a_packet") the classifier says the crop
                 is none of the product's classes. Its reject crops are the DETECTOR'S OWN false detections on the
                 frozen version (no overlap with any annotated box, split kept) - never arbitrary background crops.
                 reject_policy "uncertain" (default): kept and marked identity_uncertain, like UNCERTAIN;
                 "suppress": its confidence becomes 0 so it can never count or lock as a packet (still traced).
"""
import hashlib
import math
import threading
import time
from pathlib import Path

import numpy as np

from ..storage import current_user, new_id, now_iso, read_json, write_json

PURPOSE = "product_verifier"
ADAPTER = "torchvision_mobilenet"
VERIFIED, CORRECTED, KEPT, UNCERTAIN, NOT_ROUTED = "VERIFIED", "CORRECTED", "KEPT", "UNCERTAIN", "NOT_ROUTED"
REJECTED = "REJECTED"
STRATEGIES = ("group", "ambiguous")
UNCERTAIN_POLICIES = ("uncertain", "keep_detector")
REJECT_POLICIES = ("uncertain", "suppress")
REJECT_MAX_IOU = 0.1                 # a detection overlapping no annotated box by more than this is a false detection


def labels_of(ds):
    """Output labels of a crop dataset / classifier: the product classes, then the reject label (if any)."""
    return list(ds["classes"]) + ([ds["reject_label"]] if ds.get("reject_label") else [])


def is_rejected(probs, group, reject_label, min_classifier_conf):
    """probs: ALL classifier outputs. True when the reject label wins over every class of the group with at least
    the calibrated classifier confidence."""
    if not reject_label or not probs or reject_label not in probs:
        return False
    pr = float(probs[reject_label])
    return pr >= float(min_classifier_conf) and pr > max(float(probs.get(c, 0.0)) for c in group)


def group_probs(probs, group):
    """The group's labels only, renormalised (None when the crop could not be classified)."""
    if not probs:
        return None
    sp = {k: float(v) for k, v in probs.items() if k in group}
    z = sum(sp.values()) or 1.0
    return {k: v / z for k, v in sp.items()}


class VerificationError(ValueError):
    pass


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


# ==================================================================== crops
def crop_problem(img, box, pad, min_side=8, min_std=2.0):
    """None if the padded crop of `box` is usable, else the reason (reported, never silently dropped)."""
    if img is None:
        return "source image unreadable"
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    if not (x2 > x1 and y2 > y1):
        return "empty box (zero width or height)"
    if x2 <= 0 or y2 <= 0 or x1 >= W or y1 >= H:
        return "box outside the image"
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    cx1, cy1, cx2, cy2 = int(max(0, x1 - pw)), int(max(0, y1 - ph)), int(min(W, x2 + pw)), int(min(H, y2 + ph))
    if cx2 - cx1 < min_side or cy2 - cy1 < min_side:
        return f"crop smaller than {min_side} px"
    if float(img[cy1:cy2, cx1:cx2].std()) < min_std:
        return "blank crop (no image content)"
    return None


# ==================================================================== decision fusion
def fuse_probs(labels, det_label, det_conf, probs, w_det, w_spec):
    """Log-linear fusion of the detector's opinion (det_conf on its class, the rest shared) with the classifier's
    probabilities -> posterior per label (same model as vision_platform.specialists.fuse, all labels returned)."""
    n = len(labels)
    clamp = lambda p: min(max(float(p), 0.02), 0.98)                  # noqa: E731
    other = (1.0 - det_conf) / (n - 1)
    s = [w_det * math.log(clamp(det_conf if k == det_label else other)) + w_spec * math.log(clamp(probs.get(k, 0.0)))
         for k in labels]
    m = max(s)
    e = [math.exp(x - m) for x in s]
    z = sum(e)
    return {k: v / z for k, v in zip(labels, e)}


def decide(labels, det_label, det_conf, probs, fusion):
    """One routed detection -> {status, final_class, posterior, classifier_label, classifier_conf, reason}.

    VERIFIED   detector and classifier agree and the combined evidence >= min_identity_conf
    KEPT       the classifier preferred another class, but the combined evidence keeps the detector's class
               (>= min_identity_conf) - recorded as a disagreement
    CORRECTED  the combined evidence picks another class of the group, >= min_identity_conf, AND the classifier
               itself is >= min_classifier_conf for it (a weak classifier never overrides the detector)
    UNCERTAIN  anything else: crop invalid, class not supported, evidence below the calibrated thresholds
    The final class is always a label of the group; the box and the detection's existence are never changed."""
    base = {"classifier_label": None, "classifier_conf": None, "posterior": None, "final_class": det_label}
    if det_label not in labels:
        return {**base, "status": UNCERTAIN, "reason": "detector class not supported by the classifier"}
    if not probs:
        return {**base, "status": UNCERTAIN, "reason": "crop invalid (too small, blank or outside the image)"}
    top = max(probs, key=probs.get)
    post = fuse_probs(labels, det_label, float(det_conf), probs, float(fusion["w_det"]), float(fusion["w_spec"]))
    win = max(post, key=post.get)
    if list(post.values()).count(post[win]) > 1:                          # exact tie: no decision
        win = det_label
    out = {**base, "classifier_label": top, "classifier_conf": round(float(probs[top]), 4),
           "posterior": round(float(post[win]), 4)}
    mi, mc = float(fusion["min_identity_conf"]), float(fusion["min_classifier_conf"])
    cls_min = fusion.get("class_min_conf") or {}
    if cls_min:                                   # class-specific evidence, calibrated on validation crops only
        need = cls_min.get(win)
        if need is None:
            return {**out, "status": UNCERTAIN, "reason": f"{win}: the classifier never reached the required precision "
                                                            "for this class on validation - its identity is not trusted"}
        if float(probs.get(win, 0.0)) < float(need):
            return {**out, "status": UNCERTAIN,
                    "reason": f"classifier {probs.get(win, 0.0):.2f} for {win} below its class threshold {float(need):.2f}"}
    ranked = sorted(probs.values(), reverse=True)
    if len(ranked) > 1 and ranked[0] - ranked[1] < AMBIGUITY_MARGIN:   # the classifier itself cannot tell them apart:
        second = sorted(probs, key=probs.get)[-2]                      # the detector's vote must not decide it
        return {**out, "status": UNCERTAIN,
                "reason": f"classifier ambiguous between {top} ({probs[top]:.2f}) and {second} "
                          f"({probs[second]:.2f}) - not decided"}
    if post[win] < mi:
        return {**out, "status": UNCERTAIN,
                "reason": f"combined evidence {post[win]:.2f} for {win} below the calibrated minimum {mi:.2f}"}
    if win == det_label:
        if top == det_label:
            return {**out, "status": VERIFIED, "reason": f"detector and classifier agree ({post[win]:.2f})"}
        return {**out, "status": KEPT, "reason": f"classifier preferred {top} ({probs[top]:.2f}); combined evidence "
                                                 f"keeps the detector's {det_label} ({post[win]:.2f})"}
    if float(probs.get(win, 0.0)) < mc:
        return {**out, "status": UNCERTAIN,
                "reason": f"evidence points to {win} but the classifier is only {probs.get(win, 0.0):.2f} sure "
                          f"(minimum {mc:.2f} to change the detector's class)"}
    return {**out, "status": CORRECTED, "final_class": win,
            "reason": f"{det_label} -> {win}: classifier {probs[win]:.2f}, combined {post[win]:.2f}"}


AMBIGUITY_MARGIN = 0.15          # the classifier's top label must lead its runner-up by this to confirm / correct
CLASS_PRECISION = 0.95
CLASS_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)


def class_thresholds(samples, labels, precision=CLASS_PRECISION, grid=CLASS_GRID):
    """Per class: the lowest classifier confidence at which ITS predictions of that class were >= `precision` correct
    on the validation samples (the classifier's top label among the group; detector-matched crops). None = the class
    never reached it - its identity is then never accepted from the classifier (UNCERTAIN)."""
    out, detail = {}, {}
    for c in labels:
        rows = []
        for s in samples:
            pr = {k: v for k, v in (s.get("probs") or {}).items() if k in labels}
            if not pr or s.get("truth") not in labels:
                continue
            top = max(pr, key=pr.get)
            if top == c:
                rows.append((pr[top], s["truth"] == c))
        thr = None
        for t in grid:
            kept = [ok for p, ok in rows if p >= t]
            if kept and sum(kept) / len(kept) >= precision:
                thr = t
                break
        out[c] = thr
        detail[c] = {"predicted": len(rows), "correct": sum(ok for _, ok in rows), "threshold": thr,
                     "reliable": len(rows) >= 30}
    return {"thresholds": out, "precision_target": precision, "detail": detail,
            "note": "validation only; fewer than 30 predictions of a class = an unreliable estimate"}


def route(detections, i, group_of, routing):
    """(routed?, reason) for detection i. group_of: {class: group index}."""
    d = detections[i]
    g = group_of.get(d["class_name"])
    if g is None:
        return False, "class not in a verification group"
    if routing.get("strategy", "group") == "group":
        return True, "class in a verification group"
    if float(d["conf"]) < float(routing["max_detector_conf"]):
        return True, f"detector confidence {float(d['conf']):.2f} < {float(routing['max_detector_conf']):.2f}"
    for j, o in enumerate(detections):
        if j != i and group_of.get(o["class_name"]) == g and o["class_name"] != d["class_name"] and \
                _iou(o["box"], d["box"]) >= float(routing.get("overlap_iou", 0.5)):
            return True, f"competing {o['class_name']} detection on the same object"
    return False, "unambiguous under the configured strategy"


class ProductVerifierHandle:
    """A product's classifier behind the specialist interface (vision_platform.specialists) so evaluation, image
    inspection and the live engine call it exactly like the existing specialists."""
    kind = "product_verifier"

    def __init__(self, cfg, version, record, weights_path, shape_dir=None):
        from ..adapters import get_adapter
        self.version, self.record = version, record
        self.shape, self.shape_error, self.shape_status = None, None, "off"
        sc = version.get("shape") or {}
        if sc.get("enabled"):
            from . import shape_verifier as sv
            if not (cfg.get("verification") or {}).get("shape_verification", True):
                self.shape_status = "off (platform setting verification.shape_verification = false)"
            else:
                try:
                    if shape_dir is None:
                        raise sv.ShapeProfileError("no shape profile directory")
                    self.shape = sv.from_config(sc, shape_dir)
                    self.shape_status = f"on (profile {sc['profile']}, veto below {self.shape.veto_below})"
                except sv.ShapeProfileError as e:      # configured but unusable: reported, never silently skipped
                    self.shape_error = f"shape verification unavailable: {e}"
                    self.shape_status = self.shape_error
        self.groups = [list(g["classes"]) for g in version["groups"]]
        self.group_of = {c: i for i, g in enumerate(self.groups) for c in g}
        self.routing, self.fusion = dict(version["routing"]), dict(version["fusion"])
        self.uncertain_policy = version.get("uncertain_policy", "uncertain")
        self.reject_label = record.get("reject_label")
        self.reject_policy = version.get("reject_policy", "uncertain")
        # an EXPERIMENTAL classifier (no independent evidence) may confirm or flag - it never relabels a detection
        # and never suppresses one: its CORRECTED becomes UNCERTAIN (needs review), its rejections only flag
        self.experimental = bool(record.get("experimental"))
        if self.experimental:
            self.reject_policy = "uncertain"
        self.lock = threading.Lock()
        self.predictor, self.labels = None, []
        from ..specialists import CallTimes
        self.timer = CallTimes()
        try:
            ad = get_adapter(record["adapter"])
            self.predictor = ad.load({**record, "classes": record.get("classes") or []}, weights_path,
                                     cfg["inference"])
            self.labels = list(self.predictor.names)
            missing = [c for g in self.groups for c in g if c not in self.labels]
            if missing:
                raise VerificationError(f"classifier has no output for {', '.join(missing)}")
            self.status = f"loaded {record['name']} ({record['id']}, classes {', '.join(self.labels)})"
        except Exception as e:
            self.predictor = None
            self.status = f"unavailable: {type(e).__name__}: {e}"

    @property
    def available(self):
        return self.predictor is not None

    @property
    def size(self):
        """Classifier input size (POC2's live engine reports it next to latency())."""
        return int((getattr(self.predictor, "pre", None) or {}).get("imgsz") or
                   (self.record.get("preprocessing") or {}).get("imgsz") or 0)

    def latency(self):
        return self.timer.latency()

    def targets(self):
        return list(self.group_of)

    def family_of(self, class_name, bindings=None):
        return class_name if class_name in self.group_of else None

    def classify_box(self, img, box):
        with self.lock:
            p = self.predictor.classify_crops(img, [box])[0]
        if p is None:
            return None, {}
        probs = {k: float(v) for k, v in zip(self.labels, p)}
        return max(probs, key=probs.get), probs

    def apply(self, cfg, img, detections, required=None, bindings=None):
        """-> (final detections, trace, number of crops classified, error | None). Box, existence confidence and the
        number of detections are never changed; identity follows decide()."""
        final = [dict(d) for d in detections]
        trace = [{"yolo_class": d["class_name"], "yolo_conf": round(float(d["conf"]), 4),
                  "final_class": d["class_name"], "final_conf": round(float(d["conf"]), 4), "spec_label": None,
                  "spec_conf": None, "spec_p3": None, "spec_unmapped": False, "verification": NOT_ROUTED,
                  "verify_reason": None, "group": None, "classifier_probs": None, "posterior": None, "shape": None}
                 for d in detections]
        todo = []
        for i in range(len(detections)):
            ok, why = route(detections, i, self.group_of, self.routing)
            trace[i]["verify_reason"] = why
            if ok:
                todo.append(i)
        if not todo:
            return final, trace, 0, None
        if not self.available:
            return final, trace, 0, f"identity verification unavailable ({self.status})"
        t0 = time.perf_counter()
        try:
            with self.lock:
                probs = self.predictor.classify_crops(img, [detections[i]["box"] for i in todo])
        except Exception as e:
            for i in todo:
                trace[i].update(verification=UNCERTAIN, verify_reason=f"classifier error ({type(e).__name__})")
                final[i]["identity_uncertain"] = self.uncertain_policy == "uncertain"
            return final, trace, 0, f"identity verification error on this image ({type(e).__name__})"
        self.timer.add((time.perf_counter() - t0) * 1000)
        ms = (time.perf_counter() - t0) * 1000 / len(todo)
        for i, p in zip(todo, probs):
            d = detections[i]
            g = self.groups[self.group_of[d["class_name"]]]
            allp = None if p is None else {k: float(v) for k, v in zip(self.labels, p)}
            t = trace[i]
            if is_rejected(allp, g, self.reject_label, self.fusion["min_classifier_conf"]):
                t.update(verification=REJECTED, group=list(g), classifier_probs={k: round(v, 4) for k, v in allp.items()},
                         spec_label=self.reject_label, spec_conf=round(allp[self.reject_label], 4), verify_ms=round(ms, 2),
                         verify_reason=f"classifier: not a packet of the group ({self.reject_label} "
                                       f"{allp[self.reject_label]:.2f}) - {self.reject_policy}")
                final[i]["verification"] = REJECTED
                if self.reject_policy == "suppress":                  # never counts / locks; still traced
                    final[i]["conf"] = 0.0
                    t["final_conf"] = 0.0
                else:
                    final[i]["identity_uncertain"] = True
                continue
            sp = group_probs(allp, g)                                 # the group's labels only
            r = decide(g, d["class_name"], float(d["conf"]), sp, self.fusion)
            if getattr(self, "experimental", False) and r["status"] == CORRECTED:
                r = {**r, "status": UNCERTAIN, "final_class": d["class_name"],
                     "reason": f"EXPERIMENTAL classifier disagrees ({r['reason']}) - flagged for review, never "
                               "relabeled (approve a classifier with independent evidence to allow corrections)"}
            if getattr(self, "shape", None) is not None and r["status"] in (VERIFIED, KEPT, CORRECTED) and \
                    r["final_class"] in self.shape.classes:
                r = self._shape_vote(img, d, r, t)
            t.update(verification=r["status"], verify_reason=r["reason"], group=list(g),
                     classifier_probs=sp and {k: round(v, 4) for k, v in sp.items()}, posterior=r["posterior"],
                     spec_label=r["classifier_label"], spec_conf=r["classifier_conf"], verify_ms=round(ms, 2))
            if r["status"] == UNCERTAIN:
                final[i]["identity_uncertain"] = self.uncertain_policy == "uncertain"
                final[i]["verification"] = UNCERTAIN
                continue
            final[i] = {**d, "class_name": r["final_class"], "conf": float(r["posterior"]),
                        "verification": r["status"]}
            t.update(final_class=r["final_class"], final_conf=r["posterior"])
        return final, trace, len(todo), None

    def _shape_vote(self, img, d, r, t):
        """Independent OpenCV shape check of an identity the detector + classifier established: keeps it (CONFIRMED_x)
        or withdraws it (UNCERTAIN / INVALID_CROP -> the detector's class, identity uncertain). Never picks a class."""
        from .shape_verifier import fuse
        s = self.shape.check(img, d["box"], r["final_class"])
        out, why = fuse(r["status"], r["final_class"], s, self.shape.require_support)
        t["shape"] = {"outcome": out, "status": s["status"], "looks_like": s["looks_like"], "probs": s["probs"],
                      "reason": why, "ms": s.get("ms")}
        if out.startswith("CONFIRMED"):
            return r
        return {**r, "status": UNCERTAIN, "final_class": d["class_name"], "reason": f"{r['reason']} | {why}"}

    def engine_hook(self, pipe, bindings=None, gate=None):
        """POC2 live pipeline: per-frame identity verification (instance attribute; POC2 code unchanged). An
        UNCERTAIN identity keeps the detector's class in the live engine (its temporal identity voting decides)."""
        import packet_vision.products as products
        handle = self
        pipe.specialist = self
        pipe.specialist_status = self.status
        pipe.platform_verifier = self                         # its own labels on the overlay (live_engine)
        if getattr(pipe, "platform_cycle", None) is not None:
            pipe.platform_cycle.reject_policy = self.reject_policy

        def apply(frame, dets):
            cn = products.CLASS_NAMES
            ds = [{"class_name": cn[d.cls], "conf": float(d.conf), "box": [float(v) for v in d.box]} for d in dets]
            final, trace, n, err = handle.apply(None, frame, ds)
            rows = getattr(pipe, "platform_frame_verification", None)
            if rows is not None:                                  # per-detection outcome for the cycle state / log
                rows.extend({"t": getattr(pipe, "platform_t", None), "box": x["box"], "class": x["class_name"],
                             "conf": round(float(x["conf"]), 4), "verification": t["verification"],
                             "reason": t.get("verify_reason"), "label": t.get("spec_label"),
                             "label_conf": t.get("spec_conf"), "shape": t.get("shape")}
                            for x, t in zip(ds, trace) if t["verification"] != NOT_ROUTED)
            for d, f, t in zip(dets, final, trace):
                if t["verification"] == REJECTED and handle.reject_policy == "suppress":
                    d.conf = 0.0                                      # below every threshold: never locks
                if t["verification"] in (VERIFIED, CORRECTED, KEPT):
                    if f["class_name"] not in cn:
                        cn.append(f["class_name"])
                    d.cls = cn.index(f["class_name"])
                    d.conf = float(f["conf"]) if gate is None else gate(float(t["yolo_conf"]), float(f["conf"]))
                if t["verification"] != NOT_ROUTED:
                    from ..specialists import live_spec
                    d.spec = live_spec(t, verification=t["verification"])
            if err:
                pipe.specialist_errors += 1
            return n
        pipe._apply_specialist = apply


# ==================================================================== service
class VerificationService:
    def __init__(self, ws, cfg, catalog, datasets, models, specialists, model_cache=None):
        self.ws, self.cfg, self.catalog, self.datasets = ws, cfg, catalog, datasets
        self.models, self.specialists, self.model_cache = models, specialists, model_cache
        self.dir = ws.root / "verification"
        for d in ("configs", "crop_datasets", "calibrations"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)
        self._handles = {}
        self.training = None                                   # set by the platform (TrainingService)

    @property
    def vcfg(self):
        return self.cfg["verification"]

    # ---------------------------------------------------------------- classifiers of a product
    def classifiers(self, pid=None, vid=None):
        out = [x for x in self.specialists.list() if x.get("purpose") == PURPOSE]
        return [x for x in out if (pid is None or x.get("product_id") == pid) and (vid is None or x.get("variant_id") == vid)]

    def class_map(self, pid, vid, classes):
        """Ordered class map of a group: platform class name + the variant's packet type id (identity by record)."""
        pts = {p["class_name"]: p for p in self.catalog.variant_packet_types(pid, vid)}
        return [{"index": i, "class_name": c, "packet_type_id": (pts.get(c) or {}).get("id"),
                 "code": (pts.get(c) or {}).get("code", c)} for i, c in enumerate(classes)]

    def classifier_problems(self, rec, pid, vid, classes, for_activation=True):
        """Why classifier `rec` cannot verify `classes` of this product variant ([] = compatible)."""
        out = []
        if rec is None:
            return ["no classifier selected"]
        if rec.get("purpose") != PURPOSE:
            out.append(f"{rec['id']} is not a product verification classifier")
        if (rec.get("product_id"), rec.get("variant_id")) != (pid, vid):
            out.append(f"{rec['id']} was trained for another product / variant "
                       f"({rec.get('product_id')}/{rec.get('variant_id')})")
        rej = rec.get("reject_label")
        if rej and rej in classes:
            out.append(f"reject label {rej!r} is also a product class")
        if set(rec.get("classes") or []) - ({rej} if rej else set()) != set(classes):
            out.append(f"class map {rec.get('classes')} does not equal the group {sorted(classes)}")
        cur = {x["class_name"]: x["packet_type_id"] for x in self.class_map(pid, vid, classes)}
        for x in rec.get("class_map") or []:
            if x["class_name"] in cur and x.get("packet_type_id") != cur[x["class_name"]]:
                out.append(f"{x['class_name']}: packet type changed since training ({x.get('packet_type_id')} -> "
                           f"{cur[x['class_name']]})")
        if not rec.get("preprocessing"):
            out.append("preprocessing (input size, crop margin, normalisation) not recorded")
        w = self.specialists.weights_path(rec["id"])
        if not w.exists():
            out.append("classifier weights missing")
        elif hashlib.md5(w.read_bytes(), usedforsecurity=False).hexdigest() != rec.get("md5"):
            out.append("classifier weights changed on disk (md5 differs from the registry)")
        if for_activation and rec.get("status") != "approved":
            out.append(f"classifier is {rec.get('status')} - only an approved classifier can be activated")
        return out

    # ---------------------------------------------------------------- configuration (versioned)
    def _cfg_path(self, pid, vid):
        return self.dir / "configs" / f"{pid}__{vid}.json"

    def config(self, pid, vid):
        return read_json(self._cfg_path(pid, vid), {"product_id": pid, "variant_id": vid, "versions": [],
                                                     "active": None})

    def required(self, pid, vid):
        """True when this product's inspection must NOT run without its identity verification (then a detector the
        verification was not calibrated for cannot be deployed / inspected). False (default): detector-only."""
        return bool(self.config(pid, vid).get("required"))

    def set_required(self, pid, vid, required, reason):
        if not str(reason or "").strip():
            raise VerificationError("a reason is required")
        self.catalog.get_variant(pid, vid)
        c = self.config(pid, vid)
        c["required"] = bool(required)
        c.setdefault("history", []).append({"action": "required" if required else "optional", "reason": str(reason),
                                            "by": current_user(), "at": now_iso()})
        write_json(self._cfg_path(pid, vid), c)
        self.ws.audit("verification.required", f"{pid}/{vid}", required=bool(required), reason=reason)
        return self.status(pid, vid)

    def active(self, pid, vid):
        c = self.config(pid, vid)
        if c["active"] is None:
            return None
        v = next((x for x in c["versions"] if x["version"] == c["active"]), None)
        return v if v and v.get("enabled") else None

    def normalize(self, pid, vid, proposal):
        """Proposal -> a complete configuration body (validated, nothing product-specific assumed)."""
        self.catalog.get_variant(pid, vid)
        vcls = set(self.catalog.variant_classes(pid, vid))
        groups = []
        for g in proposal.get("groups") or []:
            cl = list(dict.fromkeys(g.get("classes") or []))
            if len(cl) < 2:
                raise VerificationError("a verification group needs at least 2 classes of the product")
            bad = [c for c in cl if c not in vcls]
            if bad:
                raise VerificationError(f"not classes of this product variant: {', '.join(bad)}")
            groups.append({"name": g.get("name") or " / ".join(cl), "classes": cl})
        seen = [c for g in groups for c in g["classes"]]
        if len(seen) != len(set(seen)):
            raise VerificationError("a class can belong to one verification group only")
        enabled = bool(proposal.get("enabled"))
        if enabled and not groups:
            raise VerificationError("select the look-alike classes to verify")
        routing = {"strategy": "group", "max_detector_conf": 0.0, "overlap_iou": 0.5, **(proposal.get("routing") or {})}
        if routing["strategy"] not in STRATEGIES:
            raise VerificationError(f"routing strategy must be one of {', '.join(STRATEGIES)}")
        fusion = {"w_det": 1.0, **(proposal.get("fusion") or {})}
        pol = proposal.get("uncertain_policy", "uncertain")
        if pol not in UNCERTAIN_POLICIES:
            raise VerificationError(f"uncertain_policy must be one of {', '.join(UNCERTAIN_POLICIES)}")
        rpol = proposal.get("reject_policy", "uncertain")
        if rpol not in REJECT_POLICIES:
            raise VerificationError(f"reject_policy must be one of {', '.join(REJECT_POLICIES)}")
        if enabled:
            for k in ("w_spec", "min_identity_conf", "min_classifier_conf"):
                if fusion.get(k) is None:
                    raise VerificationError(f"fusion.{k} is not set - calibrate the classifier on validation data first")
        from .shape_verifier import ShapeProfileError, normalize_config
        try:
            shape = normalize_config(proposal.get("shape"), seen)
        except ShapeProfileError as e:
            raise VerificationError(str(e))
        return {"enabled": enabled, "groups": groups, "detection_model_id": proposal.get("detection_model_id"),
                "classifier_id": proposal.get("classifier_id"), "routing": routing, "fusion": fusion,
                "uncertain_policy": pol, "reject_policy": rpol, "calibration_id": proposal.get("calibration_id"),
                "shape": shape}

    @property
    def shape_dir(self):
        return self.dir / "shape_profiles"

    def shape_problems(self, body, classes):
        """Why the configuration's OpenCV shape check cannot run ([] = it can, or it is off)."""
        sc = body.get("shape") or {}
        if not sc.get("enabled"):
            return []
        from .shape_verifier import ShapeProfileError, load_profile
        try:
            prof = load_profile(self.shape_dir / f"{sc['profile']}.json")
        except ShapeProfileError as e:
            return [f"shape: {e}"]
        extra = [c for c in prof["classes"] if c not in classes]
        return [f"shape profile classes {', '.join(extra)} are not verified by this configuration's groups"] if extra \
            else []

    def check(self, pid, vid, body, for_activation=True):
        """All reasons a configuration cannot be ACTIVE ([] = it can)."""
        if not body["enabled"]:
            return []
        out = []
        classes = [c for g in body["groups"] for c in g["classes"]]
        try:
            rec = self.specialists.get(body["classifier_id"]) if body.get("classifier_id") else None
        except Exception:
            rec = None
            out.append(f"unknown classifier {body.get('classifier_id')}")
        out += self.classifier_problems(rec, pid, vid, classes, for_activation) if rec or not out else []
        if body.get("detection_model_id"):
            try:
                m = self.models.get_model(body["detection_model_id"])
                out += [f"detection model: {x}" for x in self.models.compatibility(m, classes, "detection")]
            except Exception:
                out.append(f"unknown detection model {body['detection_model_id']}")
        else:
            out.append("no source detection model selected")
        out += self.shape_problems(body, classes)
        if for_activation:
            cal = self.get_calibration(body["calibration_id"]) if body.get("calibration_id") else None
            if cal is None:
                out.append("not calibrated: calibrate the thresholds on validation data before activating")
            elif cal["classifier_id"] != body["classifier_id"] or (cal["product_id"], cal["variant_id"]) != (pid, vid):
                out.append("the calibration belongs to another classifier / product")
            if rec is not None and not out:
                h = ProductVerifierHandle(self.cfg, {**body, "version": 0}, rec, self.specialists.weights_path(rec["id"]),
                                          self.shape_dir)
                if not h.available:
                    out.append(f"classifier does not load: {h.status}")
                if h.shape_error:
                    out.append(h.shape_error)
        return out

    def save(self, pid, vid, proposal, reason, activate=True):
        """New configuration version. activate=True makes it the active one only if every check passes (the backend
        decides - the UI only shows what is returned)."""
        if not str(reason or "").strip():
            raise VerificationError("a reason is required")
        body = self.normalize(pid, vid, proposal)
        problems = self.check(pid, vid, body, for_activation=True) if activate else []
        if problems:
            raise VerificationError("cannot activate: " + "; ".join(problems))
        c = self.config(pid, vid)
        n = (max([x["version"] for x in c["versions"]] or [0])) + 1
        ver = {**body, "version": n, "created_at": now_iso(), "created_by": current_user(), "reason": str(reason)}
        c["versions"].append(ver)
        if activate:
            c["active"] = n
        c.setdefault("history", []).append({"action": "activate" if activate else "save", "version": n,
                                            "reason": str(reason), "by": current_user(), "at": now_iso()})
        write_json(self._cfg_path(pid, vid), c)
        self._handles.pop((pid, vid), None)
        self.ws.audit("verification.config", f"{pid}/{vid}", version=n, enabled=body["enabled"], activated=activate,
                      classifier=body.get("classifier_id"), reason=reason)
        return ver

    def activate_version(self, pid, vid, version, reason):
        """Make an earlier version active again (rollback) - re-checked against today's records."""
        if not str(reason or "").strip():
            raise VerificationError("a reason is required")
        c = self.config(pid, vid)
        ver = next((x for x in c["versions"] if x["version"] == int(version)), None)
        if ver is None:
            raise VerificationError(f"unknown configuration version {version}")
        problems = self.check(pid, vid, ver)
        if problems:
            raise VerificationError("cannot activate: " + "; ".join(problems))
        c["active"] = ver["version"]
        c.setdefault("history", []).append({"action": "rollback", "version": ver["version"], "reason": str(reason),
                                            "by": current_user(), "at": now_iso()})
        write_json(self._cfg_path(pid, vid), c)
        self._handles.pop((pid, vid), None)
        self.ws.audit("verification.rollback", f"{pid}/{vid}", version=ver["version"], reason=reason)
        return ver

    def disable(self, pid, vid, reason):
        cur = self.active(pid, vid) or {}
        return self.save(pid, vid, {**{k: cur.get(k) for k in ("groups", "detection_model_id", "classifier_id",
                                                                 "routing", "fusion", "uncertain_policy",
                                                                 "reject_policy", "calibration_id", "shape")
                                       if cur.get(k) is not None},
                                    "enabled": False}, reason, activate=True)

    def handle_for(self, pid, vid, body=None):
        """(handle | None, info). body=None -> the ACTIVE configuration. A configured but unloadable classifier
        returns info["error"] (callers block; nothing falls back to YOLO-only or to another product)."""
        ver = body or self.active(pid, vid)
        if ver is None or not ver.get("enabled"):
            return None, {"mode": "YOLO only", "version": None, "error": None}
        key = (pid, vid, ver.get("version"), ver.get("classifier_id"), repr(ver.get("fusion")), repr(ver.get("routing")),
               ver.get("reject_policy"), repr(ver.get("shape")))
        shape_on = bool((ver.get("shape") or {}).get("enabled"))
        info = {"mode": "YOLO + MobileNet verification" + (" + OpenCV shape" if shape_on else ""),
                "version": ver.get("version"), "classifier_id": ver.get("classifier_id"), "groups": ver["groups"],
                "error": None}
        try:
            rec = self.specialists.get(ver["classifier_id"])
        except Exception as e:
            return None, {**info, "error": f"configured classifier unavailable: {e}"}
        classes = [c for g in ver["groups"] for c in g["classes"]]
        probs = self.classifier_problems(rec, pid, vid, classes, for_activation=body is None)
        if probs:
            return None, {**info, "error": "identity verification blocked: " + "; ".join(probs)}
        if key not in self._handles:
            self._handles[key] = ProductVerifierHandle(self.cfg, ver, rec, self.specialists.weights_path(rec["id"]),
                                                       self.shape_dir)
        h = self._handles[key]
        if not h.available:
            return None, {**info, "error": f"identity verification blocked: {h.status}"}
        if h.shape_error:                                 # configured shape check unusable: blocked, never skipped
            return None, {**info, "error": f"identity verification blocked: {h.shape_error}"}
        info["classifier"] = {k: rec.get(k) for k in ("id", "name", "md5", "status")}
        info["shape"] = h.shape_status
        return h, info

    def status(self, pid, vid):
        c = self.config(pid, vid)
        act = self.active(pid, vid)
        h, info = self.handle_for(pid, vid) if act else (None, {"mode": "YOLO only", "error": None})
        return {"product_id": pid, "variant_id": vid, "mode": "YOLO only" if not act else info["mode"],
                "active": act, "active_version": c["active"], "error": info.get("error"),
                "required": bool(c.get("required")),
                "versions": c["versions"], "history": c.get("history", [])}

    # ---------------------------------------------------------------- crop dataset
    def build_crop_dataset(self, pid, vid, classes, dataset_version=None, pad=None, note="", reject_label=None,
                           detection_model_id=None, reject_min_conf=0.1):
        """Labelled crops of `classes` from a FROZEN detection dataset version of this variant: its splits (grouped
        by capture session) are kept, so no crop of a training image reaches validation / test. Labels are the
        version's annotation revisions - never changed here. Invalid crops are excluded and listed.
        reject_label (optional, needs detection_model_id): crops of that detector's FALSE detections (confidence >=
        reject_min_conf, IoU <= REJECT_MAX_IOU with every annotated box of any class) in the same images and splits -
        the non-packet things the detector really confuses, for an explicit "not a packet" outcome."""
        self.catalog.get_variant(pid, vid)
        classes = list(dict.fromkeys(classes or []))
        if len(classes) < 2:
            raise VerificationError("select at least 2 look-alike classes")
        bad = [c for c in classes if c not in self.catalog.variant_classes(pid, vid)]
        if bad:
            raise VerificationError(f"not classes of this product variant: {', '.join(bad)}")
        reject_label = str(reject_label).strip() if reject_label else None
        det_model = None
        if reject_label:
            if reject_label in self.catalog.class_names() or reject_label in classes:
                raise VerificationError(f"reject label {reject_label!r} is a packet class - choose another name")
            if not detection_model_id:
                raise VerificationError("reject crops need the detection model whose false detections they are")
            det_model = self.model_cache.get(detection_model_id)
        vs = [v for v in self.datasets.versions_of((pid, vid)) if (v.get("task_type") or "detection") == "detection"]
        if dataset_version is not None:
            vs = [v for v in vs if int(v["version"]) == int(dataset_version)]
        if not vs:
            raise VerificationError("no detection dataset version of this product variant - create one in Datasets")
        v = vs[-1]
        miss = [c for c in classes if c not in v["classes"]]
        if miss:
            raise VerificationError(f"dataset v{v['version']} has no class {', '.join(miss)}")
        pad = float(self.vcfg["training"]["pad"] if pad is None else pad)
        if not 0.0 <= pad <= 0.5:
            raise VerificationError("crop margin must be between 0 and 0.5 x box size")
        cc = self.vcfg["crops"]
        from .inference import read_image
        crops, excluded, groups = [], [], {"train": set(), "val": set(), "test": set()}
        for item in v["images"]:
            sp = item["split"]
            if sp not in groups:
                continue
            a = self.datasets.version_annotation(item) or {}
            every = a.get("boxes") or []
            boxes = [b for b in every if b["class_name"] in classes]
            if not boxes and not (det_model and a.get("status") in ("annotated", "negative")):
                continue
            m = self.datasets.get_meta(item["id"])
            img = read_image(self.datasets.root / "images" / m["file"])
            sess = self.datasets.session_of(m)
            groups[sp].add(sess)
            rows = [(b["class_name"], [b["x1"], b["y1"], b["x2"], b["y2"]], None) for b in boxes]
            if det_model is not None:                    # reviewed images only: an unannotated packet is never "reject"
                gts = [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in every]
                rows += [(reject_label, d["box"], round(float(d["conf"]), 4)) for d in det_model.predict(img)
                         if float(d["conf"]) >= float(reject_min_conf)
                         and max((_iou(d["box"], g) for g in gts), default=0.0) <= REJECT_MAX_IOU]
            for k, (cname, box, dconf) in enumerate(rows):
                why = crop_problem(img, box, pad, int(cc["min_side_px"]), float(cc["min_std"]))
                rec = {"image_id": item["id"], "box_index": k, "class_name": cname, "split": sp,
                       "box": [round(float(x), 1) for x in box]}
                if dconf is not None:
                    rec.update(source="detector false detection", detector_conf=dconf)
                if why:
                    excluded.append({**rec, "reason": why})
                    continue
                crops.append({**rec, "id": f"{item['id']}#{k}", "sha1": item.get("sha1"),
                              "annotation_revision": item.get("annotation_revision"), "session": sess,
                              "verified_session": self.datasets._known_provenance(m)})   # inferred != verified
        leak = sorted((groups["train"] & groups["val"]) | (groups["train"] & groups["test"]) |
                      (groups["val"] & groups["test"]))
        unverified = sum(1 for c in crops if not c["verified_session"])
        labels = classes + ([reject_label] if reject_label else [])
        counts = {sp: {c: sum(1 for x in crops if x["split"] == sp and x["class_name"] == c) for c in labels}
                  for sp in ("train", "val", "test")}
        cmap = self.class_map(pid, vid, classes)
        if reject_label:
            cmap.append({"index": len(classes), "class_name": reject_label, "packet_type_id": None,
                         "code": reject_label, "reject": True})
        cid = new_id("cds")
        ds = {"id": cid, "product_id": pid, "variant_id": vid, "label": self.catalog.variant_label(pid, vid),
              "classes": classes, "reject_label": reject_label, "class_map": cmap,
              "reject_source": {"detection_model_id": detection_model_id, "min_conf": reject_min_conf,
                                "max_iou_with_annotations": REJECT_MAX_IOU} if reject_label else None,
              "source": {"dataset_version": v["version"], "split_revision": v.get("split_revision"),
                         "class_map": v.get("class_map")},
              "crop": {"pad": pad, "min_side_px": int(cc["min_side_px"]), "min_std": float(cc["min_std"]),
                       "from": "annotated boxes of the frozen version (annotation revision recorded per crop)"},
              "counts": counts, "excluded": excluded, "crops": crops,
              "independence": {"session_leakage": leak, "crops_without_session": unverified,
                               "verified": not leak and unverified == 0,
                               "note": ("capture sessions are disjoint between train / val / test" if not leak and
                                        not unverified else
                                        f"{unverified} crop(s) come from images whose capture session is not recorded "
                                        "(inferred from capture times / video names) - their independence cannot be "
                                        "verified" if not leak else
                                        f"capture sessions shared between splits: {', '.join(leak[:5])}")},
              "note": note, "created_at": now_iso(), "created_by": current_user()}
        write_json(self.dir / "crop_datasets" / f"{cid}.json", ds)
        self.ws.audit("verification.crop_dataset", cid, product=pid, variant=vid, classes=classes,
                      dataset_version=v["version"], crops=len(crops), excluded=len(excluded))
        return ds

    def get_crop_dataset(self, cid):
        ds = read_json(self.dir / "crop_datasets" / f"{cid}.json")
        if ds is None:
            raise VerificationError(f"unknown crop dataset {cid}")
        return ds

    def list_crop_datasets(self, pid=None, vid=None):
        out = []
        for f in sorted((self.dir / "crop_datasets").glob("cds_*.json")):
            d = read_json(f) or {}
            if d and (pid is None or d["product_id"] == pid) and (vid is None or d["variant_id"] == vid):
                out.append({k: d[k] for k in ("id", "product_id", "variant_id", "label", "classes", "source", "crop",
                                              "counts", "independence", "created_at")} | {"excluded": len(d["excluded"])})
        return out

    def crop_jpeg(self, cid, idx, excluded=False, size=160):
        """JPEG of crop number `idx` (of the crops, or of the excluded boxes) for review - generated from the source
        image and the recorded box, exactly as the classifier sees it (margin included)."""
        import cv2
        from ..adapters.onnx_classifier import crop_box
        from .inference import read_image
        ds = self.get_crop_dataset(cid)
        rows = ds["excluded"] if excluded else ds["crops"]
        if not 0 <= int(idx) < len(rows):
            raise VerificationError(f"unknown crop {idx}")
        c = rows[int(idx)]
        img = read_image(self.datasets.root / "images" / self.datasets.get_meta(c["image_id"])["file"])
        cr = crop_box(img, c["box"], ds["crop"]["pad"])
        if cr is None:
            cr = np.full((size, size, 3), 200, np.uint8)
        s = size / max(cr.shape[:2])
        cr = cv2.resize(cr, (max(1, int(cr.shape[1] * s)), max(1, int(cr.shape[0] * s))))
        return cv2.imencode(".jpg", cr)[1].tobytes()

    def manifest_for_training(self, cid):
        """Train + validation crops ONLY (test crops are never handed to the trainer) with their source files."""
        ds = self.get_crop_dataset(cid)
        rows = []
        for c in ds["crops"]:
            if c["split"] not in ("train", "val"):
                continue
            m = self.datasets.get_meta(c["image_id"])
            rows.append({"path": str(self.datasets.root / "images" / m["file"]), "box": c["box"],
                         "label": labels_of(ds).index(c["class_name"]), "split": c["split"], "id": c["id"]})
        return ds, rows

    # ---------------------------------------------------------------- training
    def preflight(self, cid, params=None, experimental=False):
        """[{check, ok, message}] for training a classifier on crop dataset `cid`."""
        import importlib.util
        ds = self.get_crop_dataset(cid)
        t = {**self.vcfg["training"], **(params or {})}
        out = []
        add = lambda c, ok, msg: out.append({"check": c, "ok": bool(ok), "message": msg})   # noqa: E731
        miss = [m for m in ("torch", "torchvision", "onnxruntime", "onnx") if importlib.util.find_spec(m) is None]
        add("runtime", not miss, "torch / torchvision / ONNX available (CPU, offline)" if not miss else
            "missing Python package(s) " + ", ".join(miss))
        from ..adapters.mobilenet_verifier import pretrained_available
        ok, msg = pretrained_available(t["arch"])
        add("pretrained weights", ok, msg)
        need = int(t["min_train_crops_per_class"])
        low = [f"{c}: {ds['counts']['train'][c]}" for c in labels_of(ds) if ds["counts"]["train"][c] < need]
        add("training crops", not low, f"at least {need} training crops per class" if not low else
            f"fewer than {need} training crops: " + ", ".join(low))
        noval = [c for c in labels_of(ds) if ds["counts"]["val"][c] == 0]
        add("validation crops", not noval, "every class has validation crops (model selection)" if not noval else
            "no validation crop of " + ", ".join(noval))
        leak = bool(ds["independence"]["session_leakage"])
        if leak and experimental:                         # measurement only: marked EXPERIMENTAL, never approvable
            add("session independence", True, "EXPERIMENTAL: " + ds["independence"]["note"] + " - the classifier is "
                "marked experimental; its validation / test crops share sessions with training, never approvable")
        else:
            add("session independence", not leak, ds["independence"]["note"])
        if self.training is not None:
            add("no other job", self.training.running_job() is None, "no training job running" if
                self.training.running_job() is None else "another training job is running")
        from . import resources
        rp = resources.preflight(self.cfg, "classifier_training", {"batch": t["batch"], "imgsz": t["imgsz"]})
        for c in rp["checks"]:
            if c["level"] == "blocker":
                add(c["check"], False, c["message"] + (f" - reduced configuration: batch {rp['reduced']['batch']}"
                                                       if rp["reduced"] else ""))
            elif c["check"] == "memory":
                add(c["check"], True, c["message"])
        return out, t

    def start_training(self, cid, params=None, name=None, experimental=False):
        checks, t = self.preflight(cid, params, experimental=experimental)
        bad = [c for c in checks if not c["ok"]]
        if bad:
            raise VerificationError("; ".join(f"{c['check']}: {c['message']}" for c in bad))
        ds, rows = self.manifest_for_training(cid)
        exp = (f"crop dataset {cid}: {ds['independence']['note']}" if experimental and
               ds["independence"]["session_leakage"] else None)
        return self.training.start_verifier(ds, rows, t, name or f"{ds['label']} identity classifier "
                                                                 f"({' / '.join(x['code'] for x in ds['class_map'])})",
                                            experimental=exp)

    # ---------------------------------------------------------------- calibration (validation crops only)
    def get_calibration(self, cal_id):
        return read_json(self.dir / "calibrations" / f"{cal_id}.json")

    def calibration_samples(self, cid, classifier_id, detection_model_id, split="val"):
        """YOLO detections of the crop dataset's source images of `split` that a group class covers, matched to the
        ground truth (IoU >= acceptance.iou): detector class / confidence, the classifier's group probabilities and
        the true class (None = false detection)."""
        if split == "test":
            raise VerificationError("test data is never used for calibration")
        from .inference import read_image
        ds = self.get_crop_dataset(cid)
        rec = self.specialists.get(classifier_id)
        probs = self.classifier_problems(rec, ds["product_id"], ds["variant_id"], ds["classes"], for_activation=False)
        if probs:
            raise VerificationError("; ".join(probs))
        h = ProductVerifierHandle(self.cfg, {"groups": [{"classes": ds["classes"]}], "routing": {"strategy": "group"},
                                             "fusion": {}}, rec, self.specialists.weights_path(rec["id"]))
        if not h.available:
            raise VerificationError(h.status)
        model = self.model_cache.get(detection_model_id)
        v = self.datasets.get_version(ds["source"]["dataset_version"])
        thr_iou, conf = float(self.cfg["acceptance"]["iou"]), float(self.cfg["acceptance"]["conf"])
        out = []
        for item in v["images"]:
            if item["split"] != split:
                continue
            gt = [b for b in (self.datasets.version_annotation(item) or {}).get("boxes") or []]
            img = read_image(self.datasets.root / "images" / self.datasets.get_meta(item["id"])["file"])
            dets = [d for d in model.predict(img) if d["conf"] >= min(conf, float(self.cfg["inference"]["min_conf"]))]
            for i, d in enumerate(dets):
                if d["class_name"] not in ds["classes"]:
                    continue
                best = max(((_iou(d["box"], [b["x1"], b["y1"], b["x2"], b["y2"]]), b["class_name"]) for b in gt),
                           default=(0.0, None))
                truth = best[1] if best[0] >= thr_iou else None
                _, p = h.classify_box(img, d["box"])
                comp = any(j != i and o["class_name"] in ds["classes"] and o["class_name"] != d["class_name"] and
                           _iou(o["box"], d["box"]) >= float(self.vcfg["calibration"]["overlap_iou"])
                           for j, o in enumerate(dets))
                out.append({"image_id": item["id"], "det": d["class_name"], "conf": float(d["conf"]), "truth": truth,
                            "probs": {k: v_ for k, v_ in p.items() if k in labels_of(ds)} if p else None,
                            "competitor": comp})
        return ds, out

    @staticmethod
    def simulate(samples, labels, routing, fusion, reject_label=None):
        """Identity outcome of a configuration on calibration samples. Identity errors count only samples with a
        true group class; false detections (truth None) count apart: flagged by the reject label or silent."""
        r = {"n": 0, "wrong": 0, "uncertain": 0, "corrected": 0, "broken": 0, "routed": 0, "yolo_wrong": 0,
             "rejected_true": 0, "false_detections": 0, "false_rejected": 0}
        for s in samples:
            routed = routing["strategy"] == "group" or s["conf"] < routing["max_detector_conf"] or s["competitor"]
            rej = routed and is_rejected(s["probs"], labels, reject_label, fusion["min_classifier_conf"])
            if s["truth"] not in labels:
                r["false_detections"] += 1
                r["false_rejected"] += rej
                continue
            r["n"] += 1
            r["yolo_wrong"] += s["det"] != s["truth"]
            if not routed:
                r["wrong"] += s["det"] != s["truth"]
                continue
            r["routed"] += 1
            if rej:                                    # a real packet called "not a packet": never silent, but lost
                r["rejected_true"] += 1
                r["uncertain"] += 1
                continue
            d = decide(labels, s["det"], s["conf"], group_probs(s["probs"], labels), fusion)
            if d["status"] == UNCERTAIN:
                r["uncertain"] += 1
                continue
            ok = d["final_class"] == s["truth"]
            r["wrong"] += not ok
            r["corrected"] += ok and s["det"] != s["truth"]
            r["broken"] += (not ok) and s["det"] == s["truth"]
        return r

    def calibrate(self, cid, classifier_id, detection_model_id):
        """Grid search over the configured space on VALIDATION samples: fewest silent identity errors, then fewest
        UNCERTAIN, then the simplest setting. The test split is not touched (verified later by the comparison)."""
        ds, samples = self.calibration_samples(cid, classifier_id, detection_model_id, "val")
        cc, labels = self.vcfg["calibration"], ds["classes"]
        routings = []
        for st in cc["strategies"]:
            if st == "group":
                routings.append({"strategy": "group", "max_detector_conf": 0.0, "overlap_iou": cc["overlap_iou"]})
            else:
                routings += [{"strategy": "ambiguous", "max_detector_conf": float(x), "overlap_iou": cc["overlap_iou"]}
                             for x in cc["ambiguous_max_detector_conf"]]
        table = []
        for ro in routings:
            for w in cc["w_spec"]:
                for mi in cc["min_identity_conf"]:
                    for mc in cc["min_classifier_conf"]:
                        fu = {"w_det": 1.0, "w_spec": float(w), "min_identity_conf": float(mi),
                              "min_classifier_conf": float(mc)}
                        r = self.simulate(samples, labels, ro, fu, ds.get("reject_label"))
                        table.append({"routing": ro, "fusion": fu, **r})
        # fewest silent identity errors, then fewest uncertain (incl. real packets rejected), then the most false
        # detections flagged by the reject label, then the simplest setting
        table.sort(key=lambda x: (x["wrong"], x["uncertain"], -x["false_rejected"], x["routing"]["strategy"] != "group",
                                  abs(x["fusion"]["w_spec"] - 1.0), x["fusion"]["min_identity_conf"]))
        per_cls = {c: sum(1 for s in samples if s["truth"] == c) for c in labels}
        n = sum(per_cls.values())
        sufficient = n >= int(cc["min_samples"]) and all(v >= int(cc["min_samples_per_class"]) for v in per_cls.values())
        best = table[0] if table else None
        class_min = class_thresholds(samples, labels)
        if best is not None:
            best = {**best, "fusion": {**best["fusion"], "class_min_conf": class_min["thresholds"]}}
        cal = {"id": new_id("cal"), "class_thresholds": class_min, "product_id": ds["product_id"], "variant_id": ds["variant_id"],
               "crop_dataset_id": cid, "classifier_id": classifier_id, "detection_model_id": detection_model_id,
               "split": "val", "dataset_version": ds["source"]["dataset_version"], "samples": n,
               "samples_per_class": per_cls, "false_detections": sum(1 for s in samples if s["truth"] not in labels),
               "sufficient": sufficient, "best": best, "top": table[:10],
               "yolo_only_errors": best and best["yolo_wrong"], "created_at": now_iso(), "created_by": current_user(),
               "note": "validation data only; verify on the independent test split with the comparison evaluation"}
        write_json(self.dir / "calibrations" / f"{cal['id']}.json", cal)
        self.ws.audit("verification.calibrate", cal["id"], classifier=classifier_id, samples=n, sufficient=sufficient)
        return cal

    def proposal_from_calibration(self, cal_id, uncertain_policy="uncertain", reject_policy="uncertain"):
        cal = self.get_calibration(cal_id)
        if cal is None or not cal.get("best"):
            raise VerificationError("calibration missing or without samples")
        ds = self.get_crop_dataset(cal["crop_dataset_id"])
        return {"enabled": True, "groups": [{"classes": ds["classes"]}], "detection_model_id": cal["detection_model_id"],
                "classifier_id": cal["classifier_id"], "routing": cal["best"]["routing"],
                "fusion": cal["best"]["fusion"], "uncertain_policy": uncertain_policy, "reject_policy": reject_policy,
                "calibration_id": cal_id}

    # ---------------------------------------------------------------- approval of a classifier
    def approve_classifier(self, sid, reason, evaluation):
        """A product classifier is approved by a person, and only on a comparison evaluation of THIS classifier on
        the product's held-out TEST data in which the fused pipeline has fewer identity errors in the group than
        YOLO alone and no class newly failing the detection acceptance rule."""
        rec = self.specialists.get(sid)
        if rec.get("purpose") != PURPOSE:
            raise VerificationError("not a product verification classifier")
        if rec["status"] != "candidate":
            raise VerificationError(f"classifier is {rec['status']}; only candidates can be approved")
        if rec.get("experimental"):
            raise VerificationError("the classifier is EXPERIMENTAL (trained on crops whose capture sessions are shared "
                                    "between splits) - it can never be approved; train it on independent sessions")
        if not str(reason or "").strip():
            raise VerificationError("a reason is required")
        cmp_ = (evaluation or {}).get("verification") or {}
        if (evaluation or {}).get("specialist_id") != sid or not cmp_:
            raise VerificationError("approval needs a comparison evaluation run with this classifier")
        if (evaluation.get("scope") or {}).get("splits") != ["test"]:
            raise VerificationError("approval needs the comparison on the independent TEST split only")
        verdict = (cmp_.get("comparison") or {}).get("verdict")
        if verdict != "improved":
            raise VerificationError(f"the comparison does not show an improvement without regression ({verdict})")
        rec["status"] = "approved"
        rec["decisions"].append({"action": "approve", "reason": str(reason), "evaluation_id": evaluation["id"],
                                 "by": current_user(), "at": now_iso()})
        write_json(self.specialists.dir / sid / "spec.json", rec)
        self.ws.audit("verification.classifier_approve", sid, reason=reason, evaluation_id=evaluation["id"])
        return rec


# ==================================================================== comparison (from a stored evaluation report)
def compare(report):
    """YOLO-only vs YOLO + verification on the SAME evaluated images of one report (detector-only metrics are computed
    from the same inference). Classifier crop metrics are kept apart from detection metrics."""
    from .. import acceptance_rules as AR
    ver = report.get("verification") or {}
    labels = [c for g in ver.get("groups") or [] for c in g["classes"]]
    det, fin = report.get("per_class_detector") or {}, report.get("per_class") or {}
    rows = []
    for c in labels:
        a, b = det.get(c) or {}, fin.get(c) or {}
        ra = AR.class_result(c, a.get("gt"), a.get("tp"), a.get("fp"))
        rb = AR.class_result(c, b.get("gt"), b.get("tp"), b.get("fp"))
        rows.append({"class": c, "yolo": {k: a.get(k) for k in ("gt", "tp", "fp", "fn", "precision", "recall")},
                     "fused": {k: b.get(k) for k in ("gt", "tp", "fp", "fn", "precision", "recall")},
                     "yolo_balance": ra["status"], "fused_balance": rb["status"],
                     "fp_change": (b.get("fp") or 0) - (a.get("fp") or 0),
                     "fn_change": (b.get("fn") or 0) - (a.get("fn") or 0)})
    cd, cf = report.get("confusion_detector") or {}, report.get("confusion") or {}
    pairs = []
    for x in labels:
        for y in labels:
            if x != y:
                pairs.append({"truth": x, "predicted": y, "yolo": int((cd.get(x) or {}).get(y, 0)),
                              "fused": int((cf.get(x) or {}).get(y, 0))})
    ey, ef = sum(p["yolo"] for p in pairs), sum(p["fused"] for p in pairs)
    # of the remaining identity errors: how many are FLAGGED (identity UNCERTAIN -> the inspection cannot PASS
    # silently) and how many are silent - reported apart, never counted as corrected
    flagged = sum(1 for x in report.get("per_image") or [] for o in x.get("outcomes") or []
                  if o.get("outcome") == "wrong_class" and o.get("gt") in labels and o.get("pred") in labels
                  and o.get("verification") == UNCERTAIN)
    regress = [r["class"] for r in rows if r["yolo_balance"] == "pass" and r["fused_balance"] != "pass"]
    worse = [r["class"] for r in rows if (r["fused"].get("tp") or 0) < (r["yolo"].get("tp") or 0)]
    if regress or worse or ef > ey:
        verdict = "regression"
    elif ef < ey:
        verdict = "improved"
    else:
        verdict = "no change"
    # object-level: the SAME ground-truth box under detector-only vs the verified pipeline (diagnose_image lists the
    # ground-truth boxes first, in the same order, for both) -> corrected vs newly introduced identity errors, and
    # missed detections (no overlapping prediction) kept apart from wrong classifications of existing detections
    objs = {c: {"yolo_missed": 0, "yolo_misclassified": 0, "fused_missed": 0, "fused_misclassified": 0,
                "corrected": 0, "introduced": 0} for c in labels}
    for x in report.get("per_image") or []:
        fus = [o for o in x.get("outcomes") or [] if o.get("outcome") != "false_positive"]
        det = [o for o in x.get("detector_outcomes") or [] if o.get("outcome") != "false_positive"]
        for a, b in zip(det, fus):
            c = b.get("gt")
            if c not in objs or a.get("gt") != c:
                continue
            o = objs[c]
            o["yolo_missed"] += a["outcome"] == "missed"
            o["yolo_misclassified"] += a["outcome"] == "wrong_class"
            o["fused_missed"] += b["outcome"] == "missed"
            o["fused_misclassified"] += b["outcome"] == "wrong_class"
            o["corrected"] += a["outcome"] == "wrong_class" and b["outcome"] == "correct"
            o["introduced"] += a["outcome"] == "correct" and b["outcome"] == "wrong_class"
    from .diagnostics import f1_table
    fy = f1_table({c: (report.get("per_class_detector") or {}).get(c) or {} for c in labels})
    ff = f1_table({c: (report.get("per_class") or {}).get(c) or {} for c in labels})
    for r in rows:
        r["yolo_f1"], r["fused_f1"] = fy[r["class"]]["f1"], ff[r["class"]]["f1"]
        r["objects"] = objs[r["class"]]
    return {"classes": rows, "pair_errors": pairs,
            "objects": {"corrected": sum(o["corrected"] for o in objs.values()),
                        "introduced": sum(o["introduced"] for o in objs.values()),
                        "uncertain": ((report.get("verification") or {}).get("decisions") or {}).get("UNCERTAIN"),
                        "note": "missed = no overlapping detection (verification cannot fix it); misclassified = "
                                "detected with the wrong class"},
            "identity_errors": {"yolo": ey, "fused": ef, "fused_flagged_uncertain": flagged,
                                "fused_silent": ef - flagged}, "verdict": verdict,
            "regressions": sorted(set(regress + worse)),
            "explanation": {"improved": f"identity errors in the group {ey} -> {ef}, no class worse",
                            "no change": f"identity errors in the group unchanged ({ey})",
                            "regression": f"identity errors {ey} -> {ef}; worse: {', '.join(sorted(set(regress + worse))) or '-'}"}[verdict]}
