"""Adapter to the REAL POC2 inspection pipeline (try-packet/packet_vision). Nothing here re-implements POC2 logic.

Still-image path used by evaluation and image inspection ("full pipeline"):
    YOLO detections -> packet_vision Detection objects -> InspectionPipeline._apply_specialist (POC2 code, unchanged:
    P2/P3 product gate, MobileNetV3-Large ONNX on padded crops, log-odds fusion, variant mapping) -> final detections
The detector-only output is kept next to it so every report can show where an error originates.

Class space: every POC2 module indexes the SAME list object `packet_vision.products.CLASS_NAMES`. Models with classes
outside the 12 frozen ones are supported by APPENDING the new names to that list (ensure_classes). The 12 frozen
names and their indices never change, so POC2 behaviour for existing classes is untouched. This is a runtime
integration inside the platform process only - no file in try-packet/ is modified (POC2's own Flask / Streamlit
stations run in their own processes and never see the extension).
"""
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .engine import _ensure_path

_cls_lock = threading.RLock()                      # re-entrant: engines.frozen_class_view may nest


def engine_modules(cfg):
    _ensure_path(cfg)
    import packet_vision.p2p3_specialist as spec
    import packet_vision.pipeline as pipeline
    import packet_vision.products as products
    from packet_vision.detector import Detection
    return SimpleNamespace(products=products, pipeline=pipeline, spec=spec, Detection=Detection)


def ensure_classes(cfg, names):
    """Make every class name known to the POC2 engine (append-only; returns the shared list)."""
    em = engine_modules(cfg)
    cn = em.products.CLASS_NAMES
    with _cls_lock:
        for n in names:
            if n not in cn:
                cn.append(n)
    return cn


def p2p3_classes(cfg, aliases=None):
    """Classes the P2/P3 specialist acts on: POC2's own P2/P3 classes + platform classes mapped to them."""
    fam = engine_modules(cfg).spec.YOLO_FAMILY
    return set(fam) | {k for k, v in (aliases or {}).items() if v in fam}


def poc2_native_classes(cfg):
    """POC2 class names its P2/P3 specialist acts on natively."""
    return set(engine_modules(cfg).spec.YOLO_FAMILY)


def family_of(cfg, name, aliases=None):
    """"P2" / "P3" / None for a platform or POC2 class name."""
    fam = engine_modules(cfg).spec.YOLO_FAMILY
    return fam.get((aliases or {}).get(name, name))


def existence_gate(cfg):
    """Live engine: the confidence a detection carries into tracking after identity fusion. POC2 replaces it by the
    fused P2-vs-P3 IDENTITY confidence; the platform (fusion.existence_score = detector, default) lets the fused value
    replace it only when the detector itself is sure the object exists (>= min_existence_for_identity_lift) - an
    identity opinion alone never turns a weak detection into a physical packet. None = POC2 behaviour."""
    f = (cfg or {}).get("fusion") or {}
    mode = f.get("existence_score", "detector")
    if mode == "fused":
        return None
    if mode == "capped":
        # the identity step decides WHICH of its classes (e.g. P2 vs P3) - its probability is conditional on the object
        # being one of them, so it never raises the confidence that it is that class rather than another packet: the
        # detector's own confidence is the ceiling (a P1 misread as P3 at 0.47 stays 0.47, not 0.95)
        return lambda yolo_conf, fused_conf: min(float(fused_conf), float(yolo_conf))
    lift = float(f.get("min_existence_for_identity_lift", 0.4))
    return lambda yolo_conf, fused_conf: fused_conf if yolo_conf >= lift else yolo_conf


def _gate_dets(dets, gate):
    for d in dets:
        if d.spec and "yolo_conf" in d.spec:
            d.spec["identity_conf"], d.spec["existence_conf"] = float(d.conf), float(d.spec["yolo_conf"])
            if gate is not None:
                d.conf = gate(float(d.spec["yolo_conf"]), float(d.conf))


def apply_specialist_aliased(em, host, frame, dets, aliases, gate=None):
    """POC2's own InspectionPipeline._apply_specialist on `dets`, for platform classes that are declared aliases of
    POC2 P2/P3 classes (catalog.specialist_aliases). Aliased detections are presented to POC2 under the POC2 class
    name, the recipe (cycle.required) likewise; the fused identity is mapped back to the platform class. A fused
    identity without a platform counterpart (e.g. only the P2 packet type is mapped) keeps the YOLO identity -
    nothing is invented. Returns the number of specialist crops evaluated."""
    fam = em.spec.YOLO_FAMILY
    aliases = {k: v for k, v in (aliases or {}).items() if v in fam}
    if not aliases:
        n = em.pipeline.InspectionPipeline._apply_specialist(host, frame, dets)
        _gate_dets(dets, gate)
        return n
    cn = em.products.CLASS_NAMES
    fwd = {cn.index(k): cn.index(v) for k, v in aliases.items() if k in cn and v in cn}
    rev = {v: k for k, v in fwd.items()}
    orig = {}
    for d in dets:
        if d.cls in fwd:
            orig[id(d)] = (d.cls, d.conf)
            d.cls = fwd[d.cls]
    proxy = SimpleNamespace(specialist=host.specialist, cfg=host.cfg, specialist_errors=host.specialist_errors,
                            cycle=SimpleNamespace(required=[aliases.get(c, c) for c in host.cycle.required]))
    try:
        n = em.pipeline.InspectionPipeline._apply_specialist(proxy, frame, dets)
    finally:
        host.specialist_errors = proxy.specialist_errors
        for d in dets:
            if id(d) in orig:
                if d.cls in rev:
                    d.cls = rev[d.cls]
                else:                                            # no platform class for this identity
                    d.cls, d.conf = orig[id(d)]
                    if d.spec:
                        d.spec["unmapped"] = True
    _gate_dets(dets, gate)
    return n


def install_aliases(pipe, aliases, gate=None):
    """Make a live POC2 InspectionPipeline apply its specialist to aliased platform classes too (instance-level
    hook around POC2's unchanged method; the class itself is not modified), with the platform's existence gate."""
    if not aliases and gate is None:
        return
    import packet_vision.p2p3_specialist as spec
    import packet_vision.pipeline as pipeline
    import packet_vision.products as products
    em = SimpleNamespace(spec=spec, pipeline=pipeline, products=products)
    for k, v in (aliases or {}).items():
        if k not in products.CLASS_NAMES:
            products.CLASS_NAMES.append(k)
    pipe._apply_specialist = lambda frame, dets: apply_specialist_aliased(em, pipe, frame, dets, aliases or {}, gate)


# ==================================================================== specialist
class Poc2SpecialistHandle:
    """A loaded POC2 P2P3Specialist (exact POC2 class) for one ONNX file, or the reason it is unavailable.
    Implements the specialist interface of vision_platform.specialists with POC2's own crops, fusion and variant
    mapping (binding targets are POC2's P2/P3 class names, labels its families)."""
    kind = "poc2_p2p3"

    def __init__(self, cfg, weights=None):
        em = engine_modules(cfg)
        from packet_vision.config import load_config
        scfg = load_config().p2p3_specialist                # POC2's settings: imgsz, pad, threads, fusion weights
        if weights is not None:
            scfg.weights = str(weights)
        self.cfg = scfg
        self.specialist, self.status = em.spec.load_specialist(scfg, cfg.engine_root)
        self.weights = Path(scfg.weights)
        self.lock = threading.Lock()
        self.em = em
        self.labels = list(em.spec.FAMILIES)

    @property
    def available(self):
        return self.specialist is not None

    def targets(self):
        return sorted(self.em.spec.YOLO_FAMILY)

    def family_of(self, class_name, bindings):
        return self.em.spec.YOLO_FAMILY.get((bindings or {}).get(class_name, class_name))

    def classify_box(self, img, box):
        with self.lock:
            q = float(self.specialist.predict_p3(img, [np.asarray(box, np.float32)])[0])
        if q != q:
            return None, {}
        return ("P3" if q >= 0.5 else "P2"), {"P2": 1.0 - q, "P3": q}

    def apply(self, cfg, img, detections, required, bindings):
        final, info = _poc2_apply(cfg, img, detections, self, required, bindings)
        return final, info["trace"], info["specialist_applied"], info["error"]

    def engine_hook(self, pipe, bindings, gate=None):
        if pipe.specialist is not None:
            install_aliases(pipe, bindings, gate)


SpecialistHandle = Poc2SpecialistHandle                     # former name


class _SpecialistHost:
    """Duck-typed `self` for InspectionPipeline._apply_specialist (it reads cycle.required, specialist, cfg and
    increments specialist_errors) - lets the platform call POC2's own method on still images."""

    def __init__(self, handle, required):
        self.specialist = handle.specialist
        self.cfg = SimpleNamespace(p2p3_specialist=handle.cfg)
        self.cycle = SimpleNamespace(required=list(required or []))
        self.specialist_errors = 0


def run_pipeline_on_image(cfg, img_bgr, detections, handle, required_classes, aliases=None, model=None):
    """detections: [{"class_name", "conf", "box"}] from the detector (any model). `handle`: any specialist handle
    (vision_platform.specialists) or None. Returns (final detections, {trace, specialist_applied, error}). Final =
    after the specialist + fusion; identical to the detector output for every detection the specialist does not
    touch (or when no specialist is available)."""
    from .specialists import identity
    if handle is None or not handle.available or not detections:
        final, trace = identity(detections)
        applied, err = 0, None
    else:
        final, trace, applied, err = handle.apply(cfg, img_bgr, detections, list(required_classes or []),
                                                  aliases or {})
    separate_existence(cfg, detections, final, trace, poc2_native=is_poc2_native(cfg, model))
    return final, {"trace": trace, "specialist_applied": applied, "error": err}


def is_poc2_native(cfg, model):
    """POC2's own model (exactly its 12 frozen classes): it keeps POC2's semantics everywhere (still images and live),
    so the platform reproduces POC2's results for it. Platform models get the existence / identity separation."""
    if not model:
        return False
    try:
        from .engine import frozen_classes
        return list(model.get("classes") or []) == frozen_classes(cfg)[:12]
    except Exception:
        return False


def separate_existence(cfg, detections, final, trace, poc2_native=False):
    """Object EXISTENCE vs class IDENTITY on still images. final[i]["conf"] = the existence score (the detector's
    confidence; fusion.existence_score = fused restores POC2's fused value), final[i]["identity_conf"] = the fused
    identity confidence when a specialist decided the class. trace[i]["lifted"] = fusion raised the confidence."""
    legacy = poc2_native or ((cfg or {}).get("fusion") or {}).get("existence_score", "detector") == "fused"
    for d0, f, t in zip(detections, final, trace):
        yolo, fused = float(d0["conf"]), float(f["conf"])
        decided = t.get("spec_label") is not None
        f["identity_conf"] = fused if decided else None
        f["existence_conf"] = yolo
        if not legacy:
            f["conf"] = yolo
        t["existence_conf"], t["identity_conf"] = round(yolo, 4), (round(fused, 4) if decided else None)
        t["lifted"] = bool(decided and fused > yolo)


def _poc2_apply(cfg, img_bgr, detections, handle, required_classes, aliases=None):
    """POC2's own _apply_specialist on still-image detections (see apply_specialist_aliased)."""
    em = engine_modules(cfg)
    cn = ensure_classes(cfg, [d["class_name"] for d in detections] + list(required_classes or []) +
                        list((aliases or {}).keys()))
    dets = [em.Detection(cn.index(d["class_name"]), float(d["conf"]), np.asarray(d["box"], np.float32),
                         cn.index(d["class_name"]), float(d["conf"])) for d in detections]
    applied, err = 0, None
    if handle is not None and handle.available and dets:
        host = _SpecialistHost(handle, required_classes)
        with handle.lock:
            applied = apply_specialist_aliased(em, host, img_bgr, dets, aliases)
        if host.specialist_errors:
            err = "specialist error on this image - YOLO identity kept"
    final, trace = [], []
    for d0, d in zip(detections, dets):
        final.append({"class_name": cn[d.cls], "conf": float(d.conf), "box": d0["box"]})
        p3 = None if not d.spec else round(float(d.spec["p3"]), 4)
        trace.append({"yolo_class": d0["class_name"], "yolo_conf": round(float(d0["conf"]), 4),
                      "final_class": cn[d.cls], "final_conf": round(float(d.conf), 4),
                      "spec_label": None if p3 is None else ("P3" if p3 >= 0.5 else "P2"),
                      "spec_conf": None if p3 is None else round(max(p3, 1 - p3), 4), "spec_p3": p3,
                      "spec_unmapped": bool(d.spec and d.spec.get("unmapped"))})
    return final, {"trace": trace, "specialist_applied": applied, "error": err}


def specialist_on_box(cfg, img_bgr, box, handle):
    """POC2 specialist ALONE on one box (e.g. a ground-truth box): P(P3), NaN if the crop is degenerate.
    (Specialist-agnostic code uses handle.classify_box.)"""
    if handle is None or not handle.available:
        return float("nan")
    with handle.lock:
        return float(handle.specialist.predict_p3(img_bgr, [np.asarray(box, np.float32)])[0])


# ==================================================================== detector adapter for the live engine
class PlatformDetector:
    """POC2-compatible detector (detect() -> packet_vision Detection list, info, banner) around any registered YOLO
    model. Used by the live engine only for models whose classes differ from the 12 frozen ones; models with exactly
    the frozen classes keep POC2's own Detector."""

    def __init__(self, cfg, loaded_model, settings=None):
        self.cfg, self.m = cfg, loaded_model
        s = settings or {}                                   # per-recipe detection settings (tracking_settings)
        self.conf, self.iou, self.agnostic = s.get("min_conf"), s.get("nms_iou"), s.get("agnostic_nms")
        self.em = engine_modules(cfg)
        self.cn = ensure_classes(cfg, loaded_model.names)
        rec = loaded_model.record
        self.info = {"name": f"{rec['name']} v{rec['version']}", "weights": rec["id"], "weights_abs": rec["id"],
                     "md5": rec["md5"], "model_dir": rec["id"], "num_classes": len(loaded_model.names),
                     "classes": dict(enumerate(loaded_model.names)), "backend": "pytorch", "device": "cpu",
                     "imgsz": loaded_model.cfg["imgsz"],
                     "min_conf": self.conf if self.conf is not None else loaded_model.cfg["min_conf"],
                     "nms_iou": self.iou if self.iou is not None else loaded_model.cfg["nms_iou"],
                     "agnostic_nms": self.agnostic if self.agnostic is not None else loaded_model.cfg["agnostic_nms"]}
        self.detect(np.zeros((480, 640, 3), np.uint8))       # warm-up, like POC2's Detector

    def banner(self):
        return f"YOLO Model : {self.info['name']} (platform adapter, {self.info['num_classes']} classes)"

    def detect(self, frame):
        out = []
        kw = {k: v for k, v in (("iou", self.iou), ("agnostic", self.agnostic)) if v is not None}
        for d in self.m.predict(frame, self.conf, **kw):
            i = self.cn.index(d["class_name"])
            out.append(self.em.Detection(i, d["conf"], np.asarray(d["box"], np.float32), i, d["conf"]))
        return out


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    r = fn(*a, **kw)
    return r, (time.perf_counter() - t0) * 1000
