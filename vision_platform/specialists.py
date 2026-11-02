"""Identity specialists: an OPTIONAL second-stage classifier run on the crops of detections whose class is BOUND to
one of the specialist's labels (catalog: packet type `specialist_alias`). It never replaces the detector: its
probability is fused with the detector's evidence, and the fused identity is mapped back to a platform class.

Two implementations behind one interface (evaluation, image inspection and the live engine only use the interface):

    POC2 P2/P3 baseline   pipeline_adapter.Poc2SpecialistHandle - POC2's own loader, crops, fusion and variant
                          mapping, unchanged (adapter id "poc2_p2p3")
    generic               GenericSpecialistHandle - any classification model adapter (onnx_classifier,
                          ultralytics_classify, ...) + log-linear evidence fusion (below)

Interface
    available, status, kind, labels            the specialist's output labels (e.g. two look-alike families)
    targets()                                   names a packet type can be bound to
    family_of(class_name, bindings)            -> label | None (None = the specialist does not act on the class)
    classify_box(img, box)                     -> (label | None, {label: probability})
    apply(cfg, img, detections, required, bindings) -> (final detections, trace, crops evaluated, error | None)
    engine_hook(pipe, bindings)                 make a POC2 live InspectionPipeline use this specialist

Generic fusion (N labels): the detector's opinion is p_det[L] = conf for the label L its class is bound to and
(1 - conf) / (N - 1) for the others; the specialist's opinion is its softmax. Both clamped to [0.02, 0.98]:
    score_k = w_det * log p_det[k] + w_spec * log p_spec[k];  posterior = softmax(score)
For two labels this is exactly POC2's log-odds fusion (logit(P3) = w_yolo*logit(P_yolo) + w_spec*logit(p3)).
The winning label is mapped back to the platform class bound to it; a label without a bound platform class (or one
outside the recipe) keeps the detector's identity - nothing is invented.
"""
import math
import threading
import time

import numpy as np

CLAMP = (0.02, 0.98)


class CallTimes:
    """Per-call classifier time (all crops of one frame) in the form POC2's live engine reports
    (InspectionPipeline.specialist_info reads specialist.latency() and specialist.size)."""

    def __init__(self, keep=500):
        self.times_ms, self.keep = [], keep

    def add(self, ms):
        self.times_ms.append(float(ms))
        if len(self.times_ms) > 2 * self.keep:
            del self.times_ms[:-self.keep]

    def latency(self):
        t = np.array(self.times_ms[-self.keep:]) if self.times_ms else np.array([0.0])
        return {"calls": len(self.times_ms), "mean_ms": round(float(t.mean()), 2),
                "p95_ms": round(float(np.percentile(t, 95)), 2), "max_ms": round(float(t.max()), 2)}


def _clamp(p):
    return min(max(float(p), CLAMP[0]), CLAMP[1])


def fuse(labels, det_label, det_conf, spec_probs, w_det=1.0, w_spec=1.0):
    """-> (label, posterior probability). spec_probs: {label: p}."""
    n = len(labels)
    other = (1.0 - det_conf) / (n - 1)
    scores = []
    for k in labels:
        pd = det_conf if k == det_label else other
        scores.append(w_det * math.log(_clamp(pd)) + w_spec * math.log(_clamp(spec_probs.get(k, 0.0))))
    m = max(scores)
    e = [math.exp(s - m) for s in scores]
    z = sum(e)
    post = [x / z for x in e]
    i = int(np.argmax(post))
    if post.count(post[i]) > 1:                        # exact tie: keep the detector's label
        return det_label, post[labels.index(det_label)]
    return labels[i], post[i]


class GenericSpecialistHandle:
    kind = "generic"

    def __init__(self, cfg, record, weights_path):
        from .adapters import AdapterError, get_adapter
        self.record, self.cfg = record, cfg
        self.lock = threading.Lock()
        self.fusion = {"w_det": 1.0, "w_spec": 1.0, **(record.get("fusion") or {})}
        self.labels, self.predictor = [], None
        self.timer = CallTimes()
        try:
            ad = get_adapter(record["adapter"])
            if ad.task_type != "classification":
                raise AdapterError(f"a specialist must be a classification model, {ad.id} is {ad.task_type}")
            self.predictor = ad.load({**record, "classes": record.get("classes") or []}, weights_path,
                                     cfg["inference"])
            if not hasattr(self.predictor, "classify_crops"):
                raise AdapterError(f"{ad.id} cannot classify crops")
            self.labels = list(self.predictor.names)
            self.status = f"loaded {weights_path} ({ad.id}, labels {', '.join(self.labels)})"
        except Exception as e:
            self.predictor = None
            self.status = f"unavailable: {type(e).__name__}: {e}"

    @property
    def available(self):
        return self.predictor is not None

    @property
    def size(self):
        return int(((self.predictor.pre if self.predictor is not None and hasattr(self.predictor, "pre") else {})
                    or {}).get("imgsz") or 0)

    def latency(self):
        return self.timer.latency()

    def targets(self):
        return list(self.labels)

    def family_of(self, class_name, bindings):
        lab = (bindings or {}).get(class_name)
        return lab if lab in self.labels else None

    def classify_box(self, img, box):
        with self.lock:
            p = self.predictor.classify_crops(img, [box])[0]
        if p is None:
            return None, {}
        probs = {k: float(v) for k, v in zip(self.labels, p)}
        return max(probs, key=probs.get), probs

    def apply(self, cfg, img, detections, required, bindings):
        bindings = {k: v for k, v in (bindings or {}).items() if v in self.labels}
        reverse = {}
        for c, lab in bindings.items():
            if not required or c in required:
                reverse.setdefault(lab, c)
        final = [dict(d) for d in detections]
        trace = [{"yolo_class": d["class_name"], "yolo_conf": round(float(d["conf"]), 4), "final_class": d["class_name"],
                  "final_conf": round(float(d["conf"]), 4), "spec_label": None, "spec_conf": None, "spec_p3": None,
                  "spec_unmapped": False} for d in detections]
        todo = [i for i, d in enumerate(detections) if d["class_name"] in bindings
                and (not required or d["class_name"] in required)]
        if not todo or not self.available:
            return final, trace, 0, None
        t0 = time.perf_counter()
        try:
            with self.lock:
                probs = self.predictor.classify_crops(img, [detections[i]["box"] for i in todo])
        except Exception as e:
            return final, trace, 0, f"specialist error on this image - detector identity kept ({type(e).__name__})"
        self.timer.add((time.perf_counter() - t0) * 1000)
        for i, p in zip(todo, probs):
            if p is None:
                continue
            sp = {k: float(v) for k, v in zip(self.labels, p)}
            d = detections[i]
            lab, conf = fuse(self.labels, bindings[d["class_name"]], float(d["conf"]), sp,
                             float(self.fusion["w_det"]), float(self.fusion["w_spec"]))
            top = max(sp, key=sp.get)
            trace[i].update(spec_label=top, spec_conf=round(sp[top], 4))
            target = reverse.get(lab)
            if target is None:
                trace[i]["spec_unmapped"] = True
                continue
            final[i] = {**d, "class_name": target, "conf": float(conf)}
            trace[i].update(final_class=target, final_conf=round(float(conf), 4))
        return final, trace, len(todo), None

    def engine_hook(self, pipe, bindings, gate=None):
        """POC2 live pipeline: replace its specialist step by this one (instance attribute; POC2 code unchanged)."""
        import packet_vision.products as products
        handle = self
        pipe.specialist = self
        pipe.specialist_status = self.status

        def apply(frame, dets):
            cn = products.CLASS_NAMES
            ds = [{"class_name": cn[d.cls], "conf": float(d.conf), "box": [float(v) for v in d.box]} for d in dets]
            final, trace, n, err = handle.apply(None, frame, ds, list(pipe.cycle.required), bindings)
            for d, f, t in zip(dets, final, trace):
                if t["spec_label"] is not None:
                    if f["class_name"] not in cn:
                        cn.append(f["class_name"])
                    d.cls = cn.index(f["class_name"])
                    d.conf = float(f["conf"]) if gate is None else gate(float(t["yolo_conf"]), float(f["conf"]))
                    d.spec = live_spec(t)
            if err:
                pipe.specialist_errors += 1
            return n
        pipe._apply_specialist = apply


def live_spec(trace, **extra):
    """The `spec` record POC2's live engine keeps on a detection (its own field names, incl. "p3" = the classifier's
    probability of the decided label) built from a platform trace row."""
    return {"yolo_class": trace["yolo_class"], "yolo_conf": trace["yolo_conf"], "label": trace["spec_label"],
            "p3": trace["spec_conf"], **extra}


def load_handle(cfg, record, weights_path):
    """Specialist handle for a registered specialist record (POC2 baseline or any classification adapter)."""
    adapter = (record or {}).get("adapter") or "poc2_p2p3"
    if adapter == "poc2_p2p3":
        from .pipeline_adapter import Poc2SpecialistHandle
        return Poc2SpecialistHandle(cfg, weights_path)
    return GenericSpecialistHandle(cfg, record, weights_path)


def native_classes(cfg, record):
    """Classes a specialist acts on without any binding (the POC2 baseline: POC2's own class names)."""
    if (record.get("adapter") or "poc2_p2p3") == "poc2_p2p3":
        try:
            from .pipeline_adapter import poc2_native_classes
            return poc2_native_classes(cfg)
        except Exception:
            return set()
    return set(record.get("native_classes") or [])


def identity(detections):
    trace = [{"yolo_class": d["class_name"], "yolo_conf": round(float(d["conf"]), 4), "final_class": d["class_name"],
              "final_conf": round(float(d["conf"]), 4), "spec_label": None, "spec_conf": None, "spec_p3": None,
              "spec_unmapped": False} for d in detections]
    return [dict(d) for d in detections], trace
