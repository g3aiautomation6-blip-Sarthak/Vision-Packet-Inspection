"""P2/P3 specialist: a 2-class (P2 / P3) MobileNetV3-Large crop classifier, ONNX Runtime on CPU.

It never replaces YOLO. It only looks at crops of detections that YOLO already labelled P2_36_54KW / P2_10KW /
P3_36_54KW / P3_10KW, and its output is FUSED with YOLO's evidence (log-odds, see fuse()). The fused observation
(class + confidence) then goes through the unchanged identity logic (fast lock, temporal confirmation, fast
correction, duplicates), so the box label, the packet list, the cycle and PASS/FAIL always use one identity.

Product compatibility: the specialist decides only the FAMILY (P2 vs P3). The variant (_36_54KW vs _10KW) is taken
from the selected product; if YOLO's own class is not valid for the selected product, the specialist is not applied
to that detection (the existing product rules handle it) - it can never produce a class the product does not have.

Preprocessing is shared by training (training/p2p3_specialist) and live inference, so both see identical crops:
box + `pad` context on every side -> letterbox to `imgsz` (grey 114 padding, aspect kept) -> RGB -> ImageNet norm.
Any failure to load or run the model disables the specialist and the pipeline falls back to YOLO-only identity.
"""
import time
from pathlib import Path

import numpy as np

FAMILIES = ("P2", "P3")                       # model output order
YOLO_FAMILY = {"P2_36_54KW": "P2", "P2_10KW": "P2", "P3_36_54KW": "P3", "P3_10KW": "P3"}
VARIANTS = {"_36_54KW": {"P2": "P2_36_54KW", "P3": "P3_36_54KW"}, "_10KW": {"P2": "P2_10KW", "P3": "P3_10KW"}}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_box(img, box, pad):
    """Box (xyxy, pixels) plus `pad` x box size on every side, clipped to the image. None if degenerate."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1, x2, y2 = int(max(0, x1 - pw)), int(max(0, y1 - ph)), int(min(W, x2 + pw)), int(min(H, y2 + ph))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return img[y1:y2, x1:x2]


def letterbox(img, size):
    """Aspect-preserving resize into a size x size grey canvas (BGR uint8 in, BGR uint8 out)."""
    import cv2
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    out = np.full((size, size, 3), 114, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out


def to_tensor(img_bgr_sq):
    """size x size BGR uint8 -> 3 x size x size float32, RGB, ImageNet-normalised."""
    x = img_bgr_sq[:, :, ::-1].astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def preprocess(img, box, pad, size):
    c = crop_box(img, box, pad)
    return None if c is None else to_tensor(letterbox(c, size))


def _logit(p):
    p = min(max(float(p), 0.02), 0.98)
    return np.log(p / (1 - p))


def fuse(yolo_family, yolo_conf, p3, w_yolo, w_spec):
    """Log-odds fusion of two independent P2-vs-P3 opinions -> (family, confidence).
    YOLO's opinion: P(P3) = conf if YOLO says P3 else 1 - conf.  Specialist: P(P3) = p3.
    logit(P3) = w_yolo * logit(P_yolo(P3)) + w_spec * logit(p3).  Weak / contradictory evidence ends near 0.5 and
    therefore stays below the fast-lock / correction confidence thresholds (no invented certainty)."""
    py3 = yolo_conf if yolo_family == "P3" else 1.0 - yolo_conf
    z = w_yolo * _logit(py3) + w_spec * _logit(p3)
    q3 = 1.0 / (1.0 + np.exp(-z))
    if abs(z) < 1e-9:                                    # exact tie: keep YOLO's family, confidence 0.5
        return yolo_family, 0.5
    return ("P3", float(q3)) if q3 > 0.5 else ("P2", float(1.0 - q3))


class P2P3Specialist:
    def __init__(self, cfg):
        import onnxruntime as ort
        t0 = time.perf_counter()
        self.cfg = cfg
        path = Path(cfg.weights)
        if not path.exists():
            raise FileNotFoundError(f"P2/P3 specialist weights not found: {path}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(getattr(cfg, "threads", 2))
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        out = self.session.run(None, {self.input: np.zeros((1, 3, cfg.imgsz, cfg.imgsz), np.float32)})[0]
        if out.shape[-1] != 2:
            raise ValueError(f"P2/P3 specialist must have 2 outputs (P2, P3), got shape {out.shape}")
        self.pad, self.size = float(cfg.pad), int(cfg.imgsz)
        self.times_ms = []                        # per-call latency (all crops of one frame, incl. preprocessing)
        self.load_time_s = time.perf_counter() - t0
        import hashlib
        self.info = {"weights": str(path), "md5": hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest(), "imgsz": self.size,
                     "pad": self.pad, "threads": so.intra_op_num_threads, "load_time_s": round(self.load_time_s, 2)}

    def predict_p3(self, frame, boxes):
        """P(P3) per box (NaN where the crop is degenerate). One batched ONNX call per frame."""
        t0 = time.perf_counter()
        out = np.full(len(boxes), np.nan, np.float32)
        xs, idx = [], []
        for i, b in enumerate(boxes):
            x = preprocess(frame, b, self.pad, self.size)
            if x is not None:
                xs.append(x); idx.append(i)
        if xs:
            logits = self.session.run(None, {self.input: np.stack(xs)})[0]
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            out[idx] = (e / e.sum(axis=1, keepdims=True))[:, 1]
        self.times_ms.append((time.perf_counter() - t0) * 1000)
        if len(self.times_ms) > 2000:
            del self.times_ms[:1000]
        return out

    def latency(self):
        t = np.array(self.times_ms[-500:]) if self.times_ms else np.array([0.0])
        return {"calls": len(self.times_ms), "mean_ms": round(float(t.mean()), 2),
                "p95_ms": round(float(np.percentile(t, 95)), 2), "max_ms": round(float(t.max()), 2)}


def load_specialist(cfg, root):
    """The specialist, or None (disabled / missing / broken model) - never raises: the inspection falls back to
    YOLO-only identity. Returns (specialist or None, status text)."""
    if cfg is None or not getattr(cfg, "enabled", False):
        return None, "disabled in config"
    try:
        w = Path(cfg.weights)
        cfg.weights = str(w if w.is_absolute() else Path(root) / w)
        s = P2P3Specialist(cfg)
        return s, f"loaded {cfg.weights}"
    except Exception as e:                                          # fallback, never crash the station
        return None, f"NOT loaded ({e.__class__.__name__}: {e}) - YOLO-only P2/P3 identity"
