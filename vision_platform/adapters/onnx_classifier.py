"""Generic ONNX image classifier (ONNX Runtime, CPU). The weights come with a config.json next to them:

    {"classes": ["A", "B", ...],          output order of the model (required)
     "imgsz": 160,                         square input size (required)
     "pad": 0.1,                           context added around a box when used on crops (specialist use)
     "preprocessing": {                    optional - defaults match torchvision ImageNet models
         "resize": "letterbox" | "stretch",   letterbox = aspect kept, grey `pad_value` border
         "pad_value": 114,
         "channels": "RGB" | "BGR",
         "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "scale": 255.0,
         "output": "logits" | "probs"}}

The POC2 P2/P3 specialist (models/p2_p3_specialist_v2/model.onnx + config.json) is such a model: this adapter
reproduces its preprocessing (box + pad -> letterbox 114 -> RGB -> ImageNet norm) without importing POC2 code.
"""
import json
import threading
from pathlib import Path

import numpy as np

from . import AdapterError, ModelAdapter, register_adapter
from .ultralytics_yolo import InferenceError

DEFAULT_PRE = {"resize": "letterbox", "pad_value": 114, "channels": "RGB", "mean": [0.485, 0.456, 0.406],
               "std": [0.229, 0.224, 0.225], "scale": 255.0, "output": "logits"}


def crop_box(img, box, pad):
    """Box (xyxy, pixels) plus `pad` x box size on every side, clipped to the image. None if degenerate."""
    H, W = img.shape[:2]
    # float32 like detector output (and POC2's crop): the padded edge is truncated to whole pixels, so float64 vs
    # float32 coordinates can shift a crop edge by one pixel
    x1, y1, x2, y2 = [float(v) for v in np.asarray(box, np.float32)]
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1, x2, y2 = int(max(0, x1 - pw)), int(max(0, y1 - ph)), int(min(W, x2 + pw)), int(min(H, y2 + ph))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return img[y1:y2, x1:x2]


def _resize(img, size, pre):
    import cv2
    if pre["resize"] == "stretch":
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    out = np.full((size, size, 3), int(pre["pad_value"]), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out


def to_tensor(img_bgr, size, pre):
    x = _resize(img_bgr, size, pre)
    if pre["channels"].upper() == "RGB":
        x = x[:, :, ::-1]
    x = x.astype(np.float32) / float(pre["scale"])
    x = (x - np.asarray(pre["mean"], np.float32)) / np.asarray(pre["std"], np.float32)
    return x.transpose(2, 0, 1)


def read_config(weights_path):
    p = Path(weights_path).with_name("config.json")
    if not p.exists():
        raise AdapterError(f"{Path(weights_path).name}: config.json (classes, imgsz, preprocessing) is required next "
                           "to an ONNX classifier")
    c = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(c.get("classes"), list) or len(c["classes"]) < 2:
        raise AdapterError("config.json: 'classes' must list at least 2 class names in output order")
    if not int(c.get("imgsz") or 0) > 0:
        raise AdapterError("config.json: 'imgsz' (square input size) is required")
    pre = {**DEFAULT_PRE, **(c.get("preprocessing") or {})}
    if pre["resize"] not in ("letterbox", "stretch") or pre["channels"].upper() not in ("RGB", "BGR") or \
            pre["output"] not in ("logits", "probs") or len(pre["mean"]) != 3 or len(pre["std"]) != 3:
        raise AdapterError("config.json: invalid preprocessing")
    return {"classes": [str(x) for x in c["classes"]], "imgsz": int(c["imgsz"]), "crop_pad": float(c.get("pad", 0.1)),
            **pre}


class OnnxClassifierPredictor:
    task_type = "classification"

    def __init__(self, record, weights_path, inference_cfg):
        try:
            import onnxruntime as ort
        except Exception as e:                              # pragma: no cover
            raise InferenceError(f"ONNX Runtime is not available: {e}")
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise InferenceError(f"weights missing: {weights_path}")
        self.record = record
        self.pre = {**read_config(weights_path), **(record.get("preprocessing") or {})}
        raw = list(self.pre["classes"])
        if list(record.get("weights_classes") or record.get("classes") or raw) != raw:
            raise InferenceError(f"{record.get('id')}: registered classes differ from config.json")
        self.names = list(record.get("classes") or raw)
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(inference_cfg.get("onnx_threads", 2))
        so.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(str(weights_path), so, providers=["CPUExecutionProvider"])
        except Exception as e:
            raise InferenceError(f"cannot load {weights_path.name}: {type(e).__name__}: {e}") from e
        self.input = self.session.get_inputs()[0].name
        out = self.session.run(None, {self.input: np.zeros((1, 3, self.pre["imgsz"], self.pre["imgsz"]), np.float32)})[0]
        if out.shape[-1] != len(self.names):
            raise InferenceError(f"model has {out.shape[-1]} outputs but config.json lists {len(self.names)} classes")
        self.pad = float(self.pre["crop_pad"])
        self._lock = threading.Lock()

    def _probs(self, tensors):
        with self._lock:
            out = self.session.run(None, {self.input: np.stack(tensors)})[0].astype(np.float64)
        if self.pre["output"] == "logits":
            e = np.exp(out - out.max(axis=1, keepdims=True))
            out = e / e.sum(axis=1, keepdims=True)
        return list(out)

    def predict(self, img_bgr, conf=None):
        p = self._probs([to_tensor(img_bgr, self.pre["imgsz"], self.pre)])[0]
        return sorted([{"class_name": n, "conf": float(v)} for n, v in zip(self.names, p)], key=lambda d: -d["conf"])

    def classify_crops(self, img_bgr, boxes):
        """Probability vectors (order = self.names) per box; None where the crop is degenerate. One batched call."""
        xs, idx = [], []
        for i, b in enumerate(boxes):
            c = crop_box(img_bgr, b, self.pad)
            if c is not None:
                xs.append(to_tensor(c, self.pre["imgsz"], self.pre))
                idx.append(i)
        out = [None] * len(boxes)
        if xs:
            for i, p in zip(idx, self._probs(xs)):
                out[i] = p
        return out


class OnnxClassifier(ModelAdapter):
    id = "onnx_classifier"
    label = "ONNX image classifier + config.json (ONNX Runtime CPU)"
    task_type = "classification"
    suffixes = (".onnx",)
    weights_name = "model.onnx"
    requires = ("onnxruntime",)
    trainable = False

    def read_classes(self, path):
        return read_config(path)["classes"]

    def preprocessing(self, path):
        c = read_config(path)
        return {k: c[k] for k in ("imgsz", "crop_pad", "resize", "pad_value", "channels", "mean", "std", "output")}

    def sidecar_files(self, path):
        return [Path(path).with_name("config.json")]

    def load(self, record, path, inference_cfg):
        return OnnxClassifierPredictor(record, path, inference_cfg)


register_adapter(OnnxClassifier())
