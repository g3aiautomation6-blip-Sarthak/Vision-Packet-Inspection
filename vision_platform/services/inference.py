"""CPU inference for still images (inspection + evaluation) through the model adapters (vision_platform.adapters):
any registered model, whatever its framework, task type or class list. Loaded models are cached per model id."""
import threading

import cv2
import numpy as np

from ..adapters.ultralytics_yolo import InferenceError  # noqa: F401  (one error type for every adapter)


def read_image(path):
    """cv2.imread that also works with non-ASCII Windows paths."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise InferenceError(f"cannot read image {path}")
    return img


def LoadedModel(record, weights_path, inference_cfg):
    """Loaded predictor of a registered model through its adapter (kept for callers of the former YOLO-only class)."""
    from ..adapters import adapter_for
    return adapter_for(record).load(record, weights_path, inference_cfg)


class ModelCache:
    """Loaded predictors per model id (any adapter / task type)."""

    def __init__(self, registry, inference_cfg):
        self.registry, self.cfg = registry, inference_cfg
        self._models = {}
        self._lock = threading.Lock()

    def forget(self, model_id):
        """Drop a loaded predictor (its registry record changed, e.g. an output-class mapping)."""
        with self._lock:
            self._models.pop(model_id, None)

    def release(self, model_id):
        """Forget a predictor AND return its memory now (switching models: never two models resident longer than
        needed). Callers still holding the predictor keep a working object until they drop it."""
        with self._lock:
            had = self._models.pop(model_id, None) is not None
        if had:
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:                                   # pragma: no cover - torch missing / no CUDA
                pass
        return had

    def loaded_ids(self):
        with self._lock:
            return list(self._models)

    def get(self, model_id):
        with self._lock:
            if model_id not in self._models:
                rec = self.registry.get_model(model_id)
                self._models[model_id] = LoadedModel(rec, self.registry.weights_path(model_id), self.cfg)
            return self._models[model_id]


def class_color_bgr(name):
    """Stable, distinct colour per class name."""
    h = (sum(ord(ch) * (i + 7) for i, ch in enumerate(name)) * 47) % 180
    hsv = np.uint8([[[h, 200, 230]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_detections(img_bgr, detections, expected=None, min_conf=0.0):
    """Boxes + labels; detections below min_conf are drawn dashed-grey (ignored by the recipe rules)."""
    out = img_bgr.copy()
    th = max(2, int(round(max(out.shape[:2]) / 450)))
    fs = max(0.5, max(out.shape[:2]) / 1400)
    for d in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
        counted = d["conf"] >= min_conf
        col = class_color_bgr(d["class_name"]) if counted else (150, 150, 150)
        if expected is not None and counted and d["class_name"] not in expected:
            col = (60, 60, 230)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th if counted else 1)
        label = f"{d['class_name']} {d['conf'] * 100:.0f}%"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, th - 1))
        cv2.rectangle(out, (x1, max(0, y1 - tht - 8)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(out, label, (x1 + 3, max(tht, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                    max(1, th - 1), cv2.LINE_AA)
    return out


def draw_diagnosis(img_bgr, outcomes):
    """Per-image diagnosis: correct = green, wrong class = orange (predicted vs ground truth), missed ground truth =
    red, false positive = magenta. Boxes in image pixels (from evaluation.diagnose_image)."""
    out = img_bgr.copy()
    th = max(2, int(round(max(out.shape[:2]) / 500)))
    fs = max(0.6, max(out.shape[:2]) / 1400)
    col = {"correct": (40, 200, 40), "wrong_class": (0, 140, 255), "missed": (40, 40, 230),
           "false_positive": (220, 40, 220)}
    for o in outcomes:
        c = col[o["outcome"]]
        box = o["pred_box"] or o["gt_box"]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        if o["outcome"] == "wrong_class" and o["gt_box"]:
            g = [int(round(v)) for v in o["gt_box"]]
            cv2.rectangle(out, (g[0], g[1]), (g[2], g[3]), (40, 200, 40), max(1, th // 2))
        cv2.rectangle(out, (x1, y1), (x2, y2), c, th)
        short = lambda n: n.split("_")[0] if n else "?"
        cf = f"{o['conf']:.2f}" if o.get("conf") is not None else ""
        text = {"correct": f"{short(o['pred'])} {cf}",
                "wrong_class": f"{short(o['pred'])} {cf} (GT {short(o['gt'])})",
                "missed": f"MISSED {short(o['gt'])}",
                "false_positive": f"FP {short(o['pred'])} {cf}"}[o["outcome"]]
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, th // 2))
        ty = max(tht + 4, y1 - 4)
        cv2.rectangle(out, (x1, ty - tht - 4), (x1 + tw + 6, ty + 4), c, -1)
        cv2.putText(out, text, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, th // 2),
                    cv2.LINE_AA)
    return out


def draw_comparison(img_bgr, gt_boxes, predictions, conf=0.0):
    """Ground truth (green, thin, 'GT') vs predictions (class colour, labelled) for failed-scenario review."""
    out = draw_detections(img_bgr, [p for p in predictions if p["conf"] >= conf])
    th = max(1, int(round(max(out.shape[:2]) / 900)))
    fs = max(0.45, max(out.shape[:2]) / 1600)
    for b in gt_boxes:
        x1, y1, x2, y2 = (int(round(b[k])) for k in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 220, 40), th)
        cv2.putText(out, "GT " + b["class_name"], (x1 + 2, y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (40, 220, 40),
                    max(1, th), cv2.LINE_AA)
    return out
