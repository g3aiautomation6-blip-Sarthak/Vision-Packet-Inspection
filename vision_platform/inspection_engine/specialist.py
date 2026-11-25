"""Look-alike specialist (crop classifier, e.g. MobileNetV3-Small: <A> / <B> / OTHER_UNKNOWN) for the classes listed in
the variant's `recognition.lookalike_classes`. Loaded ONCE per session; runs only on eligible crops (a look-alike
detection, stable above the inverter). Class names come from the checkpoint's `classes_map` (product data).

classify(crop, yolo_class) -> {"status": <look-alike> | "OTHER_UNKNOWN" | "UNKNOWN" | "ABSTAIN", "identity": full class
name or None, "probs", "top_prob", "margin", "quality", "reason", "latency_ms"}
  ABSTAIN        crop too small / too blurred (quality gate - never an identity)
  UNKNOWN        top probability or margin below the validation-calibrated thresholds
  OTHER_UNKNOWN  not one of the look-alikes (never forced into one)
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np


def _blur(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


class LookalikeSpecialist:
    def __init__(self, checkpoint, device=None, threads=2):
        import torch
        import torch.nn as nn
        import torchvision.models as tvm
        self.torch = torch
        if threads:
            torch.set_num_threads(int(threads))
        self.path = Path(checkpoint)
        ck = torch.load(str(self.path), map_location="cpu", weights_only=True)   # tensors, class names and sizes only
        self.classes = list(ck["classes"])
        m = tvm.mobilenet_v3_small(weights=None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(self.classes))
        m.load_state_dict(ck["state_dict"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = m.eval().to(self.device)
        self.size, self.lb = int(ck["input_size"]), int(ck.get("letterbox_size", 256))
        self.pad = float(ck.get("crop_pad", 0.15))
        self.mean, self.std = np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32)
        self.tau, self.margin = float(ck["accept"]["tau"]), float(ck["accept"]["margin"])
        self.calibrated = bool(ck["accept"].get("calibrated"))
        self.min_side, self.blur_min = int(ck["quality"]["min_side"]), float(ck["quality"]["blur_min"])
        self.map = dict(ck.get("classes_map") or {})              # short label -> recipe class name
        self.other = [c for c in self.classes if c not in self.map][0]
        self.health = {"ready": True, "checkpoint": str(self.path), "device": str(self.device), "threads": threads,
                       "classes": self.classes, "accept_tau": self.tau, "accept_margin": self.margin,
                       "calibrated": self.calibrated, "trained": ck.get("trained"), "val_macro_f1": ck.get("val_macro_f1")}
        self._lock = threading.Lock()

    def crop(self, frame, box):
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        return frame[int(max(0, y1 - self.pad * bh)):int(min(H, y2 + self.pad * bh)),
                     int(max(0, x1 - self.pad * bw)):int(min(W, x2 + self.pad * bw))]

    def _tensor(self, crop):
        h, w = crop.shape[:2]
        k = self.lb / max(h, w)
        r = cv2.resize(crop, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
        sq = np.full((self.lb, self.lb, 3), 114, np.uint8)
        y0, x0 = (self.lb - r.shape[0]) // 2, (self.lb - r.shape[1]) // 2
        sq[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
        sq = cv2.resize(sq, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = (cv2.cvtColor(sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - self.mean) / self.std
        return self.torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

    def classify(self, crop, yolo_class=None):
        t0 = time.perf_counter()
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < self.min_side:
            return {"status": "ABSTAIN", "identity": None, "reason": f"crop smaller than {self.min_side}px",
                    "quality": {"size_ok": False}}
        lb = cv2.resize(crop, (self.lb, int(self.lb * crop.shape[0] / crop.shape[1])) if crop.shape[1] >= crop.shape[0]
                        else (int(self.lb * crop.shape[1] / crop.shape[0]), self.lb), interpolation=cv2.INTER_AREA)
        blur = _blur(lb)
        q = {"size_ok": True, "blur_score": round(blur, 1), "blur_ok": blur >= self.blur_min}
        if not q["blur_ok"]:
            return {"status": "ABSTAIN", "identity": None, "quality": q,
                    "reason": f"crop too blurred ({blur:.0f} < {self.blur_min:.0f})"}
        with self._lock, self.torch.no_grad():
            p = self.torch.softmax(self.model(self._tensor(crop)), 1)[0].cpu().numpy()
        order = np.argsort(p)[::-1]
        top, second = int(order[0]), int(order[1])
        top_p, margin = float(p[top]), float(p[top] - p[second])
        label = self.classes[top]
        res = {"probs": {c: round(float(v), 4) for c, v in zip(self.classes, p)}, "top_prob": round(top_p, 4),
               "margin": round(margin, 4), "quality": q, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        if label == self.other:
            return {**res, "status": "OTHER_UNKNOWN", "identity": None,
                    "reason": f"not a look-alike packet ({label} {top_p:.2f})"}
        if top_p < self.tau or margin < self.margin:
            return {**res, "status": "UNKNOWN", "identity": None,
                    "reason": f"{label} p={top_p:.2f} margin={margin:.2f} below the calibrated {self.tau:.2f}/{self.margin:.2f}"}
        return {**res, "status": label, "identity": self.map[label], "reason": f"{label} p={top_p:.2f} margin={margin:.2f}"}


class OnnxLookalikeSpecialist(LookalikeSpecialist):
    """A Kaggle-trained ONNX crop classifier (folder with model.onnx + config.json, all recipe classes) used as the
    look-alike specialist: only the look-alike classes (`lookalike`, e.g. P1/P2/P3) keep their own answer; every other
    class's probability is summed into OTHER_UNKNOWN ("not a look-alike"). Same classify() contract and quality gates
    as the .pt specialist; tau / margin are stricter than the export's validation thresholds (auto-correction)."""
    OTHER = "OTHER_UNKNOWN"

    def __init__(self, folder, lookalike, device=None, threads=2, tau=0.9, margin=0.15, min_side=32, blur_min=129.8):
        import json
        import onnxruntime as ort
        self.path = Path(folder)
        cfg = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
        self.sess = ort.InferenceSession(str(self.path / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.full = list(cfg["classes"])
        keep = [c for c in self.full if c in set(lookalike)]
        if not keep:
            raise ValueError(f"{self.path}: none of the look-alike classes {sorted(lookalike)} in {self.full}")
        self.map = {c.split("_")[0]: c for c in keep}            # short label -> recipe class name
        self.classes = list(self.map) + [self.OTHER]
        self.other = self.OTHER
        self.size, self.pad, self.pre = int(cfg["imgsz"]), float(cfg.get("pad", 0.15)), cfg["preprocessing"]
        self.tau, self.margin, self.calibrated = float(tau), float(margin), False
        self.min_side, self.blur_min = int(min_side), float(blur_min)
        self.device = "cpu"
        self.health = {"ready": True, "checkpoint": str(self.path), "device": "cpu (onnxruntime)", "threads": threads,
                       "classes": self.classes, "source_classes": self.full, "accept_tau": self.tau,
                       "accept_margin": self.margin, "calibrated": False, "format": "onnx"}
        self._lock = threading.Lock()

    def classify(self, crop, yolo_class=None):
        from ..adapters.onnx_classifier import to_tensor
        t0 = time.perf_counter()
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < self.min_side:
            return {"status": "ABSTAIN", "identity": None, "reason": f"crop smaller than {self.min_side}px",
                    "quality": {"size_ok": False}}
        lb = cv2.resize(crop, (256, int(256 * crop.shape[0] / crop.shape[1])) if crop.shape[1] >= crop.shape[0]
                        else (int(256 * crop.shape[1] / crop.shape[0]), 256), interpolation=cv2.INTER_AREA)
        blur = _blur(lb)
        q = {"size_ok": True, "blur_score": round(blur, 1), "blur_ok": blur >= self.blur_min}
        if not q["blur_ok"]:
            return {"status": "ABSTAIN", "identity": None, "quality": q,
                    "reason": f"crop too blurred ({blur:.0f} < {self.blur_min:.0f})"}
        x = np.ascontiguousarray(to_tensor(crop, self.size, self.pre)[None], dtype=np.float32)
        with self._lock:
            lg = self.sess.run(None, {self.inp: x})[0][0].astype(np.float64)
        e = np.exp(lg - lg.max())
        full = e / e.sum()
        pr = {s: float(full[self.full.index(c)]) for s, c in self.map.items()}
        pr[self.OTHER] = float(1.0 - sum(pr.values()))
        p = np.array([pr[c] for c in self.classes])
        order = np.argsort(p)[::-1]
        top, second = int(order[0]), int(order[1])
        top_p, margin = float(p[top]), float(p[top] - p[second])
        label = self.classes[top]
        res = {"probs": {c: round(float(v), 4) for c, v in zip(self.classes, p)}, "top_prob": round(top_p, 4),
               "margin": round(margin, 4), "quality": q, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        if label == self.OTHER:
            best = self.full[int(np.argmax(full))]
            return {**res, "status": self.OTHER, "identity": None,
                    "reason": f"not a look-alike packet ({best} {float(full.max()):.2f})"}
        if top_p < self.tau or margin < self.margin:
            return {**res, "status": "UNKNOWN", "identity": None,
                    "reason": f"{label} p={top_p:.2f} margin={margin:.2f} below {self.tau:.2f}/{self.margin:.2f}"}
        return {**res, "status": label, "identity": self.map[label], "reason": f"{label} p={top_p:.2f} margin={margin:.2f}"}
