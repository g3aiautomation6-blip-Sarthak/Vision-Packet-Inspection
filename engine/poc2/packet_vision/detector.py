"""YOLO detector wrapper. Loads .pt / .onnx / OpenVINO exports through Ultralytics and reports what it really runs."""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import CLASS_NAMES


@dataclass
class Detection:
    cls: int
    conf: float        # identity confidence used as class evidence (detector conf, or fused P2/P3 confidence)
    box: np.ndarray    # xyxy, pixels of the frame given to detect()
    det_cls: int = -1  # raw detector class/conf, kept for diagnostics
    det_conf: float = 0.0
    spec: dict = None  # P2/P3 specialist evidence when it was applied (cls/conf then hold the fused identity)

    @property
    def name(self):
        return CLASS_NAMES[self.cls]


class Detector:
    def __init__(self, cfg):
        from ultralytics import YOLO
        t0 = time.perf_counter()
        self.cfg = cfg
        path = Path(cfg.weights)
        if not path.exists():
            raise FileNotFoundError(f"STARTUP CHECK FAILED - detector weights not found: {path} "
                                    f"(set detector.weights in packet_vision/config.yaml)")
        self.model = YOLO(str(path), task="detect")
        self.device = str(cfg.device)
        if self.device != "cpu":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError(f"config asks for device {self.device} but CUDA is not available")
        names = [self.model.names[i] for i in sorted(self.model.names)]
        expected_n = int(getattr(cfg, "num_classes", len(CLASS_NAMES)))
        if len(names) != expected_n or names != CLASS_NAMES:
            raise ValueError(f"STARTUP CHECK FAILED - wrong detector model {path}: it has {len(names)} classes {names}; "
                             f"the inspection needs exactly the {len(CLASS_NAMES)} frozen classes {CLASS_NAMES}")
        self.backend = {".pt": "pytorch", ".onnx": "onnxruntime"}.get(path.suffix, "openvino" if path.is_dir() else path.suffix)
        # warm-up so the first live frame is not an outlier
        self.detect(np.zeros((480, 640, 3), np.uint8))
        self.load_time_s = time.perf_counter() - t0
        # architecture as recorded inside the checkpoint (e.g. "yolov8n"), not guessed from the folder name
        ckpt = getattr(self.model, "ckpt", None) or {}
        arch = Path(str((ckpt.get("train_args") or {}).get("model", ""))).stem if isinstance(ckpt, dict) else ""
        try:
            rel = str(path.relative_to(Path(__file__).resolve().parent.parent))
        except ValueError:
            rel = str(path)
        import hashlib
        md5 = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() if path.is_file() else ""
        self.info = {"name": getattr(cfg, "name", arch or path.stem), "weights": rel, "weights_abs": str(path),
                     "md5": md5, "model_dir": arch or path.stem, "num_classes": len(names),
                     "classes": {i: n for i, n in enumerate(names)},
                     "backend": self.backend, "device": self._device_name(), "imgsz": cfg.imgsz,
                     "min_conf": cfg.min_conf, "nms_iou": cfg.nms_iou, "agnostic_nms": bool(cfg.agnostic_nms),
                     "load_time_s": round(self.load_time_s, 2)}

    def banner(self):
        """Startup report: which model is really loaded."""
        i = self.info
        lines = [f"YOLO Model : {i['name']}", f"Model path : {i['weights_abs']}", f"Model MD5  : {i['md5']}",
                 f"Classes    : {i['num_classes']}", f"Device     : {i['device']} ({i['backend']})",
                 f"Thresholds : conf {i['min_conf']} | NMS IoU {i['nms_iou']} | agnostic NMS {i['agnostic_nms']} | imgsz {i['imgsz']}"]
        lines += [f"   {k:2d}  {n}" for k, n in i["classes"].items()]
        return "\n".join(lines)

    def _device_name(self):
        if self.device == "cpu":
            import platform
            return f"CPU ({platform.processor() or platform.machine()})"
        import torch
        return f"CUDA:{self.device} ({torch.cuda.get_device_name(int(self.device))})"

    def detect(self, frame):
        r = self.model.predict(frame, imgsz=self.cfg.imgsz, conf=self.cfg.min_conf, iou=self.cfg.nms_iou,
                               agnostic_nms=self.cfg.agnostic_nms, device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        xyxy = r.boxes.xyxy.cpu().numpy()
        return [Detection(int(c), float(p), b.astype(np.float32), int(c), float(p)) for c, p, b in zip(cls, conf, xyxy)]
