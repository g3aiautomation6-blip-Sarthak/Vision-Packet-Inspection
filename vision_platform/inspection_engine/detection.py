"""ModelLoader + DetectionService on top of the platform's model registry / cache (no new model handling).

The variant's model comes from the existing product configuration (deployed model or an explicit selection) - no
path is hard-coded. Loaded ONCE through `platform.model_cache` and reused for every frame. Health is explicit: the
model's class names must contain every recipe identity (the class mapping is read from the model, never assumed by
index), otherwise the engine is not ready.
"""
from __future__ import annotations

import time

from .contracts import Det


class ModelLoader:
    def __init__(self, platform, model_record):
        self.p, self.record = platform, model_record
        self.health = {"ready": False, "model_id": model_record.get("id"), "name": model_record.get("name"),
                       "version": model_record.get("version"), "md5": model_record.get("md5"), "error": None}

    def load(self, required_classes):
        try:
            t = time.perf_counter()
            cache = getattr(self.p, "model_cache", None) or self.p.models   # platform | InspectionService
            m = cache.get(self.record["id"])
            names = list(m.names)
            missing = [c for c in required_classes if c not in names]
            self.health.update(classes=dict(enumerate(names)), load_s=round(time.perf_counter() - t, 2),
                               imgsz=getattr(m, "imgsz", None) or m.cfg.get("imgsz"),
                               runtime=getattr(m, "runtime", None), device=getattr(m, "device", None))
            if missing:
                self.health["error"] = f"model classes do not contain the recipe identities {missing}"
                return None
            self.health["ready"] = True
            return m
        except Exception as e:  # noqa: BLE001
            self.health["error"] = f"model could not be loaded: {e!r}"[:300]
            return None


class DetectionService:
    """detect(frame) -> [Det] (pixel boxes, class names, confidences); multiple packets per frame, no ROI."""

    def __init__(self, loaded_model, min_conf=0.25, nms_iou=0.5, agnostic=True):
        self.m, self.min_conf, self.nms_iou, self.agnostic = loaded_model, min_conf, nms_iou, agnostic
        self.last_ms = None

    def detect(self, frame_bgr):
        t = time.perf_counter()
        out = [Det(tuple(float(v) for v in d["box"]), d["class_name"], float(d["conf"]))
               for d in self.m.predict(frame_bgr, self.min_conf, iou=self.nms_iou, agnostic=self.agnostic)]
        self.last_ms = (time.perf_counter() - t) * 1000
        return out
