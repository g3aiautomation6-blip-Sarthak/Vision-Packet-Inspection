"""Ultralytics YOLO adapters: detector (.pt, task=detect) and image classifier (.pt, task=classify). CPU only."""
import csv
import threading
import time
from pathlib import Path

import numpy as np

from . import AdapterError, ModelAdapter, register_adapter


class InferenceError(RuntimeError):
    pass


def _yolo(path, task):
    try:
        from ultralytics import YOLO
    except Exception as e:                                  # pragma: no cover - environment problem
        raise InferenceError(f"Ultralytics is not available: {e}")
    if not Path(path).exists():
        raise InferenceError(f"weights missing: {path}")
    try:
        return YOLO(str(path), task=task)
    except Exception as e:                                  # corrupt / truncated checkpoint
        raise InferenceError(f"cannot load model weights {Path(path).name}: {type(e).__name__}: {e}") from e


def _names(model):
    return [model.names[i] for i in sorted(model.names)]


def _parity_checked_runtime(weights_path, allow=("openvino", "onnx")):
    """(path, [h, w], runtime, device) of a faster export of THESE weights that tools/export_onnx_runtime.py
    parity-checked - OpenVINO first (Intel iGPU: unaffected by CPU load), then ONNX Runtime - else None."""
    import hashlib
    import json
    d = Path(weights_path).parent
    digest = None
    for fmt in allow:
        try:
            info = json.loads((d / f"{fmt}_runtime.json").read_text(encoding="utf-8"))
            f = d / info["file"]
            if not info.get("passed") or not f.exists():
                continue
            if digest is None:
                h = hashlib.sha256()
                with open(weights_path, "rb") as fh:
                    for b in iter(lambda: fh.read(1 << 20), b""):
                        h.update(b)
                digest = h.hexdigest()
            if digest != info.get("source_sha256"):
                continue
            device = info.get("device") or "cpu"
            if fmt == "openvino":
                import openvino as ov
                if device.endswith("gpu") and "GPU" not in ov.Core().available_devices:
                    device = "intel:cpu"                   # no usable iGPU (driver) -> OpenVINO on the CPU
            return f, info["imgsz"], {"onnx": "onnxruntime"}.get(fmt, fmt), device
        except (OSError, ValueError, KeyError, ImportError):
            continue
    return None


class DetectPredictor:
    """A loaded Ultralytics detector. Calls are serialised (one model object per process)."""
    task_type = "detection"

    def __init__(self, record, weights_path, inference_cfg):
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise InferenceError(f"weights missing: {weights_path}")
        self.record = record
        self.cfg = {**inference_cfg, **(record.get("preprocessing") or {})}
        self.runtime, self.imgsz, self.device = "pytorch", int(self.cfg["imgsz"]), str(self.cfg["device"])
        fast = (_parity_checked_runtime(weights_path, tuple(inference_cfg.get("accelerated_runtimes",
                                                                              ("openvino", "onnx"))))
                if inference_cfg.get("prefer_onnx", True) else None)
        if fast is not None:                               # same detections (parity-checked), much faster
            self.model = _yolo(fast[0], "detect")
            self.imgsz, self.runtime, self.device = tuple(fast[1]), fast[2], fast[3]
        else:
            self.model = _yolo(weights_path, "detect")
        names = _names(self.model)
        # weights_classes = the names stored in the weights; classes = the platform's current names (a class rename
        # maps them by index - the weights are never modified)
        if names != list(record.get("weights_classes") or record["classes"]):
            raise InferenceError(f"weights of {record['id']} do not match its registered classes")
        self.names = list(record["classes"])
        self._lock = threading.Lock()
        self.predict(np.zeros((480, 640, 3), np.uint8))   # warm-up (as POC2's Detector): the first real image is
                                                          # not a 1 s outlier (measured by the benchmark)

    def predict(self, img_bgr, conf=None, iou=None, agnostic=None):
        """iou / agnostic: per-recipe NMS overrides (live engine); None = the model's inference settings."""
        c = self.cfg
        with self._lock:
            r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=float(conf if conf is not None else c["min_conf"]),
                                   iou=float(iou if iou is not None else c["nms_iou"]),
                                   agnostic_nms=bool(agnostic if agnostic is not None else c["agnostic_nms"]),
                                   device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        cls = r.boxes.cls.cpu().numpy().astype(int)
        cf = r.boxes.conf.cpu().numpy()
        xyxy = r.boxes.xyxy.cpu().numpy()
        return [{"class_name": self.names[k], "conf": float(p), "box": [float(v) for v in b]}
                for k, p, b in zip(cls, cf, xyxy)]


class ClassifyPredictor:
    """A loaded Ultralytics image classifier: whole-image labels, or crops (specialist use)."""
    task_type = "classification"

    def __init__(self, record, weights_path, inference_cfg):
        self.record = record
        self.model = _yolo(weights_path, "classify")
        raw = _names(self.model)
        if names_mismatch(raw, record.get("weights_classes") or record["classes"]):
            raise InferenceError(f"weights of {record['id']} do not match its registered classes")
        self.names = list(record["classes"])
        pre = record.get("preprocessing") or {}
        self.imgsz = int(pre.get("imgsz") or 224)
        self.pad = float(pre.get("crop_pad", 0.1))
        self.device = str(inference_cfg.get("device", "cpu"))
        self._lock = threading.Lock()
        self.predict(np.zeros((self.imgsz, self.imgsz, 3), np.uint8))

    def probs(self, imgs_bgr):
        with self._lock:
            rs = self.model.predict(list(imgs_bgr), imgsz=self.imgsz, device=self.device, verbose=False)
        return [r.probs.data.cpu().numpy().astype(np.float64) for r in rs]

    def predict(self, img_bgr, conf=None):
        p = self.probs([img_bgr])[0]
        out = [{"class_name": n, "conf": float(v)} for n, v in zip(self.names, p)]
        return sorted(out, key=lambda d: -d["conf"])

    def classify_crops(self, img_bgr, boxes):
        """Probability vectors (class order = self.names) per box; None where the crop is degenerate."""
        from .onnx_classifier import crop_box
        crops = [crop_box(img_bgr, b, self.pad) for b in boxes]
        ok = [c for c in crops if c is not None]
        res = iter(self.probs(ok)) if ok else iter(())
        return [None if c is None else next(res) for c in crops]


def names_mismatch(a, b):
    return list(a) != list(b)


# ==================================================================== detector architecture of a checkpoint
# Family = the network's own building blocks, never the file name (checkpoints written by older Ultralytics versions -
# e.g. every platform-trained YOLOv8n - store no yaml_file / scale). Scale = (layer-0 width, layer-2 repeats) matched
# against the family's bundled YAML scales, unless the checkpoint records it.
FAMILIES = {"yolo11": {"blocks": {"C3k2", "C2PSA"}, "yaml": "yolo11.yaml"},
            "yolov8": {"blocks": {"C2f"}, "excludes": {"C3k2"}, "yaml": "yolov8.yaml"}}


def _family_of(modules):
    for fam, d in FAMILIES.items():
        if d["blocks"] <= modules and not (d.get("excludes", set()) & modules):
            return fam
    return None


def _scale_from_structure(net, family):
    """(scale, how): match the first conv width and the first block's repeats with the family YAML's scales."""
    import math
    from ultralytics.nn.tasks import yaml_model_load
    ref = yaml_model_load(FAMILIES[family]["yaml"])
    layers = list(net.model)
    ch0 = int(layers[0].conv.out_channels)
    reps = len(getattr(layers[2], "m", []))
    base_ch, base_n = ref["backbone"][0][3][0], ref["backbone"][2][1]
    hits = []
    for s, (depth, width, max_ch) in ref["scales"].items():
        exp_ch = int(math.ceil(min(base_ch, max_ch) * width / 8) * 8)
        exp_n = max(round(base_n * depth), 1) if base_n > 1 else base_n
        if exp_ch == ch0 and exp_n == reps:
            hits.append(s)
    return (hits[0], "structure") if len(hits) == 1 else (None, f"structure ambiguous ({ch0} ch, {reps} repeats)")


def checkpoint_info(path):
    """What an Ultralytics .pt checkpoint IS, read from its network: {"architecture": "yolo11s" | "yolov8n" | None,
    "family", "scale", "task", "classes", "nc", "params", "yaml_file", "how"}. Never downloads anything (the file must
    exist); raises InferenceError with a plain reason for a missing, empty, corrupt or non-detector file."""
    p = Path(path)
    if not p.is_file():
        raise InferenceError(f"weights file not found: {p}")
    if p.suffix.lower() != ".pt":
        raise InferenceError(f"{p.name} is not a .pt checkpoint")
    if p.stat().st_size == 0:
        raise InferenceError(f"{p.name} is empty (0 bytes)")
    try:
        import torch
        from ultralytics.nn import tasks
    except Exception as e:                                  # pragma: no cover - environment problem
        raise InferenceError(f"Ultralytics is not available: {e}")
    try:
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
    except Exception as e:
        raise InferenceError(f"cannot read {p.name} (corrupt or truncated checkpoint): {type(e).__name__}: {e}") from e
    net = (ck.get("ema") or ck.get("model")) if isinstance(ck, dict) else None
    if net is None or not hasattr(net, "yaml") or not hasattr(net, "model"):
        raise InferenceError(f"{p.name} is not an Ultralytics model checkpoint")
    task = tasks.guess_model_task(net)
    if task != "detect":
        raise InferenceError(f"{p.name} is a {task} model, not a detector")
    y = net.yaml or {}
    modules = {str(layer[2]) for layer in (y.get("backbone") or []) + (y.get("head") or [])}
    family = _family_of(modules)
    scale, how = (y.get("scale") or None), "checkpoint"
    if family and y.get("yaml_file"):                       # recorded by Ultralytics: must agree with the network
        import re
        m = re.match(r"(yolov8|yolo11)([nsmlx])?", Path(str(y["yaml_file"])).stem)
        if m and m.group(1) != family:
            raise InferenceError(f"{p.name}: its recorded architecture {y['yaml_file']} does not match its network "
                                 f"({family} blocks) - the checkpoint is inconsistent")
        scale = scale or (m.group(2) if m else None)
    if family and not scale:
        scale, how = _scale_from_structure(net, family)
    names = getattr(net, "names", None) or {}
    classes = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    return {"architecture": f"{family}{scale}" if family and scale else None, "family": family, "scale": scale,
            "task": task, "classes": classes, "nc": int(y.get("nc") or len(classes)),
            "params": int(sum(x.numel() for x in net.parameters())), "yaml_file": y.get("yaml_file"), "how": how}


def _results(run_dir, keys):
    p = Path(run_dir) / "results.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as fh:
        return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(fh)]


def _f(r, k):
    try:
        return float(r.get(k, 0) or 0)
    except ValueError:
        return 0.0


class _UltralyticsBase(ModelAdapter):
    requires = ("ultralytics", "torch")
    suffixes = (".pt",)
    weights_name = "weights.pt"
    trainable = True
    yolo_task = ""

    def read_classes(self, path):
        m = _yolo(path, self.yolo_task)
        if getattr(m, "task", self.yolo_task) != self.yolo_task:
            raise AdapterError(f"{Path(path).name} is a {m.task} model, not {self.yolo_task}")
        return _names(m)

    def _run(self, job, job_dir, hooks, model, data):
        p = job["params"]
        t0 = time.time()
        times = []

        best = {"fitness": None, "epoch": None}

        def threads():
            # Ultralytics sets torch's thread count itself when imported / set up (measured: 8 on this PC whatever
            # the job asked for) - the job's value is applied again here, after its setup, and then recorded
            import torch
            if p.get("threads"):
                torch.set_num_threads(int(p["threads"]))

        def on_batch_end(trainer):
            if hooks["cancelled"]():
                trainer.stop = True                          # Ultralytics stops between batches

        def on_train_start(trainer):
            # what Ultralytics ACTUALLY uses (never assumed from the request)
            import torch
            threads()
            a = trainer.args
            used = {"device": str(trainer.device), "cuda": bool(torch.cuda.is_available()),
                    "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
                    "epochs": a.epochs, "imgsz": a.imgsz, "batch": a.batch, "patience": a.patience,
                    "workers": a.workers, "cache": a.cache, "optimizer": str(a.optimizer),
                    "augment": {k: getattr(a, k, None) for k in ("mosaic", "close_mosaic", "fliplr", "flipud",
                                                                  "degrees", "translate", "scale", "hsv_h", "hsv_s",
                                                                  "hsv_v")},
                    "train_images": len(getattr(trainer.train_loader, "dataset", []) or []),
                    "resumed_from_epoch": int(trainer.start_epoch) if getattr(trainer, "start_epoch", 0) else 0}
            hooks["progress"](phase="training", actual=used)
            hooks["log"](f"actual training configuration: {used}")
            if hooks.get("actual"):
                hooks["actual"](used)

        def on_epoch_end(trainer):
            m = {k: round(float(v), 4) for k, v in (trainer.metrics or {}).items()}
            ep = min(int(trainer.epoch) + 1, p["epochs"])    # the final validation re-fires this callback
            now = time.time()
            times.append(now)
            f = getattr(trainer, "fitness", None)
            if f is not None and (best["fitness"] is None or float(f) >= best["fitness"]):
                best.update(fitness=float(f), epoch=ep)
            per = (times[-1] - times[0]) / (len(times) - 1) if len(times) >= 2 else now - t0
            hooks["progress"](phase="training", epoch=ep, epochs=p["epochs"], metrics=m, elapsed_s=round(now - t0),
                              best_fitness=float(trainer.best_fitness or 0), best_epoch=best["epoch"],
                              epoch_s=round(per, 1), eta_s=round(per * max(0, p["epochs"] - ep)),
                              patience=p["patience"])
            hooks["log"](f"epoch {ep}/{p['epochs']} ({per:.0f} s/epoch) {m}")

        model.add_callback("on_pretrain_routine_start", lambda trainer: threads())
        model.add_callback("on_train_batch_end", on_batch_end)
        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_fit_epoch_end", on_epoch_end)
        if job.get("resume_from"):                           # an interrupted job continues from its last checkpoint
            model.train(resume=True, device=p.get("device") or "cpu", workers=int(p.get("workers", 0)))
        else:
            model.train(data=data, epochs=p["epochs"], imgsz=p["imgsz"], batch=p["batch"], patience=p["patience"],
                        device=p.get("device") or "cpu", workers=int(p.get("workers", 0)),
                        cache=p.get("cache") or False, project=str(Path(job_dir) / "run"), name="train",
                        exist_ok=True, plots=False, amp=False, seed=0, deterministic=False, verbose=True, val=True)
        run_dir = Path(job_dir) / "run" / "train"
        best = run_dir / "weights" / "best.pt"               # the best VALIDATION checkpoint (Ultralytics fitness)
        if not best.exists():
            best = run_dir / "weights" / "last.pt"
        return (best if best.exists() else None), self.metrics(run_dir)


class UltralyticsDetect(_UltralyticsBase):
    id = "ultralytics_detect"
    label = "Ultralytics YOLO detector (.pt)"
    task_type = "detection"
    dataset_format = "yolo-detect"
    yolo_task = "detect"

    def load(self, record, path, inference_cfg):
        return DetectPredictor(record, path, inference_cfg)

    def checkpoint_info(self, path):
        return checkpoint_info(path)

    def base_options(self, cfg, registry):
        """Approved models to fine-tune (same architecture as they are) and the start weights of each configured
        architecture - YOLOv8n first, then e.g. YOLO11n / YOLO11s (vision_platform.architectures.start_weights).
        The start weights decide which network is trained."""
        from ..architectures import ArchitectureIndex, pretty, start_weights
        out, index = [], ArchitectureIndex(registry)
        for m in registry.list_models():
            if m["status"] == "approved" and registry.adapter_id(m) == self.id:
                arch = index.of(m)
                out.append((f"Fine-tune {m['name']} v{m['version']}" + (f" ({pretty(arch)})" if arch else ""),
                            {"type": "model", "model_id": m["id"], "architecture": arch}))
        for sw in start_weights(cfg):
            if sw["ok"]:
                out.append((sw["label"], {"type": "weights", "path": sw["path"], "architecture": sw["architecture"]}))
        return out

    @staticmethod
    def metrics(run_dir):
        rows = _results(run_dir, ())
        if not rows:
            return {}
        best = max(rows, key=lambda r: 0.1 * _f(r, "metrics/mAP50(B)") + 0.9 * _f(r, "metrics/mAP50-95(B)"))
        pick = lambda r: {"epoch": int(_f(r, "epoch")), "precision": _f(r, "metrics/precision(B)"),
                          "recall": _f(r, "metrics/recall(B)"), "mAP50": _f(r, "metrics/mAP50(B)"),
                          "mAP50-95": _f(r, "metrics/mAP50-95(B)")}
        return {"epochs_trained": len(rows), "best_epoch": pick(best), "last_epoch": pick(rows[-1]),
                "note": "validation-split metrics computed by Ultralytics during training (not an acceptance test)"}

    def train(self, job, job_dir, hooks):
        from ultralytics import YOLO
        model = YOLO(job.get("resume_from") or job["base"]["weights"])
        return self._run(job, job_dir, hooks, model, job["data_yaml"])


class UltralyticsClassify(_UltralyticsBase):
    id = "ultralytics_classify"
    label = "Ultralytics YOLO image classifier (.pt)"
    task_type = "classification"
    dataset_format = "imagefolder"
    yolo_task = "classify"
    MODEL_YAML = "yolov8n-cls.yaml"

    def load(self, record, path, inference_cfg):
        return ClassifyPredictor(record, path, inference_cfg)

    def base_options(self, cfg, registry):
        out = []
        for m in registry.list_models():
            if m["status"] == "approved" and registry.adapter_id(m) == self.id:
                out.append((f"Fine-tune {m['name']} v{m['version']}", {"type": "model", "model_id": m["id"]}))
        fb = cfg.path(cfg["training"]["fallback_base_weights"])
        if fb.exists():
            out.append((f"YOLOv8n-cls, backbone transferred from {fb.name} (offline)",
                        {"type": "transfer", "path": str(fb), "model_yaml": self.MODEL_YAML}))
        return out

    @staticmethod
    def metrics(run_dir):
        rows = _results(run_dir, ())
        if not rows:
            return {}
        best = max(rows, key=lambda r: _f(r, "metrics/accuracy_top1"))
        pick = lambda r: {"epoch": int(_f(r, "epoch")), "top1": _f(r, "metrics/accuracy_top1")}
        return {"epochs_trained": len(rows), "best_epoch": pick(best), "last_epoch": pick(rows[-1]),
                "note": "validation-split top-1 accuracy computed by Ultralytics during training (not an acceptance "
                        "test)"}

    def train(self, job, job_dir, hooks):
        from ultralytics import YOLO
        base = job["base"]
        if base.get("type") == "transfer":
            model = YOLO(base.get("model_yaml") or self.MODEL_YAML, task="classify")
            model.load(base["weights"])                     # backbone layers whose names / shapes match
        else:
            model = YOLO(base["weights"], task="classify")
        return self._run(job, job_dir, hooks, model, job["data_dir"])


register_adapter(UltralyticsDetect())
register_adapter(UltralyticsClassify())
