"""Model adapters: the ONLY place that knows how a model family is loaded, run, trained and fed with data.

Every registered model, candidate and specialist names its adapter (model.json "adapter"). Services ask the adapter
instead of assuming a framework:

    adapter.task_type            "detection" | "classification" (vision_platform.tasktypes)
    adapter.available()          (ok, message) - e.g. its runtime package is installed
    adapter.read_classes(path)   class names stored in / next to the weights
    adapter.load(record, path, inference_cfg) -> predictor with .predict(img_bgr, conf=None), .names, .record
        detection predictions:      [{"class_name", "conf", "box": [x1, y1, x2, y2]}]
        classification predictions: [{"class_name", "conf"}] for every class, highest first
    adapter.trainable / .base_options(cfg, registry) / .train(job, job_dir, hooks)   (background worker only)
    adapter.dataset_format       export format the trainer consumes (tasktypes: yolo-detect, imagefolder)

Built in:
    ultralytics_detect     Ultralytics YOLO detector (.pt)       - the platform's / POC2's detectors
    ultralytics_classify   Ultralytics YOLO classifier (.pt)     - trains offline from yolov8n-cls.yaml
    onnx_classifier        any ONNX image classifier + config.json (classes + preprocessing), ONNX Runtime CPU
    torchvision_mobilenet  MobileNetV3 crop classifier trained on the platform (product identity verification)

A new model family = one module that defines a ModelAdapter subclass and calls register_adapter(). No service,
product or recipe code changes. (Specialists use the same adapters plus vision_platform.specialists.)
"""
import importlib.util


class AdapterError(ValueError):
    pass


class ModelAdapter:
    id = ""
    label = ""
    task_type = ""
    weights_name = "weights.pt"            # file name inside models/<id>/
    suffixes = (".pt",)
    trainable = False
    dataset_format = ""
    requires = ()                          # Python packages needed at runtime

    def available(self):
        missing = [m for m in self.requires if importlib.util.find_spec(m) is None]
        return (not missing, "missing Python package(s) " + ", ".join(missing) if missing else "available")

    def read_classes(self, path):
        raise AdapterError(f"{self.id}: cannot read class names - give them explicitly")

    def sidecar_files(self, path):
        """Extra files registered with the weights (e.g. a preprocessing config)."""
        return []

    def preprocessing(self, path):
        return {}

    def checkpoint_info(self, path):
        """{"architecture", "family", "scale", ...} read from the weights' own network (vision_platform.architectures);
        None when this model family has no architecture variants."""
        return None

    def load(self, record, path, inference_cfg):
        raise NotImplementedError

    def base_options(self, cfg, registry):
        return []

    def train(self, job, job_dir, hooks):
        raise AdapterError(f"{self.id} cannot be trained on this platform")

    def describe(self):
        ok, msg = self.available()
        return {"id": self.id, "label": self.label, "task_type": self.task_type, "trainable": self.trainable,
                "suffixes": list(self.suffixes), "dataset_format": self.dataset_format, "available": ok,
                "status": msg}


ADAPTERS = {}


def register_adapter(adapter):
    if not adapter.id or adapter.id in ADAPTERS:
        raise AdapterError(f"adapter id {adapter.id!r} is empty or already registered")
    from .. import tasktypes
    tasktypes.require_supported(adapter.task_type)
    ADAPTERS[adapter.id] = adapter
    return adapter


def get_adapter(adapter_id):
    a = ADAPTERS.get(adapter_id)
    if a is None:
        raise AdapterError(f"unknown model adapter {adapter_id!r} (installed: {', '.join(sorted(ADAPTERS))})")
    return a


LEGACY = {("ultralytics-yolo", "detect"): "ultralytics_detect"}


def adapter_id_of(record):
    """Adapter of a model record; records written before adapters existed are Ultralytics detectors."""
    if record.get("adapter"):
        return record["adapter"]
    return LEGACY.get((record.get("framework"), record.get("task")), "ultralytics_detect")


def adapter_for(record):
    return get_adapter(adapter_id_of(record))


def list_adapters(task_type=None):
    return [a.describe() for a in ADAPTERS.values() if task_type is None or a.task_type == task_type]


from . import mobilenet_verifier, onnx_classifier, ultralytics_yolo  # noqa: E402,F401  (built-in adapters register themselves)
