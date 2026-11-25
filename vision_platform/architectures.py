"""Detector architectures (YOLOv8n, YOLO11n, YOLO11s, ...): which network a checkpoint IS, and which start weights a
training can begin from.

The architecture is chosen when TRAINING (Training -> Start from): the start weights decide the network that is
trained, and the trained candidate keeps it. Live inspection simply runs the model deployed for the product, whatever
its architecture - it never offers a model choice.

    training:
      fallback_base_weights: assets/base_weights/yolov8n.pt    # YOLOv8n, the default
      start_weights: {yolo11n: assets/base_weights/yolo11n.pt, yolo11s: assets/base_weights/yolo11s.pt}

A file is identified by its own network (adapters.ultralytics_yolo.checkpoint_info), never by its name: a start-weights
file that is not the network its key names is not offered. Files are only read; nothing is downloaded.
"""
import hashlib
import json
import re
import threading
from pathlib import Path

ARCH_RE = re.compile(r"^(yolov8|yolo11)[nsmlx]$")
DEFAULT_ARCHITECTURE = "yolov8n"
# Ultralytics' published GFLOPs at 640 px (model tables) - used only to scale a CPU training-time estimate when this
# PC has not trained that architecture yet; the estimate says so
GFLOPS = {"yolov8n": 8.7, "yolov8s": 28.6, "yolov8m": 78.9, "yolo11n": 6.5, "yolo11s": 21.5, "yolo11m": 68.0}


def pretty(arch):
    """'yolo11n' -> 'YOLO11n', 'yolov8n' -> 'YOLOv8n'."""
    return re.sub(r"^yolo", "YOLO", arch) if arch else "unknown architecture"


# ==================================================================== architecture of files and registry models
_file_cache, _file_lock = {}, threading.Lock()


def _md5(path):
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_file(path):
    """checkpoint_info + md5 of a file, cached per (path, size, mtime). Raises InferenceError with a plain reason."""
    from .adapters.ultralytics_yolo import checkpoint_info
    p = Path(path)
    st = p.stat() if p.is_file() else None
    key = (str(p.resolve()), st and st.st_size, st and st.st_mtime_ns)
    with _file_lock:
        if st is not None and key in _file_cache:
            return dict(_file_cache[key])
    info = checkpoint_info(p)                     # raises for a missing / empty / corrupt / non-detector file
    info["md5"] = _md5(p)
    with _file_lock:
        _file_cache[key] = dict(info)
    return info


class ArchitectureIndex:
    """Architecture of each registered detector, detected once from its weights and cached by md5
    (models/architectures.json) - existing model records are never rewritten."""

    def __init__(self, registry):
        self.registry = registry
        self.path = registry.dir / "architectures.json"
        self._lock = threading.Lock()

    def _read(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def of(self, m):
        """'yolov8n' / 'yolo11s' / None (not an Ultralytics detector, or not readable)."""
        if m is None or m.get("task_type", "detection") != "detection" or \
                self.registry.adapter_id(m) != "ultralytics_detect":
            return None
        if m.get("architecture"):
            return m["architecture"]
        md5 = m.get("md5")
        with self._lock:
            known = self._read()
            if md5 and md5 in known:
                return known[md5].get("architecture")
        from .adapters.ultralytics_yolo import InferenceError, checkpoint_info
        try:
            i = checkpoint_info(self.registry.weights_path(m["id"]))
            rec = {"architecture": i["architecture"], "family": i["family"], "scale": i["scale"], "how": i["how"]}
        except InferenceError as e:
            rec = {"architecture": None, "error": str(e)}
        if md5:
            with self._lock:
                known = self._read()
                known[md5] = rec
                from .storage import write_json
                write_json(self.path, known)
        return rec["architecture"]


# ==================================================================== start weights of a training
def start_weights(cfg):
    """Every configured start-weights file, default (YOLOv8n) first:
    [{architecture, label, path, ok, message, params}]. ok False: missing / unreadable / not the named network - such
    a file is shown with its reason and never offered."""
    t = cfg["training"]
    entries = [(DEFAULT_ARCHITECTURE, t.get("fallback_base_weights"))]
    for arch, path in (t.get("start_weights") or {}).items():
        if not ARCH_RE.match(str(arch)):
            raise ValueError(f"training.start_weights: {arch!r} is not a supported detector architecture "
                             "(yolov8n/s/m/l/x, yolo11n/s/m/l/x)")
        if arch != DEFAULT_ARCHITECTURE:
            entries.append((arch, path))
    out = []
    from .adapters.ultralytics_yolo import InferenceError
    for arch, path in entries:
        if not path:
            continue
        p = cfg.path(path)
        tag = "current model" if arch == DEFAULT_ARCHITECTURE else "new option"
        o = {"architecture": arch, "label": f"{pretty(arch)} — {tag} (start weights {p.name})", "path": str(p),
             "ok": False, "params": None}
        if not p.is_file():
            out.append({**o, "message": f"{pretty(arch)}: start weights not found at {p} (nothing is downloaded)"})
            continue
        try:
            info = inspect_file(p)
        except InferenceError as e:
            out.append({**o, "message": f"{pretty(arch)}: start weights unusable - {e}"})
            continue
        if info["architecture"] != arch:
            out.append({**o, "message": f"{pretty(arch)}: {p.name} is a {pretty(info['architecture'])} network, not "
                                        f"{pretty(arch)} - not offered"})
            continue
        out.append({**o, "ok": True, "params": info["params"],
                    "message": f"{pretty(arch)} start weights {p.name} ({info['params'] / 1e6:.1f} M parameters)"})
    return out
