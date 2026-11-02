"""Bridge to the existing POC2 engine (try-packet/packet_vision). The engine is imported unchanged.

POC2 itself only accepts its 12 frozen classes and treats a second copy of a packet as DUPLICATE. The platform lifts
both limits WITHOUT editing POC2 (see pipeline_adapter.ensure_classes / PlatformDetector and
services/live_engine.py). What remains are real capability limits, reported by live_compatibility(): the engine must
be present and the model must be able to detect every recipe class - configuration alone never creates capability.
"""
import sys


class EngineUnavailable(RuntimeError):
    pass


def _ensure_path(cfg):
    root = cfg.engine_root
    if not (root / "packet_vision" / "__init__.py").exists():
        raise EngineUnavailable(f"POC2 engine not found at {root} (set engine_root in platform_config.yaml)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def engine_status(cfg):
    """(available, message)"""
    try:
        _ensure_path(cfg)
        import packet_vision.products  # noqa: F401
        return True, f"POC2 engine at {cfg.engine_root}"
    except Exception as e:
        return False, str(e)


def frozen_classes(cfg):
    """The 12 frozen POC2 classes (the engine's list may have been extended at runtime: only the first 12 are frozen)."""
    _ensure_path(cfg)
    from packet_vision.products import CLASS_NAMES, NUM_CLASSES
    return list(CLASS_NAMES[:NUM_CLASSES])


def poc2_products(cfg):
    _ensure_path(cfg)
    from packet_vision.products import PRODUCT_LABELS, PRODUCTS
    return {k: dict(v) for k, v in PRODUCTS.items()}, dict(PRODUCT_LABELS)


def engine_detector_defaults(cfg):
    """The engine's own detector settings (packet_vision/config.yaml), reused for still-image inference."""
    _ensure_path(cfg)
    from packet_vision.config import load_config
    d = load_config().detector
    return {"imgsz": int(d.imgsz), "nms_iou": float(d.nms_iou), "agnostic_nms": bool(d.agnostic_nms),
            "weights": d.weights}


def live_compatibility(cfg, model, expected_counts):
    """Blocking reasons for live inspection of this model + recipe (empty = runnable). Informational notes are not
    blockers: a model with non-frozen classes runs through the platform detector adapter."""
    ok, msg = engine_status(cfg)
    if not ok:
        return [f"POC2 engine unavailable: {msg}"]
    if model is None:
        return ["no approved model is deployed"]
    missing = [c for c in expected_counts if c not in (model.get("classes") or [])]
    return ["the model cannot detect " + ", ".join(missing) + " - train a model with these classes"] if missing else []


def live_detector_mode(cfg, model):
    try:
        frozen = frozen_classes(cfg)[:12]
    except Exception:
        return "engine unavailable"
    return ("POC2 detector (12 frozen classes)" if list(model.get("classes") or []) == frozen
            else f"platform detector adapter ({len(model.get('classes') or [])} classes)")
