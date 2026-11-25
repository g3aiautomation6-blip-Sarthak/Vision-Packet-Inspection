"""Load platform_config.yaml (merged over built-in defaults) and resolve its paths."""
import copy
import os
from pathlib import Path

import yaml

PLATFORM_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PLATFORM_ROOT / "platform_config.yaml"

DEFAULTS = {
    "engine_root": "engine/poc2",
    "workspace": "workspace",
    "inference": {"device": "cpu", "imgsz": 640, "nms_iou": 0.5, "agnostic_nms": True, "min_conf": 0.25},
    "readiness": {"min_train_instances_per_class": 20, "min_val_instances_per_class": 5,
                  "min_images_per_variant": 10, "min_images_per_new_appearance": 10,
                  "auto_split": {"train": 70, "val": 15, "test": 15}, "near_duplicate_hamming": 4,
                  "tags_require_boxes": False, "max_class_imbalance": 5.0, "enforce_minimums": False,
                  "block_class_without_train_data": False, "block_split_leakage": False},
    "acceptance": {"iou": 0.5, "conf": 0.40, "detection_rule": "precision_recall_balance_v1",
                   "max_precision_recall_difference_pp": 10.0,
                   # NOT detection gates any more (precision_recall_balance_v1 decides); kept for old requirement sets
                   "min_class_precision": 0.90, "min_class_recall": 0.90,
                   "min_eval_instances_per_class": 5, "min_verdict_accuracy": 0.95, "max_false_pass": 0,
                   # RECOMMENDED targets (warnings only - PASS_WITH_WARNINGS, never a FAIL)
                   "recommended_class_precision": 0.95, "recommended_class_recall": 0.95,
                   # statistics of the decision: a metric below a MANDATORY threshold is a FAIL only when the 95 %
                   # interval of the observed rate lies entirely below it; otherwise INSUFFICIENT_EVIDENCE
                   "confidence_level": 0.95, "fail_requires_conclusive_evidence": True,
                   "recommended_defect_identification": 0.9,   # Layer B: share of defective cases whose exact
                                                               # missing / duplicated packets the pipeline names
                   "map_conf": 0.001},                 # detector confidence floor for mAP (Layer A)
    "evidence": {"min_heldout_instances_per_class": 10, "min_heldout_instances_high_risk": 20,
                 "high_risk_classes": [], "require_pass_case": True,
                 "require_missing_case": True, "require_duplicate_case": True, "video_ai_stride": 3},
    # transport of the live video between the station's browser and the backend:
    #   auto   - WebRTC (browser camera) when a network adapter has an IP, else / when WebRTC fails: local mode
    #   webrtc - always WebRTC (needs an adapter with an IP address - LAN cable, Wi-Fi or a loopback adapter)
    #   local  - never WebRTC: the backend opens the USB camera (OpenCV) and the page shows the annotated video as an
    #            MJPEG image from 127.0.0.1 - works with no network at all
    "live": {"uncertain_margin": 0.15, "min_covisible_frames": 5, "transport": "auto"},
    # object EXISTENCE vs class IDENTITY: the detector's confidence is the existence score; an identity specialist
    # (e.g. P2/P3) only decides WHICH class. "fused" = legacy POC2 behaviour (fused identity confidence replaces it).
    "fusion": {"existence_score": "detector", "min_existence_for_identity_lift": 0.40},
    # inspection CYCLE state (live engine + image cycles): packets whose placement hides them (e.g. a packet placed
    # inside the product) are counted once their placement is confirmed by this evidence and then kept for the cycle
    "cycle": {"default_auto_finish_s": 0, "hidden_placement_min_conf": 0.60, "hidden_placement_min_frames": 2,
              "auto_next_after_finish_s": 0},
    "benchmark": {"max_image_latency_ms": 1000, "min_live_ai_fps": 5, "max_finish_latency_ms": 500,
                  "max_cpu_percent": 90},
    # start_weights: further detector architectures a training can start from (YOLOv8n = fallback_base_weights, the
    # default); offline files, each checked to be the network its key names (vision_platform/architectures.py)
    "training": {"fallback_base_weights": "assets/base_weights/yolov8n.pt",
                 "start_weights": {"yolo11n": "assets/base_weights/yolo11n.pt",
                                   "yolo11s": "assets/base_weights/yolo11s.pt"}, "epochs": 50,
                 "imgsz": 640, "batch": 8, "patience": 15, "cpu_threads": 0, "low_priority": True,
                 "min_free_gb": 2.0},
    "camera": {"default_index": 0, "width": 1280, "height": 720},   # backend (OpenCV) camera: requested size
    # Augment & Train (services/augment.py): defaults; each product variant can store its own (Training page)
    # target_variants: generated variants per run (derived per image from the training originals, CPU-friendly);
    # multiplier: maximum variants of one original; default_epochs: epochs of a new Augment & Train run
    "augmentation": {"min_original_images": 100, "target_variants": 750, "multiplier": 10, "preset": "standard",
                     "seed": 0, "ratios": {"train": 70, "val": 15, "test": 15}, "max_attempts": 4,
                     "default_epochs": 50},
    # simple model evaluation (services/simple_eval.py): PASS / WARNING / FAIL used by Evaluation and the registry
    "simple_evaluation": {"max_precision_recall_difference_pp": 10.0, "accuracy_review_at": 0.995, "fit_gap": 0.15},
    # model diagnostics (services/diagnostics.py) - informational signals, never acceptance gates
    "diagnostics": {"threshold_sweep": [0.1, 0.25, 0.4, 0.55, 0.7], "min_epochs_for_diagnosis": 5,
                    "underfit_max_val_metric": 0.5, "overfit_val_loss_rise": 0.10, "overfit_min_epochs_after_best": 10,
                    "unstable_window": 10, "unstable_std": 0.03},
    # cycle-level inspection acceptance (services/cycles.py) - versioned separately from detector acceptance
    "cycle_acceptance": {"profile": "cycle_decision_v1", "max_false_pass": 0, "min_cycle_accuracy": 0.95,
                         "min_cycles": 5, "event_tolerance_s": 3.0},
    # shared resource preflight (services/resources.py): estimates are approximate and configurable
    "resources": {"margin_gb": 0.3, "cpu_busy_percent": 85, "live_during_training": "warn"},
    # frozen dataset-version integrity audit (services/integrity.py)
    "integrity": {"burst_gap_s": 15, "imbalance_warn_ratio": 3.0},
    "annotation": {"held_not_allowed": {}},   # "product/variant": [classes never boxed as 'in hand'] (annotation only)
    # product-specific identity verification (vision_platform/services/verification.py): YOLO detects, an optional
    # per-product MobileNet classifier verifies the identity of configured look-alike classes. These are TRAINING
    # defaults and the CALIBRATION search space only - the thresholds a product uses are calibrated on its validation
    # data and stored in its versioned verification configuration.
    "verification": {
        # 224 px + "video" augmentation: best VALIDATION result for look-alike packets of ~400 px (160 px loses
        # print detail; webcam-style augmentation matches live frames) - selected on validation, not on test
        "training": {"arch": "mnv3l", "imgsz": 224, "pad": 0.10, "epochs": 20, "patience": 6, "batch": 16,
                     "lr": 0.001, "augment": "video", "seed": 0, "min_train_crops_per_class": 10},
        "crops": {"min_side_px": 8, "min_std": 2.0},
        # master switch of the OpenCV shape check (services/shape_verifier.py). It only acts where a product's
        # verification configuration enables "shape" (off by default); false = every product runs without it
        "shape_verification": True,
        "calibration": {"strategies": ["group", "ambiguous"], "ambiguous_max_detector_conf": [0.5, 0.7, 0.9],
                        "overlap_iou": 0.5, "w_spec": [0.5, 1.0, 2.0, 3.0],
                        "min_identity_conf": [0.5, 0.6, 0.7, 0.8, 0.9], "min_classifier_conf": [0.5, 0.7, 0.9],
                        "min_samples": 20, "min_samples_per_class": 5},
    },
    "quality": {},                       # requirement profiles per task type / class risk (vision_platform.requirements)
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _resolve(p):
    p = Path(p)
    return p if p.is_absolute() else (PLATFORM_ROOT / p).resolve()


class PlatformConfig(dict):
    """The merged configuration dict plus resolved paths."""

    @property
    def engine_root(self):
        return _resolve(os.environ.get("POC2_DATA_ROOT") or self["engine_root"])

    @property
    def workspace(self):
        return _resolve(os.environ.get("POC_PLATFORM_WORKSPACE") or self["workspace"])

    def path(self, value):
        return _resolve(value)


class ConfigError(Exception):
    """platform_config.yaml is missing, empty or malformed. The message lists every problem found."""


# VAPT checkpoint "verify the configuration file after installation": the file must exist, not be empty, be a YAML
# mapping, and carry these sections with these types. A missing or empty file is never replaced by silent defaults.
REQUIRED_SECTIONS = {"engine_root": str, "workspace": str, "inference": dict, "acceptance": dict, "training": dict,
                     "inspection_engine": dict, "camera": dict, "live": dict}
# (section, key) -> (type(s), lowest, highest); checked when the key is present
TYPED_VALUES = {("inference", "imgsz"): (int, 32, 4096), ("inference", "min_conf"): ((int, float), 0, 1),
                ("inference", "nms_iou"): ((int, float), 0, 1), ("acceptance", "iou"): ((int, float), 0, 1),
                ("acceptance", "conf"): ((int, float), 0, 1), ("camera", "default_index"): (int, 0, 64),
                ("inspection_engine", "reset_pin_sha256"): (str, None, None)}


def verify_config_data(data, source="platform_config.yaml"):
    """Problems (list of str) of an already parsed configuration; [] = valid."""
    if data is None:
        return [f"{source} is empty"]
    if not isinstance(data, dict):
        return [f"{source} must be a YAML mapping (key: value), not {type(data).__name__}"]
    problems = []
    for key, kind in REQUIRED_SECTIONS.items():
        if key not in data or data[key] in (None, "", {}):
            problems.append(f"{source}: required section '{key}' is missing or empty")
        elif not isinstance(data[key], kind):
            problems.append(f"{source}: '{key}' must be a {kind.__name__}, not {type(data[key]).__name__}")
    for (section, key), (kind, lo, hi) in TYPED_VALUES.items():
        sec = data.get(section)
        if not isinstance(sec, dict) or key not in sec:
            continue
        v = sec[key]
        if isinstance(v, bool) or not isinstance(v, kind):
            names = "/".join(k.__name__ for k in (kind if isinstance(kind, tuple) else (kind,)))
            problems.append(f"{source}: {section}.{key} must be {names}, not {type(v).__name__} ({v!r})")
        elif lo is not None and not (lo <= v <= hi):
            problems.append(f"{source}: {section}.{key} = {v} is outside {lo} .. {hi}")
    return problems


def verify_config_file(path=None):
    """(data, problems) of the configuration file: problems is [] only when the file exists, is not empty and is valid."""
    p = Path(path or DEFAULT_CONFIG)
    if not p.is_file():
        return None, [f"configuration file not found: {p}"]
    text = p.read_text(encoding="utf-8-sig")
    if not text.strip():
        return None, [f"configuration file is empty (0 settings): {p}"]
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        return None, [f"configuration file is not valid YAML: {p}: {e}"]
    return data, verify_config_data(data, p.name)


def load_config(path=None, **overrides):
    """overrides: top-level sections merged over the file, e.g. load_config(workspace="C:/tmp/ws").
    Raises ConfigError when the file is missing, empty or malformed (it is never silently replaced by defaults)."""
    data, problems = verify_config_file(path)
    if problems:
        raise ConfigError("; ".join(problems))
    return PlatformConfig(_merge(_merge(DEFAULTS, data), overrides))
