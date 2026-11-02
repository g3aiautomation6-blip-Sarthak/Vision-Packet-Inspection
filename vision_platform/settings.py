"""Validated operator settings: a small whitelist of operational values, stored in <workspace>/settings.json and applied
over platform_config.yaml at startup (and immediately when saved).

Governed sections (acceptance, evidence, readiness, live verdict rules, inference) are deliberately NOT editable
here: changing them changes what counts as validated, so they stay in platform_config.yaml under change control.
"""
from pathlib import Path

from .storage import current_user, now_iso, read_json_lenient, write_json

G_CAM, G_TRAIN, G_RES, G_STORE = "Camera", "Training defaults", "Training resources", "Storage and backups"
EDITABLE = {
    "camera.default_index": {"type": "int", "min": 0, "max": 9, "label": "Default camera index", "group": G_CAM,
                             "help": "Camera opened by Live Inspection unless another one is chosen there."},
    "training.imgsz": {"type": "choice", "choices": [320, 416, 512, 640, 800, 960], "label": "Image size", "group": G_TRAIN,
                       "help": "Pre-fills Augment & Train's advanced settings."},
    "training.batch": {"type": "int", "min": 1, "max": 64, "label": "Batch", "group": G_TRAIN,
                       "help": "Pre-fills Augment & Train's advanced settings."},
    "training.patience": {"type": "int", "min": 0, "max": 200, "label": "Early-stop patience", "group": G_TRAIN,
                          "help": "Pre-fills Augment & Train's advanced settings."},
    "training.epochs": {"type": "int", "min": 1, "max": 500, "label": "Epochs for jobs started without a value", "group": G_TRAIN,
                        "help": "Only for jobs started through the API. Augment & Train has its own epochs field on the Training page."},
    "training_plan.time_budget_min": {"type": "int", "min": 10, "max": 1440, "label": "Training time budget (minutes)",
                                      "group": G_TRAIN, "help": "Augment & Train plans epochs and augmentation to fit "
                                      "this on this PC (epochs first)."},
    "training_plan.target_epochs": {"type": "int", "min": 10, "max": 300, "label": "Target epochs (automatic plan)",
                                    "group": G_TRAIN, "help": "Used when it fits the time budget."},
    "training.cpu_threads": {"type": "int", "min": 0, "max": 64, "label": "Training CPU threads (0 = half of cores)", "group": G_RES,
                             "help": "Pre-fills Augment & Train's advanced settings."},
    "training.low_priority": {"type": "bool", "label": "Run training at below-normal priority", "group": G_RES,
                              "help": "Keeps Live Inspection responsive while a model trains."},
    "training.min_free_gb": {"type": "float", "min": 0.5, "max": 10000, "label": "Minimum free disk space (GB)", "group": G_RES,
                             "help": "Training does not start below this."},
    "backup.dir": {"type": "dir", "label": "Backup folder (absolute path, outside the workspace)", "group": G_STORE,
                   "help": "Where Logs & Reports → Backups writes. Empty = next to the workspace."},
}
GOVERNED = {
    "acceptance": "model / recipe acceptance criteria - changing them changes what counts as validated",
    "evidence": "held-out evidence requirements for recipe validation",
    "readiness": "dataset readiness minimums that gate training",
    "live": "UNCERTAIN margin and quantity rule of the inspection verdict",
    "inference": "detector operating point used by inspection and evaluation",
    "quality": "requirement profiles per task type and class risk (readiness, acceptance, evidence gates)",
}


class SettingsError(ValueError):
    pass


def _get(cfg, key):
    sec, k = key.split(".")
    return (cfg.get(sec) or {}).get(k)


def _validate(key, value, ws_root):
    spec = EDITABLE.get(key)
    if spec is None:
        raise SettingsError(f"{key} is not an editable setting" + (f" ({GOVERNED[key.split('.')[0]]})"
                                                                     if key.split(".")[0] in GOVERNED else ""))
    t = spec["type"]
    try:
        if t == "int":
            v = int(value)
            if isinstance(value, float) and value != v:
                raise ValueError
        elif t == "float":
            v = float(value)
        elif t == "bool":
            if not isinstance(value, bool):
                raise ValueError
            v = value
        elif t == "choice":
            v = int(value)
            if v not in spec["choices"]:
                raise SettingsError(f"{spec['label']}: choose one of {spec['choices']}")
        elif t == "dir":
            v = str(value).strip()
            p = Path(v)
            if not p.is_absolute():
                raise SettingsError(f"{spec['label']}: an absolute folder path is required")
            if Path(ws_root).resolve() in [p.resolve(), *p.resolve().parents]:
                raise SettingsError(f"{spec['label']}: must be outside the workspace")
            return v
        else:
            raise SettingsError(f"unsupported setting type {t}")
    except SettingsError:
        raise
    except (TypeError, ValueError):
        raise SettingsError(f"{spec['label']}: invalid value {value!r}")
    if "min" in spec and v < spec["min"] or "max" in spec and v > spec["max"]:
        raise SettingsError(f"{spec['label']}: must be between {spec['min']} and {spec['max']}")
    return v


def _set(cfg, key, value):
    sec, k = key.split(".")
    cfg.setdefault(sec, {})[k] = value


def apply_overrides(cfg, ws_root):
    """Apply saved settings (invalid entries are ignored and reported)."""
    data = read_json_lenient(Path(ws_root) / "settings.json") or {}
    problems = []
    for key, value in (data.get("values") or {}).items():
        try:
            _set(cfg, key, _validate(key, value, ws_root))
        except SettingsError as e:
            problems.append(str(e))
    cfg.setdefault("backup", {}).setdefault("dir", str(Path(ws_root).parent / "backups"))
    return problems


def describe(cfg, ws_root):
    return {"editable": [{"key": k, **spec, "value": _get(cfg, k)} for k, spec in EDITABLE.items()],
            "governed": [{"section": s, "reason": r, "values": cfg.get(s)} for s, r in GOVERNED.items()],
            "file": str(Path(ws_root) / "settings.json")}


def save(cfg, ws, changes):
    """Validate ALL changes first (nothing is written if one is invalid), then persist + apply in place."""
    clean = {k: _validate(k, v, ws.root) for k, v in (changes or {}).items()}
    path = ws.root / "settings.json"
    data = read_json_lenient(path) or {"values": {}}
    data.setdefault("values", {}).update(clean)
    data["updated_at"], data["updated_by"] = now_iso(), current_user()
    write_json(path, data)
    for k, v in clean.items():
        _set(cfg, k, v)
    ws.audit("settings.update", "settings", changes=clean)
    return clean
