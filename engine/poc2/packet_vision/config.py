"""Load packet_vision/config.yaml into attribute-accessible sections."""
from pathlib import Path
from types import SimpleNamespace
import yaml

from .paths import ROOT

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


def _ns(d):
    return SimpleNamespace(**{k: _ns(v) if isinstance(v, dict) else v for k, v in d.items()})


def load_config(path=None, **overrides):
    """overrides: dotted keys, e.g. load_config(**{"detector.weights": "x.pt"})."""
    data = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8-sig"))   # tolerate a BOM
    for key, value in overrides.items():
        node = data
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    cfg = _ns(data)
    for section in (cfg.detector,):
        w = Path(section.weights)
        section.weights = str(w if w.is_absolute() else ROOT / w)
    return cfg


def load_validation_config(path=None, **overrides):
    """config.yaml with its validation_mode overrides applied (YOLO V2 + P2/P3 specialist V2 + ByteTrack)."""
    base = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8-sig"))
    return load_config(path, **{**(base.get("validation_mode") or {}), **overrides})
