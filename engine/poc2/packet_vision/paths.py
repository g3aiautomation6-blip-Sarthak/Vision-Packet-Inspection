"""Project-relative paths. Nothing in the project hardcodes a machine-specific path."""
import os
from pathlib import Path

from .products import CLASS_NAMES  # noqa: F401  (12 frozen classes, re-exported for convenience)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def video_dirs(cfg):
    """Folders offered as TEST VIDEO sources: station.video_dirs from the config (project-relative) plus the folders in
    the environment variable PACKET_VIDEO_DIR (os.pathsep-separated). Only existing folders are returned."""
    st = getattr(cfg, "station", None)
    dirs = [ROOT / d for d in (getattr(st, "video_dirs", None) or ["videos"])]
    dirs += [Path(d) for d in os.environ.get("PACKET_VIDEO_DIR", "").split(os.pathsep) if d.strip()]
    return [d for d in dirs if d.is_dir()]
