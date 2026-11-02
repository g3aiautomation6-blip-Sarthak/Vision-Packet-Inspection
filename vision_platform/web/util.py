"""Transport helpers shared by all blueprints: JSON envelopes, input validation, error mapping, safe uploads.

Every API response is  {"ok": true, "data": ...}  or  {"ok": false, "error": {"message", "code", "details"}}.
Business rules stay in vision_platform.services; routes only validate input and translate errors.
"""
import re
import shutil
import time
import uuid
from datetime import date
from pathlib import Path, PurePosixPath

import numpy as np
from flask import current_app, jsonify, request
from flask.json.provider import DefaultJSONProvider

ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,120}$")
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SEGMENT_RE = re.compile(r"^[^<>:\"|?*\x00-\x1f]{1,180}$")

UPLOAD_KINDS = {                                        # what each upload purpose may contain
    "images": {".jpg", ".jpeg", ".png", ".bmp"},
    "yolo": {".jpg", ".jpeg", ".png", ".bmp", ".txt", ".yaml", ".yml", ".csv"},
    "video": {".mp4", ".avi", ".mov", ".mkv", ".m4v"},
    "model": {".pt", ".onnx", ".json"},              # weights of any model adapter (+ an ONNX config.json)
    "specialist": {".onnx", ".json"},
}


class ApiError(Exception):
    def __init__(self, message, status=400, code="bad_request", details=None):
        super().__init__(message)
        self.message, self.status, self.code, self.details = message, status, code, details


class NumpyJSON(DefaultJSONProvider):
    """Service results may contain NumPy scalars / arrays, paths or sets."""

    @staticmethod
    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            v = float(o)
            return None if v != v else v
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        if isinstance(o, Path):
            return str(o)
        return DefaultJSONProvider.default(o)


def ok(data=None, status=200):
    return jsonify({"ok": True, "data": data}), status


def body():
    if request.mimetype == "application/json":
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ApiError("request body must be a JSON object")
        return data
    return dict(request.form)


def req(data, key, kind=str, required=True, default=None, choices=None, lo=None, hi=None):
    """Validated field from a request body."""
    if key not in data or data[key] in (None, ""):
        if required:
            raise ApiError(f"'{key}' is required", code="missing_field")
        return default
    v = data[key]
    try:
        if kind is bool:
            if isinstance(v, str):
                v = v.lower() in ("1", "true", "yes", "on")
            else:
                v = bool(v)
        elif kind is int:
            v = int(v)
        elif kind is float:
            v = float(v)
        elif kind is str:
            v = str(v).strip()
        elif kind in (dict, list):
            if not isinstance(v, kind):
                raise ValueError
    except (TypeError, ValueError):
        raise ApiError(f"'{key}' has an invalid value", code="invalid_field")
    if choices is not None and v not in choices:
        raise ApiError(f"'{key}' must be one of {sorted(choices, key=str)}", code="invalid_field")
    if lo is not None and v < lo or hi is not None and v > hi:
        raise ApiError(f"'{key}' must be between {lo} and {hi}", code="invalid_field")
    return v


def safe_id(value, what="id"):
    if not isinstance(value, str) or not ID_RE.match(value):
        raise ApiError(f"invalid {what}", code="invalid_id")
    return value


def safe_day(value):
    if not value:
        return date.today().isoformat()
    if not DAY_RE.match(value):
        raise ApiError("day must be YYYY-MM-DD", code="invalid_field")
    return value


# ==================================================================== uploads (staged, never a server path)
def upload_root():
    return Path(current_app.config["VP_PLATFORM"].ws.root) / "tmp" / "uploads"


def new_upload(kind):
    if kind not in UPLOAD_KINDS:
        raise ApiError(f"unknown upload kind {kind!r}", code="invalid_field")
    uid = uuid.uuid4().hex
    d = upload_root() / uid
    d.mkdir(parents=True)
    (d / ".kind").write_text(kind, encoding="utf-8")
    return uid


def upload_dir(uid):
    if not isinstance(uid, str) or not re.fullmatch(r"[0-9a-f]{32}", uid):
        raise ApiError("invalid upload id", code="invalid_id")
    d = upload_root() / uid
    if not d.is_dir():
        raise ApiError("upload not found or expired", status=404, code="not_found")
    return d, (d / ".kind").read_text(encoding="utf-8")


def safe_relpath(rel):
    """A client-supplied relative path (folder upload) -> safe relative Path, or ApiError."""
    rel = str(rel or "").replace("\\", "/").strip("/")
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or any(part in ("", ".", "..") or not SEGMENT_RE.match(part) for part in p.parts):
        raise ApiError(f"unsafe file name {rel!r}", code="unsafe_path")
    if len(p.parts) > 8:
        raise ApiError(f"path too deep: {rel!r}", code="unsafe_path")
    return Path(*p.parts)


def store_upload_files(uid, files, relpaths):
    d, kind = upload_dir(uid)
    allowed = UPLOAD_KINDS[kind]
    saved, rejected = [], []
    for f, rel in zip(files, relpaths):
        rp = safe_relpath(rel or f.filename)
        if rp.suffix.lower() not in allowed:
            rejected.append(f"{rp.as_posix()}: unsupported type for a {kind} upload")
            continue
        dst = d / "files" / rp
        dst.parent.mkdir(parents=True, exist_ok=True)
        f.save(dst)
        if dst.stat().st_size == 0:
            dst.unlink()
            rejected.append(f"{rp.as_posix()}: empty file")
            continue
        saved.append(rp.as_posix())
    return saved, rejected


def upload_files(uid):
    d, kind = upload_dir(uid)
    root = d / "files"
    return root, kind, sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []


def drop_upload(uid):
    try:
        d, _ = upload_dir(uid)
        shutil.rmtree(d, ignore_errors=True)
    except ApiError:
        pass


def clean_stale_uploads(max_age_s=24 * 3600):
    root = upload_root()
    if not root.exists():
        return
    for d in root.iterdir():
        try:
            if time.time() - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def strip_report(rep):
    """Evaluation report without the bulky per-image prediction lists (served on demand)."""
    out = dict(rep)
    out["failures"] = [{k: v for k, v in f.items() if k not in ("predictions", "detector_predictions")}
                       for f in rep.get("failures", [])]
    out["inputs"] = {k: len(v) for k, v in (rep.get("inputs") or {}).items()}
    out["per_image"] = [{k: v for k, v in x.items() if k != "detector_outcomes"} for x in rep.get("per_image", [])]
    return out
