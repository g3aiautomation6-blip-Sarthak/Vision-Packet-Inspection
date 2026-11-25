"""Workspace health check and local backup / restore (no cloud, no database).

Backup = one ZIP with every workspace file (catalog + recipe revisions, dataset images / annotations / history /
versions / videos, models incl. candidate and approved weights, P2/P3 specialist versions, deployment registry,
evaluation reports, reports, daily CSV records, audit log) plus MANIFEST.json (SHA-256 + size per file).
Excluded (regenerable): thumbnails, exported training datasets and Ultralytics run folders of training jobs, temp files.

    python -m vision_platform.backup create  [--dest DIR]          -> DIR/backup_<timestamp>.zip
    python -m vision_platform.backup verify  ZIP
    python -m vision_platform.backup restore ZIP TARGET_DIR         (TARGET_DIR must be empty or not exist)
    python -m vision_platform.backup health

Restore procedure (documented in README): close the application, restore into a NEW folder, run `health` on it,
then point POC_PLATFORM_WORKSPACE (or platform_config.yaml workspace:) at it. The old workspace is never overwritten.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile
from datetime import datetime
from pathlib import Path

from .storage import current_user, now_iso

STORED = {".jpg", ".jpeg", ".png", ".mp4", ".avi", ".pt", ".onnx", ".zip"}     # already compressed


def _excluded(rel):
    parts = rel.split("/")
    if parts[-1].startswith(".") and parts[-1].endswith(".tmp"):
        return True
    if parts[-1].endswith(".lock"):
        return True
    if len(parts) >= 3 and parts[:3] == ["datasets", "main", "thumbs"]:
        return True
    if len(parts) >= 3 and parts[0] == "training_jobs" and parts[2] in ("data", "run"):
        return True
    return False


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def create_backup(ws_root, dest_dir, progress=None):
    ws_root, dest = Path(ws_root), Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in ws_root.rglob("*") if f.is_file() and not _excluded(f.relative_to(ws_root).as_posix()))
    out = dest / f"backup_{datetime.now():%Y%m%d_%H%M%S}.zip"
    tmp = out.with_suffix(".zip.partial")
    manifest = {"created_at": now_iso(), "created_by": current_user(), "workspace": str(ws_root), "files": {}}
    with zipfile.ZipFile(tmp, "w") as z:
        for i, f in enumerate(files):
            rel = f.relative_to(ws_root).as_posix()
            manifest["files"][rel] = {"sha256": _sha256(f), "size": f.stat().st_size}
            z.write(f, rel, compress_type=zipfile.ZIP_STORED if f.suffix.lower() in STORED else zipfile.ZIP_DEFLATED)
            if progress:
                progress(i + 1, len(files))
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=1))
    os.replace(tmp, out)                                  # a crash never leaves a half backup under the final name
    v = verify_backup(out)
    if not v["ok"]:
        raise RuntimeError(f"backup verification failed: {v['problems'][:5]}")
    return {"path": str(out), "files": len(files), "bytes": out.stat().st_size, "verified": True}


def verify_backup(zip_path):
    problems = []
    with zipfile.ZipFile(zip_path) as z:
        try:
            manifest = json.loads(z.read("MANIFEST.json"))
        except KeyError:
            return {"ok": False, "problems": ["MANIFEST.json missing"], "files": 0}
        names = set(z.namelist())
        for rel, meta in manifest["files"].items():
            if rel not in names:
                problems.append(f"missing {rel}")
                continue
            h = hashlib.sha256()
            with z.open(rel) as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != meta["sha256"]:
                problems.append(f"checksum mismatch {rel}")
    return {"ok": not problems, "problems": problems, "files": len(manifest["files"]),
            "created_at": manifest.get("created_at"), "created_by": manifest.get("created_by")}


def restore_backup(zip_path, target_dir):
    target = Path(target_dir)
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"restore target {target} is not empty - restore into a new folder")
    v = verify_backup(zip_path)
    if not v["ok"]:
        raise RuntimeError(f"backup is damaged, not restored: {v['problems'][:5]}")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name == "MANIFEST.json":
                continue
            dst = (target / name).resolve()
            if target.resolve() not in dst.parents:
                raise RuntimeError(f"unsafe path in backup: {name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(dst, "wb") as fh:
                fh.write(src.read())
    after = {p.relative_to(target).as_posix(): _sha256(p) for p in target.rglob("*") if p.is_file()}
    manifest = json.loads(zipfile.ZipFile(zip_path).read("MANIFEST.json"))
    bad = [r for r, m in manifest["files"].items() if after.get(r) != m["sha256"]]
    if bad:
        raise RuntimeError(f"restored files differ from the backup: {bad[:5]}")
    return {"restored_to": str(target), "files": len(after), "verified": True}


def health(ws_root):
    """Problems a user must see: unreadable JSON, missing referenced files, dangling pointers, torn CSV rows."""
    root = Path(ws_root)
    issues = []
    for f in root.rglob("*.json"):
        rel = f.relative_to(root).as_posix()
        if _excluded(rel):
            continue
        try:
            json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            issues.append({"level": "error", "file": rel, "message": f"unreadable JSON ({type(e).__name__}) - restore "
                           "this file from a backup"})
    models = root / "models"
    reg = {}
    try:
        reg = json.loads((models / "registry.json").read_text(encoding="utf-8")) if (models / "registry.json").exists() else {}
    except Exception:
        pass
    for d in models.iterdir() if models.exists() else []:
        if (d / "model.json").exists():
            try:
                m = json.loads((d / "model.json").read_text(encoding="utf-8"))
                if not (d / m.get("weights", "weights.pt")).exists():
                    issues.append({"level": "error", "file": f"models/{d.name}", "message": "model weights missing"})
            except Exception:
                pass
    if reg.get("deployed_model_id") and not (models / reg["deployed_model_id"] / "model.json").exists():
        issues.append({"level": "error", "file": "models/registry.json",
                       "message": f"deployed model {reg['deployed_model_id']} is missing - restore it from a backup"})
    if reg.get("specialist_id") and not (models / "specialists" / reg["specialist_id"] / "model.onnx").exists():
        issues.append({"level": "error", "file": "models/registry.json", "message": "specialist in use is missing"})
    ds = root / "datasets" / "main"
    for f in (ds / "meta").glob("*.json") if (ds / "meta").exists() else []:
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
            if not (ds / "images" / m["file"]).exists():
                issues.append({"level": "error", "file": f"datasets/main/meta/{f.name}", "message": "image file missing"})
        except Exception:
            pass
    for f in (ds / "videos").glob("*.json") if (ds / "videos").exists() else []:
        try:
            v = json.loads(f.read_text(encoding="utf-8"))
            if not (ds / "videos" / v["file"]).exists():
                issues.append({"level": "error", "file": f"datasets/main/videos/{f.name}", "message": "video file missing"})
        except Exception:
            pass
    for f in (root / "records").rglob("*.csv") if (root / "records").exists() else []:
        try:
            with open(f, encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.reader(fh))
            width = len(rows[0]) if rows else 0
            torn = sum(1 for r in rows[1:] if r and len(r) != width)
            if torn:
                issues.append({"level": "warning", "file": f.relative_to(root).as_posix(),
                               "message": f"{torn} incomplete CSV row(s) (interrupted write) - skipped when read"})
        except Exception as e:
            issues.append({"level": "error", "file": f.relative_to(root).as_posix(), "message": f"unreadable CSV: {e}"})
    return issues


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["create", "verify", "restore", "health"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--dest")
    a = ap.parse_args()
    from .config import load_config
    ws = load_config().workspace
    if a.cmd == "create":
        r = create_backup(ws, a.dest or (ws.parent / "backups"))
    elif a.cmd == "verify":
        r = verify_backup(a.args[0])
    elif a.cmd == "restore":
        r = restore_backup(a.args[0], a.args[1])
    else:
        r = health(ws)
    print(json.dumps(r, indent=1))
    # exit code 0 only for a complete, checked result (vision_platform/exit_codes.py); create / restore raise -> 1
    from .exit_codes import FAILED, OK
    if a.cmd == "verify":
        return OK if r["ok"] else FAILED
    if a.cmd == "health":
        return FAILED if any(i.get("level") == "error" for i in r) else OK
    return OK


if __name__ == "__main__":
    sys.exit(main())
