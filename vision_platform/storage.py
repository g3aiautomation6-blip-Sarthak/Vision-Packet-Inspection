"""File-based storage: atomic JSON documents, the workspace folder layout and an append-only audit log.

workspace/
  catalog/classes.json              model classes (packet + defect)
  catalog/packet_types.json         packet types with their appearance revisions
  catalog/products/<id>.json        product + variants
  catalog/recipes/<product>/<variant>/rev_0001.json ...   recipe revisions (immutable once submitted)
  datasets/main/                    images, per-image metadata, annotations (+ history), versions, thumbnails
  models/<model_id>/                model.json + weights.pt ; models/registry.json = deployment pointer + history
  training_jobs/<job_id>/           job.json, progress.json, train.log, exported dataset
  evaluations/<eval_id>.json        evaluation reports
  records/<YYYY-MM-DD>/             daily CSV inspection records
  audit/audit_log.jsonl             every change (who, when, what)
"""
import getpass
import json
import os
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

_audit_lock = threading.Lock()


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def new_id(prefix):
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"


def slugify(text):
    s = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).strip()).strip("_").lower()
    return s or "item"


def current_user():
    try:
        return getpass.getuser()
    except Exception:
        return "operator"


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_json_lenient(path):
    """For LISTINGS: a corrupted / half-written document is skipped (None) instead of breaking the whole list.
    backup.health() reports such files to the user."""
    try:
        return read_json(path)
    except (ValueError, OSError):
        return None


def write_json(path, data):
    """Atomic write: a reader never sees a half-written document (temp file + os.replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    replace_with_retry(tmp, path)
    return path


def replace_with_retry(src, dst, attempts=40, delay=0.025):
    """os.replace that tolerates Windows' transient 'Access is denied' when another reader (a thread, the search
    indexer, an antivirus scan) has the destination open for a moment. Still atomic; a lasting failure is raised."""
    import time
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                try:
                    os.unlink(src)
                except OSError:
                    pass
                raise
            time.sleep(delay * min(1 + i, 8))


class Workspace:
    def __init__(self, root):
        self.root = Path(root)
        for d in ("catalog/products", "catalog/recipes", "datasets/main", "models", "training_jobs",
                  "evaluations", "records", "audit"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def __truediv__(self, other):
        return self.root / other

    def audit(self, action, entity, **details):
        rec = {"at": now_iso(), "user": current_user(), "action": action, "entity": entity, **details}
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with _audit_lock, open(self.root / "audit" / "audit_log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(line)
        return rec

    def read_audit(self, limit=200):
        p = self.root / "audit" / "audit_log.jsonl"
        if not p.exists():
            return []
        lines = p.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(x) for x in reversed(lines) if x.strip()]
