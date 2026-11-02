"""Backup of one product variant's annotations BEFORE manual re-boxing. Read-only on the dataset.

    python tools/backup_annotations.py <pid> <vid> "<reason>"

Copies, for every image of the variant INCLUDING archived ones: meta/<id>.json, annotations/<id>.json and
annotations/history/<id>/ (every earlier revision). Image files are not copied (re-boxing never touches them) but
each one is re-hashed and compared with its recorded SHA-1. Writes workspace/backups/annotations_<pid>_<vid>_<time>/
with BACKUP_MANIFEST.json: reason, class order, per image (id, file, recorded + measured SHA-1, archived, status,
revision, boxes), the sha256 of every copied file. Restore = copy the files back (the platform keeps working on them).
"""
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv, p=None):
    import os
    os.chdir(ROOT)
    pid, vid, reason = argv[0], argv[1], argv[2]
    if p is None:
        from vision_platform.core import Platform
        p = Platform()
    ds = p.datasets
    imgs = [m for m in ds.list_images(include_archived=True) if ds.owner_of(m) == (pid, vid)]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bdir = p.ws.root / "backups" / f"annotations_{pid}_{vid}_{stamp}"
    files, rows, bad = {}, [], []
    for m in imgs:
        srcs = [ds.root / "meta" / f"{m['id']}.json", ds.root / "annotations" / f"{m['id']}.json"]
        hd = ds.root / "annotations" / "history" / m["id"]
        srcs += sorted(hd.glob("*.json")) if hd.exists() else []
        for s in srcs:
            if s.exists():
                rel = s.relative_to(ds.root)
                dst = bdir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, dst)
                files[rel.as_posix()] = hashlib.sha256(dst.read_bytes()).hexdigest()
        f = ds.root / "images" / m["file"]
        sha = hashlib.sha1(f.read_bytes()).hexdigest() if f.exists() else None
        if sha != m["sha1"]:
            bad.append(m["id"])
        a = ds.get_annotation(m["id"]) or {}
        rows.append({"image_id": m["id"], "file": m["file"], "original_name": m.get("original_name"),
                     "sha1_recorded": m["sha1"], "sha1_measured": sha, "archived": bool(m.get("archived")),
                     "archive_reason": m.get("archive_reason"), "status": ds.status_of(m["id"]),
                     "revision": a.get("revision"), "history_revisions": len(list(hd.glob("*.json"))) if hd.exists() else 0,
                     "boxes": a.get("boxes") or []})
    man = {"created": stamp, "reason": reason, "product": f"{pid}/{vid}",
           "class_order": list(ds.variant_classes(pid, vid)), "images": len(rows),
           "active": sum(1 for r in rows if not r["archived"]), "archived": sum(1 for r in rows if r["archived"]),
           "image_checksum_mismatches": bad, "files": files, "records": rows,
           "restore": "copy meta/, annotations/ and annotations/history/ back into workspace/datasets/main/ "
                      "(stop the platform first)"}
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "BACKUP_MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("product", "class_order", "images", "active", "archived",
                                          "image_checksum_mismatches")} | {"files": len(files), "backup": str(bdir)},
                     indent=1))
    return man


if __name__ == "__main__":
    main(sys.argv[1:])
